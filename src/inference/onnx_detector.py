"""Pure ONNX Runtime YOLO11 / YOLOv8 Detector (zero PyTorch dependency).

Designed for low-RAM (~150-200 MB) CPU inference on Streamlit Community Cloud
while keeping mathematically faithful letterbox preprocessing, vectorized NMS,
and explicit COCO -> BDD100K class remapping for Milestone 0 Zero-shot.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import onnxruntime as ort

from src.utils.config_loader import get_class_color, load_classes_config


@dataclass
class Detection:
    """Single object detection in original image pixel coordinates."""

    box_xyxy: Tuple[float, float, float, float]
    score: float
    class_id: int
    class_name: str


def letterbox(
    image_rgb: np.ndarray,
    new_shape: Tuple[int, int] = (640, 640),
    color: Tuple[int, int, int] = (114, 114, 114),
) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    """Resize and pad RGB image while preserving aspect ratio (Ultralytics standard)."""
    orig_h, orig_w = image_rgb.shape[:2]
    target_h, target_w = int(new_shape[0]), int(new_shape[1])

    scale = min(target_w / orig_w, target_h / orig_h)
    new_unpad_w = int(round(orig_w * scale))
    new_unpad_h = int(round(orig_h * scale))

    dw = (target_w - new_unpad_w) / 2.0
    dh = (target_h - new_unpad_h) / 2.0

    if (orig_w, orig_h) != (new_unpad_w, new_unpad_h):
        resized = cv2.resize(image_rgb, (new_unpad_w, new_unpad_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = image_rgb

    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))

    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )
    return padded, scale, (dw, dh)


def nms_boxes_numpy(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float,
) -> np.ndarray:
    """Fast vectorized greedy Non-Maximum Suppression in pure NumPy."""
    if boxes.shape[0] == 0:
        return np.empty((0,), dtype=np.int64)

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

    order = scores.argsort()[::-1]
    keep: List[int] = []

    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break

        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])

        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter
        iou = np.where(union > 0.0, inter / union, 0.0)
        order = rest[iou <= iou_threshold]

    return np.array(keep, dtype=np.int64)


def decode_yolo_output(
    raw_output: np.ndarray,
    orig_shape: Tuple[int, int],
    scale: float,
    pad: Tuple[float, float],
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.50,
    max_det: int = 300,
    class_remap: Optional[Dict[int, int]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode Ultralytics YOLOv8/YOLO11 ONNX output into (boxes_xyxy, scores, class_ids).

    Supports both:
    - Standard export: shape (1, 4 + nc, num_anchors) or (1, num_anchors, 4 + nc)
    - End-to-end NMS export: shape (1, num_det, 6) -> [x1, y1, x2, y2, score, cls]
    """
    out = np.asarray(raw_output, dtype=np.float32)
    if out.ndim == 3:
        out = out[0]

    orig_h, orig_w = orig_shape
    pad_w, pad_h = pad

    # Case A: End-to-end NMS ONNX output (N, 6) where N != 4+nc
    if out.ndim == 2 and out.shape[1] == 6 and out.shape[0] != 13 and out.shape[0] != 84:
        mask = out[:, 4] >= conf_threshold
        out = out[mask]
        if out.shape[0] == 0:
            return (
                np.empty((0, 4), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0,), dtype=np.int64),
            )
        boxes = out[:, :4].copy()
        scores = out[:, 4].copy()
        class_ids = out[:, 5].astype(np.int64)
        boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - pad_w) / scale, 0.0, orig_w)
        boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - pad_h) / scale, 0.0, orig_h)
        if class_remap is not None:
            keep_mask = np.array([int(c) in class_remap for c in class_ids], dtype=bool)
            boxes = boxes[keep_mask]
            scores = scores[keep_mask]
            class_ids = np.array([class_remap[int(c)] for c in class_ids[keep_mask]], dtype=np.int64)
        if scores.shape[0] > max_det:
            top_idx = np.argsort(scores)[::-1][:max_det]
            boxes, scores, class_ids = boxes[top_idx], scores[top_idx], class_ids[top_idx]
        return boxes, scores, class_ids

    # Case B: Standard Ultralytics YOLO11/v8 output (4 + nc, N) -> transpose to (N, 4 + nc)
    if out.ndim == 2 and (out.shape[0] < out.shape[1] or (out.shape[1] <= 4 and out.shape[0] > 4)):
        preds = out.T
    else:
        preds = out

    if preds.shape[0] == 0 or preds.shape[1] <= 4:
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
        )

    xywh = preds[:, :4]
    cls_scores = preds[:, 4:]

    # If COCO -> BDD100K remapping is active, evaluate only mapped COCO columns!
    # This avoids unmapped COCO classes (e.g. `bench`, `backpack`) suppressing a valid mapped class.
    if class_remap is not None:
        mapped_coco_cols = sorted(c for c in class_remap.keys() if c < cls_scores.shape[1])
        if not mapped_coco_cols:
            return (
                np.empty((0, 4), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0,), dtype=np.int64),
            )
        sub_scores = cls_scores[:, mapped_coco_cols]
        best_local = np.argmax(sub_scores, axis=1)
        scores = sub_scores[np.arange(sub_scores.shape[0]), best_local]
        keep_conf = scores >= conf_threshold
        if not np.any(keep_conf):
            return (
                np.empty((0, 4), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0,), dtype=np.int64),
            )
        xywh = xywh[keep_conf]
        scores = scores[keep_conf]
        best_local = best_local[keep_conf]
        class_ids = np.array(
            [class_remap[mapped_coco_cols[int(idx)]] for idx in best_local],
            dtype=np.int64,
        )
    else:
        class_ids = np.argmax(cls_scores, axis=1).astype(np.int64)
        scores = cls_scores[np.arange(cls_scores.shape[0]), class_ids]
        keep_conf = scores >= conf_threshold
        if not np.any(keep_conf):
            return (
                np.empty((0, 4), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0,), dtype=np.int64),
            )
        xywh = xywh[keep_conf]
        scores = scores[keep_conf]
        class_ids = class_ids[keep_conf]

    # Pre-limit candidates before per-class NMS for speed (standard Ultralytics max_nms=30000)
    if scores.shape[0] > 30000:
        top_pre = np.argsort(scores)[::-1][:30000]
        xywh, scores, class_ids = xywh[top_pre], scores[top_pre], class_ids[top_pre]

    # Convert cx, cy, w, h -> x1, y1, x2, y2 in letterbox coordinates
    half_w = xywh[:, 2] / 2.0
    half_h = xywh[:, 3] / 2.0
    boxes = np.stack(
        [xywh[:, 0] - half_w, xywh[:, 1] - half_h, xywh[:, 0] + half_w, xywh[:, 1] + half_h],
        axis=1,
    )

    # Map back to original image pixels
    boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - pad_w) / scale, 0.0, orig_w)
    boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - pad_h) / scale, 0.0, orig_h)

    # Class-aware NMS (offset coordinates by class_id * max_wh — fast & exact)
    max_wh = 7680.0
    offsets = class_ids.astype(np.float32)[:, None] * max_wh
    keep_idx = nms_boxes_numpy(boxes + offsets, scores, iou_threshold=iou_threshold)

    boxes = boxes[keep_idx]
    scores = scores[keep_idx]
    class_ids = class_ids[keep_idx]

    if scores.shape[0] > max_det:
        top_k = np.argsort(scores)[::-1][:max_det]
        boxes, scores, class_ids = boxes[top_k], scores[top_k], class_ids[top_k]

    return boxes, scores, class_ids


class ONNXDetector:
    """Lightweight YOLO11/v8 ONNX Runtime inference wrapper."""

    def __init__(
        self,
        onnx_path: Path | str,
        classes_cfg: Optional[Dict[str, Any]] = None,
        is_coco_model: bool = False,
        default_imgsz: int = 640,
        providers: Optional[Sequence[str]] = None,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.exists():
            raise FileNotFoundError(f"ONNX weights not found: {self.onnx_path}")

        self.classes_cfg = classes_cfg or load_classes_config()
        self.names: Dict[int, str] = self.classes_cfg["names"]
        self.is_coco_model = bool(is_coco_model)
        self.class_remap = self.classes_cfg["coco_to_bdd_id"] if self.is_coco_model else None

        avail = ort.get_available_providers()
        if providers is None:
            chosen = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
            if not chosen:
                chosen = ["CPUExecutionProvider"]
        else:
            chosen = list(providers)

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(self.onnx_path), sess_options=sess_opts, providers=chosen
        )
        self.input_meta = self.session.get_inputs()[0]
        self.input_name = self.input_meta.name
        self.output_name = self.session.get_outputs()[0].name

        # Detect static (H, W) from ONNX graph or fall back to default_imgsz
        shape = self.input_meta.shape
        h = shape[2] if len(shape) >= 4 and isinstance(shape[2], int) and shape[2] > 0 else default_imgsz
        w = shape[3] if len(shape) >= 4 and isinstance(shape[3], int) and shape[3] > 0 else default_imgsz
        self.input_hw = (int(h), int(w))

    def predict_arrays(
        self,
        image_rgb: np.ndarray,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.50,
        max_det: int = 300,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Run inference on an RGB uint8 numpy image; returns (boxes, scores, class_ids, latency_ms)."""
        t0 = time.perf_counter()
        orig_h, orig_w = image_rgb.shape[:2]
        padded, scale, pad = letterbox(image_rgb, new_shape=self.input_hw)

        blob = padded.astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[None, ...]
        blob = np.ascontiguousarray(blob)

        raw_out = self.session.run([self.output_name], {self.input_name: blob})[0]
        boxes, scores, class_ids = decode_yolo_output(
            raw_output=raw_out,
            orig_shape=(orig_h, orig_w),
            scale=scale,
            pad=pad,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            max_det=max_det,
            class_remap=self.class_remap,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return boxes, scores, class_ids, latency_ms

    def predict(
        self,
        image_rgb: np.ndarray,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.50,
        max_det: int = 300,
        allowed_classes: Optional[Sequence[str]] = None,
    ) -> Tuple[List[Detection], float]:
        """Run inference and return structured Detection objects + latency_ms."""
        boxes, scores, class_ids, latency_ms = self.predict_arrays(
            image_rgb=image_rgb,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            max_det=max_det,
        )
        allowed_set = set(allowed_classes) if allowed_classes is not None else None
        detections: List[Detection] = []
        for box, score, cid in zip(boxes, scores, class_ids):
            cname = self.names.get(int(cid), f"class_{int(cid)}")
            if allowed_set is not None and cname not in allowed_set:
                continue
            detections.append(
                Detection(
                    box_xyxy=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                    score=float(score),
                    class_id=int(cid),
                    class_name=cname,
                )
            )
        return detections, latency_ms


def draw_detections(
    image_rgb: np.ndarray,
    detections: Sequence[Detection],
    classes_cfg: Optional[Dict[str, Any]] = None,
    show_conf: bool = True,
) -> np.ndarray:
    """Render clean, readable bounding boxes and class labels onto an RGB image copy."""
    cfg = classes_cfg or load_classes_config()
    canvas = image_rgb.copy()
    h, w = canvas.shape[:2]
    thickness = max(2, int(round(min(h, w) / 420.0)))
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.45, min(h, w) / 1400.0)

    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det.box_xyxy]
        color = get_class_color(det.class_name, cfg)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

        label = f"{det.class_name} {det.score:.2f}" if show_conf else det.class_name
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, max(1, thickness - 1))

        # Place label above box if space allows, else inside top-left of box
        ty_top = y1 - th - baseline - 4
        if ty_top < 0:
            ty_top = y1
            ty_bottom = min(h - 1, y1 + th + baseline + 4)
            text_y = ty_bottom - baseline - 2
        else:
            ty_bottom = y1
            text_y = y1 - baseline - 2

        tx_right = min(w - 1, x1 + tw + 6)
        cv2.rectangle(canvas, (x1, ty_top), (tx_right, ty_bottom), color, -1)

        # Pick dark or white text based on luminance of pill color
        lum = 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]
        text_color = (15, 23, 42) if lum > 155 else (255, 255, 255)
        cv2.putText(
            canvas,
            label,
            (x1 + 3, text_y),
            font,
            font_scale,
            text_color,
            max(1, thickness - 1),
            cv2.LINE_AA,
        )

    return canvas


def annotate_video(
    detector: ONNXDetector,
    input_video_path: Path | str,
    output_video_path: Path | str,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.50,
    frame_stride: int = 2,
    max_frames: int = 180,
    allowed_classes: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Run frame-by-frame ONNX detection on a short video clip and write annotated MP4."""
    cap = cv2.VideoCapture(str(input_video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video file: {input_video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_fps = max(5.0, fps / max(1, frame_stride))

    out_path = Path(output_video_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Try avc1 (H.264) first for browser playback, fallback to mp4v
    writer = None
    for codec in ("avc1", "H264", "mp4v"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        cand = cv2.VideoWriter(str(out_path), fourcc, out_fps, (width, height))
        if cand.isOpened():
            writer = cand
            break
        cand.release()
    if writer is None:
        cap.release()
        raise RuntimeError("Could not initialize OpenCV VideoWriter for MP4 output.")

    processed = 0
    frame_idx = 0
    total_dets = 0
    latencies: List[float] = []

    try:
        while processed < max_frames:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            if frame_idx % max(1, frame_stride) != 0:
                frame_idx += 1
                continue

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            dets, lat_ms = detector.predict(
                frame_rgb,
                conf_threshold=conf_threshold,
                iou_threshold=iou_threshold,
                allowed_classes=allowed_classes,
            )
            annotated_rgb = draw_detections(frame_rgb, dets, classes_cfg=detector.classes_cfg)
            writer.write(cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR))

            latencies.append(lat_ms)
            total_dets += len(dets)
            processed += 1
            frame_idx += 1
    finally:
        cap.release()
        writer.release()

    avg_ms = float(np.mean(latencies)) if latencies else 0.0
    return {
        "frames_processed": processed,
        "total_detections": total_dets,
        "avg_latency_ms": round(avg_ms, 2),
        "avg_fps": round(1000.0 / avg_ms, 2) if avg_ms > 0 else 0.0,
        "output_path": str(out_path),
    }
