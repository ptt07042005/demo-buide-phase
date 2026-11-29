"""Pure-NumPy COCO-style Object Detection Metrics Engine.

Computes exact mAP@50-95 (IoU 0.50:0.05:0.95, 101-point interpolation),
mAP@50, mAP@75, operating-point Precision / Recall / F1, per-class metrics,
7-class COCO-shared fair subset metrics, Confusion Matrix, and Time-of-Day slices.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

IOU_THRESHOLDS = np.linspace(0.50, 0.95, 10, dtype=np.float32)


def box_iou_matrix(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix between boxes1 (N, 4) and boxes2 (M, 4) in xyxy format."""
    if boxes1.shape[0] == 0 or boxes2.shape[0] == 0:
        return np.zeros((boxes1.shape[0], boxes2.shape[0]), dtype=np.float32)

    area1 = np.maximum(0.0, boxes1[:, 2] - boxes1[:, 0]) * np.maximum(0.0, boxes1[:, 3] - boxes1[:, 1])
    area2 = np.maximum(0.0, boxes2[:, 2] - boxes2[:, 0]) * np.maximum(0.0, boxes2[:, 3] - boxes2[:, 1])

    lt = np.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = np.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = np.maximum(0.0, rb - lt)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = area1[:, None] + area2[None, :] - inter
    return np.where(union > 0.0, inter / union, 0.0).astype(np.float32)


def compute_ap_101(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Compute official pycocotools-exact 101-point interpolated Average Precision."""
    if recalls.size == 0 or precisions.size == 0:
        return 0.0

    # Monotonically non-increasing precision envelope from right to left
    prec_env = np.flip(np.maximum.accumulate(np.flip(precisions.astype(np.float64))))
    prec_env_padded = np.append(prec_env, 0.0)

    recall_points = np.linspace(0.0, 1.0, 101)
    inds = np.searchsorted(recalls.astype(np.float64), recall_points, side="left")
    ap = float(np.mean(prec_env_padded[inds]))
    return ap


def _match_image_predictions(
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
    pred_classes: np.ndarray,
    gt_boxes: np.ndarray,
    gt_classes: np.ndarray,
    iou_thresholds: np.ndarray,
) -> np.ndarray:
    """Greedy one-to-one matching per IoU threshold; returns bool array (num_preds, num_ious)."""
    num_preds = pred_boxes.shape[0]
    num_ious = iou_thresholds.shape[0]
    correct = np.zeros((num_preds, num_ious), dtype=bool)
    if num_preds == 0 or gt_boxes.shape[0] == 0:
        return correct

    order = np.argsort(pred_scores)[::-1]
    sorted_boxes = pred_boxes[order]
    sorted_classes = pred_classes[order]
    iou_mat = box_iou_matrix(sorted_boxes, gt_boxes)

    sorted_correct = np.zeros((num_preds, num_ious), dtype=bool)
    for t_idx, iou_thr in enumerate(iou_thresholds):
        gt_matched = np.zeros(gt_boxes.shape[0], dtype=bool)
        for p_idx in range(num_preds):
            cls_id = sorted_classes[p_idx]
            cand_gt = np.where((gt_classes == cls_id) & (~gt_matched))[0]
            if cand_gt.size == 0:
                continue
            ious = iou_mat[p_idx, cand_gt]
            best_pos = int(np.argmax(ious))
            if ious[best_pos] >= iou_thr:
                gt_matched[cand_gt[best_pos]] = True
                sorted_correct[p_idx, t_idx] = True

    correct[order] = sorted_correct
    return correct


def update_confusion_matrix(
    cm: np.ndarray,
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
    pred_classes: np.ndarray,
    gt_boxes: np.ndarray,
    gt_classes: np.ndarray,
    num_classes: int,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.50,
) -> None:
    """Update (num_classes + 1) x (num_classes + 1) confusion matrix (rows=pred, cols=gt).

    Last index (`num_classes`) represents `background` (FP in last column, FN in last row).
    """
    keep = pred_scores >= conf_threshold
    p_boxes = pred_boxes[keep]
    p_scores = pred_scores[keep]
    p_cls = pred_classes[keep]

    if p_boxes.shape[0] == 0:
        for g in gt_classes:
            cm[num_classes, int(g)] += 1
        return
    if gt_boxes.shape[0] == 0:
        for p in p_cls:
            cm[int(p), num_classes] += 1
        return

    order = np.argsort(p_scores)[::-1]
    p_boxes = p_boxes[order]
    p_cls = p_cls[order]

    iou_mat = box_iou_matrix(gt_boxes, p_boxes)  # (G, P)
    gt_matched = np.zeros(gt_boxes.shape[0], dtype=bool)
    pred_matched = np.zeros(p_boxes.shape[0], dtype=bool)

    # Match highest-IoU pairs above threshold (standard Ultralytics ConfusionMatrix)
    pairs = np.argwhere(iou_mat >= iou_threshold)
    if pairs.shape[0] > 0:
        pair_ious = iou_mat[pairs[:, 0], pairs[:, 1]]
        for idx in np.argsort(pair_ious)[::-1]:
            g_i, p_i = int(pairs[idx, 0]), int(pairs[idx, 1])
            if not gt_matched[g_i] and not pred_matched[p_i]:
                gt_matched[g_i] = True
                pred_matched[p_i] = True
                cm[int(p_cls[p_i]), int(gt_classes[g_i])] += 1

    # Unmatched GTs -> False Negatives (predicted background)
    for g_i in np.where(~gt_matched)[0]:
        cm[num_classes, int(gt_classes[g_i])] += 1

    # Unmatched Predictions -> False Positives (true background)
    for p_i in np.where(~pred_matched)[0]:
        cm[int(p_cls[p_i]), num_classes] += 1


def evaluate_predictions(
    predictions_by_image: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]],
    ground_truths_by_image: Dict[str, Tuple[np.ndarray, np.ndarray]],
    class_names: Sequence[str],
    coco_shared_ids: Optional[Sequence[int]] = None,
    op_conf_threshold: float = 0.25,
    match_iou_threshold: float = 0.50,
    image_subset: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Evaluate object detection predictions against ground truth on an image set.

    Args:
        predictions_by_image: img_id -> (boxes_xyxy [P,4], scores [P], class_ids [P])
        ground_truths_by_image: img_id -> (boxes_xyxy [G,4], class_ids [G])
        class_names: ordered list of canonical class names (length = num_classes)
        coco_shared_ids: optional subset of class IDs for fair COCO domain comparison
        op_conf_threshold: confidence threshold for operating-point Precision/Recall/CM
        match_iou_threshold: IoU threshold for operating-point Precision/Recall/CM
        image_subset: optional list of image IDs to evaluate (e.g., daytime or night slice)
    """
    num_classes = len(class_names)
    img_ids = list(image_subset) if image_subset is not None else sorted(ground_truths_by_image.keys())

    all_tp_curves: List[np.ndarray] = []
    all_scores: List[np.ndarray] = []
    all_pred_cls: List[np.ndarray] = []
    all_gt_cls: List[np.ndarray] = []

    cm = np.zeros((num_classes + 1, num_classes + 1), dtype=np.int64)

    for img_id in img_ids:
        gt_boxes, gt_cls = ground_truths_by_image.get(
            img_id, (np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.int64))
        )
        p_boxes, p_scores, p_cls = predictions_by_image.get(
            img_id,
            (
                np.empty((0, 4), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0,), dtype=np.int64),
            ),
        )
        gt_boxes = np.asarray(gt_boxes, dtype=np.float32).reshape(-1, 4)
        gt_cls = np.asarray(gt_cls, dtype=np.int64).reshape(-1)
        p_boxes = np.asarray(p_boxes, dtype=np.float32).reshape(-1, 4)
        p_scores = np.asarray(p_scores, dtype=np.float32).reshape(-1)
        p_cls = np.asarray(p_cls, dtype=np.int64).reshape(-1)

        tp_mat = _match_image_predictions(p_boxes, p_scores, p_cls, gt_boxes, gt_cls, IOU_THRESHOLDS)
        all_tp_curves.append(tp_mat)
        all_scores.append(p_scores)
        all_pred_cls.append(p_cls)
        all_gt_cls.append(gt_cls)

        update_confusion_matrix(
            cm=cm,
            pred_boxes=p_boxes,
            pred_scores=p_scores,
            pred_classes=p_cls,
            gt_boxes=gt_boxes,
            gt_classes=gt_cls,
            num_classes=num_classes,
            conf_threshold=op_conf_threshold,
            iou_threshold=match_iou_threshold,
        )

    tp_cat = np.concatenate(all_tp_curves, axis=0) if all_tp_curves else np.zeros((0, len(IOU_THRESHOLDS)), dtype=bool)
    scores_cat = np.concatenate(all_scores, axis=0) if all_scores else np.zeros((0,), dtype=np.float32)
    pred_cls_cat = np.concatenate(all_pred_cls, axis=0) if all_pred_cls else np.zeros((0,), dtype=np.int64)
    gt_cls_cat = np.concatenate(all_gt_cls, axis=0) if all_gt_cls else np.zeros((0,), dtype=np.int64)

    # Sort globally by descending score
    if scores_cat.size > 0:
        global_order = np.argsort(scores_cat)[::-1]
        tp_cat = tp_cat[global_order]
        scores_cat = scores_cat[global_order]
        pred_cls_cat = pred_cls_cat[global_order]

    iou50_idx = 0
    iou75_idx = 5
    match_idx = int(np.argmin(np.abs(IOU_THRESHOLDS - match_iou_threshold)))

    per_class: Dict[str, Dict[str, Any]] = {}
    present_cids: List[int] = []

    total_tp_op = 0
    total_fp_op = 0
    total_fn_op = 0

    for cid, cname in enumerate(class_names):
        n_gt = int(np.sum(gt_cls_cat == cid))
        c_mask = pred_cls_cat == cid
        n_pred_all = int(np.sum(c_mask))

        # Operating point TP / FP / FN at conf >= op_conf_threshold
        op_mask = c_mask & (scores_cat >= op_conf_threshold)
        tp_op = int(np.sum(tp_cat[op_mask, match_idx])) if np.any(op_mask) else 0
        pred_op = int(np.sum(op_mask))
        fp_op = pred_op - tp_op
        fn_op = max(0, n_gt - tp_op)

        prec_op = tp_op / (tp_op + fp_op) if (tp_op + fp_op) > 0 else 0.0
        rec_op = tp_op / n_gt if n_gt > 0 else 0.0
        f1_op = (2.0 * prec_op * rec_op / (prec_op + rec_op)) if (prec_op + rec_op) > 0 else 0.0

        total_tp_op += tp_op
        total_fp_op += fp_op
        total_fn_op += fn_op

        ap_per_iou = np.zeros(len(IOU_THRESHOLDS), dtype=np.float64)
        if n_gt > 0:
            present_cids.append(cid)
            if n_pred_all > 0:
                c_tp = tp_cat[c_mask].astype(np.float64)
                c_fp = 1.0 - c_tp
                cum_tp = np.cumsum(c_tp, axis=0)
                cum_fp = np.cumsum(c_fp, axis=0)
                rec_curve = cum_tp / float(n_gt)
                prec_curve = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)
                for t_idx in range(len(IOU_THRESHOLDS)):
                    ap_per_iou[t_idx] = compute_ap_101(rec_curve[:, t_idx], prec_curve[:, t_idx])

        per_class[cname] = {
            "class_id": cid,
            "gt_count": n_gt,
            "pred_count_op": pred_op,
            "tp": tp_op,
            "fp": fp_op,
            "fn": fn_op,
            "precision": round(float(prec_op), 4),
            "recall": round(float(rec_op), 4),
            "f1": round(float(f1_op), 4),
            "ap50": round(float(ap_per_iou[iou50_idx]), 4),
            "ap75": round(float(ap_per_iou[iou75_idx]), 4),
            "ap50_95": round(float(np.mean(ap_per_iou)), 4),
        }

    def _aggregate_ids(cids: Sequence[int]) -> Dict[str, float]:
        valid = [c for c in cids if per_class[class_names[c]]["gt_count"] > 0]
        if not valid:
            return {"mAP50_95": 0.0, "mAP50": 0.0, "mAP75": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
        m50_95 = float(np.mean([per_class[class_names[c]]["ap50_95"] for c in valid]))
        m50 = float(np.mean([per_class[class_names[c]]["ap50"] for c in valid]))
        m75 = float(np.mean([per_class[class_names[c]]["ap75"] for c in valid]))
        prec = float(np.mean([per_class[class_names[c]]["precision"] for c in valid]))
        rec = float(np.mean([per_class[class_names[c]]["recall"] for c in valid]))
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        return {
            "mAP50_95": round(m50_95, 4),
            "mAP50": round(m50, 4),
            "mAP75": round(m75, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }

    overall = _aggregate_ids(present_cids)
    micro_prec = total_tp_op / (total_tp_op + total_fp_op) if (total_tp_op + total_fp_op) > 0 else 0.0
    micro_rec = total_tp_op / (total_tp_op + total_fn_op) if (total_tp_op + total_fn_op) > 0 else 0.0
    overall["micro_precision"] = round(float(micro_prec), 4)
    overall["micro_recall"] = round(float(micro_rec), 4)
    overall["num_images"] = len(img_ids)
    overall["total_gt_boxes"] = int(gt_cls_cat.size)
    overall["total_tp"] = int(total_tp_op)
    overall["total_fp"] = int(total_fp_op)
    overall["total_fn"] = int(total_fn_op)

    result: Dict[str, Any] = {
        "overall": overall,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "confusion_labels": list(class_names) + ["background"],
    }
    if coco_shared_ids:
        result["coco_shared_7_classes"] = _aggregate_ids(coco_shared_ids)

    return result
