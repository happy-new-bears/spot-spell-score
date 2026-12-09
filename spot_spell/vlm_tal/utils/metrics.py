from __future__ import annotations
from collections import defaultdict
import torch


def segment_iou(a: list[float] | torch.Tensor, b: list[float] | torch.Tensor) -> float:
    if isinstance(a, torch.Tensor):
        a = [float(a[0]), float(a[1])]
    if isinstance(b, torch.Tensor):
        b = [float(b[0]), float(b[1])]
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(0.0, a[1] - a[0]) + max(0.0, b[1] - b[0]) - inter
    return inter / max(union, 1e-06)


def evaluate_map(
    predictions: list[dict], ground_truth: dict, tiou_thresholds: list[float]
) -> dict[str, float]:
    gt_by_class = defaultdict(list)
    pred_by_class = defaultdict(list)
    for video_id, item in ground_truth.items():
        for ann in item["annotations"]:
            gt_by_class[int(ann["label_id"])].append(
                {"video_id": video_id, "segment": ann["segment"], "used": False}
            )
    for pred in predictions:
        pred_by_class[int(pred["label_id"])].append(pred)
    metrics = {}
    for thr in tiou_thresholds:
        aps = []
        for cls_id, gt_items in gt_by_class.items():
            preds = sorted(
                pred_by_class.get(cls_id, []), key=lambda x: x["score"], reverse=True
            )
            gt_state = [
                {"video_id": g["video_id"], "segment": g["segment"], "used": False}
                for g in gt_items
            ]
            tp = []
            fp = []
            for pred in preds:
                best_iou = 0.0
                best_idx = -1
                for idx, gt in enumerate(gt_state):
                    if gt["used"] or gt["video_id"] != pred["video_id"]:
                        continue
                    iou = segment_iou(pred["segment"], gt["segment"])
                    if iou > best_iou:
                        best_iou = iou
                        best_idx = idx
                if best_iou >= thr and best_idx >= 0:
                    gt_state[best_idx]["used"] = True
                    tp.append(1.0)
                    fp.append(0.0)
                else:
                    tp.append(0.0)
                    fp.append(1.0)
            aps.append(average_precision(tp, fp, len(gt_items)))
        metrics[f"mAP@{thr:.1f}"] = sum(aps) / max(len(aps), 1)
    metrics["avg_mAP"] = sum(metrics.values()) / max(len(metrics), 1)
    metrics["num_predictions"] = float(len(predictions))
    return metrics


def average_precision(tp: list[float], fp: list[float], num_gt: int) -> float:
    if num_gt == 0:
        return 0.0
    if len(tp) == 0:
        return 0.0
    tp_t = torch.tensor(tp).cumsum(0)
    fp_t = torch.tensor(fp).cumsum(0)
    recalls = tp_t / max(num_gt, 1)
    precisions = tp_t / torch.clamp(tp_t + fp_t, min=1e-06)
    ap = 0.0
    prev_recall = 0.0
    for recall, precision in zip(recalls.tolist(), precisions.tolist()):
        ap += precision * max(0.0, recall - prev_recall)
        prev_recall = recall
    return float(ap)
