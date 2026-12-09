from __future__ import annotations
import torch
import torch.nn.functional as F


def sigmoid_focal_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
    reduction: str = "sum",
) -> torch.Tensor:
    prob = inputs.sigmoid()
    ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    p_t = prob * targets + (1 - prob) * (1 - targets)
    loss = ce_loss * (1 - p_t) ** gamma
    alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
    loss = alpha_t * loss
    if reduction == "sum":
        return loss.sum()
    if reduction == "mean":
        return loss.mean()
    return loss


def grid_to_seconds(segments_grid: torch.Tensor, item: dict) -> torch.Tensor:
    if item.get("grid_to_sec_mode") == "uniform_duration":
        return (segments_grid + 0.5) * float(item["token_stride_sec"])
    return (
        segments_grid * float(item["feat_stride"])
        + 0.5 * float(item["feat_num_frames"])
    ) / float(item["fps"])


def segment_iou_1d(target: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
    inter_start = torch.maximum(target[0], candidates[:, 0])
    inter_end = torch.minimum(target[1], candidates[:, 1])
    inter = (inter_end - inter_start).clamp(min=0)
    union = (
        (target[1] - target[0]).clamp(min=0)
        + (candidates[:, 1] - candidates[:, 0]).clamp(min=0)
        - inter
    )
    return inter / union.clamp(min=1e-06)


def temporal_nms(
    segments: torch.Tensor, scores: torch.Tensor, threshold: float
) -> list[int]:
    if segments.numel() == 0:
        return []
    order = scores.argsort(descending=True)
    keep: list[int] = []
    while order.numel() > 0:
        i = int(order[0].item())
        keep.append(i)
        if order.numel() == 1:
            break
        ious = segment_iou_1d(segments[i], segments[order[1:]])
        order = order[1:][ious <= threshold]
    return keep
