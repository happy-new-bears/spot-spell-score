from __future__ import annotations
import json
import math
from pathlib import Path
from typing import Any
import numpy as np
import torch
from torch.utils.data import Dataset


def feature_timing(
    meta: dict[str, Any], fallback_fps: float | None = None
) -> dict[str, float]:
    fps = meta.get("fps", fallback_fps if fallback_fps is not None else 25.0)
    return {
        "fps": float(fps),
        "feat_stride": float(meta.get("feat_stride", meta.get("clip_stride", 1.0))),
        "feat_num_frames": float(
            meta.get("feat_num_frames", meta.get("clip_len", 1.0))
        ),
    }


class FineFSInferenceDataset(Dataset):
    def __init__(
        self,
        fine_ann_json: Path,
        qwen_dir: Path,
        dense_dir: Path | None = None,
        flow_dir: Path | None = None,
    ) -> None:
        self.database = json.loads(fine_ann_json.read_text())["database"]
        self.qwen_dir = qwen_dir
        self.dense_dir = dense_dir
        self.flow_dir = flow_dir
        self.ids = []
        for video_id in sorted(self.database.keys(), key=int):
            if (qwen_dir / f"{video_id}.npy").exists() and (
                qwen_dir / f"{video_id}.json"
            ).exists():
                self.ids.append(video_id)
        if not self.ids:
            raise RuntimeError(f"No usable videos found in {qwen_dir}")

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> dict[str, Any]:
        video_id = self.ids[index]
        meta_item = self.database[video_id]
        feats = np.load(self.qwen_dir / f"{video_id}.npy").astype("float32")
        feat_meta = json.loads((self.qwen_dir / f"{video_id}.json").read_text())
        dense_feats, dense_meta = (None, {})
        if self.dense_dir is not None:
            dnpy = self.dense_dir / f"{video_id}.npy"
            dmeta = self.dense_dir / f"{video_id}.json"
            if dnpy.exists() and dmeta.exists():
                dense_feats = torch.from_numpy(np.load(dnpy).astype("float32"))
                dm = json.loads(dmeta.read_text())
                dense_meta = feature_timing(
                    dm, fallback_fps=float(feat_meta.get("fps", 25.0))
                )
        flow_feats, flow_meta = (None, {})
        if self.flow_dir is not None:
            fnpy = self.flow_dir / f"{video_id}_flow.npy"
            fts = self.flow_dir / f"{video_id}_timestamps_ms.npy"
            if fnpy.exists() and fts.exists():
                fl = np.load(fnpy).astype("float32")
                ts = np.load(fts) / 1000.0
                n = min(len(fl), len(ts))
                if n >= 2:
                    fps_path = self.flow_dir / f"{video_id}_fps.npy"
                    ffps = float(np.load(fps_path)) if fps_path.exists() else 25.0
                    stride_frames = float(np.median(np.diff(ts[:n]))) * ffps
                    flow_feats = torch.from_numpy(fl[:n])
                    flow_meta = {
                        "fps": ffps,
                        "feat_stride": stride_frames,
                        "feat_num_frames": stride_frames,
                    }
        return {
            "video_id": video_id,
            "qwen_feats": torch.from_numpy(feats),
            "segments_sec": torch.zeros((0, 2), dtype=torch.float32),
            "coarse_labels": torch.zeros((0,), dtype=torch.long),
            "fine_labels": torch.zeros((0,), dtype=torch.long),
            "subset": meta_item["subset"],
            "program_type": meta_item["program_type"],
            **feature_timing(feat_meta),
            "dense_feats": dense_feats,
            "dense_meta": dense_meta,
            "flow_feats": flow_feats,
            "flow_meta": flow_meta,
        }


def collate_video_list(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return batch


def seconds_to_finefs_time(start_sec: float, end_sec: float) -> str:
    start_int = max(0, int(math.floor(start_sec)))
    end_int = max(start_int, int(math.ceil(end_sec)))
    start_m, start_s = divmod(start_int, 60)
    end_m, end_s = divmod(end_int, 60)
    return f"{start_m}-{start_s:02d},{end_m}-{end_s:02d}"


def fine_topk_payload(
    fine_logits: torch.Tensor, protos: Any, top_k: int
) -> list[dict[str, Any]]:
    k = min(top_k, int(torch.isfinite(fine_logits).sum().item()))
    if k <= 0:
        return []
    values, indices = torch.topk(fine_logits, k=k)
    weights = torch.softmax(values, dim=0)
    out = []
    for rank, (fine_id, raw_logit, norm) in enumerate(
        zip(indices, values, weights), start=1
    ):
        fid = int(fine_id.item())
        out.append(
            {
                "rank": rank,
                "fine_id": fid,
                "element": protos.fine_names[fid],
                "raw_logit": float(raw_logit.item()),
                "top3_norm": float(norm.item()),
            }
        )
    return out


def predict_with_fine_topk(
    model: Any, batch: list[dict[str, Any]], protos: Any, top_k: int
) -> list[dict[str, Any]]:
    from vlm_tal.modeling.detection_ops import grid_to_seconds, temporal_nms
    from vlm_tal.modeling.fpn_textproto_detector import COARSE_NAMES

    predictions = []
    for sample in batch:
        item = model._prepare(sample)
        feats = model._pyramid(item["feat_dt"])
        device = item["feat_dt"].device
        v0 = None
        if model.fovea_head is not None:
            item["h0"] = model.head_tower(feats[0]).squeeze(0).transpose(0, 1)
        cand = {c: {"seg": [], "score": []} for c in range(model.num_coarse)}
        for lvl, h in enumerate(feats):
            v, coarse_logits, reg = model._heads(h)
            if lvl == 0:
                v0 = v
            centers = model._level_centers(
                coarse_logits.shape[0], model.cfg.fpn_strides[lvl], device
            )
            scores = coarse_logits.sigmoid()
            starts = centers - reg[:, 0]
            ends = centers + reg[:, 1]
            seg_grid = torch.stack([starts, ends], dim=1)
            for c in range(model.num_coarse):
                keep = scores[:, c] >= model.cfg.score_thresh
                if keep.any():
                    cand[c]["seg"].append(seg_grid[keep])
                    cand[c]["score"].append(scores[keep, c])
        quota = model.cfg.quota.get(item["program_type"], {})
        for c in range(model.num_coarse):
            if not cand[c]["seg"]:
                continue
            seg_grid = torch.cat(cand[c]["seg"], dim=0)
            score = torch.cat(cand[c]["score"], dim=0)
            keep_idx = temporal_nms(seg_grid, score, model.cfg.nms_thresh)
            k_quota = int(quota.get(COARSE_NAMES[c], 0))
            kept = sorted(keep_idx, key=lambda i: float(score[i]), reverse=True)[
                :k_quota
            ]
            for i in kept:
                sg = seg_grid[i]
                seg_sec = grid_to_seconds(sg.unsqueeze(0), item).squeeze(0)
                fine_logits = model._mask_fine_to_coarse(
                    model._fine_logits_for_segment(item, v0, sg, seg_sec, c), c
                )
                topk = fine_topk_payload(fine_logits, protos, top_k)
                fine_id = (
                    int(topk[0]["fine_id"])
                    if topk
                    else int(fine_logits.argmax().item())
                )
                predictions.append(
                    {
                        "video_id": item["video_id"],
                        "segment": [float(seg_sec[0]), float(seg_sec[1])],
                        "label_id": int(c),
                        "fine_id": fine_id,
                        "score": float(score[i]),
                        "fine_top3": topk,
                    }
                )
    return predictions


def build_element_payload(pred: dict[str, Any], fine_name: str) -> dict[str, Any]:
    coarse_map = {0: "jump", 1: "spin", 2: "sequence"}
    coarse_id = int(pred["label_id"])
    coarse_name = coarse_map[coarse_id]
    payload = {
        "element": fine_name,
        "jump_comb": 1
        if coarse_name == "jump" and "+" in fine_name
        else 0
        if coarse_name == "jump"
        else -1,
        "time": seconds_to_finefs_time(
            float(pred["segment"][0]), float(pred["segment"][1])
        ),
        "coarse_class": coarse_name,
        "segment": [float(pred["segment"][0]), float(pred["segment"][1])],
        "label_id": coarse_id,
        "fine_id": int(pred["fine_id"]),
        "score": float(pred["score"]),
        "fine_top3": pred.get("fine_top3", []),
    }
    return payload


def load_template_meta(template_dir: Path | None, video_id: str) -> dict[str, Any]:
    if template_dir is None:
        return {}
    template_file = template_dir / f"{video_id}.json"
    if not template_file.exists():
        return {}
    raw = json.loads(template_file.read_text())
    return {
        key: raw[key]
        for key in ("competition", "competition_index", "factor")
        if key in raw
    }
