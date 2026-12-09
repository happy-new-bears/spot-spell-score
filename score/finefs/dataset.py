from __future__ import annotations
import csv
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Optional
import numpy as np
import torch
from torch.utils.data import Dataset
from finefs.cleaning import has_lzf
from finefs.isu_table import isu_goe_fixed_per_grade, isu_lookup
from finefs.labels import goe_mask, goe_mean, tes_labels
from finefs.parse import parse_jump, parse_sequence, parse_spin
from finefs.scoring import (
    is_bonus_jump,
    is_repeat as scoring_is_repeat,
    segment_from_count,
)
from finefs.top3_bv import goe_base_ratio_for_row

DEFAULT_DATA_DIR = Path(os.environ.get("FINEFS_DATA_DIR", "data"))
DEFAULT_ANN_SUBDIR = "annotations"
DEFAULT_FEATURE_SUBDIR_JUMP_SPIN = "qwen_l5_s5"
DEFAULT_FEATURE_SUBDIR_SEQUENCE = "qwen_l25_s25"
DEFAULT_SKELETON_SUBDIR = "skeleton_hrnet2d"
COARSE_ID = {"jump": 0, "spin": 1, "sequence": 2}
SEGMENT_ID = {"SP": 0, "FS": 1, "other": 2}
SKEL_FPS = 25


def parse_time_str(time_str: str) -> tuple[float, float]:
    s, e = time_str.split(",")

    def to_sec(x: str) -> float:
        parts = x.split("-")
        if len(parts) == 2:
            m, sec = parts
            return int(m) * 60 + int(sec)
        return float(parts[0])

    return (to_sec(s), to_sec(e))


def time_to_slices(
    time_str: str, t_feat: int, t_skel: int, mp4_duration: float, fps: int = SKEL_FPS
) -> tuple[tuple[int, int], tuple[int, int]]:
    t0, t1 = parse_time_str(time_str)
    feat_per_s = t_feat / max(mp4_duration, 1e-06)
    f0 = max(0, int(round(t0 * feat_per_s)))
    f1 = min(t_feat, max(f0 + 1, int(round(t1 * feat_per_s))))
    s0 = max(0, int(round(t0 * fps)))
    s1 = min(t_skel, max(s0 + 1, int(round(t1 * fps))))
    return ((f0, f1), (s0, s1))


@lru_cache(maxsize=64)
def _load_features(data_dir: str, feature_subdir: str, sample_id: int) -> torch.Tensor:
    p = Path(data_dir) / feature_subdir / f"{sample_id}.npy"
    arr = np.load(p)
    if arr.ndim != 2:
        raise ValueError(
            f"expected 2D Qwen feature for sample {sample_id}, got {arr.shape}"
        )
    return torch.from_numpy(arr)


@lru_cache(maxsize=64)
def _load_skeleton(data_dir: str, skeleton_subdir: str, sample_id: int) -> np.ndarray:
    p = Path(data_dir) / skeleton_subdir / f"{sample_id}.npz"
    z = np.load(p)
    if "keypoints" in z.files:
        kp = z["keypoints"].astype("float32")
        score = (
            z["keypoint_scores"].astype("float32")
            if "keypoint_scores" in z.files
            else np.ones(kp.shape[:2], dtype="float32")
        )
        meta_path = Path(data_dir) / skeleton_subdir / "meta" / f"{sample_id}.json"
        width, height = (1.0, 1.0)
        if meta_path.exists():
            with open(meta_path) as f:
                meta = json.load(f)
            width = float(meta.get("width") or 1.0)
            height = float(meta.get("height") or 1.0)
        out = np.empty((kp.shape[0], kp.shape[1], 3), dtype="float32")
        out[..., 0] = (kp[..., 0] / max(width, 1.0) - 0.5) * 2.0
        out[..., 1] = (kp[..., 1] / max(height, 1.0) - 0.5) * 2.0
        out[..., 2] = np.clip(score, 0.0, 1.0)
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    raise ValueError(
        f"expected HRNet2D skeleton npz with keypoints/keypoint_scores: {p} keys={z.files}"
    )


@lru_cache(maxsize=256)
def _load_annotation(data_dir: str, ann_subdir: str, sample_id: int) -> dict:
    p = Path(data_dir) / ann_subdir / f"{sample_id}.json"
    with open(p) as f:
        return json.load(f)


def _coerce_bool(val) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.lower() in ("true", "1", "yes")
    return bool(val)


def load_index(index_path: Path, split: Optional[str] = None) -> list[dict]:
    rows: list[dict] = []
    with open(index_path) as f:
        for r in csv.DictReader(f):
            r["sample_id"] = int(r["sample_id"])
            r["bv"] = float(r["bv"] or 0)
            if "cond_bv" in r and r["cond_bv"] != "":
                r["cond_bv"] = float(r["cond_bv"])
            r["jump_comb"] = int(r["jump_comb"] or -1)
            r["t_feat"] = int(r["t_feat"])
            r["t_skel"] = int(r["t_skel"])
            r["mp4_duration"] = float(r["mp4_duration"])
            r["skel_corrupt"] = _coerce_bool(r["skel_corrupt"])
            r["goe_valid"] = _coerce_bool(r.get("goe_valid", "True"))
            if split is not None and r.get("split") != split:
                continue
            rows.append(r)
    return rows


def program_context_from_annotation(ann: dict, element_key: str) -> dict:
    executed = ann.get("executed_element", {})
    keys = list(executed.keys())
    n_elements = len(keys)
    if n_elements == 7:
        segment = "SP"
    elif n_elements == 12:
        segment = "FS"
    else:
        segment = "other"
    try:
        element_index = keys.index(element_key)
    except ValueError:
        element_index = 0
    denom = max(n_elements - 1, 1)
    return {
        "segment_id": SEGMENT_ID[segment],
        "element_index": min(element_index, 12),
        "num_elements": float(n_elements),
        "relative_index": float(element_index) / denom,
    }


class FineFSElementDataset(Dataset):
    def __init__(
        self,
        index_path: str | Path,
        data_dir: str | Path = DEFAULT_DATA_DIR,
        ann_subdir: str = DEFAULT_ANN_SUBDIR,
        gt_ann_subdir: str | None = None,
        feature_subdir: str | None = None,
        feature_subdir_jump_spin: str = DEFAULT_FEATURE_SUBDIR_JUMP_SPIN,
        feature_subdir_sequence: str = DEFAULT_FEATURE_SUBDIR_SEQUENCE,
        skeleton_subdir: str = DEFAULT_SKELETON_SUBDIR,
        split: Optional[str] = None,
    ) -> None:
        self.data_dir = str(Path(data_dir))
        self.ann_subdir = ann_subdir
        self.gt_ann_subdir = gt_ann_subdir or ann_subdir
        self.feature_subdir_jump_spin = feature_subdir or feature_subdir_jump_spin
        self.feature_subdir_sequence = feature_subdir_sequence
        self.skeleton_subdir = skeleton_subdir
        self.items = load_index(Path(index_path), split=split)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        row = self.items[idx]
        sid = row["sample_id"]
        ek = row["element_key"]
        cc = row["cc"]
        feature_subdir = row.get("feature_subdir") or (
            self.feature_subdir_sequence
            if cc == "sequence"
            else self.feature_subdir_jump_spin
        )
        feat = _load_features(self.data_dir, feature_subdir, sid)
        skeleton_subdir = row.get("skeleton_subdir") or self.skeleton_subdir
        skel = _load_skeleton(self.data_dir, skeleton_subdir, sid)
        ann = _load_annotation(self.data_dir, self.ann_subdir, sid)
        gt_ann = _load_annotation(self.data_dir, self.gt_ann_subdir, sid)
        gt_key = row.get("gt_element_key") or ek
        label_element = gt_ann["executed_element"][gt_key]
        assert feat.shape[0] == row["t_feat"], f"t_feat mismatch on sample {sid}"
        assert skel.shape[0] == row["t_skel"], f"t_skel mismatch on sample {sid}"
        (f0, f1), (s0, s1) = time_to_slices(
            row["time"], row["t_feat"], row["t_skel"], row["mp4_duration"]
        )
        vis_seg = feat[f0:f1].clone().float()
        if row["skel_corrupt"]:
            skel_seg = None
        else:
            skel_seg = torch.from_numpy(skel[s0:s1].copy()).float()
        canonical_bv = float(row.get("cond_bv", "") or isu_lookup(row["element"]))
        program_ctx = program_context_from_annotation(ann, ek)
        cond = {
            "coarse_id": COARSE_ID[cc],
            **program_ctx,
            "bv": float(canonical_bv),
            "jump_comb": max(0, row["jump_comb"]),
            "subjumps": [],
            "spin": None,
            "seq": None,
            "is_lzf": 0,
        }
        if cc == "jump":
            cond["subjumps"] = parse_jump(row["element"])
            cond["is_lzf"] = int(has_lzf(row["element"]))
        elif cc == "spin":
            cond["spin"] = parse_spin(row["element"])
        elif cc == "sequence":
            cond["seq"] = parse_sequence(row["element"])
        element_start_sec = float(parse_time_str(row["time"])[0])
        program_total_sec = float(row["mp4_duration"])
        executed = ann["executed_element"]
        segment = segment_from_count(len(executed))
        jump_keys = [k for k, e in executed.items() if e.get("coarse_class") == "jump"]
        is_second_half_flag = False
        jump_history: list[str] = []
        if cc == "jump" and ek in jump_keys:
            pos = jump_keys.index(ek)
            is_second_half_flag = is_bonus_jump(
                len(jump_keys) - pos - 1, segment, len(executed)
            )
            jump_history = [
                executed[k].get("element", "") or "" for k in jump_keys[:pos]
            ]
        is_rep_flag = cc == "jump" and scoring_is_repeat(
            row["element"], jump_history, segment
        )
        labels = {
            "goe_mean": torch.tensor(
                goe_mean(label_element.get("judge_score", [])), dtype=torch.float32
            ),
            "goe_mask": goe_mask(label_element),
        }
        tl = tes_labels(
            label_element,
            row["element"],
            is_second_half_flag,
            is_rep_flag,
            canonical_bv=canonical_bv,
        )
        labels.update(
            {
                "residual_gt": tl["residual_gt"],
                "residual_mask": tl["residual_mask"],
                "tes_gt": tl["tes_gt"],
                "tes_mask": tl["tes_mask"],
                "is_second_half": int(is_second_half_flag),
                "is_rep": int(is_rep_flag),
                "goe_base_ratio": float(goe_base_ratio_for_row(row, canonical_bv)),
                "goe_fixed_unit": float(isu_goe_fixed_per_grade(row["element"])),
            }
        )
        sample_meta = {
            "program_total_sec": program_total_sec,
            "element_start_sec": element_start_sec,
        }
        return {
            "sample_id": sid,
            "element_key": ek,
            "gt_element_key": gt_key,
            "element_name": row["element"],
            "coarse_class": cc,
            "vis": vis_seg,
            "skel": skel_seg,
            "cond": cond,
            "labels": labels,
            "sample_meta": sample_meta,
        }


class PairFineFSElementDataset(Dataset):
    def __init__(self, base: FineFSElementDataset):
        import random as _random
        from finefs.pairing import ExemplarBank

        self.base = base
        self.bank = ExemplarBank(base.items, require_goe_valid=True)
        self._rng = _random

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> dict:
        row = self.base.items[idx]
        j, tier = self.bank.sample_train_exemplar(row, idx, self._rng)
        query = self.base[idx]
        exemplar = self.base[j]
        query["pair_tier"] = tier
        return {"query": query, "exemplar": exemplar}
