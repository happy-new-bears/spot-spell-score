from __future__ import annotations
import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any
import numpy as np
import torch
from scipy.stats import spearmanr as scipy_spearmanr
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from finefs.collate import collate_fn
from finefs.dataset import FineFSElementDataset, load_index, parse_time_str
from finefs.labels import goe_mean
from finefs.loss import compose_predicted_tes
from finefs.model import FineFSModel, load_scoring_state_dict
from finefs.pairing import tier_counts
from finefs.top3_bv import compact_top3_json, condition_bv_for_element
from score.train import to_device

ELEMENT_MATCH_MIN_IOU = 0.1


def pearson(pred: list[float], gt: list[float]) -> float | None:
    if len(pred) < 2:
        return None
    x = np.asarray(pred, dtype=np.float64)
    y = np.asarray(gt, dtype=np.float64)
    if float(x.std()) < 1e-12 or float(y.std()) < 1e-12:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def spearman(pred: list[float], gt: list[float]) -> float | None:
    if len(pred) < 3:
        return None
    x = np.asarray(pred, dtype=np.float64)
    y = np.asarray(gt, dtype=np.float64)
    if float(x.std()) < 1e-12 or float(y.std()) < 1e-12:
        return None
    rho = scipy_spearmanr(x, y).statistic
    if rho is None or not np.isfinite(rho):
        return None
    return float(rho)


def metric_block(pred: list[float], gt: list[float]) -> dict[str, float | int | None]:
    if not pred:
        return {
            "n": 0,
            "pearson": None,
            "spearman": None,
            "mae": None,
            "mse": None,
            "rmse": None,
            "bias": None,
        }
    x = np.asarray(pred, dtype=np.float64)
    y = np.asarray(gt, dtype=np.float64)
    err = x - y
    mse = float(np.mean(err**2))
    return {
        "n": int(len(pred)),
        "pearson": pearson(pred, gt),
        "spearman": spearman(pred, gt),
        "mae": float(np.mean(np.abs(err))),
        "mse": mse,
        "rmse": float(math.sqrt(mse)),
        "bias": float(np.mean(err)),
    }


def segment_from_count(n_elements: int) -> str:
    if n_elements == 7:
        return "SP"
    if n_elements == 12:
        return "FS"
    return "other"


def read_annotation(data_dir: Path, ann_subdir: str, sample_id: int) -> dict[str, Any]:
    with (data_dir / ann_subdir / f"{sample_id}.json").open() as f:
        return json.load(f)


def annotation_tes(ann: dict[str, Any]) -> float:
    if ann.get("total_element_score") is not None:
        return float(ann["total_element_score"])
    return float(sum((float(v) for v in ann.get("element_score", []))))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("")
        return
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _ann_time_for_model(elem: dict[str, Any]) -> str:
    seg = elem.get("segment")
    if isinstance(seg, list) and len(seg) == 2:
        return f"{float(seg[0]):.6f},{float(seg[1]):.6f}"
    return str(elem.get("time", "") or "")


def build_model_input_index_from_ann(
    base_index: Path,
    data_dir: Path,
    ann_subdir: str,
    split: str,
    feature_subdir_jump_spin: str,
    feature_subdir_sequence: str,
    skeleton_subdir: str,
    out_path: Path,
    top3_bv_mode: str | None = None,
) -> Path:
    base_rows = load_index(base_index, split=split)
    meta_by_sample: dict[int, dict[str, Any]] = {}
    for r in base_rows:
        sid = int(r["sample_id"])
        meta_by_sample.setdefault(
            sid,
            {
                "t_skel": int(r["t_skel"]),
                "mp4_duration": float(r["mp4_duration"]),
                "skel_corrupt": bool(r["skel_corrupt"]),
                "skeleton_subdir": r.get("skeleton_subdir") or skeleton_subdir,
            },
        )
    t_feat_cache: dict[tuple[str, int], int] = {}

    def t_feat_for(feature_subdir: str, sample_id: int) -> int:
        key = (feature_subdir, sample_id)
        if key not in t_feat_cache:
            p = data_dir / feature_subdir / f"{sample_id}.npy"
            t_feat_cache[key] = int(np.load(p, mmap_mode="r").shape[0])
        return t_feat_cache[key]

    rows: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    for sample_id, meta in sorted(meta_by_sample.items()):
        ann = read_annotation(data_dir, ann_subdir, sample_id)
        for ek, elem in ann.get("executed_element", {}).items():
            cc = elem.get("coarse_class")
            elem_name = elem.get("element", "") or ""
            time_str = _ann_time_for_model(elem)
            cond_bv, cond_bv_source = condition_bv_for_element(elem, top3_bv_mode)
            base_row = {
                "sample_id": sample_id,
                "element_key": ek,
                "cc": cc,
                "element": elem_name,
                "time": time_str,
                "bv": float(elem.get("bv", 0.0) or 0.0),
                "cond_bv": round(float(cond_bv), 6),
                "cond_bv_source": cond_bv_source,
                "fine_top3": compact_top3_json(elem.get("fine_top3") or []),
                "jump_comb": int(elem.get("jump_comb", -1)),
                "goe_valid": False,
                "n_judges": 0,
            }
            if cc not in ("jump", "spin", "sequence"):
                dropped.append({**base_row, "drop_reason": "unknown_coarse_class"})
                continue
            if not elem_name or not time_str:
                dropped.append({**base_row, "drop_reason": "missing_element_or_time"})
                continue
            feature_subdir = (
                feature_subdir_sequence
                if cc == "sequence"
                else feature_subdir_jump_spin
            )
            rows.append(
                {
                    **base_row,
                    "skel_corrupt": meta["skel_corrupt"],
                    "skeleton_subdir": meta["skeleton_subdir"],
                    "feature_subdir": feature_subdir,
                    "t_feat": t_feat_for(feature_subdir, sample_id),
                    "t_skel": meta["t_skel"],
                    "mp4_duration": meta["mp4_duration"],
                    "split": split,
                }
            )
    if not rows:
        raise SystemExit(
            f"[fatal] no usable predicted elements found in ann_subdir={ann_subdir}"
        )
    write_csv(out_path, rows)
    if dropped:
        write_csv(out_path.with_name(out_path.stem + "_dropped.csv"), dropped)
    return out_path


@torch.no_grad()
def predict_elements(
    args: argparse.Namespace,
    ckpt: dict[str, Any],
    index: Path,
    data_dir: Path,
    ann_subdir: str,
    feature_subdir_jump_spin: str,
    feature_subdir_sequence: str,
    skeleton_subdir: str,
    device: torch.device,
) -> list[dict[str, Any]]:
    ds = FineFSElementDataset(
        index_path=index,
        data_dir=data_dir,
        ann_subdir=ann_subdir,
        feature_subdir_jump_spin=feature_subdir_jump_spin,
        feature_subdir_sequence=feature_subdir_sequence,
        skeleton_subdir=skeleton_subdir,
        split=args.split,
    )
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
    )
    model = FineFSModel().to(device)
    load_scoring_state_dict(model, ckpt["model"])
    model.eval()
    from score.resources import cached_voting_context
    import hashlib

    bank = torch.load(args.exemplars, map_location="cpu", weights_only=True)
    digest = hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest()
    if bank["checkpoint_sha256"] != digest:
        raise ValueError("Use the exemplar bank exported with this Score checkpoint.")
    vote_ctx = cached_voting_context(bank, ds.items, device)
    rows: list[dict[str, Any]] = []
    all_tiers: list[str] = []
    for batch in loader:
        original = batch
        batch = to_device(batch, device)
        out = model(batch)
        labels = batch["labels"]
        pred_goe, tiers = vote_ctx.voted_goe(
            model, out["h"], original["element_name"], original["coarse_class"]
        )
        all_tiers.extend(tiers)
        pred_tes = compose_predicted_tes(
            bv_residual=out["bv_residual"],
            expected_goe=pred_goe,
            canonical_bv=batch["cond"]["bv"],
            coarse_id=batch["cond"]["coarse_id"],
            is_second_half=labels["is_second_half"],
            is_rep=labels["is_rep"],
            goe_base_ratio=labels["goe_base_ratio"],
            goe_fixed_unit=labels["goe_fixed_unit"],
        )
        cpu = {
            "pred_goe": pred_goe.cpu().tolist(),
            "goe_tier": tiers,
            "pred_tes": pred_tes.cpu().tolist(),
            "goe_gt": labels["goe_mean"].cpu().tolist(),
            "goe_mask": labels["goe_mask"].cpu().tolist(),
            "tes_gt": labels["tes_gt"].cpu().tolist(),
            "tes_mask": labels["tes_mask"].cpu().tolist(),
            "residual_pred": out["bv_residual"].cpu().tolist(),
            "residual_gt": labels["residual_gt"].cpu().tolist(),
            "canonical_bv": batch["cond"]["bv"].cpu().tolist(),
            "is_second_half": labels["is_second_half"].cpu().tolist(),
            "is_rep": labels["is_rep"].cpu().tolist(),
            "goe_base_ratio": labels["goe_base_ratio"].cpu().tolist(),
            "goe_fixed_unit": labels["goe_fixed_unit"].cpu().tolist(),
            "start": batch["sample_meta"]["element_start_sec"].cpu().tolist(),
            "duration": batch["sample_meta"]["program_total_sec"].cpu().tolist(),
        }
        for i, sample_id in enumerate(original["sample_id"]):
            pred_tes_i = float(cpu["pred_tes"][i])
            gt_tes_i = float(cpu["tes_gt"][i])
            pred_goe_i = float(cpu["pred_goe"][i])
            gt_goe_i = float(cpu["goe_gt"][i])
            rows.append(
                {
                    "sample_id": int(sample_id),
                    "element_key": original["element_key"][i],
                    "element_name": original["element_name"][i],
                    "coarse_class": original["coarse_class"][i],
                    "pred_tes": round(pred_tes_i, 6),
                    "tes_gt": round(gt_tes_i, 6),
                    "tes_error": round(pred_tes_i - gt_tes_i, 6),
                    "abs_tes_error": round(abs(pred_tes_i - gt_tes_i), 6),
                    "tes_valid": bool(cpu["tes_mask"][i]),
                    "pred_goe": round(pred_goe_i, 6),
                    "goe_tier": cpu["goe_tier"][i],
                    "goe_gt": round(gt_goe_i, 6),
                    "goe_error": round(pred_goe_i - gt_goe_i, 6),
                    "abs_goe_error": round(abs(pred_goe_i - gt_goe_i), 6),
                    "goe_valid": bool(cpu["goe_mask"][i]),
                    "canonical_bv": round(float(cpu["canonical_bv"][i]), 6),
                    "bv_residual_pred": round(float(cpu["residual_pred"][i]), 6),
                    "bv_residual_gt": round(float(cpu["residual_gt"][i]), 6),
                    "is_second_half": bool(cpu["is_second_half"][i]),
                    "is_rep": bool(cpu["is_rep"][i]),
                    "goe_base_ratio": round(float(cpu["goe_base_ratio"][i]), 6),
                    "goe_fixed_unit": round(float(cpu["goe_fixed_unit"][i]), 6),
                    "element_start_sec": round(float(cpu["start"][i]), 6),
                    "program_total_sec": round(float(cpu["duration"][i]), 6),
                }
            )
    print(f"[pairing] element vote tiers: {tier_counts(all_tiers)}")
    return rows


def annotation_goe_sum(ann: dict[str, Any]) -> float:
    total = 0.0
    for elem in ann.get("executed_element", {}).values():
        total += goe_mean(elem.get("judge_score", []))
    return total


def aggregate_programs(
    element_rows: list[dict[str, Any]], data_dir: Path, gt_ann_subdir: str
) -> list[dict[str, Any]]:
    by_sample: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in element_rows:
        by_sample[int(row["sample_id"])].append(row)
    out: list[dict[str, Any]] = []
    for sample_id, rows in sorted(by_sample.items()):
        gt_ann = read_annotation(data_dir, gt_ann_subdir, sample_id)
        n_elements = len(rows)
        pred_tes = float(sum((float(r["pred_tes"]) for r in rows)))
        gt_tes = annotation_tes(gt_ann)
        pred_goe_sum = float(sum((float(r["pred_goe"]) for r in rows)))
        gt_goe_sum = annotation_goe_sum(gt_ann)
        out.append(
            {
                "sample_id": sample_id,
                "competition": gt_ann.get("competition", ""),
                "segment": segment_from_count(n_elements),
                "n_elements": n_elements,
                "n_goe_valid": sum((1 for r in rows if r["goe_valid"])),
                "n_tes_valid": sum((1 for r in rows if r["tes_valid"])),
                "n_jump": sum((1 for r in rows if r["coarse_class"] == "jump")),
                "n_spin": sum((1 for r in rows if r["coarse_class"] == "spin")),
                "n_sequence": sum((1 for r in rows if r["coarse_class"] == "sequence")),
                "pred_tes": round(pred_tes, 6),
                "gt_tes": round(gt_tes, 6),
                "tes_error": round(pred_tes - gt_tes, 6),
                "abs_tes_error": round(abs(pred_tes - gt_tes), 6),
                "pred_goe_sum": round(pred_goe_sum, 6),
                "gt_goe_sum": round(gt_goe_sum, 6),
                "goe_sum_error": round(pred_goe_sum - gt_goe_sum, 6),
                "abs_goe_sum_error": round(abs(pred_goe_sum - gt_goe_sum), 6),
                "complete_program": n_elements in (7, 12),
            }
        )
    return out


def _temporal_iou(a: tuple[float, float], b: tuple[float, float]) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    if inter <= 0.0:
        return 0.0
    union = a[1] - a[0] + (b[1] - b[0]) - inter
    return inter / union if union > 0 else 0.0


def match_elements_by_time(
    element_rows: list[dict[str, Any]],
    data_dir: Path,
    pred_ann_subdir: str,
    gt_ann_subdir: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    pred_by_sample: dict[int, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in element_rows:
        pred_by_sample[int(r["sample_id"])][r["element_key"]] = r
    matched: list[dict[str, Any]] = []
    n_pred_total = 0
    n_gt_total = 0
    for sample_id, pred_rows in sorted(pred_by_sample.items()):
        pred_ann = read_annotation(data_dir, pred_ann_subdir, sample_id)
        gt_ann = read_annotation(data_dir, gt_ann_subdir, sample_id)
        preds: list[dict[str, Any]] = []
        for ek, elem in pred_ann.get("executed_element", {}).items():
            row = pred_rows.get(ek)
            seg = elem.get("segment")
            if row is None or not seg or len(seg) != 2:
                continue
            preds.append(
                {
                    "coarse_class": elem.get("coarse_class"),
                    "span": (float(seg[0]), float(seg[1])),
                    "pred_tes": float(row["pred_tes"]),
                    "pred_goe": float(row["pred_goe"]),
                }
            )
        gts: list[dict[str, Any]] = []
        for elem in gt_ann.get("executed_element", {}).values():
            time_str = elem.get("time")
            if not time_str:
                continue
            try:
                span = parse_time_str(time_str)
            except (ValueError, IndexError):
                continue
            gts.append(
                {
                    "coarse_class": elem.get("coarse_class"),
                    "span": span,
                    "gt_tes": float(elem.get("score_of_pannel", 0.0)),
                    "gt_goe": goe_mean(elem.get("judge_score", [])),
                }
            )
        n_pred_total += len(preds)
        n_gt_total += len(gts)
        candidates: list[tuple[float, int, int]] = []
        for pi, p in enumerate(preds):
            for gi, g in enumerate(gts):
                if p["coarse_class"] != g["coarse_class"]:
                    continue
                iou = _temporal_iou(p["span"], g["span"])
                if iou >= ELEMENT_MATCH_MIN_IOU:
                    candidates.append((iou, pi, gi))
        candidates.sort(reverse=True)
        used_p: set[int] = set()
        used_g: set[int] = set()
        for iou, pi, gi in candidates:
            if pi in used_p or gi in used_g:
                continue
            used_p.add(pi)
            used_g.add(gi)
            p, g = (preds[pi], gts[gi])
            matched.append(
                {
                    "sample_id": sample_id,
                    "coarse_class": p["coarse_class"],
                    "iou": round(iou, 4),
                    "pred_start": round(p["span"][0], 3),
                    "pred_end": round(p["span"][1], 3),
                    "gt_start": round(g["span"][0], 3),
                    "gt_end": round(g["span"][1], 3),
                    "pred_tes": round(p["pred_tes"], 6),
                    "gt_tes": round(g["gt_tes"], 6),
                    "pred_goe": round(p["pred_goe"], 6),
                    "gt_goe": round(g["gt_goe"], 6),
                }
            )
    counts: dict[str, Any] = {
        "matched": len(matched),
        "n_pred": n_pred_total,
        "n_gt": n_gt_total,
        "precision": round(len(matched) / n_pred_total, 4) if n_pred_total else None,
        "recall": round(len(matched) / n_gt_total, 4) if n_gt_total else None,
        "min_iou": ELEMENT_MATCH_MIN_IOU,
    }
    return (matched, counts)


def compute_metrics(
    matched_pairs: list[dict[str, Any]],
    match_counts: dict[str, Any],
    program_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        "element_wise": {"tes": {}, "goe": {}},
        "program_wise": {"tes": {}, "goe_sum": {}},
        "segment_rule": "7 evaluated elements = SP, 12 evaluated elements = FS; other counts are reported separately.",
    }
    metrics["element_wise"]["tes"]["all"] = metric_block(
        [r["pred_tes"] for r in matched_pairs], [r["gt_tes"] for r in matched_pairs]
    )
    metrics["element_wise"]["goe"]["all"] = metric_block(
        [r["pred_goe"] for r in matched_pairs], [r["gt_goe"] for r in matched_pairs]
    )
    for cls in ["jump", "spin", "sequence"]:
        rows = [r for r in matched_pairs if r["coarse_class"] == cls]
        metrics["element_wise"]["tes"][cls] = metric_block(
            [r["pred_tes"] for r in rows], [r["gt_tes"] for r in rows]
        )
        metrics["element_wise"]["goe"][cls] = metric_block(
            [r["pred_goe"] for r in rows], [r["gt_goe"] for r in rows]
        )
    metrics["element_wise"]["match"] = match_counts
    for seg in ["all", "SP", "FS", "other"]:
        rows = (
            program_rows
            if seg == "all"
            else [r for r in program_rows if r["segment"] == seg]
        )
        metrics["program_wise"]["tes"][seg] = metric_block(
            [float(r["pred_tes"]) for r in rows], [float(r["gt_tes"]) for r in rows]
        )
        metrics["program_wise"]["goe_sum"][seg] = metric_block(
            [float(r["pred_goe_sum"]) for r in rows],
            [float(r["gt_goe_sum"]) for r in rows],
        )
    metrics["counts"] = {
        "matched_elements": len(matched_pairs),
        "programs": len(program_rows),
        "programs_by_segment": {
            seg: sum((1 for r in program_rows if r["segment"] == seg))
            for seg in ["SP", "FS", "other"]
        },
    }
    return metrics
