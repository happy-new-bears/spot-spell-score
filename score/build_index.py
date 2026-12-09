from __future__ import annotations
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from finefs.top3_bv import (
    compact_top3_json,
    condition_bv_for_element,
    normalize_top3_bv_mode,
)

DEFAULT_MIN_IOU = 0.1
DEFAULT_FEATURE_SUBDIR_JUMP_SPIN = "qwen_l5_s5"
DEFAULT_FEATURE_SUBDIR_SEQUENCE = "qwen_l25_s25"
DEFAULT_SKELETON_SUBDIR = "skeleton_hrnet2d"


def resolve_path(value: str | Path) -> Path:
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


def data_path(data_dir: Path, subdir: str | Path, sample_id: int) -> Path:
    return data_dir / Path(subdir) / f"{sample_id}.json"


def parse_time_str(time_str: str) -> tuple[float, float]:
    s, e = str(time_str).split(",")

    def to_sec(x: str) -> float:
        parts = x.split("-")
        if len(parts) == 2:
            return int(parts[0]) * 60 + float(parts[1])
        return float(parts[0])

    return (to_sec(s), to_sec(e))


def elem_span(elem: dict[str, Any]) -> tuple[float, float] | None:
    seg = elem.get("segment")
    if isinstance(seg, list) and len(seg) == 2:
        try:
            return (float(seg[0]), float(seg[1]))
        except (TypeError, ValueError):
            return None
    time_str = elem.get("time")
    if not time_str:
        return None
    try:
        return parse_time_str(str(time_str))
    except Exception:
        return None


def span_to_time(span: tuple[float, float]) -> str:
    return f"{span[0]:.6f},{span[1]:.6f}"


def temporal_iou(a: tuple[float, float], b: tuple[float, float]) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    if inter <= 0.0:
        return 0.0
    union = a[1] - a[0] + (b[1] - b[0]) - inter
    return inter / union if union > 0 else 0.0


def read_json(path: Path) -> dict[str, Any]:
    with path.open() as f:
        return json.load(f)


def load_base_meta(index_path: Path) -> dict[int, dict[str, Any]]:
    meta: dict[int, dict[str, Any]] = {}
    with index_path.open() as f:
        for row in csv.DictReader(f):
            sid = int(row["sample_id"])
            meta.setdefault(
                sid,
                {
                    "split": row["split"],
                    "skel_corrupt": row["skel_corrupt"],
                    "t_skel": int(row["t_skel"]),
                    "mp4_duration": float(row["mp4_duration"]),
                    "skeleton_subdir": row.get("skeleton_subdir")
                    or DEFAULT_SKELETON_SUBDIR,
                },
            )
    return meta


def t_feat_for(
    data_dir: Path,
    feature_subdir: str,
    sample_id: int,
    cache: dict[tuple[str, int], int],
) -> int:
    key = (feature_subdir, sample_id)
    if key not in cache:
        cache[key] = int(
            np.load(
                data_dir / feature_subdir / f"{sample_id}.npy", mmap_mode="r"
            ).shape[0]
        )
    return cache[key]


def match_program(
    sample_id: int, pred_ann: dict[str, Any], gt_ann: dict[str, Any], min_iou: float
) -> tuple[list[tuple[str, str, float, tuple[float, float]]], dict[str, int]]:
    preds: list[tuple[str, dict[str, Any], tuple[float, float]]] = []
    gts: list[tuple[str, dict[str, Any], tuple[float, float]]] = []
    for key, elem in pred_ann.get("executed_element", {}).items():
        span = elem_span(elem)
        if span is not None and elem.get("coarse_class") in (
            "jump",
            "spin",
            "sequence",
        ):
            preds.append((key, elem, span))
    for key, elem in gt_ann.get("executed_element", {}).items():
        span = elem_span(elem)
        if span is not None and elem.get("coarse_class") in (
            "jump",
            "spin",
            "sequence",
        ):
            gts.append((key, elem, span))
    candidates: list[tuple[float, int, int]] = []
    for pi, (_, pe, ps) in enumerate(preds):
        for gi, (_, ge, gs) in enumerate(gts):
            if pe.get("coarse_class") != ge.get("coarse_class"):
                continue
            iou = temporal_iou(ps, gs)
            if iou >= min_iou:
                candidates.append((iou, pi, gi))
    candidates.sort(reverse=True)
    used_p: set[int] = set()
    used_g: set[int] = set()
    matches: list[tuple[str, str, float, tuple[float, float]]] = []
    for iou, pi, gi in candidates:
        if pi in used_p or gi in used_g:
            continue
        used_p.add(pi)
        used_g.add(gi)
        pred_key, _, pred_span = preds[pi]
        gt_key, _, _ = gts[gi]
        matches.append((pred_key, gt_key, iou, pred_span))
    return (
        matches,
        {
            "pred": len(preds),
            "gt": len(gts),
            "matched": len(matches),
            "unmatched_pred": len(preds) - len(used_p),
            "unmatched_gt": len(gts) - len(used_g),
        },
    )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(ROOT / "configs" / "score.yaml"))
    p.add_argument("--data-dir", default=None)
    p.add_argument("--pred-ann-subdir", default=None)
    p.add_argument("--gt-ann-subdir", default=None)
    p.add_argument("--base-index", default=None)
    p.add_argument("--out-index", default=None)
    p.add_argument("--min-iou", type=float, default=DEFAULT_MIN_IOU)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f) or {}
    paths = cfg.get("paths", {})
    data_dir = resolve_path(args.data_dir or paths["data_dir"])
    pred_ann_subdir = args.pred_ann_subdir or paths.get("annotation_subdir")
    gt_ann_subdir = args.gt_ann_subdir or paths.get(
        "gt_annotation_subdir", "annotations"
    )
    base_index = resolve_path(
        args.base_index or paths.get("gt_index", "data_meta/index.csv")
    )
    out_index = resolve_path(
        args.out_index or paths.get("index", "data_meta/index_predicted_matched.csv")
    )
    feature_subdir_jump_spin = (
        paths.get("feature_subdir_jump_spin")
        or paths.get("feature_subdir")
        or DEFAULT_FEATURE_SUBDIR_JUMP_SPIN
    )
    feature_subdir_sequence = (
        paths.get("feature_subdir_sequence") or DEFAULT_FEATURE_SUBDIR_SEQUENCE
    )
    skeleton_subdir = paths.get("skeleton_subdir") or DEFAULT_SKELETON_SUBDIR
    top3_bv_mode = normalize_top3_bv_mode(paths.get("top3_bv_mode"))
    if not data_dir.exists():
        raise SystemExit(f"[fatal] data_dir not found: {data_dir}")
    if not base_index.exists():
        raise SystemExit(f"[fatal] base GT index not found: {base_index}")
    pred_dir = data_dir / Path(pred_ann_subdir)
    gt_dir = data_dir / Path(gt_ann_subdir)
    if not pred_dir.exists():
        raise SystemExit(
            f"[fatal] predicted annotation directory not found: {pred_dir}"
        )
    if not gt_dir.exists():
        raise SystemExit(f"[fatal] GT annotation directory not found: {gt_dir}")
    print(f"[setup] data_dir={data_dir}")
    print(f"[setup] pred_ann={pred_dir}")
    print(f"[setup] gt_ann={gt_dir}")
    print(f"[setup] base_index={base_index}")
    print(f"[setup] out_index={out_index} min_iou={args.min_iou}")
    print(f"[setup] top3_bv_mode={top3_bv_mode}")
    meta_by_sample = load_base_meta(base_index)
    for meta in meta_by_sample.values():
        meta.setdefault("skeleton_subdir", skeleton_subdir)
    t_feat_cache: dict[tuple[str, int], int] = {}
    rows: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    counts = Counter()
    by_split = defaultdict(Counter)
    for sample_id in sorted(meta_by_sample):
        pred_path = data_path(data_dir, pred_ann_subdir, sample_id)
        gt_path = data_path(data_dir, gt_ann_subdir, sample_id)
        if not pred_path.exists() or not gt_path.exists():
            counts["missing_program_json"] += 1
            continue
        pred_ann = read_json(pred_path)
        gt_ann = read_json(gt_path)
        matches, c = match_program(sample_id, pred_ann, gt_ann, args.min_iou)
        split = meta_by_sample[sample_id]["split"]
        counts.update(c)
        by_split[split].update(c)
        matched_pred_keys = {m[0] for m in matches}
        for pred_key, gt_key, iou, pred_span in matches:
            pred_elem = pred_ann["executed_element"][pred_key]
            gt_elem = gt_ann["executed_element"][gt_key]
            cc = pred_elem.get("coarse_class")
            feature_subdir = (
                feature_subdir_sequence
                if cc == "sequence"
                else feature_subdir_jump_spin
            )
            judge_score = gt_elem.get("judge_score", []) or []
            cond_bv, cond_bv_source = condition_bv_for_element(pred_elem, top3_bv_mode)
            fine_top3 = pred_elem.get("fine_top3") or []
            rows.append(
                {
                    "sample_id": sample_id,
                    "element_key": pred_key,
                    "gt_element_key": gt_key,
                    "match_iou": round(float(iou), 6),
                    "cc": cc,
                    "element": pred_elem.get("element", "") or "",
                    "gt_element": gt_elem.get("element", "") or "",
                    "time": span_to_time(pred_span),
                    "gt_time": gt_elem.get("time", ""),
                    "bv": float(gt_elem.get("bv", 0.0) or 0.0),
                    "cond_bv": round(float(cond_bv), 6),
                    "cond_bv_source": cond_bv_source,
                    "fine_top3": compact_top3_json(fine_top3),
                    "jump_comb": int(
                        pred_elem.get("jump_comb", gt_elem.get("jump_comb", -1)) or -1
                    ),
                    "goe_valid": bool(gt_elem.get("goe_valid", True)),
                    "n_judges": len(judge_score),
                    "skel_corrupt": meta_by_sample[sample_id]["skel_corrupt"],
                    "skeleton_subdir": meta_by_sample[sample_id]["skeleton_subdir"],
                    "feature_subdir": feature_subdir,
                    "t_feat": t_feat_for(
                        data_dir, feature_subdir, sample_id, t_feat_cache
                    ),
                    "t_skel": meta_by_sample[sample_id]["t_skel"],
                    "mp4_duration": meta_by_sample[sample_id]["mp4_duration"],
                    "split": split,
                }
            )
        for pred_key, pred_elem in pred_ann.get("executed_element", {}).items():
            if pred_key not in matched_pred_keys:
                dropped.append(
                    {
                        "sample_id": sample_id,
                        "element_key": pred_key,
                        "cc": pred_elem.get("coarse_class"),
                        "element": pred_elem.get("element", "") or "",
                        "drop_reason": "unmatched_predicted_element",
                        "split": split,
                    }
                )
    write_csv(out_index, rows)
    summary = {
        "data_dir": str(data_dir),
        "pred_annotation_dir": str(pred_dir),
        "gt_annotation_dir": str(gt_dir),
        "base_index": str(base_index),
        "out_index": str(out_index),
        "min_iou": args.min_iou,
        "num_rows": len(rows),
        "num_dropped_pred": len(dropped),
        "counts": dict(counts),
        "counts_by_split": {k: dict(v) for k, v in by_split.items()},
        "skeleton_subdir": skeleton_subdir,
        "top3_bv_mode": top3_bv_mode,
        "cond_bv_source_counts": dict(
            Counter((r.get("cond_bv_source", "") for r in rows))
        ),
        "class_counts": dict(Counter((r["cc"] for r in rows))),
        "class_counts_by_split": {
            split: dict(Counter((r["cc"] for r in rows if r["split"] == split)))
            for split in sorted({r["split"] for r in rows})
        },
    }
    out_index.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
