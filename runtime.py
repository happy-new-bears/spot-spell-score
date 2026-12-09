from __future__ import annotations

import argparse
import importlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parent
for package in ("spot_spell", "score"):
    sys.path.insert(0, str(ROOT / package))


def common_args(parser: argparse.ArgumentParser):
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "resources")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--config", type=Path)


def configure(args):
    torch.set_num_threads(args.threads)
    for key in ("data_dir", "model_dir", "output_dir"):
        setattr(args, key, getattr(args, key).resolve())
    args.output_dir.mkdir(parents=True, exist_ok=True)


def spot_config(args):
    path = (
        getattr(args, "spot_config", None)
        or args.config
        or ROOT / "configs/spot_spell.yaml"
    )
    cfg = yaml.safe_load(path.read_text())
    for key, value in {
        "fine_ann_json": args.data_dir / "metadata/tal_annotations.json",
        "qwen_dir": args.data_dir / "qwen_l25_s25",
        "qwen_dense_dir": args.data_dir / "qwen_l5_s5",
        "flow_dir": args.data_dir / "i3d_flow",
        "proto_dir": args.model_dir / "assets/text",
        "atom_matrix": args.model_dir / "assets/atoms/atom_matrix.npy",
        "label_map_fine": ROOT / "assets/labels/label_map_fine.json",
        "fine_to_coarse_json": ROOT / "assets/labels/fine_to_coarse.json",
    }.items():
        cfg[key] = str(value)
    cfg["train"]["num_workers"] = args.num_workers
    if args.batch_size is not None:
        cfg["train"]["batch_size"] = args.batch_size
    if getattr(args, "epochs", None) is not None:
        cfg["train"]["epochs"] = args.epochs
    return cfg


def score_config(args, predictions=None):
    path = (
        getattr(args, "score_config", None)
        or args.config
        or ROOT / "configs/score.yaml"
    )
    cfg = yaml.safe_load(path.read_text())
    paths = cfg["paths"]
    paths.update(
        {
            "data_dir": str(args.data_dir),
            "gt_index": str(args.data_dir / "metadata/index_gt.csv"),
            "index": str(args.data_dir / "metadata/index_score.csv"),
            "annotation_subdir": str(predictions)
            if predictions
            else "predictions/spot_spell",
            "gt_annotation_subdir": "annotations",
            "out_dir": str(args.output_dir / "score"),
            "isu_sov_json": str(ROOT / "assets/isu_sov.json"),
        }
    )
    cfg["train"]["device"] = args.device
    cfg["train"]["num_workers"] = args.num_workers
    if args.batch_size is not None:
        cfg["train"]["batch_size"] = args.batch_size
    if getattr(args, "epochs", None) is not None:
        cfg["train"]["epochs"] = args.epochs
    return cfg


def run_entry(module, argv):
    previous = sys.argv
    sys.argv = [module, *map(str, argv)]
    try:
        importlib.import_module(module).main()
    finally:
        sys.argv = previous


def save_config(cfg, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def load_spot(cfg, checkpoint, device):
    from vlm_tal.modeling.fpn_textproto_detector import (
        MultiScaleTextProtoDetector,
        TextProtoDetectorConfig,
    )
    from vlm_tal.utils.proto_io import load_atom_matrix, load_prototypes

    prototypes = load_prototypes(cfg["proto_dir"])
    matrix = load_atom_matrix(cfg["atom_matrix"], prototypes.num_fine)
    model = MultiScaleTextProtoDetector(
        TextProtoDetectorConfig(**cfg["model"]), prototypes, atom_matrix=matrix
    )
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(payload["model"], strict=True)
    return model.to(device).eval(), prototypes


def gt_views(path, ids, subset):
    database = json.loads(Path(path).read_text())["database"]
    coarse, fine = {}, {}
    for vid in ids:
        item = database[vid]
        if item["subset"] != subset:
            continue
        coarse[vid] = {
            "annotations": [
                {"segment": a["segment"], "label_id": a["label_id"]}
                for a in item["annotations"]
            ]
        }
        fine[vid] = {
            "annotations": [
                {"segment": a["segment"], "label_id": a["fine_id"]}
                for a in item["annotations"]
            ]
        }
    return coarse, fine


@torch.inference_mode()
def export_predictions(cfg, checkpoint, output, device, split="all", num_workers=0):
    from torch.utils.data import DataLoader
    from tqdm import tqdm
    from spot_spell.inference import (
        FineFSInferenceDataset,
        build_element_payload,
        collate_video_list,
        load_template_meta,
        predict_with_fine_topk,
    )

    model, prototypes = load_spot(cfg, checkpoint, device)
    dataset = FineFSInferenceDataset(
        Path(cfg["fine_ann_json"]),
        Path(cfg["qwen_dir"]),
        Path(cfg["qwen_dense_dir"]),
        Path(cfg["flow_dir"]),
    )
    if split != "all":
        dataset.ids = [
            vid for vid in dataset.ids if dataset.database[vid]["subset"] == split
        ]
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_video_list,
    )
    predictions = []
    for batch in tqdm(loader, desc="Spot + Spell"):
        predictions.extend(predict_with_fine_topk(model, batch, prototypes, 3))
    by_video = defaultdict(list)
    for prediction in predictions:
        by_video[prediction["video_id"]].append(prediction)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    template_dir = Path(cfg["fine_ann_json"]).parent.parent / "annotations"
    for vid in dataset.ids:
        entries = sorted(
            by_video[vid], key=lambda p: (p["segment"][0], p["segment"][1], -p["score"])
        )
        elements = {
            f"element{i}": build_element_payload(p, prototypes.fine_names[p["fine_id"]])
            for i, p in enumerate(entries, 1)
        }
        item = dataset.database[vid]
        payload = {
            "video_id": vid,
            "subset": item["subset"],
            "program_type": item["program_type"],
            **load_template_meta(template_dir, vid),
            "num_predicted_elements": len(entries),
            "executed_element": elements,
        }
        (output / f"{vid}.json").write_text(json.dumps(payload, indent=2))
    if split != "all":
        from vlm_tal.utils.metrics import evaluate_map

        coarse, fine = gt_views(cfg["fine_ann_json"], dataset.ids, split)
        thresholds = cfg["eval"]["tiou_thresholds"]
        metrics = {
            "spot": evaluate_map(predictions, coarse, thresholds),
            "spell": evaluate_map(
                [{**p, "label_id": p["fine_id"]} for p in predictions], fine, thresholds
            ),
        }
        (output.parent / "spot_spell_metrics.json").write_text(
            json.dumps(metrics, indent=2)
        )
    print(f"Saved {len(dataset.ids)} programs to {output}")
    return output


def evaluate_score(args, cfg, predictions, checkpoint, exemplars):
    from types import SimpleNamespace
    from score.evaluate import (
        aggregate_programs,
        build_model_input_index_from_ann,
        compute_metrics,
        match_elements_by_time,
        predict_elements,
        write_csv,
    )

    out = args.output_dir / "test"
    out.mkdir(parents=True, exist_ok=True)
    paths = cfg["paths"]
    index = build_model_input_index_from_ann(
        args.data_dir / "metadata/index_gt.csv",
        args.data_dir,
        str(predictions),
        args.split,
        paths["feature_subdir_jump_spin"],
        paths["feature_subdir_sequence"],
        paths["skeleton_subdir"],
        out / "model_input_index.csv",
        top3_bv_mode="jump",
    )
    checkpoint = Path(checkpoint).resolve()
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    options = SimpleNamespace(
        split=args.split,
        batch_size=args.batch_size or 32,
        num_workers=args.num_workers,
        checkpoint=checkpoint,
        exemplars=exemplars,
    )
    elements = predict_elements(
        options,
        payload,
        index,
        args.data_dir,
        str(predictions),
        paths["feature_subdir_jump_spin"],
        paths["feature_subdir_sequence"],
        paths["skeleton_subdir"],
        torch.device(args.device),
    )
    programs = aggregate_programs(elements, args.data_dir, "annotations")
    matched, counts = match_elements_by_time(
        elements, args.data_dir, str(predictions), "annotations"
    )
    metrics = compute_metrics(matched, counts, programs)
    write_csv(out / "element_predictions.csv", elements)
    write_csv(out / "program_predictions.csv", programs)
    write_csv(out / "matched_elements.csv", matched)
    (out / "metrics_summary.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics["program_wise"]["tes"], indent=2))
    print(f"Saved results to {out}")
