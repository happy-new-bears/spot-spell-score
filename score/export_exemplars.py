from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from finefs.collate import collate_fn
from finefs.dataset import FineFSElementDataset, load_index
from finefs.model import FineFSModel
from score.train import to_device


@torch.inference_mode()
def export_exemplars(
    checkpoint, cfg, output, device="cpu", batch_size=32, num_workers=0
):
    paths = cfg["paths"]
    checkpoint = Path(checkpoint)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = FineFSModel().to(device).eval()
    model.load_state_dict(payload["model"], strict=True)
    rows = load_index(Path(paths["index"]), split="train")
    selected = [i for i, row in enumerate(rows) if row["goe_valid"]]
    dataset = FineFSElementDataset(
        index_path=Path(paths["index"]),
        data_dir=Path(paths["data_dir"]),
        ann_subdir=paths["annotation_subdir"],
        gt_ann_subdir=paths["gt_annotation_subdir"],
        feature_subdir_jump_spin=paths["feature_subdir_jump_spin"],
        feature_subdir_sequence=paths["feature_subdir_sequence"],
        skeleton_subdir=paths["skeleton_subdir"],
        split="train",
    )
    loader = DataLoader(
        Subset(dataset, selected),
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        collate_fn=collate_fn,
    )
    hidden, grades = [], []
    for batch in tqdm(loader, desc="Export exemplars"):
        batch = to_device(batch, torch.device(device))
        hidden.append(model(batch)["h"].cpu())
        grades.append(batch["labels"]["goe_mean"].cpu())
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": 1,
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "rows": [
                {
                    key: row[key]
                    for key in (
                        "sample_id",
                        "element_key",
                        "element",
                        "cc",
                        "goe_valid",
                    )
                }
                for row in rows
            ],
            "row_indices": selected,
            "h": torch.cat(hidden),
            "goe": torch.cat(grades),
            "n_voters": 10,
            "selection_seed": 20260608,
        },
        output,
    )
    print(f"Saved {len(selected)} exemplars to {output}")
