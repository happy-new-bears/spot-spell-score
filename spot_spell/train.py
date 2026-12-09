from __future__ import annotations

import copy
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from vlm_tal.data.dataset_qwen_textproto import (
    FineFSQwenTextDataset,
    collate_video_list,
)
from vlm_tal.modeling.fpn_textproto_detector import (
    MultiScaleTextProtoDetector,
    TextProtoDetectorConfig,
)
from vlm_tal.utils.metrics import evaluate_map
from vlm_tal.utils.proto_io import load_atom_matrix, load_prototypes


class ModelEma:
    def __init__(self, model, decay):
        self.module = copy.deepcopy(model).eval()
        self.module.requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model):
        state = model.state_dict()
        for key, value in self.module.state_dict().items():
            source = state[key].detach()
            if value.dtype.is_floating_point:
                value.mul_(self.decay).add_(source, alpha=1.0 - self.decay)
            else:
                value.copy_(source)


def train(cfg, device, output):
    from runtime import gt_views

    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = torch.device(device)
    options = cfg["train"]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    data_args = dict(
        fine_ann_json=cfg["fine_ann_json"],
        qwen_dir=cfg["qwen_dir"],
        dense_dir=cfg["qwen_dense_dir"],
        flow_dir=cfg["flow_dir"],
    )
    training = FineFSQwenTextDataset(split="train", **data_args)
    testing = FineFSQwenTextDataset(split="test", **data_args)
    loader = DataLoader(
        training,
        batch_size=options["batch_size"],
        shuffle=True,
        num_workers=options["num_workers"],
        collate_fn=collate_video_list,
        pin_memory=device.type == "cuda",
    )
    test_loader = DataLoader(
        testing,
        batch_size=1,
        shuffle=False,
        num_workers=options["num_workers"],
        collate_fn=collate_video_list,
        pin_memory=device.type == "cuda",
    )
    prototypes = load_prototypes(cfg["proto_dir"])
    matrix = load_atom_matrix(cfg["atom_matrix"], prototypes.num_fine)
    model = MultiScaleTextProtoDetector(
        TextProtoDetectorConfig(**cfg["model"]), prototypes, atom_matrix=matrix
    ).to(device)
    patch = [p for name, p in model.named_parameters() if name == "atom_patch"]
    other = [p for name, p in model.named_parameters() if name != "atom_patch"]
    optimizer = torch.optim.AdamW(
        [
            {"params": other},
            {"params": patch, "weight_decay": options["patch_weight_decay"]},
        ],
        lr=options["lr"],
        weight_decay=options["weight_decay"],
    )
    total_steps = options["epochs"] * max(len(loader), 1)
    warmup = options["warmup_epochs"] * max(len(loader), 1)

    def rate(step):
        if step < warmup:
            return (step + 1) / max(warmup, 1)
        progress = (step - warmup) / max(total_steps - warmup, 1)
        return 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, rate)
    ema = ModelEma(model, options["ema_decay"])
    use_amp = bool(options["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    coarse_db, fine_db = gt_views(cfg["fine_ann_json"], testing.ids, "test")
    best = -1.0
    checkpoint = output / "best.pt"
    for epoch in range(options["epochs"]):
        model.train()
        progress = tqdm(loader, desc=f"Spot + Spell epoch {epoch + 1}")
        for batch in progress:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                losses = model(batch, mode="loss")
                loss = losses["final_loss"]
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), options["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            ema.update(model)
            progress.set_postfix(loss=float(loss.detach()))
        if (epoch + 1) % options["val_interval"] == 0 or epoch + 1 == options["epochs"]:
            predictions = []
            with torch.inference_mode():
                for batch in test_loader:
                    predictions.extend(ema.module.predict(batch))
            thresholds = cfg["eval"]["tiou_thresholds"]
            coarse = evaluate_map(predictions, coarse_db, thresholds)
            fine = evaluate_map(
                [{**p, "label_id": p["fine_id"]} for p in predictions],
                fine_db,
                thresholds,
            )
            print(
                f"Epoch {epoch + 1}: coarse mAP={coarse['avg_mAP']:.4f}, fine mAP={fine['avg_mAP']:.4f}"
            )
            if fine["avg_mAP"] > best:
                best = fine["avg_mAP"]
                torch.save(
                    {"model": ema.module.state_dict(), "epoch": epoch, "cfg": cfg},
                    checkpoint,
                )
    return checkpoint
