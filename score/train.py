from __future__ import annotations
import argparse
import copy
import json
import math
import os
import random
import sys
import time
from pathlib import Path
import torch
import yaml
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from finefs.collate import collate_fn, pair_collate_fn
from finefs.dataset import FineFSElementDataset, PairFineFSElementDataset
from finefs.loss import (
    LAMBDA_PAIR,
    compose_predicted_tes,
    compute_loss,
    pair_delta_loss,
)
from finefs.metrics import RegressionMetricAccumulator, TESMetricAccumulator
from finefs.model import FineFSModel
from finefs.pairing import DEFAULT_N_VOTERS, VotingContext, tier_counts


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--out-dir", type=str, default=None)
    p.add_argument(
        "--index",
        type=str,
        default=None,
        help="Override paths.index from the YAML config.",
    )
    p.add_argument(
        "--annotation-subdir",
        type=str,
        default=None,
        help="Override paths.annotation_subdir used as model input.",
    )
    p.add_argument(
        "--gt-annotation-subdir",
        type=str,
        default=None,
        help="Override paths.gt_annotation_subdir used for supervision.",
    )
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--limit-train-batches", type=int, default=None)
    p.add_argument("--val-every", type=int, default=None)
    return p.parse_args()


def load_config(path: str) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}

    def expand_env(value):
        if isinstance(value, dict):
            return {k: expand_env(v) for k, v in value.items()}
        if isinstance(value, list):
            return [expand_env(v) for v in value]
        if isinstance(value, str):
            return os.path.expandvars(value)
        return value

    cfg = expand_env(cfg)
    cfg.setdefault("paths", {})
    cfg.setdefault("train", {})
    cfg.setdefault("optim", {})
    cfg.setdefault("schedule", {})
    return cfg


def apply_cli_overrides(cfg: dict, args) -> dict:
    cfg = copy.deepcopy(cfg)
    if args.out_dir is not None:
        cfg["paths"]["out_dir"] = args.out_dir
    if args.index is not None:
        cfg["paths"]["index"] = args.index
    if args.annotation_subdir is not None:
        cfg["paths"]["annotation_subdir"] = args.annotation_subdir
    if args.gt_annotation_subdir is not None:
        cfg["paths"]["gt_annotation_subdir"] = args.gt_annotation_subdir
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["train"]["batch_size"] = args.batch_size
    if args.num_workers is not None:
        cfg["train"]["num_workers"] = args.num_workers
    if args.device is not None:
        cfg["train"]["device"] = args.device
    if args.seed is not None:
        cfg["train"]["seed"] = args.seed
    if args.limit_train_batches is not None:
        cfg["train"]["limit_train_batches"] = args.limit_train_batches
    if args.lr is not None:
        cfg["optim"]["lr"] = args.lr
    if args.val_every is not None:
        cfg["schedule"]["val_every"] = args.val_every
    return cfg


def resolve_path(p) -> Path:
    pp = Path(p)
    return pp if pp.is_absolute() else ROOT / pp


def pick_device(name) -> torch.device:
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def to_device(batch: dict, device: torch.device) -> dict:

    def _move(x):
        if isinstance(x, torch.Tensor):
            return x.to(device, non_blocking=True)
        if isinstance(x, dict):
            return {k: _move(v) for k, v in x.items()}
        if isinstance(x, list):
            return x
        return x

    return _move(batch)


def cosine_with_warmup(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return step / max(1, warmup)
    prog = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


@torch.no_grad()
def evaluate(
    model,
    loader,
    device,
    vote_ctx: VotingContext,
    voter_ds,
    batch_size: int = 64,
    num_workers: int = 4,
) -> dict:
    model.eval()
    vote_ctx.refresh(
        model, voter_ds, device, batch_size=batch_size, num_workers=num_workers
    )
    goe_voted = RegressionMetricAccumulator()
    residual = RegressionMetricAccumulator()
    tes = TESMetricAccumulator()
    all_tiers: list[str] = []
    for batch in loader:
        element_names = batch["element_name"]
        coarse_classes = batch["coarse_class"]
        batch = to_device(batch, device)
        out = model(batch)
        labels = batch["labels"]
        coarse_id = batch["cond"]["coarse_id"]
        voted, tiers = vote_ctx.voted_goe(
            model, out["h"], element_names, coarse_classes
        )
        all_tiers.extend(tiers)
        goe_voted.update(voted, labels["goe_mean"], labels["goe_mask"])
        residual.update(
            out["bv_residual"], labels["residual_gt"], labels["residual_mask"]
        )
        tes_pred = compose_predicted_tes(
            bv_residual=out["bv_residual"],
            expected_goe=voted,
            canonical_bv=batch["cond"]["bv"],
            coarse_id=coarse_id,
            is_second_half=labels["is_second_half"],
            is_rep=labels["is_rep"],
            goe_base_ratio=labels["goe_base_ratio"],
            goe_fixed_unit=labels["goe_fixed_unit"],
        )
        tes.update(tes_pred, labels["tes_gt"], coarse_id, labels["tes_mask"])
    return {
        "goe_voted": goe_voted.compute(),
        "vote_tiers": tier_counts(all_tiers),
        "residual": residual.compute(),
        "tes": tes.compute(),
    }


def main():
    args = parse_args()
    cfg = apply_cli_overrides(load_config(args.config), args)
    epochs = cfg["train"]["epochs"]
    batch_size = cfg["train"]["batch_size"]
    num_workers = cfg["train"]["num_workers"]
    seed = cfg["train"]["seed"]
    device_cfg = cfg["train"].get("device")
    limit_train_batches = cfg["train"].get("limit_train_batches", 0) or 0
    lr = cfg["optim"]["lr"]
    weight_decay = cfg["optim"]["weight_decay"]
    warmup_frac = cfg["optim"]["warmup_frac"]
    grad_clip = cfg["optim"].get("grad_clip", 1.0)
    val_every = cfg["schedule"]["val_every"]
    save_every = 0
    index_path = resolve_path(cfg["paths"]["index"])
    out_dir = resolve_path(cfg["paths"]["out_dir"])
    data_dir_cfg = cfg["paths"].get("data_dir")
    data_dir = resolve_path(data_dir_cfg) if data_dir_cfg else None
    ann_subdir = cfg["paths"].get("annotation_subdir", "annotations")
    gt_ann_subdir = cfg["paths"].get("gt_annotation_subdir", ann_subdir)
    feature_subdir_jump_spin = cfg["paths"].get(
        "feature_subdir_jump_spin", cfg["paths"].get("feature_subdir", "qwen_l5_s5")
    )
    feature_subdir_sequence = cfg["paths"].get(
        "feature_subdir_sequence", "qwen_l25_s25"
    )
    skeleton_subdir = cfg["paths"].get("skeleton_subdir", "skeleton_hrnet2d")
    if data_dir is not None and (not data_dir.exists()):
        raise SystemExit(
            f"[fatal] paths.data_dir does not exist on this machine: {data_dir}"
        )
    torch.manual_seed(seed)
    random.seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = pick_device(device_cfg)
    print(
        f"[setup] device={device}  config={args.config}  jump_spin_feature={feature_subdir_jump_spin}  sequence_feature={feature_subdir_sequence}  skeleton={skeleton_subdir}"
    )
    print(
        f"[data] input_ann_subdir={ann_subdir}  gt_ann_subdir={gt_ann_subdir}  index={index_path}"
    )
    with open(out_dir / "config.resolved.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    ds_kwargs = {
        "index_path": index_path,
        "ann_subdir": ann_subdir,
        "gt_ann_subdir": gt_ann_subdir,
        "feature_subdir_jump_spin": feature_subdir_jump_spin,
        "feature_subdir_sequence": feature_subdir_sequence,
        "skeleton_subdir": skeleton_subdir,
    }
    if data_dir is not None:
        ds_kwargs["data_dir"] = data_dir
    train_ds = FineFSElementDataset(split="train", **ds_kwargs)
    val_ds = FineFSElementDataset(split="test", **ds_kwargs)
    print(f"[data] train elements: {len(train_ds)}   val elements: {len(val_ds)}")
    pair_ds = PairFineFSElementDataset(train_ds)
    bank_stats = pair_ds.bank.stats()
    print(f"[pairing] exemplar bank: {json.dumps(bank_stats)}")
    n_voters = cfg["train"].get("n_voters", DEFAULT_N_VOTERS)
    vote_ctx = VotingContext(pair_ds.bank, val_ds.items, n_voters=n_voters, seed=seed)
    plan_tiers = tier_counts([tier for _, tier in vote_ctx.plan.values()])
    print(
        f"[pairing] val voter plan: n_voters={n_voters}  unique_keys={len(vote_ctx.plan)}  key_tiers={plan_tiers}  voters_to_embed={len(vote_ctx.union)}"
    )
    train_loader = DataLoader(
        pair_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=pair_collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
    )
    model = FineFSModel().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    n_per_epoch = limit_train_batches if limit_train_batches > 0 else len(train_loader)
    total_steps = epochs * n_per_epoch
    warmup_steps = int(warmup_frac * total_steps)
    best_tes_mae = float("inf")
    best_epoch = -1
    global_step = 0
    print(
        f"[plan] epochs={epochs}  val_every={val_every}  save_every={save_every}  batch_size={batch_size}  steps/epoch={n_per_epoch}  warmup_steps={warmup_steps}"
    )
    TRAIN_KEYS = ("total", "pair", "residual")
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_start = time.time()
        running = {k: 0.0 for k in TRAIN_KEYS}
        n_batches = 0
        for pair_batch in train_loader:
            if limit_train_batches > 0 and n_batches >= limit_train_batches:
                break
            pair_batch = to_device(pair_batch, device)
            batch = pair_batch["query"]
            ex_batch = pair_batch["exemplar"]
            out = model(batch)
            out_e = model(ex_batch)
            losses = compute_loss(out, batch)
            pmask = batch["labels"]["goe_mask"] & ex_batch["labels"]["goe_mask"]
            d_qe = model.delta_goe(out["h"], out_e["h"])
            d_eq = model.delta_goe(out_e["h"], out["h"])
            pair_l = pair_delta_loss(
                d_qe,
                d_eq,
                batch["labels"]["goe_mean"],
                ex_batch["labels"]["goe_mean"],
                pmask,
            )
            losses["total"] = losses["total"] + LAMBDA_PAIR * pair_l
            losses["pair"] = pair_l.detach()
            opt.zero_grad()
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            lr_scale = cosine_with_warmup(global_step, total_steps, warmup_steps)
            for g in opt.param_groups:
                g["lr"] = lr * lr_scale
            opt.step()
            for k in running:
                running[k] += float(losses[k])
            n_batches += 1
            global_step += 1
        avg = {k: v / max(1, n_batches) for k, v in running.items()}
        dt_train = time.time() - epoch_start
        current_lr = opt.param_groups[0]["lr"]
        print(f"[epoch {epoch:3d}/{epochs}] train {dt_train:.1f}s  lr={current_lr:.2e}")
        print(f"  ├─ total          loss={avg['total']:.4f}")
        print(f"  ├─ pair ΔGOE      mse={avg['pair']:.4f}")
        print(f"  └─ BV residual    mse={avg['residual']:.4f}")
        run_val = epoch % val_every == 0 or epoch == epochs
        val = None
        dt_val = 0.0
        if run_val:
            val_start = time.time()
            val = evaluate(
                model,
                val_loader,
                device,
                vote_ctx,
                train_ds,
                batch_size=batch_size,
                num_workers=num_workers,
            )
            dt_val = time.time() - val_start
            gv = val["goe_voted"]
            res = val["residual"]
            ts = val["tes"]
            print(f"  [validation @ epoch {epoch:3d}]  ({dt_val:.1f}s)")
            print(
                f"  ├─ BV residual    MAE={res['mae']:.4f}  Pearson={res['pearson']:+.4f}  n={res['support']}"
            )
            print(
                f"  ├─ TES (voted)    MAE={ts['overall']['mae']:.4f}  Pearson={ts['overall']['pearson']:+.4f}  Spearman={ts['overall']['spearman']:+.4f}  n={ts['overall']['support']}"
            )
            print(
                f"  │   ├─ jump       MAE={ts['jump']['mae']:.4f}  n={ts['jump']['support']}"
            )
            print(
                f"  │   ├─ spin       MAE={ts['spin']['mae']:.4f}  n={ts['spin']['support']}"
            )
            print(
                f"  │   └─ sequence   MAE={ts['sequence']['mae']:.4f}  n={ts['sequence']['support']}"
            )
            print(
                f"  └─ GOE (voted)    Pearson={gv['pearson']:+.4f}  Spearman={gv['spearman']:+.4f}  MAE={gv['mae']:.4f}  n={gv['support']}  tiers={val['vote_tiers']}"
            )
        if val is not None and val["tes"]["overall"]["support"] > 0:
            cur_tes_mae = val["tes"]["overall"]["mae"]
            if cur_tes_mae < best_tes_mae:
                best_tes_mae = cur_tes_mae
                best_epoch = epoch
                torch.save(
                    {
                        "model": model.state_dict(),
                        "epoch": epoch,
                        "config": cfg,
                        "val": val,
                        "best_tes_mae": best_tes_mae,
                    },
                    out_dir / "best.pt",
                )
                print(f"  ★ new best.pt (TES MAE={best_tes_mae:.4f} @ epoch {epoch})")
    print(
        f"\n[done] best TES MAE={best_tes_mae:.4f} @ epoch {best_epoch}.  best.pt in {out_dir}"
    )


if __name__ == "__main__":
    main()
