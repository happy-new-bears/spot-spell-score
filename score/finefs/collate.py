from __future__ import annotations
import torch
from finefs.parse import MAX_SUBJUMPS, pad_subjumps

VIS_DIM = 2048
SKEL_J = 17
SKEL_D = 3


def _stack_subjumps(batch_subs: list[list[dict]]) -> dict:
    B = len(batch_subs)
    rev = torch.zeros(B, MAX_SUBJUMPS, dtype=torch.long)
    axel = torch.zeros(B, MAX_SUBJUMPS, dtype=torch.long)
    jtype = torch.zeros(B, MAX_SUBJUMPS, dtype=torch.long)
    cpos = torch.zeros(B, MAX_SUBJUMPS, dtype=torch.long)
    sj_mask = torch.zeros(B, MAX_SUBJUMPS, dtype=torch.bool)
    for i, subs in enumerate(batch_subs):
        padded = pad_subjumps(subs)
        for j, s in enumerate(padded):
            rev[i, j] = s["revolutions"]
            axel[i, j] = s["is_axel"]
            jtype[i, j] = s["jump_type"]
            cpos[i, j] = s["combo_position"]
            if j < len(subs):
                sj_mask[i, j] = True
    return {
        "revolutions": rev,
        "is_axel": axel,
        "jump_type": jtype,
        "combo_position": cpos,
        "sj_mask": sj_mask,
    }


def collate_fn(batch: list[dict]) -> dict:
    B = len(batch)
    vis_lens = [b["vis"].shape[0] for b in batch]
    Tv_max = max(vis_lens) if vis_lens else 1
    vis = torch.zeros(B, Tv_max, VIS_DIM)
    vis_mask = torch.zeros(B, Tv_max, dtype=torch.bool)
    for i, b in enumerate(batch):
        t = vis_lens[i]
        vis[i, :t] = b["vis"]
        vis_mask[i, :t] = True
    skel_lens = [b["skel"].shape[0] if b["skel"] is not None else 0 for b in batch]
    Ts_max = max(skel_lens) if max(skel_lens) > 0 else 1
    skel = torch.zeros(B, Ts_max, SKEL_J, SKEL_D)
    skel_mask = torch.zeros(B, Ts_max, dtype=torch.bool)
    for i, b in enumerate(batch):
        if b["skel"] is None:
            continue
        t = skel_lens[i]
        skel[i, :t] = b["skel"]
        skel_mask[i, :t] = True
    coarse_id = torch.tensor([b["cond"]["coarse_id"] for b in batch], dtype=torch.long)
    segment_id = torch.tensor(
        [b["cond"].get("segment_id", 2) for b in batch], dtype=torch.long
    )
    element_index = torch.tensor(
        [b["cond"].get("element_index", 0) for b in batch], dtype=torch.long
    )
    num_elements = torch.tensor(
        [b["cond"].get("num_elements", 0.0) for b in batch], dtype=torch.float32
    )
    relative_index = torch.tensor(
        [b["cond"].get("relative_index", 0.0) for b in batch], dtype=torch.float32
    )
    bv = torch.tensor([b["cond"]["bv"] for b in batch], dtype=torch.float32)
    jump_comb = torch.tensor([b["cond"]["jump_comb"] for b in batch], dtype=torch.long)
    is_lzf = torch.tensor([b["cond"]["is_lzf"] for b in batch], dtype=torch.long)
    subj = _stack_subjumps([b["cond"]["subjumps"] for b in batch])

    def _spin_field(b, key, default):
        s = b["cond"]["spin"]
        return s[key] if s is not None else default

    spin_base = torch.tensor(
        [_spin_field(b, "base_position", 0) for b in batch], dtype=torch.long
    )
    spin_fly = torch.tensor(
        [_spin_field(b, "is_flying", 0) for b in batch], dtype=torch.long
    )
    spin_chg = torch.tensor(
        [_spin_field(b, "change_foot", 0) for b in batch], dtype=torch.long
    )
    spin_level = torch.tensor(
        [_spin_field(b, "level", 0) for b in batch], dtype=torch.long
    )

    def _seq_field(b, key, default):
        s = b["cond"]["seq"]
        return s[key] if s is not None else default

    seq_kind = torch.tensor(
        [_seq_field(b, "seq_kind", 0) for b in batch], dtype=torch.long
    )
    seq_level = torch.tensor(
        [_seq_field(b, "level", 0) for b in batch], dtype=torch.long
    )
    labels = {
        "goe_mean": torch.stack([b["labels"]["goe_mean"] for b in batch]).float(),
        "goe_mask": torch.tensor(
            [b["labels"]["goe_mask"] for b in batch], dtype=torch.bool
        ),
        "residual_gt": torch.tensor(
            [b["labels"]["residual_gt"] for b in batch], dtype=torch.float32
        ),
        "residual_mask": torch.tensor(
            [b["labels"]["residual_mask"] for b in batch], dtype=torch.bool
        ),
        "tes_gt": torch.tensor(
            [b["labels"]["tes_gt"] for b in batch], dtype=torch.float32
        ),
        "tes_mask": torch.tensor(
            [b["labels"]["tes_mask"] for b in batch], dtype=torch.bool
        ),
        "is_second_half": torch.tensor(
            [b["labels"]["is_second_half"] for b in batch], dtype=torch.bool
        ),
        "is_rep": torch.tensor(
            [b["labels"]["is_rep"] for b in batch], dtype=torch.bool
        ),
        "goe_base_ratio": torch.tensor(
            [b["labels"]["goe_base_ratio"] for b in batch], dtype=torch.float32
        ),
        "goe_fixed_unit": torch.tensor(
            [b["labels"]["goe_fixed_unit"] for b in batch], dtype=torch.float32
        ),
    }
    if "sample_meta" in batch[0]:
        sample_meta = {
            "program_total_sec": torch.tensor(
                [b["sample_meta"]["program_total_sec"] for b in batch],
                dtype=torch.float32,
            ),
            "element_start_sec": torch.tensor(
                [b["sample_meta"]["element_start_sec"] for b in batch],
                dtype=torch.float32,
            ),
        }
    else:
        sample_meta = None
    pair_tiers = [b.get("pair_tier") for b in batch]
    out = {
        "sample_id": [b["sample_id"] for b in batch],
        "pair_tier": pair_tiers if any((t is not None for t in pair_tiers)) else None,
        "element_key": [b["element_key"] for b in batch],
        "element_name": [b["element_name"] for b in batch],
        "coarse_class": [b["coarse_class"] for b in batch],
        "vis": vis,
        "vis_mask": vis_mask,
        "skel": skel,
        "skel_mask": skel_mask,
        "cond": {
            "coarse_id": coarse_id,
            "segment_id": segment_id,
            "element_index": element_index.clamp(min=0, max=12),
            "num_elements": num_elements,
            "relative_index": relative_index,
            "bv": bv,
            "jump_comb": jump_comb,
            "is_lzf": is_lzf,
            **subj,
            "spin_base": spin_base,
            "spin_fly": spin_fly,
            "spin_chg": spin_chg,
            "spin_level": spin_level,
            "seq_kind": seq_kind,
            "seq_level": seq_level,
        },
        "labels": labels,
    }
    if sample_meta is not None:
        out["sample_meta"] = sample_meta
    return out


def pair_collate_fn(batch: list[dict]) -> dict:
    return {
        "query": collate_fn([b["query"] for b in batch]),
        "exemplar": collate_fn([b["exemplar"] for b in batch]),
    }
