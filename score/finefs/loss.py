from __future__ import annotations
import torch
import torch.nn.functional as F
from finefs.isu_table import _load as _load_sov

LAMBDA_RESIDUAL = 1.0
LAMBDA_PAIR = 1.0
_SOV = _load_sov()
_MODS = _SOV.get("modifiers", {})
SECOND_HALF_BONUS = float(_MODS.get("second_half_bonus", 1.1))
REPEAT_FACTOR = float(_MODS.get("repeat_jump_factor", 0.7))
GOE_FACTOR = float(_SOV.get("goe_factor_per_unit_grade", 0.1))


def masked_mse(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    if mask.sum() == 0:
        return pred.sum() * 0.0
    return F.mse_loss(pred[mask], target[mask])


def pair_delta_loss(
    delta_qe: torch.Tensor,
    delta_eq: torch.Tensor,
    goe_q: torch.Tensor,
    goe_e: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    if mask.sum() == 0:
        return (delta_qe.sum() + delta_eq.sum()) * 0.0
    target = goe_q - goe_e
    return F.mse_loss(delta_qe[mask], target[mask]) + F.mse_loss(
        delta_eq[mask], -target[mask]
    )


def compose_predicted_tes(
    bv_residual: torch.Tensor,
    expected_goe: torch.Tensor,
    canonical_bv: torch.Tensor,
    coarse_id: torch.Tensor,
    is_second_half: torch.Tensor,
    is_rep: torch.Tensor,
    goe_base_ratio: torch.Tensor,
    goe_fixed_unit: torch.Tensor,
) -> torch.Tensor:
    is_jump = coarse_id == 0
    mult = torch.ones_like(canonical_bv)
    mult = torch.where(is_jump & is_second_half, mult * SECOND_HALF_BONUS, mult)
    mult = torch.where(is_jump & is_rep, mult * REPEAT_FACTOR, mult)
    raw_bv = canonical_bv + bv_residual
    effective_bv = raw_bv * mult
    top_bv = canonical_bv * goe_base_ratio
    combo_base = top_bv + torch.clamp(bv_residual + (canonical_bv - top_bv), max=0.0)
    goe_base = torch.where(goe_base_ratio < 1.0 - 1e-06, combo_base, raw_bv)
    goe_unit = torch.where(goe_fixed_unit > 0, goe_fixed_unit, goe_base * GOE_FACTOR)
    return effective_bv + goe_unit * expected_goe


def compute_loss(out: dict, batch: dict) -> dict:
    labels = batch["labels"]
    residual_loss = masked_mse(
        out["bv_residual"], labels["residual_gt"], labels["residual_mask"]
    )
    return {
        "total": LAMBDA_RESIDUAL * residual_loss,
        "residual": residual_loss.detach(),
        "n_residual": labels["residual_mask"].sum().detach(),
    }
