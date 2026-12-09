from __future__ import annotations
import numpy as np
from finefs.scoring import residual_gt as _residual_gt, tes_gt as _tes_gt

GOE_GRADE_MIN, GOE_GRADE_MAX = (-5, 5)
MISSING_GRADE = -6


def goe_mean(judge_score) -> float:
    grades = [g for g in judge_score or [] if g != MISSING_GRADE]
    if not grades:
        return 0.0
    arr = np.clip(np.asarray(grades, dtype=np.float32), GOE_GRADE_MIN, GOE_GRADE_MAX)
    if arr.size >= 3:
        arr = np.sort(arr)[1:-1]
    return float(arr.mean())


def goe_mask(element: dict) -> int:
    return 0 if element.get("goe_valid", True) is False else 1


def tes_labels(
    element: dict,
    element_name: str,
    is_second_half: bool,
    is_rep: bool,
    canonical_bv: float | None = None,
) -> dict:
    bv_field = element.get("bv")
    if bv_field is None or bv_field == -1:
        return {"residual_gt": 0.0, "residual_mask": 0, "tes_gt": 0.0, "tes_mask": 0}
    actual_bv = float(bv_field)
    res_gt = _residual_gt(
        element_name, actual_bv, is_second_half, is_rep, canonical_bv=canonical_bv
    )
    official = _tes_gt(element)
    if goe_mask(element) and element.get("judge_score") and (official is not None):
        t_gt = official
        t_mask = 1
    else:
        t_gt = 0.0
        t_mask = 0
    return {
        "residual_gt": res_gt,
        "residual_mask": 1,
        "tes_gt": t_gt,
        "tes_mask": t_mask,
    }
