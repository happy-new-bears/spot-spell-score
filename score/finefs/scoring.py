from __future__ import annotations
import re
from finefs.isu_table import (
    _load as _load_sov,
    isu_goe_base,
    isu_goe_fixed_per_grade,
    isu_lookup,
)

_SUBJUMP_RE = re.compile("(\\d+)(Lz|Lo|Eu|F|S|T|A)")
BONUS_JUMPS = {"SP": 1, "FS": 3}


def segment_from_count(n_elements: int) -> str:
    if n_elements == 7:
        return "SP"
    if n_elements == 12:
        return "FS"
    return "other"


def n_bonus_jumps(segment: str, n_elements: int = 0) -> int:
    if segment in BONUS_JUMPS:
        return BONUS_JUMPS[segment]
    return 3 if n_elements > 8 else 1


def is_bonus_jump(jumps_after: int, segment: str, n_elements: int = 0) -> bool:
    return jumps_after < n_bonus_jumps(segment, n_elements)


def _solo_jump(element_name: str) -> str | None:
    if not element_name or "+" in element_name:
        return None
    subs = _SUBJUMP_RE.findall(element_name)
    if len(subs) != 1:
        return None
    rev, jt = subs[0]
    return f"{int(rev)}{jt}"


def is_repeat(element_name: str, history_jumps: list[str], segment: str = "FS") -> bool:
    if segment == "SP":
        return False
    cur = _solo_jump(element_name)
    if cur is None or int(cur[0]) < 3:
        return False
    earlier_solo = False
    for prev in history_jumps:
        prev = prev or ""
        prev_subs = {f"{int(r)}{t}" for r, t in _SUBJUMP_RE.findall(prev)}
        if cur not in prev_subs:
            continue
        if _solo_jump(prev) != cur:
            return False
        earlier_solo = True
    return earlier_solo


def rule_mult(
    element_name: str, is_second_half: bool, is_rep: bool, sov: dict | None = None
) -> float:
    if sov is None:
        sov = _load_sov()
    mods = sov.get("modifiers", {})
    mult = 1.0
    if _SUBJUMP_RE.search(element_name or ""):
        if is_second_half:
            mult *= float(mods.get("second_half_bonus", 1.1))
        if is_rep:
            mult *= float(mods.get("repeat_jump_factor", 0.7))
    return mult


def goe_base_ratio(element_name: str, sov: dict | None = None) -> float:
    total = isu_lookup(element_name, sov)
    if total <= 0.0:
        return 1.0
    return isu_goe_base(element_name, sov) / total


def goe_unit(
    element_name: str,
    canonical_bv: float,
    residual: float,
    ratio: float = 1.0,
    sov: dict | None = None,
) -> float:
    if sov is None:
        sov = _load_sov()
    fixed = isu_goe_fixed_per_grade(element_name, sov)
    if fixed > 0.0:
        return fixed
    if ratio < 1.0 - 1e-06:
        top_bv = float(canonical_bv) * float(ratio)
        base = top_bv + min(0.0, float(residual) + float(canonical_bv) - top_bv)
    else:
        base = float(canonical_bv) + float(residual)
    return base * float(sov.get("goe_factor_per_unit_grade", 0.1))


def compose_tes(
    element_name: str,
    residual: float,
    expected_goe: float,
    is_bonus: bool = False,
    is_rep: bool = False,
    canonical_bv: float | None = None,
    ratio: float | None = None,
    sov: dict | None = None,
) -> dict:
    if sov is None:
        sov = _load_sov()
    if canonical_bv is None:
        canonical_bv = isu_lookup(element_name, sov)
    if ratio is None:
        ratio = goe_base_ratio(element_name, sov)
    mult = rule_mult(element_name, is_bonus, is_rep, sov)
    raw_bv = float(canonical_bv) + float(residual)
    effective_BV = raw_bv * mult
    unit = goe_unit(element_name, canonical_bv, residual, ratio, sov)
    goe_credit = unit * float(expected_goe)
    tes = effective_BV + goe_credit
    return {
        "canonical_bv": round(float(canonical_bv), 4),
        "residual": round(float(residual), 4),
        "is_bonus": bool(is_bonus),
        "is_rep": bool(is_rep),
        "rule_mult": round(mult, 4),
        "effective_bv": round(effective_BV, 4),
        "goe_unit": round(unit, 4),
        "goe_credit": round(goe_credit, 4),
        "tes": round(tes, 4),
    }


def residual_gt(
    element_name: str,
    actual_bv: float,
    is_second_half: bool,
    is_rep: bool,
    canonical_bv: float | None = None,
    sov: dict | None = None,
) -> float:
    if sov is None:
        sov = _load_sov()
    canonical_BV = (
        float(canonical_bv)
        if canonical_bv is not None
        else isu_lookup(element_name, sov)
    )
    mult = rule_mult(element_name, is_second_half, is_rep, sov)
    if mult == 0:
        return 0.0
    return float(actual_bv) / mult - canonical_BV


def tes_gt(element: dict) -> float | None:
    sop = element.get("score_of_pannel")
    if sop is not None:
        return float(sop)
    if element.get("bv") is not None and element.get("goe") is not None:
        return float(element["bv"]) + float(element["goe"])
    return None
