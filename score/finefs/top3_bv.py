from __future__ import annotations
import json
from typing import Any
from finefs.isu_table import isu_goe_base, isu_lookup

TOP3_BV_JUMP = "jump"


def normalize_top3_bv_mode(mode: str | None) -> str:
    if mode is not None and mode != TOP3_BV_JUMP:
        raise ValueError("Set top3_bv_mode to jump.")
    return TOP3_BV_JUMP


def should_use_top3_bv(coarse_class: str, mode: str | None) -> bool:
    normalize_top3_bv_mode(mode)
    return coarse_class == "jump"


def parse_fine_top3(value: Any) -> list[dict[str, Any]]:
    if value is None or value == "":
        return []
    if isinstance(value, list):
        return [x for x in value if isinstance(x, dict)]
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return []
        return (
            [x for x in parsed if isinstance(x, dict)]
            if isinstance(parsed, list)
            else []
        )
    return []


def compact_top3_json(top3: list[dict[str, Any]]) -> str:
    return json.dumps(top3, separators=(",", ":"), ensure_ascii=False)


def _weighted_from_top3(top3: list[dict[str, Any]], value_fn) -> float | None:
    if not top3:
        return None
    weighted = 0.0
    total_w = 0.0
    for item in top3:
        element = item.get("element") or ""
        try:
            weight = float(item.get("top3_norm", 0.0) or 0.0)
        except (TypeError, ValueError):
            continue
        if weight <= 0.0:
            continue
        weighted += weight * value_fn(str(element))
        total_w += weight
    if total_w <= 0.0:
        return None
    return weighted / total_w


def weighted_bv_from_top3(top3: list[dict[str, Any]]) -> float | None:
    return _weighted_from_top3(top3, isu_lookup)


def weighted_goe_base_from_top3(top3: list[dict[str, Any]]) -> float | None:
    return _weighted_from_top3(top3, isu_goe_base)


def goe_base_ratio_for_row(row: dict[str, Any], canonical_bv: float) -> float:
    from finefs.scoring import goe_base_ratio

    if canonical_bv <= 0.0:
        return 1.0
    if str(row.get("cond_bv_source", "")).startswith("top3"):
        base = weighted_goe_base_from_top3(parse_fine_top3(row.get("fine_top3")))
        if base is not None:
            return base / canonical_bv
    return goe_base_ratio(str(row.get("element", "")))


def condition_bv_for_element(
    elem: dict[str, Any], mode: str | None
) -> tuple[float, str]:
    coarse_class = str(elem.get("coarse_class") or "")
    top1_name = str(elem.get("element") or "")
    top1_bv = isu_lookup(top1_name)
    if not should_use_top3_bv(coarse_class, mode):
        return (float(top1_bv), "top1")
    weighted = weighted_bv_from_top3(parse_fine_top3(elem.get("fine_top3")))
    if weighted is None:
        return (float(top1_bv), "top1_missing_top3")
    return (float(weighted), f"top3_{normalize_top3_bv_mode(mode)}")
