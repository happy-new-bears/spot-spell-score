from __future__ import annotations
import json
import re
from functools import lru_cache
from pathlib import Path

_DEFAULT_JSON = Path(__file__).parent / "data" / "isu_sov.json"
_JUMP_NAME_RE = re.compile("^\\d+(Lz|Lo|Eu|F|S|T|A)$")
_SUBJUMP_RE = re.compile("(\\d+)(Lz|Lo|Eu|F|S|T|A)")
_SPIN_NAME_RE = re.compile("^[FC]*(Co|S|C|L|U)Sp([B1-4])?$")
_SEQ_NAME_RE = re.compile("^(StSq|ChSq)([B1-4])?$")
_LEVEL_ORDER = ["B", "1", "2", "3", "4"]


@lru_cache(maxsize=1)
def _load(path: str = str(_DEFAULT_JSON)) -> dict:
    with open(path) as f:
        return json.load(f)


def is_jump(name: str) -> bool:
    return bool(name) and bool(_SUBJUMP_RE.search(name))


def is_spin(name: str) -> bool:
    return bool(_SPIN_NAME_RE.match(name or ""))


def is_sequence(name: str) -> bool:
    return bool(_SEQ_NAME_RE.match(name or ""))


def _single_jump_bv(name: str, sov: dict) -> float:
    return float(sov["jump_bv"].get(name, 0.0))


def isu_lookup(name: str, sov: dict | None = None) -> float:
    if not name:
        return 0.0
    if sov is None:
        sov = _load()
    if is_spin(name):
        return float(sov["spin_bv"].get(name, 0.0))
    if is_sequence(name):
        return float(sov["sequence_bv"].get(name, 0.0))
    if is_jump(name):
        total = 0.0
        for m in _SUBJUMP_RE.finditer(name):
            total += _single_jump_bv(m.group(0), sov)
        return round(total, 4)
    return 0.0


def isu_goe_base(name: str, sov: dict | None = None) -> float:
    if not name:
        return 0.0
    if sov is None:
        sov = _load()
    if is_jump(name) and (not is_spin(name)) and (not is_sequence(name)):
        subs = [_single_jump_bv(m.group(0), sov) for m in _SUBJUMP_RE.finditer(name)]
        return max(subs) if subs else 0.0
    return isu_lookup(name, sov)


def isu_goe_fixed_per_grade(name: str, sov: dict | None = None) -> float:
    if not name:
        return 0.0
    if sov is None:
        sov = _load()
    fixed = sov.get("goe_fixed_per_grade", {})
    if name in fixed:
        return float(fixed[name])
    if name.startswith("ChSq"):
        return float(fixed.get("ChSq1", 0.0))
    return 0.0
