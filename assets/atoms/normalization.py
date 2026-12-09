from __future__ import annotations
import re

_JUMP_TOKEN = re.compile("^(\\d)(Lz|Lo|Eu|F|S|T|A)")
_COARSE_SET = {"jump", "spin", "sequence"}


def infer_coarse(element: str) -> str:
    if "Sq" in element:
        return "sequence"
    if "Sp" in element:
        return "spin"
    return "jump"


def coarse_of(element: str, coarse_class: str | None) -> str:
    if coarse_class in _COARSE_SET:
        return coarse_class
    return infer_coarse(element or "")


def _canon_jump(element: str) -> str:
    s = (element or "").replace("EU", "Eu").replace("Eut", "Eu+")
    parts: list[str] = []
    for tok in s.split("+"):
        m = _JUMP_TOKEN.match(tok.strip())
        if m:
            parts.append(m.group(1) + m.group(2))
    return "+".join(parts)


_LEVEL_SUFFIX = re.compile("^(?P<family>[A-Za-z]+?)(?P<level>B|[1-4])$")


def split_spin_seq_level(name: str) -> tuple[str, str | None]:
    m = _LEVEL_SUFFIX.match((name or "").strip())
    if m:
        return (m.group("family"), m.group("level"))
    return ((name or "").strip(), None)


def _canon_spin(element: str) -> str:
    s = (element or "").strip()
    _, level = split_spin_seq_level(s)
    return s if level is not None else ""


def _canon_sequence(element: str) -> str:
    s = (element or "").strip()
    _, level = split_spin_seq_level(s)
    return s if level is not None else ""


def canonical_fine(element: str, coarse_class: str | None) -> str:
    coarse = coarse_of(element, coarse_class)
    if coarse == "jump":
        return _canon_jump(element)
    if coarse == "spin":
        return _canon_spin(element)
    if coarse == "sequence":
        return _canon_sequence(element)
    return ""


def is_combination(element: str, coarse_class: str | None) -> bool:
    if coarse_of(element, coarse_class) != "jump":
        return False
    return _canon_jump(element).count("+") >= 1


def split_jump_atoms(canonical_jump: str) -> list[str]:
    return [t for t in canonical_jump.split("+") if t]
