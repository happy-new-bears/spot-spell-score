from __future__ import annotations
import re

LZF_PAT = re.compile("\\d+(Lz|F)\\b")


def has_lzf(element_name: str) -> bool:
    return bool(LZF_PAT.search(element_name or ""))
