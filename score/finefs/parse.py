from __future__ import annotations
import re
from typing import Optional

JUMP_TYPES = {"PAD": 0, "Lz": 1, "F": 2, "Lo": 3, "S": 4, "T": 5, "A": 6, "Eu": 7}
JUMP_TYPES_INV = {v: k for k, v in JUMP_TYPES.items()}
N_JUMP_TYPES = len(JUMP_TYPES)
SPIN_POS = {"PAD": 0, "S": 1, "C": 2, "L": 3, "U": 4, "Co": 5}
SPIN_POS_INV = {v: k for k, v in SPIN_POS.items()}
N_SPIN_POS = len(SPIN_POS)
LEVEL_VOCAB = {"NA": 0, "B": 1, "1": 2, "2": 3, "3": 4, "4": 5}
N_LEVELS = len(LEVEL_VOCAB)
SEQ_KINDS = {"PAD": 0, "StSq": 1, "ChSq": 2}
N_SEQ_KINDS = len(SEQ_KINDS)
SUBJUMP_RE = re.compile("(\\d+)(Lz|Lo|Eu|F|S|T|A)")
SPIN_RE = re.compile("^(F)?(C)?(Co|S|C|L|U)Sp(B|1|2|3|4)?$")
STSQ_RE = re.compile("^StSq(B|1|2|3|4)$")
CHSQ_RE = re.compile("^ChSq\\d*$")
MAX_SUBJUMPS = 3


def parse_jump(element_name: str) -> list[dict]:
    subs = []
    for i, m in enumerate(SUBJUMP_RE.finditer(element_name)):
        rev = int(m.group(1))
        jt = m.group(2)
        subs.append(
            {
                "revolutions": rev,
                "is_axel": int(jt == "A"),
                "jump_type": JUMP_TYPES[jt],
                "combo_position": i + 1,
            }
        )
        if len(subs) >= MAX_SUBJUMPS:
            break
    return subs


def parse_spin(element_name: str) -> Optional[dict]:
    m = SPIN_RE.match(element_name)
    if not m:
        return None
    fly, change, pos, lvl = m.groups()
    return {
        "base_position": SPIN_POS.get(pos, SPIN_POS["PAD"]),
        "is_flying": int(bool(fly)),
        "change_foot": int(bool(change)),
        "level": LEVEL_VOCAB[lvl] if lvl else LEVEL_VOCAB["NA"],
    }


def parse_sequence(element_name: str) -> Optional[dict]:
    if m := STSQ_RE.match(element_name):
        return {"seq_kind": SEQ_KINDS["StSq"], "level": LEVEL_VOCAB[m.group(1)]}
    if CHSQ_RE.match(element_name):
        return {"seq_kind": SEQ_KINDS["ChSq"], "level": LEVEL_VOCAB["1"]}
    return None


def pad_subjumps(subs: list[dict], pad_to: int = MAX_SUBJUMPS) -> list[dict]:
    pad_entry = {
        "revolutions": 0,
        "is_axel": 0,
        "jump_type": JUMP_TYPES["PAD"],
        "combo_position": 0,
    }
    out = list(subs[:pad_to])
    while len(out) < pad_to:
        out.append(pad_entry)
    return out
