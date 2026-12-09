from __future__ import annotations
import numpy as np
from normalization import _JUMP_TOKEN, split_jump_atoms, split_spin_seq_level

JUMP_TYPES = ["T", "S", "Lo", "F", "Lz", "A", "Eu"]
MAX_SUBJUMPS = 3
_POSTURE_COLUMN = {
    "CSp": "spin_camel",
    "SSp": "spin_sit",
    "USp": "spin_upright",
    "LSp": "spin_layback",
    "CoSp": "spin_combo",
}
ATOM_NAMES: list[str] = (
    [f"jt_{t}" for t in JUMP_TYPES]
    + [f"rot_pos{i + 1}" for i in range(MAX_SUBJUMPS)]
    + ["n_subjumps"]
    + [
        "spin_flying",
        "spin_change_foot",
        "spin_camel",
        "spin_sit",
        "spin_upright",
        "spin_layback",
        "spin_combo",
        "spin_level",
    ]
)
_COL = {name: i for i, name in enumerate(ATOM_NAMES)}


def _jump_row(name: str, row: np.ndarray) -> None:
    atoms = split_jump_atoms(name)
    if not atoms:
        raise ValueError(f"jump '{name}': no parsable sub-jump atoms")
    if len(atoms) > MAX_SUBJUMPS:
        raise ValueError(
            f"jump '{name}': {len(atoms)} sub-jumps > MAX_SUBJUMPS={MAX_SUBJUMPS}"
        )
    for pos, atom in enumerate(atoms):
        match = _JUMP_TOKEN.match(atom)
        if not match:
            raise ValueError(f"jump '{name}': atom '{atom}' does not parse")
        rotation, jump_type = (int(match.group(1)), match.group(2))
        if not 1 <= rotation <= 4:
            raise ValueError(f"jump '{name}': rotation count {rotation} out of range")
        row[_COL[f"jt_{jump_type}"]] += 1.0
        row[_COL[f"rot_pos{pos + 1}"]] = float(rotation)
    row[_COL["n_subjumps"]] = float(len(atoms))


def _spin_row(name: str, row: np.ndarray) -> None:
    family, level = split_spin_seq_level(name)
    if level is None:
        raise ValueError(f"spin '{name}': the vocabulary requires a trailing level")
    row[_COL["spin_level"]] = 0.0 if level == "B" else float(level)
    family_without_prefix = family
    if family_without_prefix.startswith("F"):
        row[_COL["spin_flying"]] = 1.0
        family_without_prefix = family_without_prefix[1:]
    if family_without_prefix in _POSTURE_COLUMN:
        row[_COL[_POSTURE_COLUMN[family_without_prefix]]] = 1.0
        return
    if (
        family_without_prefix.startswith("C")
        and family_without_prefix[1:] in _POSTURE_COLUMN
    ):
        row[_COL["spin_change_foot"]] = 1.0
        row[_COL[_POSTURE_COLUMN[family_without_prefix[1:]]]] = 1.0
        return
    raise ValueError(f"spin '{name}': cannot parse family attributes")


def atom_row(name: str, coarse: str) -> np.ndarray:
    row = np.zeros(len(ATOM_NAMES), dtype="float32")
    if coarse == "jump":
        _jump_row(name, row)
    elif coarse == "spin":
        _spin_row(name, row)
    elif coarse == "sequence":
        pass
    else:
        raise ValueError(f"'{name}': unknown coarse '{coarse}'")
    return row


def build_atom_matrix(
    fine_names: list[str], fine_to_coarse: dict[str, str]
) -> tuple[np.ndarray, list[str]]:
    rows = [atom_row(name, fine_to_coarse[name]) for name in fine_names]
    return (np.stack(rows, axis=0).astype("float32"), list(ATOM_NAMES))
