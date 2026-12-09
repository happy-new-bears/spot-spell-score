from __future__ import annotations
import json
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch


@dataclass
class Prototypes:
    coarse: torch.Tensor
    fine: torch.Tensor
    bg: torch.Tensor
    coarse_names: list[str]
    fine_names: list[str]
    fine_to_coarse_id: list[int]

    @property
    def dim(self) -> int:
        return int(self.fine.shape[1])

    @property
    def num_fine(self) -> int:
        return int(self.fine.shape[0])

    def fine_ids_by_coarse(self) -> dict[int, list[int]]:
        groups: dict[int, list[int]] = {i: [] for i in range(len(self.coarse_names))}
        for fine_id, coarse_id in enumerate(self.fine_to_coarse_id):
            groups[int(coarse_id)].append(fine_id)
        return groups


def _load_norm(path: Path) -> torch.Tensor:
    arr = np.load(path).astype("float32")
    t = torch.from_numpy(arr)
    if t.ndim == 1:
        t = t.unsqueeze(0)
    t = t / t.norm(dim=-1, keepdim=True).clamp(min=1e-06)
    return t


def load_prototypes(proto_dir: str | Path) -> Prototypes:
    proto_dir = Path(proto_dir)
    index = json.loads((proto_dir / "proto_index.json").read_text())
    coarse = _load_norm(proto_dir / "proto_coarse.npy")
    fine = _load_norm(proto_dir / "proto_fine.npy")
    bg = _load_norm(proto_dir / "proto_bg.npy")
    coarse_names = index["coarse_names"]
    fine_names = index["fine_names"]
    fine_to_coarse_id = index["fine_to_coarse_id"]
    assert coarse.shape[0] == len(coarse_names), (
        f"proto_coarse rows {coarse.shape[0]} != coarse_names {len(coarse_names)}"
    )
    assert fine.shape[0] == len(fine_names) == len(fine_to_coarse_id), (
        f"proto_fine/fine_names/fine_to_coarse_id length mismatch: {fine.shape[0]}/{len(fine_names)}/{len(fine_to_coarse_id)}"
    )
    assert coarse.shape[1] == fine.shape[1] == bg.shape[1], "prototype dim mismatch"
    return Prototypes(
        coarse=coarse,
        fine=fine,
        bg=bg,
        coarse_names=coarse_names,
        fine_names=fine_names,
        fine_to_coarse_id=fine_to_coarse_id,
    )


def load_atom_matrix(path: str | Path, expected_k: int) -> torch.Tensor:
    arr = np.load(Path(path)).astype("float32")
    assert arr.ndim == 2, f"atom matrix must be 2-D, got shape {arr.shape}"
    assert arr.shape[0] == expected_k, (
        f"atom matrix rows {arr.shape[0]} != num fine classes {expected_k}; rebuild with scripts/01b_build_atom_matrix.py"
    )
    return torch.from_numpy(arr)
