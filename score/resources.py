from __future__ import annotations
import hashlib
from pathlib import Path
import torch


def load_score_resources(model, model_dir, device="cpu"):
    root = Path(model_dir)
    checkpoint_path = root / "checkpoints/score.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"], strict=True)
    model = model.to(device).eval()
    bank = torch.load(
        root / "exemplars/score_exemplars.pt", map_location="cpu", weights_only=True
    )
    digest = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    if bank["checkpoint_sha256"] != digest:
        raise ValueError("The exemplar bank belongs to a different Score checkpoint.")
    return (model, bank)


def cached_voting_context(bank, query_rows, device="cpu"):
    return CachedVotingContext(bank, query_rows, device)


class CachedVotingContext:
    def __init__(self, bank, query_rows, device="cpu"):
        import random
        from collections import defaultdict

        by_element, by_coarse = (defaultdict(list), defaultdict(list))
        for index, row in enumerate(bank["rows"]):
            if row["goe_valid"]:
                by_element[row["element"]].append(index)
                by_coarse[row["cc"]].append(index)
        rng = random.Random(bank["selection_seed"])
        self.plan = {}
        for row in query_rows:
            key = (row["element"], row["cc"])
            if key in self.plan:
                continue
            pool = by_element.get(key[0], [])
            tier = "element"
            if not pool:
                pool = by_coarse.get(key[1], [])
                tier = "cc"
            if not pool:
                raise ValueError(f"No reference exemplars for {key}")
            selected = (
                list(pool)
                if len(pool) <= bank["n_voters"]
                else rng.sample(pool, bank["n_voters"])
            )
            self.plan[key] = (selected, tier)
        self.emb = {
            "h": bank["h"].to(device),
            "goe": bank["goe"].to(device),
            "pos_of": {
                original: pos for pos, original in enumerate(bank["row_indices"])
            },
        }

    def voted_goe(self, model, hidden, element_names, coarse_classes):
        grades = hidden.new_empty(hidden.shape[0])
        tiers = []
        for index, key in enumerate(zip(element_names, coarse_classes)):
            selected, tier = self.plan[key]
            positions = [self.emb["pos_of"][original] for original in selected]
            references = self.emb["h"][positions]
            delta = model.delta_goe(
                hidden[index].unsqueeze(0).expand(len(positions), -1), references
            )
            grades[index] = (self.emb["goe"][positions] + delta).mean().clamp(-5.0, 5.0)
            tiers.append(tier)
        return (grades, tiers)
