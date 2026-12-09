from __future__ import annotations
import random
from collections import Counter, defaultdict
import torch
from torch.utils.data import DataLoader, Subset
from finefs.collate import collate_fn

DEFAULT_N_VOTERS = 10
GOE_MIN, GOE_MAX = (-5.0, 5.0)


def _move(x, device):
    if isinstance(x, torch.Tensor):
        return x.to(device, non_blocking=True)
    if isinstance(x, dict):
        return {k: _move(v, device) for k, v in x.items()}
    return x


class ExemplarBank:
    def __init__(self, rows: list[dict], require_goe_valid: bool = True):
        self.rows = rows
        self.by_element: dict[str, list[int]] = defaultdict(list)
        self.by_cc: dict[str, list[int]] = defaultdict(list)
        for i, r in enumerate(rows):
            if require_goe_valid and (not r.get("goe_valid", True)):
                continue
            self.by_element[r["element"]].append(i)
            self.by_cc[r["cc"]].append(i)

    def stats(self) -> dict:
        sizes = [len(v) for v in self.by_element.values()]
        singletons = sum((1 for s in sizes if s == 1))
        return {
            "n_rows_admitted": sum(sizes),
            "n_element_groups": len(sizes),
            "n_singleton_groups": singletons,
            "median_group_size": sorted(sizes)[len(sizes) // 2] if sizes else 0,
            "max_group_size": max(sizes) if sizes else 0,
            "cc_pool_sizes": {cc: len(v) for cc, v in self.by_cc.items()},
        }

    def sample_train_exemplar(
        self, row: dict, self_idx: int, rng: random.Random
    ) -> tuple[int, str]:
        pool = [j for j in self.by_element.get(row["element"], []) if j != self_idx]
        if pool:
            return (rng.choice(pool), "element")
        pool = [j for j in self.by_cc.get(row["cc"], []) if j != self_idx]
        if pool:
            return (rng.choice(pool), "cc")
        pool = [j for idxs in self.by_cc.values() for j in idxs if j != self_idx]
        return (rng.choice(pool), "any")

    def voters(
        self, element: str, cc: str, n: int, rng: random.Random
    ) -> tuple[list[int], str]:
        pool = self.by_element.get(element, [])
        tier = "element"
        if not pool:
            pool = self.by_cc.get(cc, [])
            tier = "cc"
        if not pool:
            return ([], "missing")
        if len(pool) <= n:
            return (list(pool), tier)
        return (rng.sample(pool, n), tier)


def build_voter_plan(
    bank: ExemplarBank,
    query_rows: list[dict],
    n: int = DEFAULT_N_VOTERS,
    seed: int = 20260608,
) -> tuple[dict, list[int]]:
    rng = random.Random(seed)
    plan: dict[tuple[str, str], tuple[list[int], str]] = {}
    for r in query_rows:
        key = (r["element"], r["cc"])
        if key not in plan:
            plan[key] = bank.voters(r["element"], r["cc"], n, rng)
    union = sorted({i for sel, _ in plan.values() for i in sel})
    return (plan, union)


@torch.no_grad()
def embed_elements(
    model,
    dataset,
    indices: list[int],
    device,
    batch_size: int = 64,
    num_workers: int = 4,
) -> dict:
    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
    )
    hs, goes = ([], [])
    for batch in loader:
        batch = _move(batch, device)
        out = model(batch)
        hs.append(out["h"])
        goes.append(batch["labels"]["goe_mean"])
    return {
        "h": torch.cat(hs) if hs else torch.zeros(0),
        "goe": torch.cat(goes) if goes else torch.zeros(0),
        "pos_of": {orig: p for p, orig in enumerate(indices)},
    }


class VotingContext:
    def __init__(
        self,
        bank: ExemplarBank,
        query_rows: list[dict],
        n_voters: int = DEFAULT_N_VOTERS,
        seed: int = 20260608,
    ):
        self.bank = bank
        self.n_voters = n_voters
        self.plan, self.union = build_voter_plan(
            bank, query_rows, n=n_voters, seed=seed
        )
        self.emb: dict | None = None

    def refresh(
        self, model, voter_dataset, device, batch_size: int = 64, num_workers: int = 4
    ) -> None:
        self.emb = embed_elements(
            model,
            voter_dataset,
            self.union,
            device,
            batch_size=batch_size,
            num_workers=num_workers,
        )

    def voted_goe(
        self,
        model,
        h_q: torch.Tensor,
        element_names: list[str],
        coarse_classes: list[str],
    ) -> tuple[torch.Tensor, list[str]]:
        assert self.emb is not None, "call refresh() before voted_goe()"
        voted = h_q.new_empty(h_q.shape[0])
        tiers: list[str] = []
        pos_of = self.emb["pos_of"]
        for i, (en, cc) in enumerate(zip(element_names, coarse_classes)):
            sel, tier = self.plan.get((en, cc), ([], "missing"))
            if not sel:
                raise RuntimeError(
                    f"Provide a GOE exemplar for element={en!r}, coarse_class={cc!r}."
                )
            pos = [pos_of[j] for j in sel]
            h_e = self.emb["h"][pos]
            delta = model.delta_goe(h_q[i].unsqueeze(0).expand(len(pos), -1), h_e)
            goe_e = self.emb["goe"][pos].to(delta.device)
            voted[i] = (goe_e + delta).mean().clamp(GOE_MIN, GOE_MAX)
            tiers.append(tier)
        return (voted, tiers)


def tier_counts(tiers: list[str]) -> dict[str, int]:
    return dict(Counter(tiers))
