from __future__ import annotations
import numpy as np
import torch
from scipy.stats import spearmanr as _scipy_spearmanr


def _spearman(pred: np.ndarray, tgt: np.ndarray) -> float:
    if len(pred) < 3 or pred.std() < 1e-09 or tgt.std() < 1e-09:
        return 0.0
    rho = _scipy_spearmanr(pred, tgt).statistic
    return float(rho) if rho is not None and np.isfinite(rho) else 0.0


class RegressionMetricAccumulator:
    def __init__(self):
        self.preds: list[float] = []
        self.tgts: list[float] = []

    def update(self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor):
        with torch.no_grad():
            if mask.sum() == 0:
                return
            self.preds.extend(pred[mask].cpu().tolist())
            self.tgts.extend(target[mask].cpu().tolist())

    def compute(self) -> dict:
        if not self.preds:
            return {
                "mae": 0.0,
                "pearson": 0.0,
                "spearman": 0.0,
                "rmse": 0.0,
                "support": 0,
            }
        pred = np.array(self.preds, dtype=np.float64)
        target = np.array(self.tgts, dtype=np.float64)
        pearson = (
            0.0
            if pred.std() < 1e-09 or target.std() < 1e-09
            else float(np.corrcoef(pred, target)[0, 1])
        )
        return {
            "mae": float(np.abs(pred - target).mean()),
            "rmse": float(np.sqrt(((pred - target) ** 2).mean())),
            "pearson": pearson,
            "spearman": _spearman(pred, target),
            "support": len(pred),
        }


class TESMetricAccumulator:
    CLASS_NAMES = ("jump", "spin", "sequence")

    def __init__(self):
        self.buckets = {
            name: RegressionMetricAccumulator() for name in self.CLASS_NAMES
        }
        self.overall = RegressionMetricAccumulator()

    def update(
        self,
        tes_pred: torch.Tensor,
        tes_gt: torch.Tensor,
        coarse_id: torch.Tensor,
        mask: torch.Tensor,
    ):
        with torch.no_grad():
            for class_id, name in enumerate(self.CLASS_NAMES):
                self.buckets[name].update(
                    tes_pred, tes_gt, mask & (coarse_id == class_id)
                )
            self.overall.update(tes_pred, tes_gt, mask)

    def compute(self) -> dict:
        return {
            **{name: acc.compute() for name, acc in self.buckets.items()},
            "overall": self.overall.compute(),
        }
