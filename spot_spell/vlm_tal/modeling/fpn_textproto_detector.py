from __future__ import annotations
from dataclasses import dataclass, field
import torch
import torch.nn.functional as F
from torch import nn
from vlm_tal.modeling.detection_ops import (
    sigmoid_focal_loss,
    temporal_nms,
    grid_to_seconds,
)
from vlm_tal.utils.proto_io import Prototypes

COARSE_NAMES = ["jump", "spin", "sequence"]


@dataclass
class TextProtoDetectorConfig:
    input_dim: int = 2048
    proto_dim: int = 2048
    hidden_dim: int = 512
    num_backbone_layers: int = 4
    num_head_layers: int = 2
    fpn_strides: list[int] = field(default_factory=lambda: [1, 2, 4, 8])
    regression_ranges: list[list[float]] = field(
        default_factory=lambda: [[0, 4], [4, 8], [8, 16], [16, 100000000.0]]
    )
    cls_scale_init: float = 10.0
    fine_scale_init: float = 10.0
    score_thresh: float = 0.05
    nms_thresh: float = 0.5
    focal_alpha: float = 0.25
    focal_gamma: float = 2.0
    lambda_reg: float = 1.0
    lambda_fine: float = 1.0
    patch_alpha: float = 0.1
    dense_dim: int = 2048
    fovea_hidden: int = 512
    fovea_nhead: int = 8
    fovea_density: dict = field(
        default_factory=lambda: {"jump": 1, "spin": 1, "sequence": 0}
    )
    flow_dim: int = 1024
    flow_density: dict = field(
        default_factory=lambda: {"jump": 1, "spin": 1, "sequence": 1}
    )
    quota: dict = field(
        default_factory=lambda: {
            "short": {"jump": 3, "spin": 3, "sequence": 1},
            "free": {"jump": 7, "spin": 3, "sequence": 2},
        }
    )


def _conv_block(in_dim: int, out_dim: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(in_dim, out_dim, kernel_size=3, stride=stride, padding=1),
        nn.GroupNorm(min(32, out_dim), out_dim),
        nn.GELU(),
    )


def _sinusoidal_pe_at(pos: torch.Tensor, dim: int) -> torch.Tensor:
    assert dim % 2 == 0, f"PE dim must be even, got {dim}"
    pos = pos.to(torch.float32).unsqueeze(1)
    div = torch.exp(
        torch.arange(0, dim, 2, device=pos.device, dtype=torch.float32)
        * (-torch.log(torch.tensor(10000.0)) / dim)
    )
    pe = torch.zeros(pos.shape[0], dim, device=pos.device)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class FoveaHead(nn.Module):
    def __init__(
        self,
        ctx_dim: int,
        dense_dim: int,
        hidden: int,
        proto_dim: int,
        nhead: int = 8,
        flow_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.ctx_proj = nn.Linear(ctx_dim, hidden)
        self.det_proj = nn.Sequential(
            nn.Linear(dense_dim, hidden), nn.LayerNorm(hidden)
        )
        self.ctx_type = nn.Parameter(torch.zeros(hidden))
        self.det_type = nn.Parameter(torch.zeros(hidden))
        if flow_dim is not None:
            self.flow_proj = nn.Sequential(
                nn.Linear(flow_dim, hidden), nn.LayerNorm(hidden)
            )
            self.flow_type = nn.Parameter(torch.zeros(hidden))
        else:
            self.flow_proj = None
            self.flow_type = None
        self.cross_attn = nn.MultiheadAttention(hidden, nhead, batch_first=True)
        self.cross_ln = nn.LayerNorm(hidden)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=nhead,
            dim_feedforward=hidden * 2,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, 1)
        self.pool_query = nn.Parameter(torch.zeros(1, 1, hidden))
        self.attn_pool = nn.MultiheadAttention(hidden, nhead, batch_first=True)
        self.out = nn.Linear(hidden, proto_dim)

    def forward(
        self,
        ctx: torch.Tensor,
        ctx_times: torch.Tensor,
        det: torch.Tensor | None,
        det_times: torch.Tensor | None,
        flow: torch.Tensor | None = None,
        flow_times: torch.Tensor | None = None,
    ) -> torch.Tensor:
        c = (
            self.ctx_proj(ctx)
            + _sinusoidal_pe_at(ctx_times * 5.0, self.ctx_proj.out_features)
            + self.ctx_type
        )
        c = c.unsqueeze(0)
        parts = [c]
        if det is not None and det.shape[0] > 0:
            d = (
                self.det_proj(det)
                + _sinusoidal_pe_at(det_times * 5.0, self.ctx_proj.out_features)
                + self.det_type
            )
            d = d.unsqueeze(0)
            d2, _ = self.cross_attn(d, c, c)
            parts.append(self.cross_ln(d + d2))
        if self.flow_proj is not None and flow is not None and (flow.shape[0] > 0):
            f = (
                self.flow_proj(flow)
                + _sinusoidal_pe_at(flow_times * 5.0, self.ctx_proj.out_features)
                + self.flow_type
            )
            f = f.unsqueeze(0)
            f2, _ = self.cross_attn(f, c, c)
            parts.append(self.cross_ln(f + f2))
        x = torch.cat(parts, dim=1) if len(parts) > 1 else c
        x = self.encoder(x)
        q = self.pool_query.expand(1, 1, x.shape[-1])
        pooled, _ = self.attn_pool(q, x, x)
        pooled_vec = pooled.squeeze(0).squeeze(0)
        v = self.out(pooled_vec)
        return F.normalize(v, dim=-1)


class MultiScaleTextProtoDetector(nn.Module):
    def __init__(
        self,
        cfg: TextProtoDetectorConfig,
        prototypes: Prototypes,
        atom_matrix: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        assert len(cfg.fpn_strides) == len(cfg.regression_ranges)
        assert prototypes.dim == cfg.proto_dim, (
            f"prototype dim {prototypes.dim} != cfg.proto_dim {cfg.proto_dim}"
        )
        assert prototypes.coarse_names == COARSE_NAMES, (
            f"coarse_names {prototypes.coarse_names} != {COARSE_NAMES}"
        )
        self.register_buffer("proto_coarse", prototypes.coarse)
        self.register_buffer("proto_fine", prototypes.fine)
        self.register_buffer(
            "fine_to_coarse",
            torch.tensor(prototypes.fine_to_coarse_id, dtype=torch.long),
        )
        self.num_coarse = prototypes.coarse.shape[0]
        self.num_fine = prototypes.fine.shape[0]
        if atom_matrix is not None:
            assert atom_matrix.shape[0] == self.num_fine, (
                f"atom_matrix rows {atom_matrix.shape[0]} != num_fine {self.num_fine}"
            )
            self.register_buffer("atom_matrix", atom_matrix.float())
            self.atom_patch = nn.Parameter(
                torch.zeros(atom_matrix.shape[1], cfg.proto_dim)
            )
        else:
            self.atom_matrix = None
            self.atom_patch = None
        layers = [_conv_block(cfg.input_dim, cfg.hidden_dim)]
        for _ in range(cfg.num_backbone_layers - 1):
            layers.append(_conv_block(cfg.hidden_dim, cfg.hidden_dim))
        self.backbone = nn.Sequential(*layers)
        self.downsamples = nn.ModuleList()
        for i in range(1, len(cfg.fpn_strides)):
            factor = cfg.fpn_strides[i] // cfg.fpn_strides[i - 1]
            assert factor == 2, "fpn_strides must double each level (e.g. [1,2,4,8])"
            self.downsamples.append(
                _conv_block(cfg.hidden_dim, cfg.hidden_dim, stride=2)
            )
        head = []
        for _ in range(cfg.num_head_layers):
            head.append(_conv_block(cfg.hidden_dim, cfg.hidden_dim))
        self.head_tower = nn.Sequential(*head)
        self.adapter = nn.Conv1d(cfg.hidden_dim, cfg.proto_dim, kernel_size=1)
        self.reg_head = nn.Conv1d(cfg.hidden_dim, 2, kernel_size=1)
        self.log_cls_scale = nn.Parameter(
            torch.tensor(float(torch.log(torch.tensor(cfg.cls_scale_init))))
        )
        self.log_fine_scale = nn.Parameter(
            torch.tensor(float(torch.log(torch.tensor(cfg.fine_scale_init))))
        )
        self.fovea_head = FoveaHead(
            cfg.hidden_dim,
            cfg.dense_dim,
            cfg.fovea_hidden,
            cfg.proto_dim,
            nhead=cfg.fovea_nhead,
            flow_dim=cfg.flow_dim,
        )
        self.log_fovea_scale = nn.Parameter(
            torch.tensor(float(torch.log(torch.tensor(cfg.fine_scale_init))))
        )
        self.fine_class_weights = None

    @staticmethod
    def sec_to_grid(
        seg_sec: torch.Tensor, fps: float, feat_stride: float, feat_num_frames: float
    ) -> torch.Tensor:
        return (seg_sec * fps - 0.5 * feat_num_frames) / feat_stride

    def _level_centers(
        self, num_points: int, stride: int, device: torch.device
    ) -> torch.Tensor:
        return (
            torch.arange(num_points, device=device, dtype=torch.float32) * stride
            + (stride - 1) / 2.0
        )

    def _pyramid(self, feat_dt: torch.Tensor) -> list[torch.Tensor]:
        x = self.backbone(feat_dt.unsqueeze(0))
        feats = [x]
        cur = x
        for ds in self.downsamples:
            cur = ds(cur)
            feats.append(cur)
        return feats

    def _heads(
        self, h: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        t = self.head_tower(h)
        v = self.adapter(t).squeeze(0).transpose(0, 1)
        v = F.normalize(v, dim=-1)
        cls_scale = self.log_cls_scale.exp().clamp(max=100.0)
        coarse_logits = cls_scale * (v @ self.proto_coarse.to(v.dtype).t())
        reg = F.softplus(self.reg_head(t)).squeeze(0).transpose(0, 1)
        return (v, coarse_logits, reg)

    def _build_level_targets(
        self,
        centers: torch.Tensor,
        reg_range: tuple[float, float],
        segments_grid: torch.Tensor,
        coarse_labels: torch.Tensor,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        Tl = centers.shape[0]
        cls_target = torch.zeros((Tl, self.num_coarse), device=device)
        reg_target = torch.zeros((Tl, 2), device=device)
        pos_mask = torch.zeros((Tl,), dtype=torch.bool, device=device)
        if segments_grid.numel() == 0:
            return (cls_target, reg_target, pos_mask)
        lo, hi = reg_range
        best_area = torch.full((Tl,), float("inf"), device=device)
        for seg, label in zip(segments_grid, coarse_labels):
            left = centers - seg[0]
            right = seg[1] - centers
            inside = (left >= 0) & (right >= 0)
            max_lr = torch.maximum(left, right)
            in_range = (max_lr >= lo) & (max_lr < hi)
            area = (seg[1] - seg[0]).clamp(min=0.0001)
            better = inside & in_range & (area < best_area)
            if better.any():
                cls_target[better] = 0.0
                cls_target[better, int(label.item())] = 1.0
                reg_target[better, 0] = left[better]
                reg_target[better, 1] = right[better]
                pos_mask[better] = True
                best_area[better] = area
        return (cls_target, reg_target, pos_mask)

    def _prepare(self, sample: dict) -> dict:
        device = next(self.parameters()).device
        feat_dt = sample["qwen_feats"].to(device).transpose(0, 1).contiguous()
        seg_sec = sample["segments_sec"].to(device)
        seg_grid = (
            self.sec_to_grid(
                seg_sec, sample["fps"], sample["feat_stride"], sample["feat_num_frames"]
            )
            if seg_sec.numel()
            else seg_sec.reshape(0, 2)
        )
        dense = sample.get("dense_feats")
        dense_meta = sample.get("dense_meta") or {}
        if not dense_meta and float(sample.get("dense_fps", 0.0) or 0.0) > 0.0:
            dense_meta = {
                "fps": float(sample["dense_fps"]),
                "feat_stride": 1.0,
                "feat_num_frames": 1.0,
            }
        return {
            "video_id": sample["video_id"],
            "feat_dt": feat_dt,
            "segments_grid": seg_grid,
            "segments_sec": seg_sec,
            "coarse_labels": sample["coarse_labels"].to(device),
            "fine_labels": sample["fine_labels"].to(device),
            "program_type": sample["program_type"],
            "fps": float(sample["fps"]),
            "feat_stride": float(sample["feat_stride"]),
            "feat_num_frames": float(sample["feat_num_frames"]),
            "grid_to_sec_mode": "actionformer_clip_grid",
            "dense_feats": dense.to(device) if dense is not None else None,
            "dense_meta": dense_meta,
            "dense_fps": float(dense_meta.get("fps", 0.0)),
            "flow_feats": sample["flow_feats"].to(device)
            if sample.get("flow_feats") is not None
            else None,
            "flow_meta": sample.get("flow_meta") or {},
        }

    def _current_proto_fine(self) -> torch.Tensor:
        if self.atom_matrix is None or self.cfg.patch_alpha == 0.0:
            return self.proto_fine
        patched = self.proto_fine + self.cfg.patch_alpha * (
            self.atom_matrix @ self.atom_patch
        )
        return F.normalize(patched, dim=-1)

    def _score_fine(self, q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        proto = self._current_proto_fine()
        return scale * (q @ proto.to(q.dtype).t())

    def _fovea_window(self, seg_sec: torch.Tensor) -> tuple[float, float]:
        return (max(float(seg_sec[0]), 0.0), float(seg_sec[1]))

    @staticmethod
    def _window_tokens(
        feats: torch.Tensor,
        win: tuple[float, float],
        fps: float,
        stride: float,
        num_frames: float,
        step: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        T = feats.shape[0]
        lo = int(
            torch.floor(torch.tensor((win[0] * fps - 0.5 * num_frames) / stride))
            .clamp(min=0, max=T - 1)
            .item()
        )
        hi = int(
            torch.ceil(torch.tensor((win[1] * fps - 0.5 * num_frames) / stride))
            .clamp(min=0, max=T - 1)
            .item()
        )
        if hi < lo:
            lo, hi = (hi, lo)
        idx = torch.arange(lo, hi + 1, step, device=feats.device)
        times = (idx.float() * stride + 0.5 * num_frames) / fps - win[0]
        return (feats[idx], times)

    def _segment_fine_logits_fovea(
        self, item: dict, h0: torch.Tensor, seg_sec: torch.Tensor, coarse_id: int
    ) -> torch.Tensor:
        win = self._fovea_window(seg_sec)
        ctx, ctx_times = self._window_tokens(
            h0, win, item["fps"], item["feat_stride"], item["feat_num_frames"]
        )
        det, det_times = (None, None)
        step = int(self.cfg.fovea_density.get(COARSE_NAMES[coarse_id], 0))
        dm = item.get("dense_meta") or {}
        if step > 0 and item.get("dense_feats") is not None and dm:
            det, det_times = self._window_tokens(
                item["dense_feats"],
                win,
                dm["fps"],
                dm["feat_stride"],
                dm["feat_num_frames"],
                step=step,
            )
        flow, flow_times = (None, None)
        fstep = int(self.cfg.flow_density.get(COARSE_NAMES[coarse_id], 0))
        fm = item.get("flow_meta") or {}
        if fstep > 0 and item.get("flow_feats") is not None and fm:
            flow, flow_times = self._window_tokens(
                item["flow_feats"],
                win,
                fm["fps"],
                fm["feat_stride"],
                fm["feat_num_frames"],
                step=fstep,
            )
        q = self.fovea_head(ctx, ctx_times, det, det_times, flow, flow_times)
        scale = self.log_fovea_scale.exp().clamp(max=100.0)
        return self._score_fine(q, scale)

    def _fine_logits_for_segment(
        self,
        item: dict,
        v0: torch.Tensor,
        seg_grid: torch.Tensor,
        seg_sec: torch.Tensor,
        coarse_id: int,
    ) -> torch.Tensor:
        return self._segment_fine_logits_fovea(item, item["h0"], seg_sec, coarse_id)

    def _mask_fine_to_coarse(
        self, fine_logits: torch.Tensor, coarse_id: int
    ) -> torch.Tensor:
        mask = self.fine_to_coarse == coarse_id
        masked = fine_logits.masked_fill(~mask, float("-inf"))
        return masked

    def forward(self, batch: list[dict], mode: str = "loss"):
        if mode == "predict":
            return self.predict(batch)
        cls_losses, reg_losses, fine_losses, pos_counts = ([], [], [], [])
        fine_coarse_accum: dict[int, list[torch.Tensor]] = {}
        for sample in batch:
            item = self._prepare(sample)
            feats = self._pyramid(item["feat_dt"])
            device = item["feat_dt"].device
            if self.fovea_head is not None:
                item["h0"] = self.head_tower(feats[0]).squeeze(0).transpose(0, 1)
            total_cls = feats[0].new_zeros(())
            total_reg = feats[0].new_zeros(())
            total_pos = feats[0].new_zeros(())
            v0 = None
            for lvl, h in enumerate(feats):
                v, coarse_logits, reg = self._heads(h)
                if lvl == 0:
                    v0 = v
                centers = self._level_centers(
                    coarse_logits.shape[0], self.cfg.fpn_strides[lvl], device
                )
                cls_t, reg_t, pos = self._build_level_targets(
                    centers,
                    tuple(self.cfg.regression_ranges[lvl]),
                    item["segments_grid"],
                    item["coarse_labels"],
                    device,
                )
                total_cls = total_cls + sigmoid_focal_loss(
                    coarse_logits,
                    cls_t,
                    self.cfg.focal_alpha,
                    self.cfg.focal_gamma,
                    reduction="sum",
                )
                if pos.any():
                    total_reg = total_reg + F.smooth_l1_loss(
                        reg[pos], reg_t[pos], reduction="sum"
                    )
                total_pos = total_pos + pos.sum()
            norm = total_pos.clamp(min=1).float()
            cls_losses.append(total_cls / norm)
            reg_losses.append(total_reg / norm)
            pos_counts.append(total_pos.detach())
            fine_loss, fine_by_coarse = self._fine_aux_loss(v0, item)
            fine_losses.append(fine_loss)
            for c_id, seg_losses in fine_by_coarse.items():
                fine_coarse_accum.setdefault(c_id, []).extend(seg_losses)
        cls_loss = torch.stack(cls_losses).mean()
        reg_loss = torch.stack(reg_losses).mean()
        fine_loss = torch.stack(fine_losses).mean()
        final = (
            cls_loss + self.cfg.lambda_reg * reg_loss + self.cfg.lambda_fine * fine_loss
        )
        out = {
            "final_loss": final,
            "cls_loss": cls_loss.detach(),
            "reg_loss": reg_loss.detach(),
            "fine_loss": fine_loss.detach(),
            "num_pos": torch.stack(pos_counts).float().mean(),
        }
        for c_id, c_name in enumerate(COARSE_NAMES):
            seg_losses = fine_coarse_accum.get(c_id, [])
            out[f"fine_loss_{c_name}"] = (
                torch.stack(seg_losses).mean()
                if seg_losses
                else fine_loss.new_zeros(())
            )
        return out

    def _fine_aux_loss(self, v0: torch.Tensor, item: dict) -> tuple[torch.Tensor, dict]:
        segs = item["segments_grid"]
        if segs.numel() == 0:
            return (v0.new_zeros(()), {})
        losses = []
        by_coarse: dict[int, list[torch.Tensor]] = {}
        for seg, seg_sec, c_id, f_id in zip(
            segs, item["segments_sec"], item["coarse_labels"], item["fine_labels"]
        ):
            logits = self._fine_logits_for_segment(
                item, v0, seg, seg_sec, int(c_id.item())
            )
            logits = self._mask_fine_to_coarse(logits, int(c_id.item()))
            loss = F.cross_entropy(
                logits.unsqueeze(0),
                f_id.view(1),
                weight=self.fine_class_weights,
                reduction="sum",
            )
            losses.append(loss)
            by_coarse.setdefault(int(c_id.item()), []).append(loss.detach())
        return (torch.stack(losses).mean(), by_coarse)

    @torch.inference_mode()
    def predict(self, batch: list[dict]) -> list[dict]:
        predictions = []
        for sample in batch:
            item = self._prepare(sample)
            feats = self._pyramid(item["feat_dt"])
            device = item["feat_dt"].device
            v0 = None
            if self.fovea_head is not None:
                item["h0"] = self.head_tower(feats[0]).squeeze(0).transpose(0, 1)
            cand = {c: {"seg": [], "score": []} for c in range(self.num_coarse)}
            for lvl, h in enumerate(feats):
                v, coarse_logits, reg = self._heads(h)
                if lvl == 0:
                    v0 = v
                centers = self._level_centers(
                    coarse_logits.shape[0], self.cfg.fpn_strides[lvl], device
                )
                scores = coarse_logits.sigmoid()
                starts = centers - reg[:, 0]
                ends = centers + reg[:, 1]
                seg_grid = torch.stack([starts, ends], dim=1)
                for c in range(self.num_coarse):
                    keep = scores[:, c] >= self.cfg.score_thresh
                    if keep.any():
                        cand[c]["seg"].append(seg_grid[keep])
                        cand[c]["score"].append(scores[keep, c])
            quota = self.cfg.quota.get(item["program_type"], {})
            for c in range(self.num_coarse):
                if not cand[c]["seg"]:
                    continue
                seg_grid = torch.cat(cand[c]["seg"], dim=0)
                score = torch.cat(cand[c]["score"], dim=0)
                keep_idx = temporal_nms(seg_grid, score, self.cfg.nms_thresh)
                k = int(quota.get(COARSE_NAMES[c], 0))
                kept = sorted(keep_idx, key=lambda i: float(score[i]), reverse=True)[:k]
                for i in kept:
                    sg = seg_grid[i]
                    seg_sec = grid_to_seconds(sg.unsqueeze(0), item).squeeze(0)
                    fine_logits = self._mask_fine_to_coarse(
                        self._fine_logits_for_segment(item, v0, sg, seg_sec, c), c
                    )
                    fine_id = int(fine_logits.argmax().item())
                    predictions.append(
                        {
                            "video_id": item["video_id"],
                            "segment": [float(seg_sec[0]), float(seg_sec[1])],
                            "label_id": int(c),
                            "fine_id": fine_id,
                            "score": float(score[i]),
                        }
                    )
        return predictions
