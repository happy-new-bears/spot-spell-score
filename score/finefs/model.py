from __future__ import annotations
import torch
import torch.nn as nn
from finefs.parse import N_JUMP_TYPES, N_LEVELS, N_SEQ_KINDS, N_SPIN_POS

VIS_DIM = 2048
SKEL_J = 17
SKEL_D = 3
SKEL_FLAT = SKEL_J * SKEL_D
N_COARSE = 3
N_SEGMENT = 3
MAX_REV = 5
MAX_COMBO_POS = 4
MAX_ELEMENT_INDEX = 13


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.unsqueeze(-1).float()
    s = (x * m).sum(dim=1)
    denom = m.sum(dim=1).clamp(min=1.0)
    return s / denom


class TemporalEncoder(nn.Module):
    def __init__(
        self, in_dim: int, d_hidden: int = 256, n_heads: int = 4, n_layers: int = 2
    ):
        super().__init__()
        self.proj = nn.Linear(in_dim, d_hidden)
        layer = nn.TransformerEncoderLayer(
            d_model=d_hidden,
            nhead=n_heads,
            dim_feedforward=d_hidden * 4,
            dropout=0.1,
            batch_first=True,
            norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=n_layers)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        kpm = ~mask
        h = self.enc(h, src_key_padding_mask=kpm)
        return masked_mean(h, mask)


class ElementCondition(nn.Module):
    D_REV = 8
    D_AXEL = 4
    D_JT = 8
    D_CPOS = 4
    D_COARSE = 4
    D_SEGMENT = 4
    D_ELEM_IDX = 8
    D_PROG_FLOAT = 8
    D_JC = 4
    D_LZF = 4
    D_BV = 8
    D_SPIN_POS = 8
    D_SPIN_FLY = 4
    D_SPIN_CHG = 4
    D_LEVEL = 8
    D_SEQ_KIND = 4

    def __init__(self, d_out: int = 64):
        super().__init__()
        self.rev_emb = nn.Embedding(MAX_REV, self.D_REV)
        self.axel_emb = nn.Embedding(2, self.D_AXEL)
        self.jtype_emb = nn.Embedding(N_JUMP_TYPES, self.D_JT)
        self.cpos_emb = nn.Embedding(MAX_COMBO_POS, self.D_CPOS)
        self.coarse_emb = nn.Embedding(N_COARSE, self.D_COARSE)
        self.segment_emb = nn.Embedding(N_SEGMENT, self.D_SEGMENT)
        self.element_index_emb = nn.Embedding(MAX_ELEMENT_INDEX, self.D_ELEM_IDX)
        self.program_float_proj = nn.Linear(2, self.D_PROG_FLOAT)
        self.jc_emb = nn.Embedding(5, self.D_JC)
        self.lzf_emb = nn.Embedding(2, self.D_LZF)
        self.bv_proj = nn.Linear(1, self.D_BV)
        self.spos_emb = nn.Embedding(N_SPIN_POS, self.D_SPIN_POS)
        self.fly_emb = nn.Embedding(2, self.D_SPIN_FLY)
        self.chg_emb = nn.Embedding(2, self.D_SPIN_CHG)
        self.level_emb = nn.Embedding(N_LEVELS, self.D_LEVEL)
        self.seq_kind_emb = nn.Embedding(N_SEQ_KINDS, self.D_SEQ_KIND)
        d_in = sum(
            [
                self.D_REV,
                self.D_AXEL,
                self.D_JT,
                self.D_CPOS,
                self.D_COARSE,
                self.D_SEGMENT,
                self.D_ELEM_IDX,
                self.D_PROG_FLOAT,
                self.D_JC,
                self.D_LZF,
                self.D_BV,
                self.D_SPIN_POS,
                self.D_SPIN_FLY,
                self.D_SPIN_CHG,
                self.D_LEVEL,
                self.D_SEQ_KIND,
            ]
        )
        self.fuse = nn.Sequential(
            nn.Linear(d_in, d_out), nn.GELU(), nn.Linear(d_out, d_out)
        )

    def _pool_subjumps(
        self, field_emb: torch.Tensor, sj_mask: torch.Tensor
    ) -> torch.Tensor:
        return masked_mean(field_emb, sj_mask)

    def forward(self, cond: dict) -> torch.Tensor:
        sj_mask = cond["sj_mask"]
        no_jump = sj_mask.sum(dim=1) == 0
        sj_mask_eff = sj_mask.clone()
        sj_mask_eff[no_jump, 0] = True
        rev_e = self.rev_emb(cond["revolutions"])
        axel_e = self.axel_emb(cond["is_axel"])
        jt_e = self.jtype_emb(cond["jump_type"])
        cp_e = self.cpos_emb(cond["combo_position"])
        rev_pooled = self._pool_subjumps(rev_e, sj_mask_eff)
        axel_pooled = self._pool_subjumps(axel_e, sj_mask_eff)
        jt_pooled = self._pool_subjumps(jt_e, sj_mask_eff)
        cp_pooled = self._pool_subjumps(cp_e, sj_mask_eff)
        coarse_e = self.coarse_emb(cond["coarse_id"])
        segment_e = self.segment_emb(cond["segment_id"].clamp(min=0, max=N_SEGMENT - 1))
        elem_idx_e = self.element_index_emb(
            cond["element_index"].clamp(min=0, max=MAX_ELEMENT_INDEX - 1)
        )
        program_float = torch.stack(
            [cond["num_elements"] / 12.0, cond["relative_index"]], dim=-1
        )
        program_float_e = self.program_float_proj(program_float)
        jc_e = self.jc_emb(cond["jump_comb"])
        lzf_e = self.lzf_emb(cond["is_lzf"])
        bv_e = self.bv_proj(cond["bv"].unsqueeze(-1))
        spos_e = self.spos_emb(cond["spin_base"])
        fly_e = self.fly_emb(cond["spin_fly"])
        chg_e = self.chg_emb(cond["spin_chg"])
        level_idx = torch.zeros_like(cond["coarse_id"])
        is_spin = cond["coarse_id"] == 1
        is_seq = cond["coarse_id"] == 2
        level_idx[is_spin] = cond["spin_level"][is_spin]
        level_idx[is_seq] = cond["seq_level"][is_seq]
        level_e = self.level_emb(level_idx)
        seq_kind_e = self.seq_kind_emb(cond["seq_kind"])
        full = torch.cat(
            [
                rev_pooled,
                axel_pooled,
                jt_pooled,
                cp_pooled,
                coarse_e,
                segment_e,
                elem_idx_e,
                program_float_e,
                jc_e,
                lzf_e,
                bv_e,
                spos_e,
                fly_e,
                chg_e,
                level_e,
                seq_kind_e,
            ],
            dim=-1,
        )
        return self.fuse(full)


class FineFSModel(nn.Module):
    def __init__(self, d_hidden: int = 256, d_cond: int = 64):
        super().__init__()
        self.vis_enc = TemporalEncoder(
            VIS_DIM, d_hidden=d_hidden, n_heads=4, n_layers=2
        )
        self.skel_enc = TemporalEncoder(
            SKEL_FLAT, d_hidden=d_hidden, n_heads=4, n_layers=2
        )
        self.cond_mod = ElementCondition(d_out=d_cond)
        self.fuse = nn.Sequential(
            nn.Linear(d_hidden * 2 + d_cond, d_hidden),
            nn.GELU(),
            nn.LayerNorm(d_hidden),
            nn.Linear(d_hidden, d_hidden),
        )
        self.bv_residual_head = nn.Sequential(
            nn.Linear(d_hidden, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.bv_residual_head[-1].weight)
        nn.init.zeros_(self.bv_residual_head[-1].bias)
        self.delta_head = nn.Sequential(
            nn.Linear(d_hidden * 2, d_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(d_hidden, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
        )

    def forward(self, batch: dict) -> dict:
        v_pool = self.vis_enc(batch["vis"], batch["vis_mask"])
        B, Ts, _, _ = batch["skel"].shape
        skel_flat = batch["skel"].reshape(B, Ts, -1)
        skel_mask = batch["skel_mask"]
        no_skel = skel_mask.sum(dim=1) == 0
        skel_mask_eff = skel_mask.clone()
        skel_mask_eff[no_skel, 0] = True
        s_pool = self.skel_enc(skel_flat, skel_mask_eff)
        s_pool = torch.where(no_skel.unsqueeze(-1), torch.zeros_like(s_pool), s_pool)
        cond_vec = self.cond_mod(batch["cond"])
        h = self.fuse(torch.cat([v_pool, s_pool, cond_vec], dim=-1))
        return {"h": h, "bv_residual": self.bv_residual_head(h).squeeze(-1)}

    def delta_goe(self, h_q: torch.Tensor, h_e: torch.Tensor) -> torch.Tensor:
        return self.delta_head(torch.cat([h_q, h_e], dim=-1)).squeeze(-1)


def load_scoring_state_dict(model, state_dict):
    return model.load_state_dict(state_dict, strict=True)
