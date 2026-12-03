import shutil
from pathlib import Path

import torch
import torch.nn as nn

from .config import CFG, ROOT

OLD_BASELINE = ROOT / "artifacts" / "CA-fusion-old-single-task.pt"


def attn_pool(tokens, query, real=None):
    w = torch.softmax(tokens @ query / query.shape[0] ** 0.5, dim=1).unsqueeze(-1)
    if real is not None:
        w = w * real.float().unsqueeze(-1)
    return (w * tokens).sum(1)


class CrossAttentionBlock(nn.Module):
    def __init__(self, d=CFG.D, heads=CFG.HEADS, p=CFG.DROPOUT):
        super().__init__()
        self.n1i, self.n1t, self.nkv = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.sa_i = nn.MultiheadAttention(d, heads, dropout=p, batch_first=True)
        self.sa_t = nn.MultiheadAttention(d, heads, dropout=p, batch_first=True)
        self.n2i, self.n2t = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ca_i = nn.MultiheadAttention(d, heads, dropout=p, batch_first=True)
        self.ca_t = nn.MultiheadAttention(d, heads, dropout=p, batch_first=True)
        self.n3i, self.n3t = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ffn_i = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(p), nn.Linear(4 * d, d))
        self.ffn_t = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(p), nn.Linear(4 * d, d))

    def forward(self, img, txt, kpad):
        a, _ = self.sa_i(self.n1i(img), self.n1i(img), self.n1i(img), need_weights=False)
        img = img + a
        a, _ = self.sa_t(self.n1t(txt), self.n1t(txt), self.n1t(txt), key_padding_mask=kpad, need_weights=False)
        txt = txt + a
        a, _ = self.ca_i(self.n2i(img), self.nkv(txt), self.nkv(txt), key_padding_mask=kpad, need_weights=False)
        img = img + a
        a, _ = self.ca_t(self.n2t(txt), self.nkv(img), self.nkv(img), need_weights=False)
        txt = txt + a
        img = img + self.ffn_i(self.n3i(img))
        txt = txt + self.ffn_t(self.n3t(txt))
        return img, txt


class TwoStreamFusion(nn.Module):
    def __init__(self, n_out, img_dim=768, txt_dim=768):
        super().__init__()
        d = CFG.D
        self.proj_i = nn.Sequential(nn.Linear(img_dim, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(CFG.DROPOUT))
        self.proj_t = nn.Sequential(nn.Linear(txt_dim, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(CFG.DROPOUT))
        self.type_img = nn.Parameter(torch.zeros(d))
        self.type_txt = nn.Parameter(torch.ones(d))
        self.blocks = nn.ModuleList([CrossAttentionBlock() for _ in range(CFG.LAYERS)])
        self.query = nn.Parameter(torch.randn(d))
        self.gate = nn.Linear(2 * d, d)
        self.head_genres = nn.Linear(d, n_out)
        self.W_q = nn.Linear(d, d)
        self.W_opt = nn.Linear(768, d)
        self.coord_mlp = nn.Sequential(nn.Linear(4, 64), nn.GELU(), nn.Linear(64, d))
        self.no_region = nn.Parameter(torch.zeros(d))
        self.exp_noul = nn.Sequential(nn.Linear(d + 768, d), nn.GELU(), nn.Dropout(CFG.DROPOUT), nn.Linear(d, 1))
        self.exp_score = nn.Sequential(nn.Linear(d + 768, d), nn.GELU(), nn.Dropout(CFG.DROPOUT), nn.Linear(d, CFG.MAX_LEVELS))

    def _group_scores(self, scores, q_opt_counts):
        parts = torch.split(scores, q_opt_counts.tolist())
        maxo = int(q_opt_counts.max().item())
        out = scores.new_full((len(parts), maxo), -1e4)
        for i, s in enumerate(parts):
            out[i, :s.shape[0]] = s
        return out

    def answer_logits(self, z, q_emb, q_kind, opt_emb, q_opt_counts, row_q_counts):
        zq = z.repeat_interleave(row_q_counts, dim=0)
        n, W = zq.shape[0], int(q_opt_counts.max())
        out = zq.new_full((n, W), -1e4)
        idx = torch.nonzero(q_kind == 1).squeeze(1)
        if idx.numel():
            owner = torch.repeat_interleave(torch.arange(n, device=z.device), q_opt_counts)
            sel = torch.isin(owner, idx)
            oc = q_opt_counts[idx]
            qz = self.W_q(zq[idx])
            oe = self.W_opt(opt_emb[sel])
            q_of_opt = torch.repeat_interleave(torch.arange(idx.shape[0], device=z.device), oc)
            g = self._group_scores((qz[q_of_opt] * oe).sum(-1), oc)
            out[idx, :g.shape[1]] = g.to(out.dtype)
        idx = torch.nonzero(q_kind == 0).squeeze(1)
        if idx.numel():
            l = self.exp_noul(torch.cat([zq[idx], q_emb[idx]], -1)).squeeze(-1).to(out.dtype)
            out[idx, 0] = l
            out[idx, 1] = -l
        idx = torch.nonzero(q_kind == 2).squeeze(1)
        if idx.numel():
            lg = self.exp_score(torch.cat([zq[idx], q_emb[idx]], -1))
            mask = torch.arange(CFG.MAX_LEVELS, device=z.device)[None, :] < q_opt_counts[idx][:, None]
            lg = torch.where(mask, lg.to(out.dtype), torch.full_like(lg, -1e4, dtype=out.dtype))
            nl = int(q_opt_counts[idx].max())
            out[idx, :nl] = lg[:, :nl]
        return out

    def forward(self, img_tokens, txt_tokens, txt_real, task="genres",
                q_emb=None, q_kind=None, opt_emb=None, q_opt_counts=None, row_q_counts=None,
                coords=None, has_region=None):
        img = self.proj_i(img_tokens.float()) + self.type_img
        txt = self.proj_t(txt_tokens.float()) + self.type_txt
        if coords is not None:
            ctok = (self.coord_mlp(coords.float()) * has_region.unsqueeze(-1).to(txt.dtype)
                    + self.no_region.to(txt.dtype) * (~has_region).unsqueeze(-1).to(txt.dtype))
            txt = torch.cat([txt, ctok.unsqueeze(1)], dim=1)
            txt_real = torch.cat([txt_real, torch.ones(txt.shape[0], 1, dtype=torch.bool, device=txt.device)], dim=1)
        kpad = ~txt_real
        for blk in self.blocks:
            img, txt = blk(img, txt, kpad)
        pi = attn_pool(img, self.query)
        pt = attn_pool(txt, self.query, txt_real)
        g = torch.sigmoid(self.gate(torch.cat([pi, pt], dim=1)))
        z = g * pi + (1 - g) * pt
        if task == "genres":
            return self.head_genres(z)
        return self.answer_logits(z, q_emb, q_kind, opt_emb, q_opt_counts, row_q_counts)


class RouterTagger(nn.Module):
    def __init__(self, n_types):
        super().__init__()
        self.type_head = nn.Sequential(nn.Linear(768, 768), nn.GELU(), nn.Dropout(0.1), nn.Linear(768, n_types))
        self.tag_head = nn.Sequential(nn.Linear(768, 768), nn.GELU(), nn.Dropout(0.1), nn.Linear(768, 5))

    def forward(self, H):
        return self.type_head(H[:, 0]), self.tag_head(H)


def warm_start_model(n_out):
    if not OLD_BASELINE.exists():
        shutil.copy(ROOT / "artifacts" / "CA-fusion.pt", OLD_BASELINE)
    model = TwoStreamFusion(n_out=n_out)
    ckpt = torch.load(OLD_BASELINE, map_location="cpu")
    missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
    return model, sorted(missing), sorted(unexpected)
