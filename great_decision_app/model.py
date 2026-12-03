"""Инференс-движок решающей модели great_decision (TwoStreamFusion, MM-IMDb).

Архитектура и константы скопированы 1:1 из great_decision.ipynb —
чекпоинты обучены именно на такой конфигурации.
"""
from __future__ import annotations

import io
import os
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from transformers import BertModel, BertTokenizerFast, CLIPImageProcessor, CLIPVisionModel

WORK = Path("/home/ashen/work")
CKPT_PATH = WORK / "artifacts" / "CA-fusion.pt"  # основной забег: test micro-F1 0.6171 / macro 0.5546
THRESHOLD = 0.55  # tuned на dev в ноутбуке (cell 26)

# --- CFG из ноутбука ---
D = 256
HEADS = 4
LAYERS = 2
DROPOUT = 0.1
TXT_MAX_TOKENS = 192
IMG_ENCODER = "openai/clip-vit-base-patch32"
TXT_ENCODER = "bert-base-uncased"

def _pick_device() -> torch.device:
    if not torch.cuda.is_available():
        return torch.device("cpu")
    free, _ = torch.cuda.mem_get_info()
    # энкодерам + фьюжну нужно ~1.5 ГБ; если GPU почти занята обучением — остаёмся на CPU
    return torch.device("cuda") if free > 3 * 1024**3 else torch.device("cpu")


DEVICE = _pick_device()


def attn_pool(tokens: torch.Tensor, query: torch.Tensor, real: torch.Tensor | None = None) -> torch.Tensor:
    w = torch.softmax(tokens @ query / query.shape[0] ** 0.5, dim=1).unsqueeze(-1)
    if real is not None:
        w = w * real.float().unsqueeze(-1)
    return (w * tokens).sum(1)


class CrossAttentionBlock(nn.Module):
    def __init__(self, d=D, heads=HEADS, p=DROPOUT):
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
    def __init__(self, img_dim=768, txt_dim=768, n_out=23):
        super().__init__()
        d = D
        self.proj_i = nn.Sequential(nn.Linear(img_dim, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(DROPOUT))
        self.proj_t = nn.Sequential(nn.Linear(txt_dim, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(DROPOUT))
        self.type_img = nn.Parameter(torch.zeros(d))
        self.type_txt = nn.Parameter(torch.ones(d))
        self.blocks = nn.ModuleList([CrossAttentionBlock() for _ in range(LAYERS)])
        self.query = nn.Parameter(torch.randn(d))
        self.gate = nn.Linear(2 * d, d)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(DROPOUT), nn.Linear(d, n_out))

    def forward(self, img_tokens, txt_tokens, txt_real):
        kpad = ~txt_real
        img = self.proj_i(img_tokens.float()) + self.type_img
        txt = self.proj_t(txt_tokens.float()) + self.type_txt
        for blk in self.blocks:
            img, txt = blk(img, txt, kpad)
        pi = attn_pool(img, self.query)
        pt = attn_pool(txt, self.query, txt_real)
        g = torch.sigmoid(self.gate(torch.cat([pi, pt], dim=1)))
        z = g * pi + (1 - g) * pt
        return self.head(z)


class Engine:
    """Загружает энкодеры и фьюжн один раз; predict() потокобезопасен.
    Фоновый наблюдатель уступает GPU чужим процессам (дообучение) и
    автоматически возвращается на неё, когда она освободится."""

    GPU_RESERVE_BYTES = 3 * 1024**3   # меньше свободной VRAM — не претендуем на GPU
    POLL_SECONDS = 2                  # как часто проверяем GPU

    def __init__(self) -> None:
        ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
        self.genres: list[str] = list(ckpt["genres"])

        self.img_proc = CLIPImageProcessor.from_pretrained(IMG_ENCODER)
        self.img_enc = CLIPVisionModel.from_pretrained(IMG_ENCODER).eval().to(DEVICE)
        self.txt_tok = BertTokenizerFast.from_pretrained(TXT_ENCODER)
        self.txt_enc = BertModel.from_pretrained(TXT_ENCODER).eval().to(DEVICE)

        n_out = len(self.genres)
        self.fusion = TwoStreamFusion(n_out=n_out)
        self.fusion.load_state_dict(ckpt["state_dict"])
        self.fusion.eval().to(DEVICE)

        self._lock = threading.Lock()
        self._dev = DEVICE
        self._nets = (self.img_enc, self.txt_enc, self.fusion)
        self._stop = threading.Event()
        self._log = []
        threading.Thread(target=self._gpu_watcher, daemon=True).start()

    # --- управление устройством ---
    def _move(self, dev: torch.device) -> None:
        with self._lock:
            if dev == self._dev:
                return
            self._dev = dev
            for net in self._nets:
                net.to(dev)
            if dev.type == "cpu":
                torch.cuda.empty_cache()
            self._log.append(f"{time.strftime('%H:%M:%S')} -> {dev}")

    def _others_on_gpu(self) -> bool:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        ).stdout
        me = os.getpid()
        return any(p.strip().isdigit() and int(p) != me for p in out.splitlines())

    def _gpu_watcher(self) -> None:
        while not self._stop.wait(self.POLL_SECONDS):
            if not torch.cuda.is_available():
                return
            try:
                free = torch.cuda.mem_get_info()[0]
                busy = self._others_on_gpu()
                want_cuda = not busy and free > self.GPU_RESERVE_BYTES
                target = torch.device("cuda") if want_cuda else torch.device("cpu")
                if target != self._dev:
                    self._move(target)
            except Exception:
                pass  # nvidia-smi недоступен и т.п. — просто ждём следующего тика

    @property
    def device(self) -> str:
        return str(self._dev)

    def events(self) -> list[str]:
        return self._log[-10:]

    @torch.no_grad()
    def _encode(self, px: torch.Tensor, ids: torch.Tensor, msk: torch.Tensor):
        img = self.img_enc(pixel_values=px.to(self._dev)).last_hidden_state[:, 1:, :]
        txt = self.txt_enc(input_ids=ids.to(self._dev), attention_mask=msk.to(self._dev)).last_hidden_state
        return img, txt

    @torch.no_grad()
    def predict(self, image: Image.Image | None, text: str | None) -> dict:
        """image/text могут отсутствовать (тогда соответствующий поток зануляется,
        как при MODALITY_DROPOUT при обучении)."""
        has_img = image is not None
        clean_text = (text or "").strip()
        if not has_img and not clean_text:
            raise ValueError("нужен хотя бы постер или описание")

        plot = clean_text if clean_text else "no plot available"

        with self._lock:
            if has_img:
                px = self.img_proc(images=[image.convert("RGB")], return_tensors="pt")["pixel_values"]
            else:
                px = torch.zeros(1, 3, 224, 224)
            enc = self.txt_tok([plot], truncation=True, max_length=TXT_MAX_TOKENS,
                               padding="max_length", return_tensors="pt")
            ids, msk = enc["input_ids"], enc["attention_mask"].bool()

            img_tok, txt_tok = self._encode(px, ids, msk)
            if not has_img:
                img_tok = torch.zeros_like(img_tok)
            if not clean_text:
                txt_tok = torch.zeros_like(txt_tok)

            logits = self.fusion(img_tok.to(self._dev), txt_tok.to(self._dev), msk.to(self._dev))
            probs = torch.sigmoid(logits.float()).squeeze(0).tolist()

        pairs = sorted(zip(self.genres, probs), key=lambda x: -x[1])
        return {
            "genres": [{"genre": g, "prob": round(p, 4), "predicted": p >= THRESHOLD} for g, p in pairs],
            "predicted": [g for g, p in pairs if p >= THRESHOLD],
            "threshold": THRESHOLD,
        }


def decode_image(data: bytes) -> Image.Image:
    return Image.open(io.BytesIO(data))
