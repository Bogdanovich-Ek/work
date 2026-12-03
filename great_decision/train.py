import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .config import CFG, DEVICE, SEED, art, free_gpu, seed_everything
from .encoders import pool_opt_emb
from .metrics import batch_to_dev, compute_loss_frozen, dev_metrics, model_qa, weighted_ce
from .models import TwoStreamFusion, warm_start_model


def _vram():
    if not torch.cuda.is_available():
        return "CUDA недоступна"
    return (f"{torch.cuda.memory_allocated() / 2 ** 20:.0f} MiB занято / "
            f"{torch.cuda.memory_reserved() / 2 ** 20:.0f} MiB зарезервировано")


def run_stage1(enc, tasks, films, seed=SEED):
    ckpt_path = art("stage1.pt")
    seed_everything(seed)
    model, missing, unexpected = warm_start_model(films.n_genres)
    print(f"warm-start: загружено {len(model.state_dict()) - len(missing)}/{len(model.state_dict())} тензоров")
    print("новые модули (инициализированы с нуля):", missing)
    print("из старого чекпоинта пропущены:", unexpected)
    model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG.E1_LR, weight_decay=CFG.WEIGHT_DECAY)
    best, wait, hist = -1.0, 0, []
    for ep in range(1, CFG.E1_EPOCHS + 1):
        model.train()
        t0 = time.time()
        losses = []
        stat = {k: [0, 0.0] for k in ("genres", "mmdec", tasks.T3)}
        for step, (batch, task) in enumerate(tasks.train_batches(), 1):
            loss = compute_loss_frozen(enc, model, batch, task, films.pos_weight)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
            stat[task][0] += 1
            stat[task][1] += loss.item()
            if step % 50 == 0:
                print(f"  эп{ep:02d} шаг {step:3d} | loss(50) {np.mean(losses[-50:]):.4f} | "
                      + " | ".join(f"{k} {v[0]} б. (loss {v[1] / max(v[0], 1):.4f})" for k, v in stat.items()))
        dm = dev_metrics(enc, model, tasks, films)
        hist.append(dict(seed=seed, epoch=ep, train_loss=float(np.mean(losses)), dev_avg=dm["avg"],
                         films_macro=dm["films"]["macro"], mmdec_macro=dm["mmdec"]["macro"],
                         third_macro=dm[tasks.T3]["macro"]))
        print(f"STAGE1 s{seed} | эпоха {ep:02d}/{CFG.E1_EPOCHS} | loss {hist[-1]['train_loss']:.4f} "
              f"| dev avg {dm['avg']:.4f} | films {dm['films']['macro']:.4f} | mmdec {dm['mmdec']['macro']:.4f} "
              f"| {tasks.T3} {dm[tasks.T3]['macro']:.4f} | {time.time() - t0:.0f}s")
        if dm["avg"] > best:
            best, wait = dm["avg"], 0
            torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                        "seed": seed, "dev_avg": best, "genres": films.genres}, ckpt_path)
            print(f"    -> чекпоинт сохранён (dev avg {best:.4f})")
        else:
            wait += 1
            if wait >= CFG.E1_PATIENCE:
                print(f"    ранняя остановка (терпение {CFG.E1_PATIENCE}); лучший dev avg {best:.4f}")
                break
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu")["state_dict"])
    free_gpu()
    return model, best, hist


def run_stage2(enc, tasks, films, model, seed=SEED):
    ckpt_path = art("e2e.pt")
    torch.manual_seed(seed)
    print("VRAM до чистки:", _vram())
    model.cpu()
    enc.to("cpu")
    free_gpu()
    print("VRAM после чистки:", _vram())
    model.to(DEVICE)
    enc.to(DEVICE)

    enc.img_enc.requires_grad_(True)
    enc.txt_enc.requires_grad_(True)
    enc.img_enc.train()
    enc.txt_enc.train()
    clip_frozen = False
    bce = nn.BCEWithLogitsLoss(pos_weight=films.pos_weight.to(DEVICE))
    opt = torch.optim.AdamW([
        {"params": model.parameters(), "lr": CFG.LR_FUSION},
        {"params": enc.txt_enc.parameters(), "lr": CFG.LR_BACKBONE},
        {"params": enc.img_enc.parameters(), "lr": CFG.LR_BACKBONE},
    ], weight_decay=CFG.WEIGHT_DECAY)

    def e2e_loss(batch, task):
        b = dict(zip(("px", "ids", "msk", "ys"), batch)) if task == "genres" else batch
        b = batch_to_dev(b, DEVICE)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            img = enc.img_enc(pixel_values=b["px"], interpolate_pos_encoding=True).last_hidden_state[:, 1:, :]
            txt = enc.txt_enc(input_ids=b["ids"], attention_mask=b["msk"]).last_hidden_state
            if task == "genres":
                logits = model(img, txt, b["msk"], task="genres")
                return bce(logits.float(), b["ys"].float())
            opt_emb = pool_opt_emb(
                enc.txt_enc(input_ids=b["opt_ids"], attention_mask=b["opt_msk"]).last_hidden_state, b["opt_msk"])
            q_emb = pool_opt_emb(
                enc.txt_enc(input_ids=b["q_ids"], attention_mask=b["q_msk"]).last_hidden_state, b["q_msk"])
            logits = model_qa(model, b, img, txt, task, opt_emb, q_emb)
            return weighted_ce(logits, b["gold"], b.get("qw"))

    def clip_params():
        params = list(model.parameters()) + list(enc.txt_enc.parameters())
        if not clip_frozen:
            params += list(enc.img_enc.parameters())
        return params

    bs = CFG.E2_BATCH_START
    best, wait, hist = -1.0, 0, []
    for ep in range(1, CFG.E2_EPOCHS + 1):
        model.train()
        if not clip_frozen:
            enc.img_enc.train()
        enc.txt_enc.train()
        t0 = time.time()
        losses = []
        stat = {k: [0, 0.0] for k in ("genres", "mmdec", tasks.T3)}
        restarted = 0
        while True:
            try:
                for step, (batch, task) in enumerate(tasks.train_batches(bs), 1):
                    loss = e2e_loss(batch, task)
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(clip_params(), 1.0)
                    opt.step()
                    losses.append(loss.item())
                    stat[task][0] += 1
                    stat[task][1] += loss.item()
                    if step % 100 == 0:
                        print(f"  эп{ep:02d} шаг {step:4d} | loss(100) {np.mean(losses[-100:]):.4f} | "
                              + " | ".join(f"{k} {v[0]} б." for k, v in stat.items())
                              + f" | VRAM {torch.cuda.memory_allocated() / 2 ** 20:.0f} MiB")
                break
            except torch.cuda.OutOfMemoryError:
                opt.zero_grad(set_to_none=True)
                losses = []
                free_gpu()
                if bs > 16:
                    bs = 24 if bs >= 32 else 16
                    print(f"    OOM -> batch {bs}, эпоха перезапускается")
                    restarted += 1
                elif not clip_frozen:
                    clip_frozen = True
                    enc.img_enc.requires_grad_(False)
                    enc.img_enc.eval()
                    print("    OOM @16 -> замораживаю CLIP, эпоха перезапускается")
                    restarted += 1
                else:
                    raise
                if restarted > 4:
                    raise RuntimeError("OOM не уходит — проверьте память")
        dm = dev_metrics(enc, model, tasks, films)
        hist.append(dict(seed=seed, epoch=ep, train_loss=float(np.mean(losses)), dev_avg=dm["avg"],
                         films_macro=dm["films"]["macro"], mmdec_macro=dm["mmdec"]["macro"],
                         third_macro=dm[tasks.T3]["macro"], batch=bs, clip_frozen=clip_frozen))
        print(f"STAGE2 s{seed} | эпоха {ep:02d}/{CFG.E2_EPOCHS} | loss {hist[-1]['train_loss']:.4f} "
              f"| dev avg {dm['avg']:.4f} | films {dm['films']['macro']:.4f} | mmdec {dm['mmdec']['macro']:.4f} "
              f"| {tasks.T3} {dm[tasks.T3]['macro']:.4f} | VRAM {torch.cuda.memory_allocated() / 2 ** 20:.0f} MiB "
              f"| batch {bs}{' | CLIP frozen' if clip_frozen else ''} | {time.time() - t0:.0f}s")
        if dm["avg"] > best:
            best, wait = dm["avg"], 0
            torch.save({"fusion": {k: v.cpu() for k, v in model.state_dict().items()},
                        "img_enc": {k: v.cpu() for k, v in enc.img_enc.state_dict().items()},
                        "txt_enc": {k: v.cpu() for k, v in enc.txt_enc.state_dict().items()},
                        "seed": seed, "dev_avg": best}, ckpt_path)
            print(f"    -> чекпоинт сохранён (dev avg {best:.4f})")
        else:
            wait += 1
            if wait >= CFG.E2_PATIENCE:
                print(f"    ранняя остановка (терпение {CFG.E2_PATIENCE}); лучший dev avg {best:.4f}")
                break
    ck = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ck["fusion"])
    enc.img_enc.load_state_dict(ck["img_enc"])
    enc.txt_enc.load_state_dict(ck["txt_enc"])
    model.eval()
    enc.eval()
    return model, best, hist


def load_stage1(films, ckpt_path=None):
    ckpt_path = Path(ckpt_path or art("stage1.pt"))
    if not ckpt_path.exists():
        raise FileNotFoundError(f"нет чекпоинта этапа 1: {ckpt_path}. Запустите этап stage1.")
    model = TwoStreamFusion(n_out=films.n_genres)
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu")["state_dict"])
    print(f"модель этапа 1 загружена из {ckpt_path}")
    return model.to(DEVICE).eval()


def load_e2e(enc, films, ckpt_path=None):
    ckpt_path = Path(ckpt_path or art("e2e.pt"))
    if not ckpt_path.exists():
        raise FileNotFoundError(f"нет чекпоинта этапа 2: {ckpt_path}. Запустите этапы stage1 и stage2.")
    ck = torch.load(ckpt_path, map_location="cpu")
    model = TwoStreamFusion(n_out=films.n_genres)
    model.load_state_dict(ck["fusion"])
    enc.img_enc.load_state_dict(ck["img_enc"])
    enc.txt_enc.load_state_dict(ck["txt_enc"])
    enc.to(DEVICE)
    enc.eval()
    print(f"модель этапа 2 загружена из {ckpt_path} (dev avg {ck.get('dev_avg')})")
    return model.to(DEVICE).eval()
