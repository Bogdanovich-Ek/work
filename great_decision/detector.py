import io
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, GroundingDinoForObjectDetection

from .config import CFG, DEVICE, SEED, art, free_gpu, res

OPTION_OBJECT_TYPES = {"anchor_nearest", "largest_object", "smallest_object",
                       "present_object_choice", "absent_object_choice", "region_content"}


def singular(w):
    w = str(w).strip().lower()
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if w.endswith(("shes", "ches", "xes", "zes")):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def norm_name(s):
    return re.sub(r"\s+", " ", str(s).strip().lower())


def cxcywh2xyxy(b):
    return [b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2]


def iou_xyxy(a, b):
    ix, iy = max(0.0, min(a[2], b[2]) - max(a[0], b[0])), max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def detector_prompt(names):
    names = [re.sub(r"[.?]", "", str(n)).strip() for n in dict.fromkeys(names)]
    return " . ".join(n for n in names if n) + "."


def match_name(lab, keys):
    k = norm_name(lab)
    if k in keys:
        return k
    return next((n for n in keys if k and (k in n or n in k)), None)


@torch.no_grad()
def detect_row(proc, det, rec, names):
    img = Image.open(io.BytesIO(rec["image"])).convert("RGB")
    W, H = img.size
    keys = {norm_name(n) for n in names if str(n).strip()}
    enc = proc(images=img, text=detector_prompt(names), return_tensors="pt").to(DEVICE)
    found = proc.post_process_grounded_object_detection(det(**enc), threshold=CFG.GDINO_SCORE, target_sizes=[(H, W)])[0]
    labs = found["labels"]
    labs = labs.tolist() if hasattr(labs, "tolist") else list(labs)
    out = {}
    for s, lab, bx in zip(found["scores"].tolist(), labs, found["boxes"].tolist()):
        k = match_name(lab, keys)
        if k is not None:
            out.setdefault(k, []).append([s, bx[0] / W, bx[1] / H, bx[2] / W, bx[3] / H])
    return {k: sorted(v, key=lambda b: -b[0])[:10] for k, v in out.items()}


def det_rows(mm_recs, split, n=None):
    rows = [(i, r) for i, r in enumerate(mm_recs[split]) if r.get("boxes")]
    return rows[:n] if n else rows


def det_recall(proc, det, mm_recs, split, n=300, thr=0.3):
    hit = tot = 0
    for i, r in det_rows(mm_recs, split, n):
        names = list(dict.fromkeys(b[0] for b in r["boxes"]))
        pred = detect_row(proc, det, r, names)
        for nm in names:
            gt = [cxcywh2xyxy(b[1:]) for b in r["boxes"] if b[0] == nm]
            tot += 1
            if any(max(iou_xyxy(pb[1:], g) for g in gt) >= 0.5 for pb in pred.get(norm_name(nm), []) if pb[0] >= thr):
                hit += 1
    return hit / max(tot, 1)


def finetune_detector(mm_recs):
    proc = AutoProcessor.from_pretrained(CFG.GDINO_ID)
    proc.image_processor.size["shortest_edge"] = CFG.DET_SHORT
    proc.image_processor.size["longest_edge"] = CFG.DET_LONG
    det = GroundingDinoForObjectDetection.from_pretrained(CFG.GDINO_ID).to(DEVICE)
    opt = torch.optim.AdamW([p for p in det.parameters() if p.requires_grad], lr=CFG.DET_LR, weight_decay=1e-4)
    rows = det_rows(mm_recs, "train")
    best, wait, hist = -1.0, 0, []
    for ep in range(1, CFG.DET_EPOCHS + 1):
        order = np.random.RandomState(SEED + ep).permutation(len(rows))
        if CFG.DET_MAX_STEPS:
            order = order[:CFG.DET_MAX_STEPS]
        det.train()
        losses = []
        for k in tqdm(order, desc=f"детектор эп.{ep}", leave=False):
            r = mm_recs["train"][rows[k][0]]
            names = list(dict.fromkeys(b[0] for b in r["boxes"]))
            img = Image.open(io.BytesIO(r["image"])).convert("RGB")
            enc = proc(images=img, text=detector_prompt(names), return_tensors="pt").to(DEVICE)
            labels = [{"class_labels": torch.tensor([names.index(b[0]) for b in r["boxes"]], device=DEVICE),
                       "boxes": torch.tensor([b[1:] for b in r["boxes"]], dtype=torch.float32, device=DEVICE)}]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = det(**enc, labels=labels)
            d = out.loss_dict
            loss = d["loss_ce"] + 5 * d["loss_bbox"] + 2 * d["loss_giou"]
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(det.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        det.eval()
        recall = det_recall(proc, det, mm_recs, "dev")
        hist.append(dict(epoch=ep, train_loss=float(np.mean(losses)), dev_recall=recall,
                         vram_mib=torch.cuda.memory_allocated() / 2 ** 20))
        print(f"DETECTOR | эпоха {ep}/{CFG.DET_EPOCHS} | loss {hist[-1]['train_loss']:.4f} | "
              f"доля найденных на dev (IoU>=0.5) {recall:.4f} | VRAM {hist[-1]['vram_mib']:.0f} MiB")
        if recall > best:
            best, wait = recall, 0
            torch.save({k: v.cpu() for k, v in det.state_dict().items()}, art("detector.pt"))
            print("    -> чекпоинт детектора сохранён")
        else:
            wait += 1
            if wait >= 1:
                break
    pd.DataFrame(hist).to_csv(res("detector_history.csv"), index=False)
    del det
    free_gpu()


def load_detector():
    proc = AutoProcessor.from_pretrained(CFG.GDINO_ID)
    det = GroundingDinoForObjectDetection.from_pretrained(CFG.GDINO_ID).eval().to(DEVICE)
    if CFG.FINETUNE_DETECTOR and Path(art("detector.pt")).exists():
        det.load_state_dict(torch.load(art("detector.pt"), map_location=DEVICE))
        print("детектор: загружены дообученные веса", art("detector.pt"))
    else:
        print("детектор: готовый GroundingDINO без дообучения")
    return proc, det


def detector_names(rec, preds):
    names = []
    for q, p in zip(rec["qs"], preds):
        for s in (p.get("obj"), p.get("ref")):
            if s:
                names += [s, singular(s)]
        if p["t"] in OPTION_OBJECT_TYPES:
            names += [o for o in q[1]]
    return list(dict.fromkeys(n.strip() for n in names if n.strip()))[:14]


def cache_boxes(split, mm_recs, router_cache):
    path = Path(art(f"boxes_{split}.pt"))
    if path.exists():
        return torch.load(path, map_location="cpu")
    recs = mm_recs[split]
    names = [detector_names(r, p) for r, p in zip(recs, router_cache[split])]
    need = [i for i, n in enumerate(names) if n]
    proc, det = load_detector()
    out = {}
    for i in tqdm(need, desc=f"детектор: {split}"):
        out[i] = detect_row(proc, det, recs[i], names[i])
    torch.save(out, path)
    del det
    free_gpu()
    return out


def run_detector(tasks, router_cache):
    if CFG.FINETUNE_DETECTOR:
        finetune_detector(tasks.mm_recs)
    else:
        print("дообучение детектора выключено (CFG.FINETUNE_DETECTOR = False)")
    proc, det = load_detector()
    recall = det_recall(proc, det, tasks.mm_recs, "dev")
    print(f"доля найденных объектов на dev (IoU>=0.5, порог 0.3): {recall:.4f}")
    del proc, det
    free_gpu()
    boxes = {sp: cache_boxes(sp, tasks.mm_recs, router_cache) for sp in ("dev", "test")}
    n_bx = sum(len(v) for r in boxes["dev"].values() for v in r.values())
    print(f"кэш боксов: dev {len(boxes['dev'])} картинок, test {len(boxes['test'])} картинок; "
          f"боксов на dev {n_bx} (порог {CFG.GDINO_SCORE})")
    return boxes
