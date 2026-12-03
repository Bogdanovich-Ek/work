import json
import re
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

from .config import CFG, DEVICE, SEED, art, free_gpu
from .encoders import load_bert
from .models import RouterTagger

TAGS = ["O", "B-OBJ", "I-OBJ", "B-REF", "I-REF"]


def type_names(mm_recs):
    return sorted({q[3] for sp in ("train", "dev") for r in mm_recs[sp] for q in r["qs"]})


def cache_sig(mm_recs):
    return f"{CFG.FAST_DEV}|{len(mm_recs['dev'])}|{len(mm_recs['test'])}|{len(type_names(mm_recs))}|{CFG.ROUTER_EPOCHS}"


def _forms(name):
    n = str(name).strip().lower()
    if n.endswith("y"):
        return [n, n[:-1] + "ies"]
    return [n, n + "es"] if n.endswith(("s", "x", "z", "ch", "sh")) else [n, n + "s"]


def find_span(text, name):
    tl = text.lower()
    for f in sorted(_forms(name), key=len, reverse=True):
        i = tl.find(f)
        while i != -1:
            if (i == 0 or not tl[i - 1].isalnum()) and (i + len(f) == len(tl) or not tl[i + len(f)].isalnum()):
                return (i, i + len(f))
            i = tl.find(f, i + 1)
    return None


def slot_spans(instr, params):
    cands = [params[k] for k in ("class_", "target") if isinstance(params.get(k), str)]
    cands += [c for c in (params.get("classes") or []) if isinstance(c, str)]
    return sorted({sp for sp in (find_span(instr, c) for c in cands) if sp})


def router_examples(tasks, split, type_to_id):
    ex = []
    for r, sl in zip(tasks.mm_recs[split], tasks.mm_slots[split]):
        for q, p in zip(r["qs"], sl):
            if q[0].strip() and q[3] in type_to_id:
                ex.append((q[0], type_to_id[q[3]], slot_spans(q[0], p or {})))
    return ex


def encode_examples(tok, ex):
    enc = tok([e[0] for e in ex], truncation=True, max_length=CFG.Q_MAX_TOKENS, padding="max_length",
              return_offsets_mapping=True, return_tensors="pt")
    ids, msk, offs = enc["input_ids"], enc["attention_mask"].bool(), enc["offset_mapping"]
    lab = torch.full(ids.shape, -100, dtype=torch.long)
    lab[msk] = 0
    for k, (_, _, spans) in enumerate(ex):
        for ti in range(int(msk[k].sum())):
            a, b = offs[k, ti].tolist()
            if b <= a:
                continue
            for si, (s, e) in enumerate(spans[:2]):
                if a >= s and b <= e:
                    lab[k, ti] = (3 if si == 1 else 1) + int(a > s)
    return ids, msk, lab


def bert_features(bert, ids, msk):
    with torch.set_grad_enabled(CFG.ROUTER_UNFREEZE > 0):
        return bert(input_ids=ids, attention_mask=msk).last_hidden_state


@torch.no_grad()
def tag_questions(tok, bert, rt, names, texts, bs=256):
    out = []
    for i in range(0, len(texts), bs):
        chunk = texts[i:i + bs]
        enc = tok(chunk, truncation=True, max_length=CFG.Q_MAX_TOKENS, padding=True,
                  return_offsets_mapping=True, return_tensors="pt")
        lt, lg = rt(bert_features(bert, enc["input_ids"].to(DEVICE), enc["attention_mask"].bool().to(DEVICE)).float())
        types, tags, offs = lt.argmax(-1).tolist(), lg.argmax(-1).cpu().tolist(), enc["offset_mapping"].tolist()
        for k, txt in enumerate(chunk):
            spans = {}
            for role, codes in (("obj", (1, 2)), ("ref", (3, 4))):
                toks = [t for t in range(len(tags[k])) if tags[k][t] in codes and offs[k][t][1] > offs[k][t][0]]
                if toks:
                    a, b = offs[k][toks[0]][0], max(offs[k][t][1] for t in toks)
                    spans[role] = txt[a:b].strip()
            out.append({"t": names[types[k]], **spans})
    return out


def train_router(tok, bert, tasks, names):
    type_to_id = {t: i for i, t in enumerate(names)}
    ex_tr = router_examples(tasks, "train", type_to_id)
    ex_dv = router_examples(tasks, "dev", type_to_id)
    ids_tr, msk_tr, lab_tr = encode_examples(tok, ex_tr)
    y_tr = torch.tensor([e[1] for e in ex_tr])
    ids_dv, msk_dv, _ = encode_examples(tok, ex_dv)
    y_dv = torch.tensor([e[1] for e in ex_dv])
    if CFG.ROUTER_UNFREEZE > 0:
        layers = [m for m in bert.modules() if type(m).__name__ == "BertLayer"]
        for p in bert.parameters():
            p.requires_grad_(False)
        for m in layers[-CFG.ROUTER_UNFREEZE:]:
            for p in m.parameters():
                p.requires_grad_(True)
    torch.manual_seed(SEED)
    rt = RouterTagger(len(names)).to(DEVICE)
    opt = torch.optim.AdamW(list(rt.parameters()) + [p for p in bert.parameters() if p.requires_grad],
                            lr=CFG.ROUTER_LR, weight_decay=1e-4)
    n = len(ex_tr)
    for ep in range(1, CFG.ROUTER_EPOCHS + 1):
        rt.train()
        perm, total = torch.randperm(n), 0.0
        for i in range(0, n, CFG.ROUTER_BS):
            j = perm[i:i + CFG.ROUTER_BS]
            lt, lg = rt(bert_features(bert, ids_tr[j].to(DEVICE), msk_tr[j].to(DEVICE)).float())
            loss = F.cross_entropy(lt, y_tr[j].to(DEVICE)) + F.cross_entropy(
                lg.reshape(-1, len(TAGS)), lab_tr[j].to(DEVICE).reshape(-1), ignore_index=-100)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(rt.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(j)
        rt.eval()
        correct = 0
        with torch.no_grad():
            for i in range(0, len(ex_dv), 256):
                lt, _ = rt(bert_features(bert, ids_dv[i:i + 256].to(DEVICE), msk_dv[i:i + 256].to(DEVICE)).float())
                correct += int((lt.argmax(-1).cpu() == y_dv[i:i + 256]).sum())
        print(f"ROUTER | эпоха {ep}/{CFG.ROUTER_EPOCHS} | loss {total / n:.4f} | "
              f"точность типа на dev {correct / len(ex_dv):.4f}")
    torch.save({"state_dict": {k: v.cpu() for k, v in rt.state_dict().items()}, "types": names}, art("router.pt"))
    return rt, ex_dv


def build_cache(tok, bert, rt, names, mm_recs, split):
    texts, counts = [], []
    for r in mm_recs[split]:
        texts += [q[0] for q in r["qs"]]
        counts.append(len(r["qs"]))
    preds = tag_questions(tok, bert, rt, names, texts)
    rows, k = [], 0
    for c in counts:
        rows.append(preds[k:k + c])
        k += c
    return rows


def ensure_router_cache(tasks):
    sig = cache_sig(tasks.mm_recs)
    path = Path(art("router_cache.json"))
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["sig"] == sig:
            print("роутер: найден кэш предсказаний, обучение пропущено")
            return saved["cache"]
    tok, bert = load_bert()
    names = type_names(tasks.mm_recs)
    rt, ex_dv = train_router(tok, bert, tasks, names)
    pr = tag_questions(tok, bert, rt, names, [e[0] for e in ex_dv])
    n_o = ok_o = n_r = ok_r = 0
    for p, (txt, _, spans) in zip(pr, ex_dv):
        g = [txt[s:e].strip().lower() for s, e in spans[:2]]
        if g:
            n_o += 1
            ok_o += int(str(p.get("obj", "")).strip().lower() == g[0])
        if len(g) > 1:
            n_r += 1
            ok_r += int(str(p.get("ref", "")).strip().lower() == g[1])
    print(f"слоты на dev: объект {ok_o / max(n_o, 1):.4f} (n={n_o}) | "
          f"второй объект {ok_r / max(n_r, 1):.4f} (n={n_r})")
    cache = {sp: build_cache(tok, bert, rt, names, tasks.mm_recs, sp) for sp in ("dev", "test")}
    path.write_text(json.dumps({"sig": sig, "cache": cache}))
    print("предсказанные типы на dev:", dict(Counter(p["t"] for row in cache["dev"] for p in row)))
    del bert, rt
    free_gpu()
    return cache
