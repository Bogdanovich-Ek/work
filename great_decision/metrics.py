import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

from .config import CFG, DEVICE


def batch_to_dev(batch, dev):
    return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in batch.items()}


def weighted_ce(logits, gold, w):
    if w is None:
        return F.cross_entropy(logits.float(), gold)
    losses = F.cross_entropy(logits.float(), gold, reduction="none")
    return (losses * w).sum() / w.sum().clamp_min(1.0)


def model_qa(model, b, img, txt, task, opt_emb, q_emb):
    return model(img, txt, b["msk"], task, q_emb=q_emb, q_kind=b["q_kind"], opt_emb=opt_emb,
                 q_opt_counts=b["q_opt_counts"], row_q_counts=b["row_q_counts"],
                 coords=b.get("coords"), has_region=b.get("has_region"))


def compute_loss_frozen(enc, model, batch, task, pos_weight):
    if task == "genres":
        px, ids, msk, ys = batch
        img, txt = enc.encode_batch(px.to(DEVICE), ids.to(DEVICE), msk.to(DEVICE))
        logits = model(img.to(DEVICE), txt.to(DEVICE), msk.to(DEVICE), task="genres")
        return F.binary_cross_entropy_with_logits(logits, ys.to(DEVICE), pos_weight=pos_weight.to(DEVICE))
    b = batch_to_dev(batch, DEVICE)
    img, txt = enc.encode_batch(b["px"], b["ids"], b["msk"])
    opt_emb, q_emb = enc.qa_parts(b)
    logits = model_qa(model, b, img.to(DEVICE), txt.to(DEVICE), task, opt_emb.to(DEVICE), q_emb.to(DEVICE))
    return weighted_ce(logits, b["gold"], b.get("qw"))


@torch.no_grad()
def forward_frozen(enc, model, batch, task, dev=DEVICE):
    b = batch_to_dev(batch, dev)
    img, txt = enc.encode_batch(b["px"], b["ids"], b["msk"])
    img, txt = img.to(dev), txt.to(dev)
    if task == "genres":
        return model(img, txt, b["msk"], task="genres")
    opt_emb, q_emb = enc.qa_parts(b)
    return model_qa(model, b, img, txt, task, opt_emb.to(dev), q_emb.to(dev))


@torch.no_grad()
def eval_genres(enc, model, loader, dev=DEVICE):
    model.eval()
    logits, ys = [], []
    for px, ids, msk, y in loader:
        logits.append(forward_frozen(enc, model, {"px": px, "ids": ids, "msk": msk}, "genres", dev).float().cpu())
        ys.append(y)
    L, Y = torch.cat(logits).numpy(), torch.cat(ys).numpy()
    pred = L >= 0.0
    return dict(macro=f1_score(Y, pred, average="macro", zero_division=0),
                micro=f1_score(Y, pred, average="micro", zero_division=0),
                acc=float((pred == Y).mean()), logits=torch.from_numpy(L), Y=torch.from_numpy(Y))


@torch.no_grad()
def eval_choice(enc, model, loader, task, dev=DEVICE):
    model.eval()
    logits, golds, types, rows, poss = [], [], [], [], []
    for batch in loader:
        logits.append(forward_frozen(enc, model, batch, task, dev).float().cpu())
        golds.append(batch["gold"])
        types += batch["types"]
        for k, c in enumerate(batch["row_q_counts"].tolist()):
            rows += [int(batch["row_idx"][k])] * c
            poss += list(range(c))
    width = max(m.shape[1] for m in logits)
    L = torch.cat([torch.cat([m, m.new_full((m.shape[0], width - m.shape[1]), -1e4)], dim=1)
                   if m.shape[1] < width else m for m in logits])
    return dict(logits=L, gold=torch.cat(golds), types=types, rows=rows, poss=poss)


def finish_choice(sem, pred=None):
    gold, types = sem["gold"].numpy(), np.array(sem["types"])
    if pred is None:
        pred = sem["logits"].argmax(1).numpy()
    per = {}
    for t in sorted(set(types)):
        m = types == t
        per[t] = dict(n=int(m.sum()), acc=float((pred[m] == gold[m]).mean()),
                      f1=f1_score(gold[m], pred[m], average="macro", zero_division=0))
    out = dict(sem)
    out.update(acc=float((pred == gold).mean()), macro=float(np.mean([v["f1"] for v in per.values()])),
               per_type=per, pred=pred)
    return out


@torch.no_grad()
def dev_metrics(enc, model, tasks, films):
    g = eval_genres(enc, model, films.loaders["dev"])
    mm = finish_choice(eval_choice(enc, model, tasks.make_loader("mmdec", "dev"), "mmdec"))
    eu = finish_choice(eval_choice(enc, model, tasks.make_loader(tasks.T3, "dev"), tasks.T3))
    avg = (g["macro"] + mm["macro"] + eu["macro"]) / 3
    return dict(avg=avg, films=g, mmdec=mm, **{tasks.T3: eu})


def ece_score(conf, correct, n_bins=15):
    conf, correct = np.asarray(conf, dtype=np.float64), np.asarray(correct)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.sum() == 0:
            continue
        ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def fit_temperature(loss_fn, steps=300, lr=0.05):
    logT = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([logT], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        loss = loss_fn(logT.exp())
        loss.backward()
        opt.step()
    return float(logT.exp().detach())


def films_conf_correct(logits, y):
    p = 1.0 / (1.0 + np.exp(-logits))
    return np.maximum(p, 1 - p), (p >= 0.5) == y


def choice_conf_correct(logits, gold):
    z = logits - logits.max(axis=1, keepdims=True)
    pr = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
    return pr.max(1), pr.argmax(1) == gold
