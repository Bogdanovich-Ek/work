import math
import re
from collections import Counter

import numpy as np
import torch
from sklearn.metrics import f1_score

from .config import CFG
from .detector import norm_name, singular, iou_xyxy

NUMW = {"no": 0, "none": 0, "zero": 0, "single": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
        "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
HALF_RE = re.compile(r"\b(upper|lower|left|right)\s+half\b")
DIR_RE = re.compile(r"\b(above|below|left|right)\b")
OPP = {"left": "right", "right": "left", "above": "below", "below": "above"}
LOWER_WORDS = ("under", "below", "less than", "up to", "fewer than")


def _c(b):
    return ((b[1] + b[3]) / 2.0, (b[2] + b[4]) / 2.0)


def _a(b):
    return max(0.0, b[3] - b[1]) * max(0.0, b[4] - b[2])


class QCtx:
    def __init__(self, rec, q, pred, boxes, tau):
        self.instr = q[0].lower()
        self.options = [str(o).lower() for o in q[1]]
        self.pred, self.boxes, self.tau, self.region = pred, boxes or {}, tau, rec.get("region")
        self.conf = 0.0

    def get(self, name):
        if not name:
            return []
        bs = self.boxes.get(norm_name(name)) or self.boxes.get(norm_name(singular(name))) or []
        bs = [b for b in bs if b[0] >= self.tau]
        if bs:
            self.conf = max(self.conf, max(b[0] for b in bs))
        return bs

    @property
    def obj(self):
        return self.get(self.pred.get("obj"))

    @property
    def ref(self):
        return self.get(self.pred.get("ref"))


def opt_with(ctx, words):
    for i, o in enumerate(ctx.options):
        if any(w in o for w in words):
            return i
    return None


def lower_bounds(options, pct):
    lbs = []
    for o in options:
        m = re.search(r"\d+(?:[.,]\d+)?", o)
        if m:
            lb = float(m.group(0).replace(",", ".")) / (100.0 if pct and "%" in o else 1.0)
        else:
            w = re.findall(r"[a-z]+", o)
            lb = NUMW.get(w[0]) if w else None
        if lb is not None and any(k in o for k in LOWER_WORDS):
            lb = 0.0
        lbs.append(lb)
    return lbs if all(lb is not None for lb in lbs) and lbs == sorted(lbs) else None


def level_of(v, lbs):
    return max(i for i, lb in enumerate(lbs) if lb <= v + 1e-9)


def r_half(c):
    m = HALF_RE.search(c.instr)
    bs = c.obj
    if not m or not bs:
        return None
    axis = 1 if m.group(1) in ("upper", "lower") else 0
    side = {_c(b)[axis] < 0.5 for b in bs}
    if len(side) != 1:
        return None
    return (0 if side.pop() == (m.group(1) in ("upper", "left")) else 1, c.conf)


def r_grid(c):
    bs = c.obj
    if not bs:
        return None
    t = " ".join(c.options)
    nr, nc = (2, 2) if ("quarter" in t or "fourth" in t) else (3, 1) if "band" in t \
        else (1, 3) if ("strip" in t or "column" in t) else (3, 3)
    cells = Counter((min(int(_c(b)[1] * nr), nr - 1), min(int(_c(b)[0] * nc), nc - 1)) for b in bs)
    (r0, c0), n0 = cells.most_common(1)[0]
    if n0 < len(bs):
        return None
    for i, o in enumerate(c.options):
        row = 0 if nr == 1 else 0 if ("top" in o or "upper" in o) else nr - 1 if ("bottom" in o or "lower" in o) else 1
        col = 0 if nc == 1 else 0 if "left" in o else nc - 1 if "right" in o else 1
        if (row, col) == (r0, c0):
            return (i, c.conf)
    return None


def _relation(c):
    A, B = c.obj, c.ref
    if not A or not B:
        return None
    ma = [sum(x) / len(x) for x in zip(*[_c(b) for b in A])]
    mb = [sum(x) / len(x) for x in zip(*[_c(b) for b in B])]
    dx, dy = ma[0] - mb[0], ma[1] - mb[1]
    if abs(dx) > 1.5 * abs(dy):
        return "right" if dx > 0 else "left"
    if abs(dy) > 1.5 * abs(dx):
        return "below" if dy > 0 else "above"
    return None


def r_relative(c):
    rel = _relation(c)
    i = opt_with(c, (rel,)) if rel else None
    return (i, c.conf) if i is not None else None


def r_relative_noul(c):
    m = DIR_RE.search(c.instr)
    rel = _relation(c) if m else None
    if rel is None:
        return None
    if m.group(1) == rel:
        return (0, c.conf)
    return (1, c.conf) if OPP[m.group(1)] == rel else None


def r_size(c):
    bs, lbs = c.obj, lower_bounds(c.options, pct=True)
    if not bs or lbs is None:
        return None
    return (level_of(max(_a(b) for b in bs), lbs), c.conf)


def r_count(c):
    lbs = lower_bounds(c.options, pct=False)
    if lbs is None:
        return None
    return (level_of(len(c.obj), lbs), max(c.conf, 0.3))


def parse_anchor(t):
    if "corner" in t:
        y = 0.0 if ("top" in t or "upper" in t) else 1.0 if ("bottom" in t or "lower" in t) else 0.5
        x = 0.0 if "left" in t else 1.0 if "right" in t else 0.5
    elif "center" in t or "middle" in t:
        x = y = 0.5
    else:
        return None
    return (x, y)


def r_anchor(c):
    pt = parse_anchor(c.instr)
    if pt is None:
        return None
    ds = []
    for i, o in enumerate(c.options):
        bs = c.get(o)
        if bs:
            ds.append((min(math.dist(_c(b), pt) for b in bs), i))
    if not ds:
        return None
    ds.sort()
    if len(ds) > 1 and ds[0][0] > 0.8 * ds[1][0]:
        return None
    return (ds[0][1], c.conf)


def r_extreme(c, largest):
    ar = []
    for i, o in enumerate(c.options):
        bs = c.get(o)
        if bs:
            ar.append(((max if largest else min)(_a(b) for b in bs), i))
    if not ar:
        return None
    ar.sort(key=lambda x: x[0], reverse=largest)
    if len(ar) > 1 and ar[0][0] < 1.3 * ar[1][0]:
        return None
    return (ar[0][1], c.conf)


def r_edge(c):
    bs = c.obj
    if not bs:
        return None
    touch = any(b[1] <= 0.01 or b[2] <= 0.01 or b[3] >= 0.99 or b[4] >= 0.99 for b in bs)
    return (0 if touch else 1, c.conf)


def parse_threshold(t):
    for pat, add in ((r"(?:at least|no fewer than)\s+(?:an?\s+)?([a-z]+|\d+)", 0),
                     (r"([a-z]+|\d+)\s+or more", 0), (r"more than\s+([a-z]+|\d+)", 1)):
        m = re.search(pat, t)
        if m:
            w = m.group(1)
            return (int(w) if w.isdigit() else NUMW.get(w)) + add if (w.isdigit() or w in NUMW) else None
    return None


def r_count_threshold(c):
    thr = parse_threshold(c.instr)
    if thr is None:
        return None
    return (0 if len(c.obj) >= thr else 1, max(c.conf, 0.3))


def r_count_comparison(c):
    A, B = c.obj, c.ref
    if not A or not B:
        return None
    return (0 if len(A) > len(B) else 1, c.conf)


def r_presence(c):
    return (0 if c.obj else 1, max(c.conf, 0.3))


def r_cooccurrence(c):
    A, B = c.obj, c.ref
    if not A and not B:
        return (1, 0.3)
    return (0 if (A and B) else 1, c.conf)


def r_present_choice(c):
    sc = [(max(b[0] for b in c.get(o)) if c.get(o) else 0.0, i) for i, o in enumerate(c.options)]
    s, i = max(sc)
    return (i, s) if s >= c.tau else None


def r_absent_choice(c):
    sc = [(max(b[0] for b in c.get(o)) if c.get(o) else 0.0, i) for i, o in enumerate(c.options)]
    missing = [i for s, i in sc if s < c.tau]
    found = [s for s, _ in sc if s >= c.tau]
    if len(missing) != 1 or not found:
        return None
    return (missing[0], min(found))


def _inside(b, rect):
    p = _c(b)
    return rect[0] <= p[0] <= rect[2] and rect[1] <= p[1] <= rect[3]


def r_region_contains(c):
    if not c.region:
        return None
    bs = c.obj
    if not bs:
        return (1, 0.3)
    return (0 if any(_inside(b, c.region) for b in bs) else 1, c.conf)


def r_region_content(c):
    if not c.region:
        return None
    inside = []
    for i, o in enumerate(c.options):
        bs = c.get(o)
        if bs and any(_inside(b, c.region) for b in bs):
            inside.append((max(b[0] for b in bs), i))
    if not inside:
        return None
    inside.sort(reverse=True)
    if len(inside) > 1 and inside[0][0] < 1.15 * inside[1][0]:
        return None
    return (inside[0][1], c.conf)


def r_box_fit(c):
    if not c.region:
        return None
    bs, lbs = c.obj, lower_bounds(c.options, pct=False)
    if not bs or lbs is None:
        return None
    v = max(iou_xyxy((b[1], b[2], b[3], b[4]), tuple(c.region)) for b in bs)
    return (level_of(v, lbs), c.conf)


def r_box_shift(c):
    if not c.region:
        return None
    bs = c.obj
    if not bs:
        return None
    b = max(bs, key=lambda x: iou_xyxy((x[1], x[2], x[3], x[4]), tuple(c.region)))
    p = _c(b)
    rc = ((c.region[0] + c.region[2]) / 2, (c.region[1] + c.region[3]) / 2)
    dx, dy = p[0] - rc[0], p[1] - rc[1]
    if abs(dx) < 0.02 and abs(dy) < 0.02:
        words = ("none", "not at all", "no move", "stay")
    elif abs(dx) >= abs(dy):
        words = ("right",) if dx > 0 else ("left",)
    else:
        words = ("down",) if dy > 0 else ("up",)
    i = opt_with(c, words)
    return (i, c.conf) if i is not None else None


RULES = {
    "half_position": r_half, "region_grid": r_grid, "relative_position": r_relative,
    "relative_position_noul": r_relative_noul, "size_level": r_size, "count_level": r_count,
    "anchor_nearest": r_anchor, "largest_object": lambda c: r_extreme(c, True),
    "smallest_object": lambda c: r_extreme(c, False), "edge_truncation": r_edge,
    "count_threshold": r_count_threshold, "count_comparison": r_count_comparison,
    "object_presence": r_presence, "cooccurrence_pair": r_cooccurrence,
    "present_object_choice": r_present_choice, "absent_object_choice": r_absent_choice,
    "region_contains": r_region_contains, "region_content": r_region_content,
    "box_label_check": r_region_contains, "box_fit_level": r_box_fit, "box_shift": r_box_shift,
}


def geometry_preds(split, tau, mm_recs, router_cache, boxes):
    split_boxes = boxes.get(split) or {}
    out = []
    for ri, (rec, pr) in enumerate(zip(mm_recs[split], router_cache[split])):
        bx = split_boxes.get(ri, {})
        for qi, q in enumerate(rec["qs"]):
            fn = RULES.get(pr[qi]["t"])
            r = fn(QCtx(rec, q, pr[qi], bx, tau)) if fn else None
            out.append((int(r[0]), float(r[1])) if r else (None, 0.0))
    return out


def build_geom(splits, mm_recs, router_cache, boxes):
    return {sp: {tau: geometry_preds(sp, tau, mm_recs, router_cache, boxes) for tau in CFG.GATE_TAUS}
            for sp in splits}


def tune_gates(sem, geom):
    P = torch.softmax(sem["logits"].float(), dim=1).numpy().astype(np.float64)
    gold, types = sem["gold"].numpy(), np.array(sem["types"])
    gates, rows = {}, []
    for t in sorted(set(types)):
        m = types == t
        Pt, gt = P[m], gold[m]
        acc_sem = float((Pt.argmax(1) == gt).mean())
        best = (acc_sem, 0.0, CFG.GATE_TAUS[0])
        for tau in CFG.GATE_TAUS:
            pr = np.array([p if p is not None else -1 for p, _ in geom[tau]], dtype=np.int64)[m]
            act = pr >= 0
            for g in CFG.GATE_WS[1:]:
                pc = Pt.copy()
                pc[act] = (1 - g) * Pt[act]
                pc[np.nonzero(act)[0], pr[act]] += g
                acc = float((pc.argmax(1) == gt).mean())
                if acc > acc_sem + CFG.GATE_MIN_GAIN and acc > best[0] + 1e-9:
                    best = (acc, g, tau)
        gates[t] = (best[2], best[1])
        cover_t = float(np.mean([geom[best[2]][k][0] is not None for k in np.nonzero(m)[0]]))
        rows.append(dict(type=t, n=int(m.sum()), tau=best[2], gate=best[1], acc_semantic=round(acc_sem, 4),
                         acc_combined_dev=round(best[0], 4), rule_coverage=round(cover_t, 3)))
    return gates, rows


def apply_geometry(sem, split, gates, geom):
    P = torch.softmax(sem["logits"].float(), dim=1).numpy().astype(np.float64)
    gold, types = sem["gold"].numpy(), np.array(sem["types"])
    active = np.zeros(len(gold), dtype=bool)
    for k, t in enumerate(types):
        if t not in gates:
            continue
        tau, g = gates[t]
        p = geom[split][tau][k][0]
        if p is not None and g > 0 and p < P.shape[1]:
            P[k] = (1 - g) * P[k]
            P[k, p] += g
            active[k] = True
    pred = P.argmax(1)
    per = {}
    for t in sorted(set(types)):
        m = types == t
        per[t] = dict(n=int(m.sum()), acc=float((pred[m] == gold[m]).mean()),
                      f1=f1_score(gold[m], pred[m], average="macro", zero_division=0),
                      rule_used=float(active[m].mean()))
    return dict(acc=float((pred == gold).mean()), macro=float(np.mean([v["f1"] for v in per.values()])),
                per_type=per, pred=pred, active=active,
                logits=torch.log(torch.from_numpy(np.clip(P, 1e-9, 1.0))), gold=sem["gold"])
