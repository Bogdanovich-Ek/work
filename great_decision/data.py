import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

from .config import CFG, SEED

SPLITS = ("train", "dev", "test")
NOUL_OPTIONS = ["true", "false"]
KIND_OF = {"noul": 0, "choice": 1, "score": 2}
EURO_QUERY = "Which land cover class is shown in this satellite image?"
EURO_CLASSES = ["annual crop", "forest", "herbaceous vegetation", "highway", "industrial",
                "pasture", "permanent crop", "residential", "river", "sea lake"]


class RawDataset(Dataset):
    def __init__(self, films, split):
        self.films = films
        self.idx = films.splits[split]

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        gi = int(self.idx[i])
        img = Image.open(io.BytesIO(self.films.df.iloc[gi]["image"]["bytes"])).convert("RGB")
        return img, self.films.texts[gi], torch.from_numpy(self.films.Y[gi])


class FilmsSubset(Dataset):
    def __init__(self, films, global_idx):
        self.films = films
        self.idx = np.asarray(global_idx)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        gi = int(self.idx[i])
        img = Image.open(io.BytesIO(self.films.df.iloc[gi]["image"]["bytes"])).convert("RGB")
        return img, self.films.texts[gi], torch.from_numpy(self.films.Y[gi])


class Films:
    def __init__(self, df, enc):
        self.df = df
        self.enc = enc
        counts = df["labels"].explode().value_counts()
        self.genres = list(counts.index)
        index_of = {g: i for i, g in enumerate(self.genres)}
        self.Y = np.zeros((len(df), len(self.genres)), dtype=np.float32)
        for row, labels in enumerate(df["labels"]):
            for g in labels:
                self.Y[row, index_of[g]] = 1.0
        self.texts = [p if isinstance(p, str) and p.strip() else "no plot available" for p in df["text"]]
        idx = np.arange(len(df))
        train_idx, rest = train_test_split(idx, test_size=0.2, random_state=SEED)
        dev_idx, test_idx = train_test_split(rest, test_size=0.5, random_state=SEED)
        self.splits = {"train": train_idx, "dev": dev_idx, "test": test_idx}
        per_genre = self.Y[train_idx].sum(axis=0)
        w = (len(train_idx) - per_genre) / np.maximum(per_genre, 1)
        self.pos_weight = torch.tensor(np.clip(w, 1.0, 10.0), dtype=torch.float32)
        self.loaders = {sp: DataLoader(RawDataset(self, sp), batch_size=CFG.BATCH,
                                       shuffle=(sp == "train"), collate_fn=self.collate)
                        for sp in SPLITS}
        common, rare = int(np.argmax(per_genre)), int(np.argmin(per_genre))
        print(f"films: {len(df)} фильмов, {len(self.genres)} жанров | train {len(train_idx)} / "
              f"dev {len(dev_idx)} / test {len(test_idx)}")
        print(f"вес pos_weight: самый частый {self.genres[common]} ({int(per_genre[common])}) -> "
              f"{self.pos_weight[common]:.2f} | самый редкий {self.genres[rare]} ({int(per_genre[rare])}) -> "
              f"{self.pos_weight[rare]:.2f}")

    @property
    def n_genres(self):
        return len(self.genres)

    def collate(self, batch):
        images = [b[0] for b in batch]
        px = self.enc.img_proc(images=images, return_tensors="pt")["pixel_values"]
        enc = self.enc.txt_tok([b[1] for b in batch], truncation=True, max_length=CFG.TXT_MAX_TOKENS,
                               padding=True, return_tensors="pt")
        return px, enc["input_ids"], enc["attention_mask"].bool(), torch.stack([b[2] for b in batch])


class TaskDataset(Dataset):
    def __init__(self, recs):
        self.recs = recs

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        return {**self.recs[i], "_i": i}


class TasksData:
    def __init__(self, mm_recs, mm_slots, third_recs, enc):
        self.T3 = CFG.THIRD_TASK
        self.mm_recs = mm_recs
        self.mm_slots = mm_slots
        self.third_recs = third_recs
        self.enc = enc
        self.datasets = {"mmdec": {sp: TaskDataset(mm_recs[sp]) for sp in SPLITS},
                         self.T3: {sp: TaskDataset(third_recs[sp]) for sp in SPLITS}}
        self.collates = {"mmdec": self.mt_collate, self.T3: self.mt_collate}

    def bind_films(self, films):
        self.datasets["genres"] = {sp: RawDataset(films, sp) for sp in SPLITS}
        self.collates["genres"] = films.collate

    def make_loader(self, task, split, batch_size=None, shuffle=False):
        bs = batch_size or CFG.MT_BATCH[task]
        return DataLoader(self.datasets[task][split], batch_size=bs, shuffle=shuffle,
                          collate_fn=self.collates[task])

    def train_batches(self, batch_size=None):
        iters = {k: iter(self.make_loader(k, "train", batch_size, shuffle=True))
                 for k in ("genres", "mmdec", self.T3)}
        return interleave(iters)

    def batches_per_epoch(self):
        return {k: round(len(self.datasets[k]["train"]) / CFG.MT_BATCH[k]) for k in ("genres", "mmdec", self.T3)}

    def mt_collate(self, batch):
        images = [Image.open(io.BytesIO(b["image"])).convert("RGB") for b in batch]
        px = self.enc.img_proc(images=images, return_tensors="pt")["pixel_values"]
        enc = self.enc.txt_tok([" | ".join(q[0] for q in b["qs"]) for b in batch],
                               truncation=True, max_length=CFG.TXT_MAX_TOKENS, padding=True, return_tensors="pt")
        qenc = self.enc.txt_tok([q[0] for b in batch for q in b["qs"]],
                                truncation=True, max_length=CFG.Q_MAX_TOKENS, padding=True, return_tensors="pt")
        oenc = self.enc.txt_tok([o for b in batch for q in b["qs"] for o in q[1]],
                                truncation=True, max_length=CFG.OPT_MAX_TOKENS, padding=True, return_tensors="pt")
        return {"px": px, "ids": enc["input_ids"], "msk": enc["attention_mask"].bool(),
                "q_ids": qenc["input_ids"], "q_msk": qenc["attention_mask"].bool(),
                "opt_ids": oenc["input_ids"], "opt_msk": oenc["attention_mask"].bool(),
                "q_kind": torch.tensor([q[4] for b in batch for q in b["qs"]]),
                "q_opt_counts": torch.tensor([len(q[1]) for b in batch for q in b["qs"]]),
                "row_q_counts": torch.tensor([len(b["qs"]) for b in batch]),
                "gold": torch.tensor([q[2] for b in batch for q in b["qs"]]),
                "types": [q[3] for b in batch for q in b["qs"]],
                "qw": torch.tensor([CFG.MMDEC_TYPE_WEIGHTS.get(q[3], 1.0) for b in batch for q in b["qs"]],
                                   dtype=torch.float32),
                "coords": torch.tensor([b.get("region") or [0., 0., 0., 0.] for b in batch], dtype=torch.float32),
                "has_region": torch.tensor([b.get("region") is not None for b in batch], dtype=torch.bool),
                "row_idx": torch.tensor([b["_i"] for b in batch])}


def interleave(task_iters):
    pending = set(task_iters)
    while pending:
        for k in tuple(task_iters):
            if k not in pending:
                continue
            try:
                yield next(task_iters[k]), k
            except StopIteration:
                pending.discard(k)


def load_films(enc):
    df = pd.read_parquet(sorted(CFG.FILMS_DIR.glob("*.parquet")))
    if CFG.FAST_DEV:
        df = df.sample(n=CFG.SUBSET_N, random_state=SEED).reset_index(drop=True)
        print(f"FAST_DEV: оставлено {len(df)} фильмов")
    return Films(df, enc)


def parse_mmdec_row(q_str, g_str, meta_str=None):
    try:
        q = json.loads(q_str)
        g = json.loads(g_str)
        meta = json.loads(meta_str) if meta_str else {}
    except Exception:
        return "json"
    out = []
    for name, spec in q.items():
        t = spec.get("type")
        crit = spec.get("criteria")
        instr = (spec.get("instructions") or "").strip()
        gold = g.get(name)
        params = (meta.get("tasks") or {}).get(name) or {}
        tname = params.get("task", name)
        try:
            if t == "choice" and isinstance(crit, dict):
                keys = list(crit.keys())
                if gold not in keys:
                    continue
                options, gold_idx = [str(crit[k]) for k in keys], keys.index(gold)
            elif t == "score" and isinstance(crit, (list, tuple)):
                gold_idx = int(gold)
                if not (0 <= gold_idx < len(crit)):
                    continue
                options = [str(c) for c in crit]
            elif t == "noul":
                if gold is None:
                    continue
                gold_idx = NOUL_OPTIONS.index(str(gold).strip().lower())
                options = list(NOUL_OPTIONS)
            else:
                continue
        except (TypeError, ValueError):
            continue
        if instr:
            qtext = instr
        elif isinstance(crit, (list, tuple)):
            qtext = "; ".join(str(c) for c in crit)
        elif isinstance(crit, dict):
            qtext = "; ".join(str(v) for v in crit.values())
        else:
            qtext = name.replace("_", " ")
        out.append((qtext, options, int(gold_idx), tname, KIND_OF.get(t, 1), params))
    return out or "empty"


def build_mmdec(parquet_path, keep_boxes):
    d = pd.read_parquet(parquet_path)
    recs, slots, sources, n_json, n_empty = [], [], [], 0, 0
    for i in range(len(d)):
        r = d.iloc[i]
        parsed = parse_mmdec_row(r["questions"], r["gold"], r.get("meta"))
        if parsed == "json":
            n_json += 1
            continue
        if parsed == "empty":
            n_empty += 1
            continue
        wh, region = None, None
        try:
            st = json.loads(r.get("state") or "{}")
            wh = (int(st["image"]["width"]), int(st["image"]["height"]))
            reg = st.get("region") or st.get("highlighted_region") or {}
            if reg.get("box") and len(reg["box"]) == 4:
                region = [float(v) / 1000.0 for v in reg["box"]]
        except Exception:
            wh, region = None, None
        boxes = None
        if keep_boxes:
            m = json.loads(r.get("meta") or "{}")
            boxes = [(b[0], (float(b[1]) + float(b[3])) / 2000.0, (float(b[2]) + float(b[4])) / 2000.0,
                      (float(b[3]) - float(b[1])) / 1000.0, (float(b[4]) - float(b[2])) / 1000.0)
                     for b in (m.get("boxes") or []) if len(b) >= 5]
        recs.append({"image": r["image"]["bytes"], "qs": [p[:5] for p in parsed], "region": region,
                     "wh": wh, "src": str(r.get("source", "?")), "boxes": boxes})
        slots.append([p[5] for p in parsed])
        sources.append(str(r.get("source", "?")))
    return recs, slots, sources, n_json, n_empty


def euro_recs(split, n=None):
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(CFG.EURO_ID, f"data/{split}-00000-of-00001.parquet", repo_type="dataset")
    d = pd.read_parquet(path, columns=["image", "label"])
    if n is not None and len(d) > n:
        d = d.sample(n=n, random_state=SEED).reset_index(drop=True)
    return [{"image": img["bytes"], "region": None, "wh": None, "src": "euro", "boxes": None,
             "qs": [(EURO_QUERY, EURO_CLASSES, int(lbl), "euro_class", 1)]}
            for img, lbl in zip(d["image"], d["label"])]


def sciqa_recs(split, n=None):
    from huggingface_hub import snapshot_download
    local = snapshot_download(CFG.SCIQA_ID, repo_type="dataset", allow_patterns=[f"data/{split}-*.parquet"])
    recs = []
    for f in sorted(Path(local).glob(f"data/{split}-*.parquet")):
        d = pd.read_parquet(f, columns=["image", "question", "choices", "answer", "hint", "subject"])
        for r in d.itertuples(index=False):
            img = r.image
            if not isinstance(img, dict) or not img.get("bytes"):
                continue
            ch = [str(c) for c in r.choices]
            try:
                a = int(r.answer)
            except (TypeError, ValueError):
                continue
            if len(ch) < 2 or not (0 <= a < len(ch)):
                continue
            h = str(r.hint or "").strip()
            recs.append({"image": img["bytes"], "region": None, "wh": None, "src": "sciqa", "boxes": None,
                         "qs": [(str(r.question).strip() + ((" " + h) if h else ""), ch, a, f"sciqa:{r.subject}", 1)]})
    if n is not None and len(recs) > n:
        recs = [recs[i] for i in np.random.RandomState(SEED).choice(len(recs), size=n, replace=False)]
    return recs


def load_tasks(enc, films=None):
    mmdec_dir = Path(CFG.MMDEC_DIR)
    if not mmdec_dir.exists():
        mmdec_dir.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(CFG.MMDEC_ZIP) as z:
            z.extractall(mmdec_dir.parent)
    mm_all, mm_slots_all, mm_src, n_json, n_empty = build_mmdec(
        mmdec_dir / "hf" / "train-00000-of-00001.parquet", True)
    mm_test, mm_slots_test, _, n_json_t, n_empty_t = build_mmdec(
        mmdec_dir / "hf" / "test-00000-of-00001.parquet", False)

    tr_i, dv_i = train_test_split(np.arange(len(mm_all)), test_size=0.10, random_state=SEED, stratify=mm_src)
    mm_recs = {"train": [mm_all[i] for i in tr_i], "dev": [mm_all[i] for i in dv_i], "test": mm_test}
    mm_slots = {"train": [mm_slots_all[i] for i in tr_i], "dev": [mm_slots_all[i] for i in dv_i],
                "test": mm_slots_test}
    if CFG.FAST_DEV:
        rng = np.random.RandomState(SEED)
        pick_tr = rng.choice(tr_i, size=CFG.MMDEC_TRAIN_N, replace=False)
        pick_dv = rng.choice(dv_i, size=CFG.MMDEC_DEV_N, replace=False)
        mm_recs["train"], mm_slots["train"] = [mm_all[i] for i in pick_tr], [mm_slots_all[i] for i in pick_tr]
        mm_recs["dev"], mm_slots["dev"] = [mm_all[i] for i in pick_dv], [mm_slots_all[i] for i in pick_dv]
        mm_recs["test"], mm_slots["test"] = mm_test[:CFG.MMDEC_TEST_N], mm_slots_test[:CFG.MMDEC_TEST_N]

    if CFG.THIRD_TASK == "sciqa":
        third_recs = {"train": sciqa_recs("train", CFG.SCIQA_TRAIN_N),
                      "dev": sciqa_recs("validation", CFG.SCIQA_DEV_N),
                      "test": sciqa_recs("test", CFG.SCIQA_TEST_N)}
    else:
        third_recs = {"train": euro_recs("train", CFG.EURO_TRAIN_N),
                      "dev": euro_recs("validation", CFG.EURO_DEV_N),
                      "test": euro_recs("test", CFG.EURO_TEST_N)}

    n_q = sum(len(r["qs"]) for sp in mm_recs for r in mm_recs[sp])
    n_types = len({q[3] for sp in ("train", "dev") for r in mm_recs[sp] for q in r["qs"]})
    print(f"mmdec: train {len(mm_recs['train'])} / dev {len(mm_recs['dev'])} / test {len(mm_recs['test'])}; "
          f"вопросов {n_q}; битых JSON: {n_json}+{n_json_t}; пустых после фильтра: {n_empty}+{n_empty_t}")
    print(f"типов вопросов: {n_types} | третья задача ({CFG.THIRD_TASK}): train {len(third_recs['train'])} / "
          f"dev {len(third_recs['dev'])} / test {len(third_recs['test'])}")

    tasks = TasksData(mm_recs, mm_slots, third_recs, enc)
    if films is not None:
        tasks.bind_films(films)
        print(tasks.batches_per_epoch(), "батчей на эпоху по задачам")
    return tasks
