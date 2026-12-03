import gc
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from .config import CFG, DEVICE, SEED, free_gpu, res
from .data import FilmsSubset
from .geometry import apply_geometry, build_geom, tune_gates
from .metrics import (choice_conf_correct, dev_metrics, ece_score, eval_choice, eval_genres,
                      films_conf_correct, finish_choice, fit_temperature, forward_frozen)
from .models import TwoStreamFusion

BV_EPOCHS, BV_PATIENCE = 6, 2


def _csv(path):
    return pd.read_csv(path) if Path(path).exists() else None


@torch.no_grad()
def forward_genres(enc, model, px, ids, msk):
    img, txt = enc.encode_batch(px.to(DEVICE), ids.to(DEVICE), msk.to(DEVICE))
    return model(img.to(DEVICE), txt.to(DEVICE), msk.to(DEVICE), task="genres")


@torch.no_grad()
def films_macro(enc, model, loader, max_batches=None):
    model.eval()
    logits, ys = [], []
    for bi, (px, ids, msk, y) in enumerate(loader):
        if max_batches and bi >= max_batches:
            break
        logits.append(forward_genres(enc, model, px, ids, msk).float().cpu())
        ys.append(y)
    L, Y = torch.cat(logits).numpy(), torch.cat(ys).numpy()
    return float(f1_score(Y, L >= 0.0, average="macro", zero_division=0))


def evaluate_pipeline(enc, tasks, films, model, router_cache, boxes, tag=""):
    geom = build_geom(("dev", "test"), tasks.mm_recs, router_cache, boxes)
    cover = {sp: float(np.mean([p is not None for p, _ in geom[sp][CFG.GATE_TAUS[0]]])) for sp in geom}
    print("доля вопросов, где правило дало ответ (порог детектора", CFG.GATE_TAUS[0], "):",
          {k: round(v, 3) for k, v in cover.items()})

    sem_dev = eval_choice(enc, model, tasks.make_loader("mmdec", "dev"), "mmdec")
    gates, gate_rows = tune_gates(sem_dev, geom["dev"])
    gate_df = pd.DataFrame(gate_rows)
    gate_df.to_csv(res("geometry_gate_dev.csv"), index=False)
    print("\nгейты геометрического потока (подобраны на dev):")
    print(gate_df.to_string(index=False))
    del sem_dev
    free_gpu()

    g = eval_genres(enc, model, films.loaders["test"])
    mm_raw = eval_choice(enc, model, tasks.make_loader("mmdec", "test"), "mmdec")
    mm_sem = finish_choice(mm_raw)
    mm = apply_geometry(mm_raw, "test", gates, geom)
    eu = finish_choice(eval_choice(enc, model, tasks.make_loader(tasks.T3, "test"), tasks.T3))

    rows = [dict(task="films", macro_f1=g["macro"], accuracy=g["acc"], micro_f1=g["micro"]),
            dict(task="mmdec", macro_f1=mm["macro"], accuracy=mm["acc"], micro_f1=np.nan),
            dict(task=tasks.T3, macro_f1=eu["macro"], accuracy=eu["acc"], micro_f1=np.nan),
            dict(task="MEAN", macro_f1=float(np.mean([g["macro"], mm["macro"], eu["macro"]])),
                 accuracy=float(np.mean([g["acc"], mm["acc"], eu["acc"]])), micro_f1=np.nan),
            dict(task="mmdec_semantic_only", macro_f1=mm_sem["macro"], accuracy=mm_sem["acc"], micro_f1=np.nan)]
    print(f"{tag}TEST (порог 0.5 для жанров, argmax для вопросов; mmdec = два потока с гейтами):")
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    pd.DataFrame(rows).to_csv(res("summary.csv"), index=False)

    per = pd.DataFrame([dict(type=t, n=v["n"], acc_semantic=round(mm_sem["per_type"][t]["acc"], 4),
                             acc=round(v["acc"], 4), f1_semantic=round(mm_sem["per_type"][t]["f1"], 4),
                             f1=round(v["f1"], 4), rule_used=round(v["rule_used"], 3))
                        for t, v in mm["per_type"].items()])
    per.to_csv(res("mmdec_by_type.csv"), index=False)
    print(f"\nmmdec по типам ({len(per)}): семантический поток vs вместе с геометрическим")
    print(per.to_string(index=False))
    pd.DataFrame([dict(type=t, **v) for t, v in eu["per_type"].items()]).to_csv(
        res(f"{tasks.T3}_by_type.csv"), index=False)
    free_gpu()
    return dict(films=g, mmdec=mm, mmdec_semantic=mm_sem, **{tasks.T3: eu}, rows=rows), gates, geom


def calibration(enc, tasks, films, model, gates, geom, main_metrics):
    dev_out = dev_metrics(enc, model, tasks, films)
    dev_out["mmdec"] = apply_geometry(
        eval_choice(enc, model, tasks.make_loader("mmdec", "dev"), "mmdec"), "dev", gates, geom)
    bce = nn.BCEWithLogitsLoss()
    ce = nn.CrossEntropyLoss()
    T_films = fit_temperature(lambda T: bce(dev_out["films"]["logits"] / T, dev_out["films"]["Y"].float()))
    T_mmdec = fit_temperature(lambda T: ce(dev_out["mmdec"]["logits"] / T, dev_out["mmdec"]["gold"]))
    T_third = fit_temperature(lambda T: ce(dev_out[tasks.T3]["logits"] / T, dev_out[tasks.T3]["gold"]))
    print(f"температуры (dev): films {T_films:.3f} | mmdec {T_mmdec:.3f} | {tasks.T3} {T_third:.3f}")

    rows = []
    for name, T, conf_fn in (("films", T_films, films_conf_correct), ("mmdec", T_mmdec, choice_conf_correct),
                             (tasks.T3, T_third, choice_conf_correct)):
        out = main_metrics[name]
        y = out["Y"].numpy() if name == "films" else out["gold"].numpy()
        c0, ok0 = conf_fn(out["logits"].numpy(), y)
        c1, ok1 = conf_fn(out["logits"].numpy() / T, y)
        rows.append(dict(task=name, temperature=round(T, 3), ece_before=round(ece_score(c0, ok0), 4),
                         ece_after=round(ece_score(c1, ok1), 4)))
    calib_df = pd.DataFrame(rows)
    calib_df.to_csv(res("calibration.csv"), index=False)
    print("\nECE на test (T подобрана по dev):")
    print(calib_df.to_string(index=False))
    print("macro-F1/accuracy от калибровки не меняются: жанры — порог 0.5 по сырым логитам; вопросы — argmax")
    free_gpu()


def bias_variance(enc, films):
    bce = nn.BCEWithLogitsLoss(pos_weight=films.pos_weight.to(DEVICE))
    best_rows, hist = {}, []
    for frac in (0.25, 0.5, 1.0):
        n = int(len(films.splits["train"]) * frac)
        sub = np.random.RandomState(SEED).choice(films.splits["train"], size=n, replace=False)
        tr_ld = DataLoader(FilmsSubset(films, sub), batch_size=CFG.BATCH, shuffle=True, collate_fn=films.collate)
        torch.manual_seed(SEED)
        m_bv = TwoStreamFusion(n_out=films.n_genres).to(DEVICE)
        opt = torch.optim.AdamW(m_bv.parameters(), lr=CFG.E1_LR, weight_decay=CFG.WEIGHT_DECAY)
        best_dev, wait = -1.0, 0
        for ep in range(1, BV_EPOCHS + 1):
            m_bv.train()
            losses = []
            for px, ids, msk, ys in tr_ld:
                img, txt = enc.encode_batch(px.to(DEVICE), ids.to(DEVICE), msk.to(DEVICE))
                logits = m_bv(img.to(DEVICE), txt.to(DEVICE), msk.to(DEVICE), "genres")
                loss = bce(logits, ys.to(DEVICE))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m_bv.parameters(), 1.0)
                opt.step()
                losses.append(loss.item())
            row = dict(frac=frac, epoch=ep, n_train=n, train_loss=float(np.mean(losses)),
                       train_macro=films_macro(enc, m_bv, tr_ld, max_batches=8),
                       dev_macro=films_macro(enc, m_bv, films.loaders["dev"]),
                       test_macro=films_macro(enc, m_bv, films.loaders["test"]))
            hist.append(row)
            print(f"BV {int(frac * 100):3d}% | эпоха {ep} | train loss {row['train_loss']:.4f} | "
                  f"train macro {row['train_macro']:.4f} | dev macro {row['dev_macro']:.4f} | "
                  f"test macro {row['test_macro']:.4f}")
            if row["dev_macro"] > best_dev:
                best_dev, wait = row["dev_macro"], 0
                best_rows[frac] = row
            else:
                wait += 1
                if wait >= BV_PATIENCE:
                    break
        del m_bv
        free_gpu()

    bv = pd.DataFrame(list(best_rows.values())).sort_values("frac")
    bv.to_csv(res("bias_variance.csv"), index=False)
    pd.DataFrame(hist).to_csv(res("bias_variance_history.csv"), index=False)
    gain = float(bv.test_macro.iloc[-1] - bv.test_macro.iloc[0])
    gap = bv.train_macro.iloc[-1] - bv.dev_macro.iloc[-1]
    print("\n--- BV-вывод ---")
    print("test macro-F1: " + ", ".join(f"{int(r.frac * 100)}% -> {r.test_macro:.4f}" for r in bv.itertuples()))
    print(f"прирост от 25% к 100% данных: {gain:+.4f}; зазор train-dev при 100%: {gap:.4f}")
    if gain >= 0.02:
        print("test macro заметно растёт с данными: доминирует ДИСПЕРСИЯ — данных не хватает, "
              "модель ещё извлекает пользу из новых примеров")
    else:
        print("test macro почти не растёт с данными: доминирует СМЕЩЕНИЕ — ёмкость/признаки ограничивают "
              "качество, добавление данных фильмов мало поможет")


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def training_plot():
    h1, h2 = _csv(res("stage1_history.csv")), _csv(res("stage2_history.csv"))
    if h1 is None or h2 is None:
        print("training_plot: нет историй этапов 1 и 2, график пропущен")
        return
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(h1.epoch, h1.dev_avg, marker="o", label="этап 1")
    ax[0].plot(h2.epoch, h2.dev_avg, marker="s", label="этап 2")
    ax[0].set(title="Средний dev macro-F1 (3 задачи)", xlabel="эпоха этапа")
    ax[0].grid(alpha=.3)
    ax[0].legend()
    for h, lbl in ((h1, "этап 1"), (h2, "этап 2")):
        ax[1].plot(h.epoch, h.train_loss, marker="o", label=lbl)
    ax[1].set(title="Train loss", xlabel="эпоха этапа")
    ax[1].grid(alpha=.3)
    ax[1].legend()
    plt.tight_layout()
    plt.savefig(res("multitask_training.png"), dpi=130)
    plt.close(fig)
    print("сохранено:", res("multitask_training.png"))


def plots():
    plt = _plt()
    t3 = CFG.THIRD_TASK
    written = []

    summary = _csv(res("summary.csv"))
    if summary is not None:
        s = summary[summary.task != "MEAN"]
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for ax_, col, ttl in ((ax[0], "macro_f1", "macro-F1"), (ax[1], "accuracy", "accuracy")):
            ax_.bar(s.task, s[col], color=["#4c72b0", "#dd8452", "#55a868"])
            for i, v in enumerate(s[col]):
                ax_.text(i, v, f"{v:.3f}", ha="center", va="bottom")
            ax_.set(title=f"{ttl} на test по задачам", ylim=(0, 1))
            ax_.grid(axis="y", alpha=.3)
        plt.tight_layout()
        plt.savefig(res("rep_tasks.png"), dpi=130)
        plt.close(fig)
        written.append("rep_tasks.png")

    by_type = _csv(res("mmdec_by_type.csv"))
    if by_type is not None:
        bt = by_type.sort_values("acc")
        fig, ax = plt.subplots(1, 2, figsize=(12, max(6, 0.28 * len(bt))))
        ax[0].barh(bt.type, bt.acc)
        ax[0].set(title="mmdec: accuracy по типам вопросов", xlim=(0, 1))
        ax[0].grid(axis="x", alpha=.3)
        ax[1].barh(bt.type, bt.f1)
        ax[1].set(title="mmdec: macro-F1 по типам вопросов", xlim=(0, 1))
        ax[1].grid(axis="x", alpha=.3)
        plt.tight_layout()
        plt.savefig(res("rep_mmdec_types.png"), dpi=130)
        plt.close(fig)
        written.append("rep_mmdec_types.png")

    calib = _csv(res("calibration.csv"))
    if calib is not None:
        fig, ax = plt.subplots(figsize=(7, 4))
        x = np.arange(len(calib))
        w = 0.35
        ax.bar(x - w / 2, calib.ece_before, w, label="ECE до")
        ax.bar(x + w / 2, calib.ece_after, w, label="ECE после")
        ax.set_xticks(x)
        ax.set_xticklabels(calib.task)
        for i, (b, a) in enumerate(zip(calib.ece_before, calib.ece_after)):
            ax.text(i - w / 2, b, f"{b:.3f}", ha="center", va="bottom")
            ax.text(i + w / 2, a, f"{a:.3f}", ha="center", va="bottom")
        ax.set(title="Калибровка: ECE до/после (test)")
        ax.legend()
        ax.grid(axis="y", alpha=.3)
        plt.tight_layout()
        plt.savefig(res("rep_calibration.png"), dpi=130)
        plt.close(fig)
        written.append("rep_calibration.png")

    h1, h2 = _csv(res("stage1_history.csv")), _csv(res("stage2_history.csv"))
    if h1 is not None or h2 is not None:
        fig, ax = plt.subplots(1, 3, figsize=(15, 4))
        for ax_, key, ttl in zip(ax, ("films_macro", "mmdec_macro", "third_macro"), ("films", "mmdec", t3)):
            if h1 is not None:
                ax_.plot(h1.epoch, h1[key], marker="o", label="этап 1 (энкодеры заморожены)")
            if h2 is not None:
                ax_.plot(h2.epoch, h2[key], marker="s", label="этап 2 (end-to-end)")
            ax_.set(title=f"dev macro-F1: {ttl}", xlabel="эпоха этапа", ylim=(0, 1))
            ax_.grid(alpha=.3)
            ax_.legend()
        plt.tight_layout()
        plt.savefig(res("rep_stage_curves.png"), dpi=130)
        plt.close(fig)
        written.append("rep_stage_curves.png")

    bv = _csv(res("bias_variance.csv"))
    if bv is not None:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(bv.frac * 100, bv.test_macro, marker="o", label="test macro")
        ax.plot(bv.frac * 100, bv.dev_macro, marker="s", label="dev macro")
        ax.set(title="Bias-variance (films): качество от объёма train", xlabel="% train", ylim=(0, 1))
        ax.grid(alpha=.3)
        ax.legend()
        plt.tight_layout()
        plt.savefig(res("rep_bv.png"), dpi=130)
        plt.close(fig)
        written.append("rep_bv.png")

    print("графики сохранены в", str(res("").parent) + ":", ", ".join(written) if written else "нет данных для графиков")
