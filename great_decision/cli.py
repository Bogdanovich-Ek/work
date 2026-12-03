import argparse
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

from . import config
from .config import CFG, DEVICE, ROOT, apply_fast_dev, res, set_output_dir
from .data import load_films, load_tasks
from .detector import run_detector
from .encoders import Encoders
from .report import bias_variance, calibration, evaluate_pipeline, plots, training_plot
from .router import ensure_router_cache
from .train import load_e2e, load_stage1, run_stage1, run_stage2

STAGES = ["stage1", "stage2", "router", "detector", "test", "calibration", "bias-variance", "plots"]
FILM_STAGES = ("stage1", "stage2", "test", "calibration", "bias-variance")

STAGE_HELP = "\n".join([
    "этапы (выполняются подряд, результаты пишутся в artifacts/ и results/):",
    "  stage1        обучение fusion на замороженных энкодерах -> v3_stage1.pt",
    "  stage2        end-to-end дообучение с чекпоинта stage1  -> v3_e2e.pt",
    "  router        роутер типов вопросов и кэш его предсказаний",
    "  detector      кэш боксов GroundingDINO для геометрического потока",
    "  test          итоговые метрики на test                   -> v3_summary.csv",
    "  calibration   температуры и ECE                          -> v3_calibration.csv",
    "  bias-variance кривые обучения films на 25/50/100% train  -> v3_bias_variance.csv",
    "  plots         графики отчёта по готовым results/*.csv",
    "",
    "примеры:",
    "  python run_pipeline.py                       весь пайплайн",
    "  python run_pipeline.py --to stage2           только обучение",
    "  python run_pipeline.py --from stage2         переобучить этап 2 с готового чекпоинта этапа 1",
    "  python run_pipeline.py --from test           только оценка по готовым артефактам",
    "  python run_pipeline.py --fast-dev            проверка всего пайплайна на маленьком сабсете",
])


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()

    def isatty(self):
        return False


@contextmanager
def stage(name):
    print(f"\n========== {name} ==========")
    t0 = time.time()
    yield
    print(f"---------- {name}: {time.time() - t0:.0f} с ----------")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="run_pipeline.py",
        description="Мультитасковый пайплайн great_decision: жанры фильмов, вопросы mmdec и третья задача.",
        epilog=STAGE_HELP, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from", dest="start", default=STAGES[0], choices=STAGES, metavar="STAGE",
                        help="первый этап (по умолчанию stage1)")
    parser.add_argument("--to", dest="stop", default=STAGES[-1], choices=STAGES, metavar="STAGE",
                        help="последний этап (по умолчанию plots)")
    parser.add_argument("--fast-dev", action="store_true",
                        help="маленький сабсет и 1-2 эпохи; результаты пишутся в fastdev/, а не в artifacts/")
    parser.add_argument("--out", type=Path, default=None, metavar="DIR",
                        help="каталог с artifacts/ и results/ (по умолчанию корень проекта)")
    return parser.parse_args(argv)


def run(stages):
    if stages == ["plots"]:
        plots()
        return

    uses_films = any(s in stages for s in FILM_STAGES)
    with stage("data"):
        enc = Encoders() if uses_films else None
        films = load_films(enc) if uses_films else None
        tasks = load_tasks(enc, films)

    model = None
    if "stage1" in stages:
        with stage("stage1"):
            model, best, hist = run_stage1(enc, tasks, films)
            pd.DataFrame(hist).to_csv(res("stage1_history.csv"), index=False)
            print(f"этап 1 завершён: лучший dev avg {best:.4f}")
    if "stage2" in stages:
        with stage("stage2"):
            if model is None:
                model = load_stage1(films)
            model, best, hist = run_stage2(enc, tasks, films, model)
            pd.DataFrame(hist).to_csv(res("stage2_history.csv"), index=False)
            training_plot()
            print(f"этап 2 завершён: лучший dev avg {best:.4f}")
    if any(s in stages for s in ("test", "calibration")) and model is None:
        with stage("load model"):
            model = load_e2e(enc, films)

    if any(s in stages for s in ("router", "detector", "test", "calibration")):
        with stage("router"):
            router_cache = ensure_router_cache(tasks)
    if any(s in stages for s in ("detector", "test", "calibration")):
        with stage("detector"):
            boxes = run_detector(tasks, router_cache)
    if "test" in stages:
        with stage("test"):
            metrics, gates, geom = evaluate_pipeline(enc, tasks, films, model, router_cache, boxes)
    if "calibration" in stages:
        with stage("calibration"):
            calibration(enc, tasks, films, model, gates, geom, metrics)
    if "bias-variance" in stages:
        with stage("bias-variance"):
            bias_variance(enc, films)
    if "plots" in stages:
        with stage("plots"):
            plots()


def main(argv=None):
    args = parse_args(argv)
    if STAGES.index(args.stop) < STAGES.index(args.start):
        sys.exit(f"--to ({args.stop}) идёт раньше, чем --from ({args.start})")
    if args.fast_dev:
        apply_fast_dev()
        if args.out is None:
            args.out = ROOT / "fastdev"
    set_output_dir(args.out or ROOT)

    log = open(config.RESULTS / "run.log", "a", encoding="utf-8", buffering=1)
    sys.stdout = Tee(sys.__stdout__, log)
    stages = STAGES[STAGES.index(args.start):STAGES.index(args.stop) + 1]
    print(f"\n### {time.strftime('%Y-%m-%d %H:%M:%S')} | этапы {stages[0]}..{stages[-1]} | "
          f"fast_dev={CFG.FAST_DEV} | устройство {DEVICE}")
    t0 = time.time()
    run(stages)
    print(f"\n### готово за {(time.time() - t0) / 60:.1f} мин | результаты: {config.RESULTS}")
