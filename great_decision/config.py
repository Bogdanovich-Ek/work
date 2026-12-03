import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import gc
import random
from pathlib import Path

import numpy as np
import torch

SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ROOT = Path(__file__).resolve().parent.parent

ARTIFACTS = ROOT / "artifacts"
RESULTS = ROOT / "results"


class CFG:
    THIRD_TASK = "sciqa"

    FILMS_DIR = ROOT / "datamm"
    MMDEC_DIR = ROOT / "data_mmdecisions" / "mm-decisions-v1"
    MMDEC_ZIP = ROOT / "datamm" / "mm-decisions-v1.zip"
    EURO_ID = "blanchon/EuroSAT_RGB"
    EURO_TRAIN_N, EURO_DEV_N, EURO_TEST_N = 10000, 1500, 1500
    SCIQA_ID = "derek-thomas/ScienceQA"
    SCIQA_TRAIN_N = SCIQA_DEV_N = SCIQA_TEST_N = None

    IMG_ENCODER = "openai/clip-vit-base-patch32"
    TXT_ENCODER = "bert-base-uncased"
    IMG_SIZE = 320
    TXT_MAX_TOKENS = 192
    Q_MAX_TOKENS = 96
    OPT_MAX_TOKENS = 32

    D = 256
    HEADS = 4
    LAYERS = 2
    DROPOUT = 0.1
    MAX_LEVELS = 9

    BATCH = 128
    MT_BATCH = {"genres": 128, "mmdec": 32, THIRD_TASK: 32}
    WEIGHT_DECAY = 1e-4
    MMDEC_TYPE_WEIGHTS = {
        "region_grid": 2.0, "box_fit_level": 2.0, "size_level": 2.0,
        "relative_position": 2.0, "anchor_nearest": 2.0, "count_level": 2.0,
        "smallest_object": 1.5, "largest_object": 1.5, "half_position": 1.5,
        "relative_position_noul": 1.5,
    }

    E1_EPOCHS, E1_PATIENCE, E1_LR = 15, 3, 3e-4
    E2_EPOCHS, E2_PATIENCE = 10, 2
    E2_BATCH_START = 24
    LR_FUSION, LR_BACKBONE = 3e-4, 2e-5

    ROUTER_LR, ROUTER_EPOCHS, ROUTER_BS = 1e-3, 4, 128
    ROUTER_UNFREEZE = 0

    GDINO_ID = "IDEA-Research/grounding-dino-tiny"
    GDINO_SCORE = 0.20
    GATE_TAUS = (0.2, 0.25, 0.3, 0.35, 0.4, 0.5)
    GATE_WS = (0.0, 0.25, 0.5, 0.75, 1.0)
    GATE_MIN_GAIN = 0.02
    FINETUNE_DETECTOR = False
    DET_LR, DET_EPOCHS, DET_SHORT, DET_LONG, DET_MAX_STEPS = 1e-5, 3, 640, 1066, None

    FAST_DEV = False
    V3 = "v3"


def apply_fast_dev():
    CFG.FAST_DEV = True
    CFG.SUBSET_N = 1500
    CFG.MMDEC_TRAIN_N, CFG.MMDEC_DEV_N, CFG.MMDEC_TEST_N = 600, 150, 300
    CFG.EURO_TRAIN_N, CFG.EURO_DEV_N, CFG.EURO_TEST_N = 600, 300, 300
    CFG.SCIQA_TRAIN_N, CFG.SCIQA_DEV_N, CFG.SCIQA_TEST_N = 300, 100, 200
    CFG.E1_EPOCHS, CFG.E1_PATIENCE = 2, 2
    CFG.E2_EPOCHS, CFG.E2_PATIENCE = 1, 1
    CFG.ROUTER_EPOCHS = 1
    CFG.DET_MAX_STEPS = 20


def set_output_dir(path):
    global ARTIFACTS, RESULTS
    ARTIFACTS = Path(path) / "artifacts"
    RESULTS = Path(path) / "results"
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)


def art(name):
    return ARTIFACTS / f"{CFG.V3}_{name}"


def res(name):
    return RESULTS / f"{CFG.V3}_{name}"


def seed_everything(seed=SEED):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
