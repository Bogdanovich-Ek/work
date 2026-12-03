# Оценка v2-модели: воспроизводит ячейки 0-19, A, B, D из great_decision_v2.ipynb,
# загружает чекпоинт multitask_e2e_v2.pt и выполняет G (test) + H (калибровка).
import json, sys, time, traceback

t0 = time.time()
nb = json.load(open("/home/ashen/work/great_decision_v2.ipynb"))
cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]

def find(sub):
    for i, s in enumerate(cells):
        if sub in s:
            return i
    raise SystemExit(f"not found: {sub}")

i_a = find("def build_mmdec")
i_b = find("def mt_collate")
i_d = find("def eval_choice")
i_g = find("MT_MAIN_METRICS = evaluate_test_all")
i_h = find("calib_df.to_csv")
print("cells:", dict(a=i_a, b=i_b, d=i_d, g=i_g, h=i_h), flush=True)

ns = {}
def run(s, tag):
    print(f"--- exec: {tag} [{time.time()-t0:.0f}s]", flush=True)
    try:
        exec(s, ns)
    except Exception:
        traceback.print_exc()
        raise

base = cells[:20]  # 0..19: импорты..smoke
for i, s in enumerate(base):
    run(s, f"base {i}")

run(cells[i_a], "A mmdec+euro")
run(cells[i_b], "B loaders")
run(cells[i_d], "D toolkit")

print("--- загрузка v2-чекпоинта", flush=True)
import torch
ck = torch.load("artifacts/multitask_e2e_v2.pt", map_location="cpu")
print("dev_avg в чекпоинте:", ck.get("dev_avg"), "| EMA:", ck.get("ema", ck.get("used_ema")), flush=True)
ns["MT_MODEL"] = ns["TwoStreamFusion"]()
MT_MODEL = ns["MT_MODEL"]
MT_MODEL.load_state_dict(ck["fusion"])
ns["img_enc"].load_state_dict(ck["img_enc"])
ns["txt_enc"].load_state_dict(ck["txt_enc"])
MT_MODEL.to(ns["DEVICE"]).eval()
ns["img_enc"].to(ns["DEVICE"]).eval()
ns["txt_enc"].to(ns["DEVICE"]).eval()

run(cells[i_g], "G test")
run(cells[i_h], "H calibration")
print(f"=== ОЦЕНКА ЗАВЕРШЕНА за {time.time()-t0:.0f}s ===", flush=True)
