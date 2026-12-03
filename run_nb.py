# Запуск ноутбука через nbclient с поячеечным логом.
# usage: python run_nb.py <notebook.ipynb> <log_path>
import sys, time, traceback
import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

nb_path, log_path = sys.argv[1], sys.argv[2]
log = open(log_path, "a", buffering=1)

def emit(msg):
    stamp = time.strftime("%H:%M:%S")
    line = f"[{stamp}] {msg}"
    log.write(line + "\n")
    print(line, flush=True)

nb = nbformat.read(nb_path, as_version=4)
client = NotebookClient(nb, timeout=-1, kernel_name="python3", allow_errors=True,
                        resources={"metadata": {"cells": {}}})

idx = {"done": 0}
def short(c):
    s = "".join(c.get("source", [])).strip().splitlines()
    return (s[0][:80] if s else "<empty>")

def on_cell_complete(cell, **kwargs):
    idx["done"] += 1
    outs = []
    for o in (cell.get("outputs") or []):
        if o.get("output_type") == "error":
            outs.append(f"ERROR {o.get('ename')}: {o.get('evalue')}")
        elif o.get("output_type") == "stream" and o.get("name") == "stdout":
            txt = o.get("text", "").strip().splitlines()
            if txt:
                outs.append(" | ".join(t.strip() for t in txt[-4:]))
        elif o.get("output_type") == "stream" and o.get("name") == "stderr":
            pass
    emit(f"cell {idx['done']:02d} done :: {short(cell)}" + (f"\n    > {outs}" if outs else ""))

def on_cell_error(cell, **kwargs):
    emit(f"cell ERROR :: {short(cell)}")

def on_cell_start(cell, **kwargs):
    emit(f"cell {idx['done']+1:02d} start :: {short(cell)}")

client.on_cell_complete = on_cell_complete
client.on_cell_error = on_cell_error
client.on_cell_start = on_cell_start

t0 = time.time()
try:
    client.execute()
    emit(f"NOTEBOOK FINISHED in {(time.time()-t0)/60:.1f} min, errors preserved in outputs")
except CellExecutionError as e:
    emit(f"NOTEBOOK STOPPED: {e}")
except Exception:
    emit("NOTEBOOK CRASHED:\n" + traceback.format_exc())
finally:
    nbformat.write(nb, nb_path)
    emit("notebook saved (with outputs)")
