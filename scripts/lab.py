"""Exec the provided protocol cells of AILAB_w11_updated.ipynb verbatim.

Usage: ns = lab.load(workdir)  -> namespace with DATA, SPLITS, helpers, baselines, harness.
The workdir gets copies of the two data files, so results/ lands there and not next to the notebook.
"""
import json, os, shutil, sys, io, contextlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NB = ROOT / "AILAB_w11_updated.ipynb"
DATA_DIR = ROOT / "data"
# cells of the provided protocol: setup, loader, helpers, refiners (provided), harness
PROTOCOL_CELLS = [10, 12, 16, 18, 20]


def cells():
    nb = json.load(open(NB, encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"]]


def load(workdir, quiet=True):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    for f in ("ailab_wikiart_clip_vitb32.npz", "ailab_wikiart_thumbnails.npz"):
        if not (workdir / f).exists():
            shutil.copy(DATA_DIR / f, workdir / f)
    os.chdir(workdir)
    src = cells()
    ns = {"__name__": "__lab__"}
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        for i in PROTOCOL_CELLS:
            exec(compile(src[i], f"<cell {i}>", "exec"), ns)
    if not quiet:
        print(buf.getvalue())
    return ns
