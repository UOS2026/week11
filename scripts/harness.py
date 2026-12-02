"""Validation-only harness: provided cells + our cells, exactly as they will sit in the notebook."""
import contextlib, io, os, shutil, sys
from pathlib import Path
import numpy as np
import lab, nbcells

def load(workdir, text_cache=None):
    workdir = Path(workdir); workdir.mkdir(parents=True, exist_ok=True)
    for f in ("ailab_wikiart_clip_vitb32.npz", "ailab_wikiart_thumbnails.npz"):
        if not (workdir / f).exists():
            shutil.copy(lab.DATA_DIR / f, workdir / f)
    if text_cache is not None:
        dst = workdir / "results/clip_refinement_w11/my_text_embeddings.npz"
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            shutil.copy(text_cache, dst)
    os.chdir(workdir)
    src = lab.cells()
    src[18] = nbcells.refine_cell()
    ns = {"__name__": "__harness__"}
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        for i in [10, 12, 14]:
            exec(compile(src[i], f"<cell {i}>", "exec"), ns)
        exec(compile(nbcells.text_cell(), "<team text>", "exec"), ns)
        exec(compile(nbcells.lib_cell(), "<team lib>", "exec"), ns)
        for i in [16, 18, 20]:
            exec(compile(src[i], f"<cell {i}>", "exec"), ns)
    return ns

def val_scores(ns, config, subset="val"):
    assert subset == "val"
    out = []
    for seed in ns["SEEDS"]:
        idx = ns["SPLITS"][seed]["val"]
        X = ns["DATA"]["image_embeddings"][idx]; S = ns["DATA"]["zero_shot_scores"][idx]
        F = ns["custom_refine"](S, X, f"val_{seed}", config)
        out.append(100 * ns["balanced_accuracy"](np.asarray(F).argmax(1), ns["LABELS"][idx]))
    return out
