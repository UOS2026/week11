"""Validation-only sweep over custom_refine configs. Usage: python sweep.py <stage> ; writes results/sweep_<stage>.csv"""
import itertools, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness
ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "work"
CACHE = ROOT / "text_cache" / "my_text_embeddings.npz"

BASE = dict(w_concept=0.25, w_artist=3.0, sinkhorn_iters=3, em_steps=5, kappa=20.0, w_image=0.5,
            w_year=1.0, year_min_sd=25.0)

def grid(**axes):
    keys = list(axes)
    for vals in itertools.product(*axes.values()):
        yield dict(zip(keys, vals))

STAGES = {
    "ladder": [
        dict(w_concept=0, w_artist=0, sinkhorn_iters=0, em_steps=0),
        dict(w_concept=0, w_artist=0, sinkhorn_iters=3, em_steps=0),
        dict(w_concept=0, w_artist=3, sinkhorn_iters=3, em_steps=0),
        dict(w_concept=0.25, w_artist=3, sinkhorn_iters=3, em_steps=0),
        dict(w_concept=0.25, w_artist=3, sinkhorn_iters=3, em_steps=5, w_year=0),
        dict(w_concept=0.25, w_artist=3, sinkhorn_iters=3, em_steps=5),
    ],
    # "title" (results/sweep_title.csv) ran on the earlier version with title-embedding prototypes
    # (scripts/archive/refine_code_with_title.py); it did not help, so that path was removed.
    "joint": list(grid(w_concept=[0.25, 0.5], w_artist=[2.0, 3.0, 4.0], sinkhorn_iters=[2, 3, 5], em_steps=[5, 10],
                       w_image=[0.25, 0.5], w_year=[0.75, 1.0, 1.5], year_min_sd=[25.0, 40.0])),
}

def run(stage, configs=None):
    ns = harness.load(WORK, text_cache=CACHE)
    rows = []
    t0 = time.time()
    for cfg in (configs or STAGES[stage]):
        full = {**BASE, **cfg}
        r = harness.val_scores(ns, full)
        rows.append({**cfg, "mean": np.mean(r), "std": np.std(r, ddof=1), "min": np.min(r),
                     **{f"s{s}": v for s, v in zip(ns["SEEDS"], r)}})
        print(json.dumps(cfg), f"{np.mean(r):.2f} ± {np.std(r, ddof=1):.2f}", f"({time.time()-t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    out = ROOT / "results"; out.mkdir(exist_ok=True)
    df.to_csv(out / f"sweep_{stage}.csv", index=False)
    return df

if __name__ == "__main__":
    run(sys.argv[1])
