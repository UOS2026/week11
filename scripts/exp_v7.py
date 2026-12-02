"""V7 probes on top of the V6 pipeline — Validation only (never touches Test).

Decision rule fixed before running anything (2026-12-02):
  switch the submission only if a single shared config beats V6 by >= +0.30 pp on the
  5-seed Validation mean AND improves at least 4 of 5 seeds.
"""
import copy, json, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness  # noqa: E402

ROOT = HERE.parent
ns = harness.load(ROOT / "work" / "val_check")
CFG = json.load(open(ROOT / "final" / "team_v6" / "final_config.json", encoding="utf-8"))
SEEDS, SPLITS, DATA, LABELS = ns["SEEDS"], ns["SPLITS"], ns["DATA"], ns["LABELS"]
bacc = ns["balanced_accuracy"]


def pool_args(seed):
    idx = SPLITS[seed]["val"]
    return idx, (DATA["zero_shot_scores"][idx], DATA["image_embeddings"][idx],
                 DATA["artist"][idx].astype(str), DATA["image_filename"][idx])


def score(per_seed_probs):
    return np.array([100 * bacc(P.argmax(1), LABELS[SPLITS[s]["val"]]) for s, P in zip(SEEDS, per_seed_probs)])


V6_REF = np.array([68.92981707625519, 70.90483371213867, 67.98878198533428, 71.11107470138339, 70.6772386614513])


def report(name, vals, rows):
    d = vals - V6_REF
    rows.append({"probe": name, **{f"s{s}": round(v, 3) for s, v in zip(SEEDS, vals)},
                 "mean": round(vals.mean(), 3), "vs V6": round(d.mean(), 3), "seeds up": int((d > 1e-9).sum()),
                 "min": round(vals.min(), 3)})
    print(f"{name:55s} {vals.mean():.3f}  {d.mean():+.3f}  up {int((d > 1e-9).sum())}/5", flush=True)
