"""Probe 3 (Validation only): extra style descriptions for the weakest styles; stacked small knobs
with a leave-one-seed-out check (pick on 4 seeds, score the 5th)."""
import copy, itertools
import numpy as np, pandas as pd
from exp_v7 import *

EXTRA = {
    "Expressionism": ("a German Expressionist painting with bold black contours and harsh clashing colors",
                      "an expressionist portrait with a mask-like face and distorted features",
                      "an expressionist street or city scene with jagged angular forms",
                      "a raw expressive landscape with thick dark outlines and unnatural color"),
    "Post Impressionism": ("a still life built from small constructive parallel brushstrokes",
                           "a landscape with swirling thick impasto brushwork",
                           "a scene with flat areas of bold color and dark outlines",
                           "a decorative Nabis-style interior with flat patterned color"),
    "Impressionism": ("a sunlit garden painted with short dabs of color",
                      "a river scene with shimmering reflections in broken brushstrokes",
                      "a snowy village street painted outdoors in soft light",
                      "a figure in soft daylight painted with loose feathery strokes"),
}
base_text = copy.deepcopy(ns["TEAM_TEXT"])
names = list(EXTRA)
emb = ns["encode_texts"]([f"An image of {d}." for n in names for d in EXTRA[n]], cache_key="v7_extra_descriptions")
emb16 = emb.astype(np.float16).astype(np.float32)
rows = []


def run(cfg, text):
    ns["TEAM_TEXT"] = text
    try:
        return [ns["team_refine"](*pool_args(s)[1], cfg, stages=("v6",))["v6"] for s in SEEDS]
    finally:
        ns["TEAM_TEXT"] = base_text


ref = run(CFG, base_text)
report("V6 (reference)", score(ref), rows)
for which in [["Expressionism"], ["Post Impressionism"], ["Impressionism"], names]:
    t = copy.deepcopy(base_text)
    sel = np.concatenate([np.arange(4) + 4 * names.index(n) for n in which])
    t["prompt"] = np.concatenate([t["prompt"], emb16[sel]])
    t["prompt_style"] = np.concatenate([t["prompt_style"], np.repeat(which, 4)])
    report(f"T extra descriptions: {', '.join(which)}", score(run(CFG, t)), rows)

# stacked knobs: artist weight x artist-level prior shift, then leave-one-seed-out
grid = {}
for aw, beta in itertools.product([2.0, 2.5, 3.0], [0.0, 0.3, 0.6]):
    c = copy.deepcopy(CFG)
    for m in c["v2"]["members"]:
        m["config"]["artist"] = aw
    out = []
    for s, Q in zip(SEEDS, run(c, base_text)):
        idx, _ = pool_args(s)
        _, g = np.unique(DATA["artist"][idx], return_inverse=True)
        A = np.zeros((g.max() + 1, 15)); np.add.at(A, g, Q); A /= np.bincount(g)[:, None]
        out.append(Q * A.mean(0) ** beta)
    grid[(aw, beta)] = score(out)
    report(f"S artist={aw}, artist-level prior beta={beta}", grid[(aw, beta)], rows)
keys = list(grid); vals = np.array([grid[k] for k in keys])
loso = []
for j in range(5):
    keep = [i for i in range(5) if i != j]
    best = int(np.argmax(vals[:, keep].mean(1)))
    loso.append((keys[best], vals[best, j] - V6_REF[j]))
print("leave-one-seed-out picks and held-out gain vs V6:", [(k, round(d, 3)) for k, d in loso])
print("LOSO mean held-out gain:", round(np.mean([d for _, d in loso]), 3))
pd.DataFrame(rows).to_csv(ROOT / "results" / "v7_probe3.csv", index=False)
