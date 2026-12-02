"""Probe 1 (Validation only): class-mass of the final prediction, V2 balance strength."""
import sys, copy
import numpy as np, pandas as pd
from exp_v7 import *

sp_softmax = ns["sp_softmax"]
cache = {}
for s in SEEDS:
    idx, a = pool_args(s)
    cache[s] = ns["team_refine"](*a, CFG, stages=("v6",))
rows = []
report("V6 (reference)", score([cache[s]["v6"] for s in SEEDS]), rows)

# A) prior shift on the V6 output: Q' ~ Q * mass^beta (label-free; beta>0 undoes balancing)
for beta in [-0.6, -0.3, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5]:
    out = []
    for s in SEEDS:
        Q = cache[s]["v6"]; m = Q.mean(0)
        out.append(Q * m ** beta)
    report(f"A prior shift beta={beta}", score(out), rows)

# A2) same at artist level: weight by the artist-pooled class mass
for beta in [0.3, 0.6, 1.0]:
    out = []
    for s in SEEDS:
        idx, _ = pool_args(s); Q = cache[s]["v6"]
        _, g = np.unique(DATA["artist"][idx], return_inverse=True)
        A = np.zeros((g.max() + 1, 15)); np.add.at(A, g, Q); A /= np.bincount(g)[:, None]
        out.append(Q * A.mean(0) ** beta)
    report(f"A2 artist-level prior shift beta={beta}", score(out), rows)

# B) balance strength inside V2 (members' balance exponent), full pipeline
for b in [0.5, 0.7, 0.85, 0.95]:
    c = copy.deepcopy(CFG)
    for m in c["v2"]["members"]:
        m["config"]["balance"] = b
    out = [ns["team_refine"](*pool_args(s)[1], c, stages=("v6",))["v6"] for s in SEEDS]
    report(f"B V2 balance={b}", score(out), rows)
pd.DataFrame(rows).to_csv(ROOT / "results" / "v7_probe1.csv", index=False)
