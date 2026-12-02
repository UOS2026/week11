"""Probe 2 (Validation only): ensemble with soyeon's EM, artist weight and EM steps in V2."""
import copy, json
import numpy as np, pandas as pd
from exp_v7 import *

# soyeon's earlier method in its own namespace (same DATA/SPLITS)
sy = dict(ns)
exec(open(HERE / "soyeon_v1" / "meta_code.py", encoding="utf-8").read(), sy)
exec(open(HERE / "soyeon_v1" / "refine_code.py", encoding="utf-8").read(), sy)
sy_cfg = json.load(open(ROOT / "final" / "soyeon_v1" / "final_config.json", encoding="utf-8"))
rows = []
v6, so, v2 = {}, {}, {}
for s in SEEDS:
    idx, a = pool_args(s)
    out = ns["team_refine"](*a, CFG, stages=("v6",))
    v6[s], v2[s] = out["v6"], out["v2"]
    so[s] = sy["custom_refine"](a[0], a[1], f"val_{s}", sy_cfg)
report("V6 (reference)", score([v6[s] for s in SEEDS]), rows)
report("soyeon alone", score([so[s] for s in SEEDS]), rows)
for w in [0.1, 0.2, 0.3, 0.4, 0.5]:
    report(f"C prob-average V6 + soyeon w={w}", score([(1 - w) * v6[s] + w * so[s] for s in SEEDS]), rows)
for w in [0.1, 0.2, 0.3]:
    report(f"C log-average V6 + soyeon w={w}", score([np.exp((1 - w) * np.log(v6[s] + 1e-9) + w * np.log(so[s] + 1e-9)) for s in SEEDS]), rows)
for aw in [2.0, 2.5, 3.5, 4.0, 5.0]:
    c = copy.deepcopy(CFG); c["v2"]["members"][0]["config"]["artist"] = aw; c["v2"]["members"][1]["config"]["artist"] = aw
    report(f"D V2 artist weight={aw}", score([ns["team_refine"](*pool_args(s)[1], c, stages=("v6",))["v6"] for s in SEEDS]), rows)
for em in [3, 8, 12]:
    c = copy.deepcopy(CFG)
    for m in c["v2"]["members"]:
        m["config"]["em"] = em
    report(f"E V2 em steps={em}", score([ns["team_refine"](*pool_args(s)[1], c, stages=("v6",))["v6"] for s in SEEDS]), rows)
pd.DataFrame(rows).to_csv(ROOT / "results" / "v7_probe2.csv", index=False)
