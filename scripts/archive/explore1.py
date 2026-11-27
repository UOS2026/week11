import sys, time
sys.path.insert(0, r"C:\Users\UOS\school\AILab\week11\scripts")
import lab, numpy as np, pandas as pd
ns = lab.load(r"C:\Users\UOS\AppData\Local\Temp\claude\e9745c7d9cc8e818\640aecb1-43d1-43b0-bb4e-18574eab0b01\scratchpad\work", quiet=False)
D = ns["DATA"]; L = ns["LABELS"]; SPL = ns["SPLITS"]
print(ns["CLASS_NAMES"])
print("class counts all:", np.bincount(L))
print("templates:", list(D["prompt_templates"]), list(D["prompt_class_names"]))
print("filenames:", D["image_filename"][:3], D["artist"][:3])
for s in ns["SEEDS"]:
    for lbl, cfg in ns["BASELINES"].items() if "BASELINES" in ns else []:
        pass
BASE = {"Vanilla CLIP": {}, "CGPR": dict(k=10, top_r=50, normalize_incidence=True, alpha=0.5, steps=1, beta=1.0)}
for lbl, cfg in BASE.items():
    for s in ns["SEEDS"]:
        r = ns["refine_and_save"](lbl, cfg, s, "val")
        print(lbl, s, round(100*r["Balanced Accuracy"], 2), round(r["Seconds"], 1))
print(pd.DataFrame(ns["CGPR_DIAGNOSTICS"]).T.round(2))
