import sys
sys.path.insert(0, r"C:\Users\UOS\school\AILab\week11\scripts")
import lab, numpy as np, pandas as pd
ns = lab.load(r"C:\Users\UOS\AppData\Local\Temp\claude\e9745c7d9cc8e818\640aecb1-43d1-43b0-bb4e-18574eab0b01\scratchpad\work")
D = ns["DATA"]; L = ns["LABELS"]; SPL = ns["SPLITS"]; C = ns["NUM_CLASSES"]; CN=ns["CLASS_NAMES"]
bacc = ns["balanced_accuracy"]; softmax = ns["softmax"]
A = D["artist"]
# artist purity on val pools (analysis only)
for s in ns["SEEDS"]:
    idx = SPL[s]["val"]; y = L[idx]; a = A[idx]
    df = pd.DataFrame({"a": a, "y": y})
    g = df.groupby("a")["y"]
    purity = (g.agg(lambda v: np.bincount(v).max()).sum()) / len(df)
    sizes = g.size()
    # oracle: majority label per artist
    print(f"seed {s}: artists {len(sizes)}, median works/artist {sizes.median():.0f}, min {sizes.min()}, max {sizes.max()}, purity {purity:.3f}")
    print("   val class counts:", np.bincount(y, minlength=C))
# vanilla confusion summary on seed 42
idx = SPL[42]["val"]; y=L[idx]; S = D["zero_shot_scores"][idx]; p = S.argmax(1)
print("pred counts:", np.bincount(p, minlength=C))
print("per-class recall:", [round(float((p[y==c]==c).mean()),2) for c in range(C)])
print("logit scale guess: score range", S.min(), S.max(), "std", S.std())
X = D["image_embeddings"][idx]; T = D["class_text_embeddings"]
cos = X @ T.T
print("ratio scores/cos:", (S/cos).mean(), (S/cos).std())
