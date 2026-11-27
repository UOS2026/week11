import sys; sys.path.insert(0, r"C:\Users\UOS\school\AILab\week11\scripts")
import numpy as np, harness
ns = harness.load(r"C:\Users\UOS\school\AILab\week11\work", text_cache=r"C:\Users\UOS\school\AILab\week11\text_cache\my_text_embeddings.npz")
D = ns["DATA"]; T = D["class_text_embeddings"]; TE = ns["TITLE_EMB"]; L = ns["LABELS"]
bacc = ns["balanced_accuracy"]
# (a) text-text title vs class prompt, alone
for seed in ns["SEEDS"]:
    idx = ns["SPLITS"][seed]["val"]
    tt = TE[idx] @ T.T
    ttz = (tt - tt.mean(0)) / tt.std(0)          # per-class standardization over the pool
    print(seed, "title-text alone", round(100*bacc(tt.argmax(1), L[idx]),1), "| col-standardized", round(100*bacc(ttz.argmax(1), L[idx]),1))
# (b) title kNN graph: how often do title-neighbours share the style (analysis)
for seed in [42]:
    idx = ns["SPLITS"][seed]["val"]; y = L[idx]; a = D["artist"][idx]
    E = TE[idx]; sim = E @ E.T; np.fill_diagonal(sim, -1)
    same_art = a[:, None] == a[None, :]
    sim_x = np.where(same_art, -1, sim)
    nb = np.argsort(-sim_x, 1)[:, :10]
    print("title 10-NN (other artists) same style:", (y[nb] == y[:, None]).mean())
    X = D["image_embeddings"][idx]; si = X @ X.T; np.fill_diagonal(si, -1); si = np.where(same_art, -1, si)
    nb2 = np.argsort(-si, 1)[:, :10]
    print("image 10-NN (other artists) same style:", (y[nb2] == y[:, None]).mean())
