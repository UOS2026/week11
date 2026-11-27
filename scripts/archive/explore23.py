import sys; sys.path.insert(0, r"C:\Users\UOS\school\AILab\week11\scripts")
import numpy as np, harness
ns = harness.load(r"C:\Users\UOS\school\AILab\week11\work", text_cache=r"C:\Users\UOS\school\AILab\week11\text_cache\my_text_embeddings.npz")
D = ns["DATA"]; C = ns["NUM_CLASSES"]; L = ns["LABELS"]; bacc = ns["balanced_accuracy"]; sm = ns["softmax"]
norm = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
z = np.load(r"C:\Users\UOS\AppData\Local\Temp\claude\e9745c7d9cc8e818\640aecb1-43d1-43b0-bb4e-18574eab0b01\scratchpad\prompt_embs.npz")
E, E2 = z["E"], z["E2"]; own = D["concept_owner"]
Ed = np.stack([norm(norm(E2[own == c]).mean(0)) for c in range(C)])
TS = {"given": D["class_text_embeddings"], "t18": norm(E.mean(0)), "dclip": Ed, "given+dclip": norm(D["class_text_embeddings"] + Ed),
      "t18+dclip": norm(norm(E.mean(0)) + Ed)}
for name, Tc in TS.items():
    for wc in [0.0, 0.25]:
        r = []
        for s in ns["SEEDS"]:
            idx = ns["SPLITS"][s]["val"]; X = D["image_embeddings"][idx]
            S = sm(100 * X @ Tc.T)
            F = ns["custom_refine"](S, X, f"val_{s}", dict(w_concept=wc))
            r.append(100 * bacc(F.argmax(1), L[idx]))
        print(f"{name:12s} w_con {wc}: {np.mean(r):.2f} ± {np.std(r, ddof=1):.2f}", np.round(r, 1), flush=True)
