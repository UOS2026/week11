import sys; sys.path.insert(0, r"C:\Users\UOS\school\AILab\week11\scripts")
import numpy as np, harness, itertools
ns = harness.load(r"C:\Users\UOS\school\AILab\week11\work", text_cache=r"C:\Users\UOS\school\AILab\week11\text_cache\my_text_embeddings.npz")
D = ns["DATA"]; L = ns["LABELS"]; bacc = ns["balanced_accuracy"]; softmax = ns["softmax"]; SPL = ns["SPLITS"]; TY = ns["TITLE_YEAR"]
def unit(v): return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
def refine(scores, X, idx, w_concept=0.25, w_artist=3.0, sk=3, em=5, kappa=20.0, w_image=0.5, w_year=1.0, min_sd=25.0,
           year_unit="image", proto_unit="image", sk_unit="image"):
    n, C = scores.shape; eps = 1e-12
    Z0 = np.log(np.clip(scores, eps, None))
    sim = 100 * X @ D["concept_embeddings"].T; owner = D["concept_owner"]
    Zc = np.zeros((n, C))
    for c in range(C):
        s = sim[:, owner == c]; top = s.max(1, keepdims=True); Zc[:, c] = (top + np.log(np.exp(s - top).mean(1, keepdims=True))).ravel()
    Z0 = Z0 + w_concept * Zc
    _, g = np.unique(D["artist"][idx], return_inverse=True); G = g.max() + 1; gs = np.bincount(g, minlength=G).astype(float)
    year = TY[idx].astype(float); ay = np.full(G, np.nan)
    for k in range(G):
        d = year[(g == k) & (year > 0)]
        if len(d): ay[k] = np.median(d)
    year = np.where(year > 0, year, ay[g]); has = np.isfinite(year) & (year > 0)
    w_img_unit = 1.0 / gs[g] if proto_unit == "artist" else np.ones(n)
    def sinkhorn(Q):
        wt = (1.0 / gs[g])[:, None] if sk_unit == "artist" else 1.0
        target = (Q * wt).sum() / C
        for _ in range(sk):
            Q = Q / (Q * wt).sum(0, keepdims=True) * target; Q = Q / Q.sum(1, keepdims=True)
        return Q
    def pool(Z):
        P = softmax(Z); M = np.zeros((G, C)); np.add.at(M, g, P); M /= gs[:, None]
        Z = Z + w_artist * np.log(M[g] + eps); return sinkhorn(softmax(Z))
    Q = pool(Z0)
    for _ in range(em):
        Z = Z0.copy()
        Z += w_image * kappa * X @ unit((Q * w_img_unit[:, None]).T @ X).T
        if year_unit == "artist":
            M = np.zeros((G, C)); np.add.at(M, g, Q); M /= gs[:, None]
            ok = np.isfinite(ay); w, yv = M[ok], ay[ok]
        else:
            w, yv = Q[has], year[has]
        mean = (w * yv[:, None]).sum(0) / w.sum(0); sd = np.maximum(np.sqrt((w * (yv[:, None] - mean) ** 2).sum(0) / w.sum(0)), min_sd)
        ll = -0.5 * ((year[has, None] - mean) / sd) ** 2 - np.log(sd); Z[has] += w_year * (ll - ll.max(1, keepdims=True))
        Q = pool(Z)
    return Q
def ev(**kw):
    r = []
    for s in ns["SEEDS"]:
        idx = SPL[s]["val"]; F = refine(D["zero_shot_scores"][idx], D["image_embeddings"][idx], idx, **kw); r.append(100 * bacc(F.argmax(1), L[idx]))
    return np.mean(r), np.std(r, ddof=1), np.min(r)
print("ref", ev())
for yu, pu, su in itertools.product(["image", "artist"], ["image", "artist"], ["image", "artist"]):
    print(yu, pu, su, np.round(ev(year_unit=yu, proto_unit=pu, sk_unit=su), 2), flush=True)
