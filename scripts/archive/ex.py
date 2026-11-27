import sys
sys.path.insert(0, r"C:\Users\UOS\school\AILab\week11\scripts")
import lab, numpy as np, pandas as pd
ns = lab.load(r"C:\Users\UOS\AppData\Local\Temp\claude\e9745c7d9cc8e818\640aecb1-43d1-43b0-bb4e-18574eab0b01\scratchpad\work")
D = ns["DATA"]; L = ns["LABELS"]; SPL = ns["SPLITS"]; C = ns["NUM_CLASSES"]; CN=ns["CLASS_NAMES"]
bacc = ns["balanced_accuracy"]; softmax = ns["softmax"]; SEEDS = ns["SEEDS"]
A = D["artist"]; T = D["class_text_embeddings"]; CE = D["concept_embeddings"]; CO = D["concept_owner"]

def pools(sub="val"):
    for s in SEEDS:
        idx = SPL[s][sub]
        yield s, idx, D["image_embeddings"][idx], D["zero_shot_scores"][idx], L[idx]

def ev(fn, sub="val", **kw):
    r = []
    for s, idx, X, S, y in pools(sub):
        F = fn(S, X, idx, **kw)
        r.append(100 * bacc(F.argmax(1), y))
    return np.mean(r), np.std(r, ddof=1), r

def artist_mean(Z, idx, include_self=True):
    a = A[idx]
    codes, inv = np.unique(a, return_inverse=True)
    sums = np.zeros((len(codes), Z.shape[1])); np.add.at(sums, inv, Z)
    cnt = np.bincount(inv).astype(float)
    if include_self:
        return sums[inv] / cnt[inv, None], cnt[inv]
    out = (sums[inv] - Z) / np.maximum(cnt[inv] - 1, 1)[:, None]
    return out, cnt[inv] - 1

def sinkhorn(P, iters=50, target=None, power=1.0):
    # balance columns toward target marginal
    n, c = P.shape
    Q = P ** power
    r = np.ones(n); cm = (np.full(c, n / c) if target is None else target * n)
    for _ in range(iters):
        Q = Q / Q.sum(0, keepdims=True) * cm
        Q = Q / Q.sum(1, keepdims=True)
    return Q
import re
_base = np.array([f.split("/", 1)[1] for f in D["image_filename"]])   # style folder dropped
TITLES = np.array([b.split("_", 1)[1].rsplit(".", 1)[0] if "_" in b else b.rsplit(".", 1)[0] for b in _base])
def _year(t):
    ys = [int(m) for m in re.findall(r"(?<!\d)(1[2-9]\d\d|20[0-2]\d)(?!\d)", t)]
    return ys[-1] if ys else -1
YEARS = np.array([_year(t) for t in TITLES], dtype=float)
def lse_concepts(X, scale=100.0):
    sim = scale * X @ CE.T
    out = np.zeros((len(X), C))
    for c in range(C):
        m = sim[:, CO == c]; mx = m.max(1)
        out[:, c] = np.log(np.exp(m - mx[:, None]).mean(1)) + mx
    return out
def norm(v): return v / np.linalg.norm(v, axis=-1, keepdims=True)
def group_mean(V, inv, ng):
    s = np.zeros((ng,) + V.shape[1:]); np.add.at(s, inv, V); return s
def artist_years(idx):
    a = A[idx]; y = YEARS[idx]
    codes, inv = np.unique(a, return_inverse=True)
    ay = np.full(len(codes), -1.0)
    for k in range(len(codes)):
        v = y[(inv == k) & (y > 0)]
        if len(v): ay[k] = np.median(v)
    own = y.copy()
    fill = np.where(own > 0, own, ay[inv])
    return own, fill, inv, len(codes)
