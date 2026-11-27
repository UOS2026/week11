exec(open(r"C:\Users\UOS\AppData\Local\Temp\claude\e9745c7d9cc8e818\640aecb1-43d1-43b0-bb4e-18574eab0b01\scratchpad\ex.py").read())
import itertools
KNN = {}
def knnP(idx, X, k):
    key = (len(idx), int(idx[0]), k)
    if key not in KNN:
        W = ns["knn_graph"](X, k); W = W.maximum(W.T) if False else W
        KNN[key] = ns["row_normalize"](W)
    return KNN[key]
def method(S, X, idx, w_con=0.5, w_art=5.0, bal=3, n_em=5, kappa=20.0, w_img=0.5, w_year=1.0, min_sd=25.0, tau=1.0,
           w_knn=0.0, k=10, extra=None, w_extra=0.0, art_extra=None, w_art_extra=0.0):
    Z0 = (np.log(S + 1e-12) + w_con * lse_concepts(X)) / tau
    if extra is not None and w_extra: Z0 = Z0 + w_extra * extra
    own, fill, inv, ng = artist_years(idx)
    if art_extra is not None and w_art_extra: Z0 = Z0 + w_art_extra * art_extra
    yv = fill; has = yv > 0
    cnt = np.bincount(inv, minlength=ng).astype(float)
    P = knnP(idx, X, k) if w_knn else None
    def post(Z):
        if w_knn:
            Z = Z + w_knn * np.log(P @ softmax(Z) + 1e-12)
        if w_art:
            Pr = softmax(Z); M = group_mean(Pr, inv, ng) / cnt[:, None]
            Z = Z + w_art * np.log(M[inv] + 1e-12)
        Q = softmax(Z)
        return sinkhorn(Q, iters=bal) if bal else Q
    Q = post(Z0)
    for t in range(n_em):
        Z = Z0.copy()
        if w_img:
            mu = norm(Q.T @ X); Z = Z + w_img * kappa * X @ mu.T
        if w_year:
            wq = Q[has]; yy = yv[has]
            m = (wq * yy[:, None]).sum(0) / wq.sum(0)
            sd = np.sqrt((wq * (yy[:, None] - m) ** 2).sum(0) / wq.sum(0)); sd = np.maximum(sd, min_sd)
            ll = -0.5 * ((yv[:, None] - m) / sd) ** 2 - np.log(sd); ll -= ll.max(1, keepdims=True)
            Z[has] += w_year * ll[has]
        Q = post(Z)
    return Q
