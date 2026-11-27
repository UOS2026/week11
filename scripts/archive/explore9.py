exec(open(r"C:\Users\UOS\AppData\Local\Temp\claude\e9745c7d9cc8e818\640aecb1-43d1-43b0-bb4e-18574eab0b01\scratchpad\ex.py").read())
import itertools
def method(S, X, idx, w_con=0.5, w_art=5.0, bal=3, n_em=5, kappa=20.0, w_img=0.5, w_year=1.0, year_mode="fill", min_sd=10.0, tau=1.0):
    Z0 = (np.log(S + 1e-12) + w_con * lse_concepts(X)) / tau
    own, fill, inv, ng = artist_years(idx)
    yv = fill if year_mode == "fill" else own
    has = yv > 0
    cnt = np.bincount(inv, minlength=ng).astype(float)
    def post(Z):
        if w_art:
            P = softmax(Z); M = group_mean(P, inv, ng) / cnt[:, None]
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
            sd = np.sqrt((wq * (yy[:, None] - m) ** 2).sum(0) / wq.sum(0))
            sd = np.maximum(sd, min_sd)
            ll = -0.5 * ((yv[:, None] - m) / sd) ** 2 - np.log(sd)
            ll -= ll.max(1, keepdims=True)
            Z[has] += w_year * ll[has]
        Q = post(Z)
    return Q
print("ref (no year):", ev(method, w_year=0)[:2])
for wy, mode, msd in itertools.product([0.5, 1.0, 2.0], ["fill", "own"], [10, 25]):
    m, sd, r = ev(method, w_year=wy, year_mode=mode, min_sd=msd)
    print(f"year w {wy} {mode} minsd {msd}: {m:.2f} ± {sd:.2f}", flush=True)
