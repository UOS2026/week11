exec(open(r"C:\Users\UOS\AppData\Local\Temp\claude\e9745c7d9cc8e818\640aecb1-43d1-43b0-bb4e-18574eab0b01\scratchpad\m3.py").read())
def method2(S, X, idx, w_con=0.25, w_art=3.0, bal=3, n_em=5, kappa=20.0, w_img=0.5, w_year=1.0, min_sd=25.0,
            ak=0, a_alpha=0.5, a_pow=1.0):
    Z0 = np.log(S + 1e-12) + w_con * lse_concepts(X)
    own, fill, inv, ng = artist_years(idx); yv = fill; has = yv > 0
    cnt = np.bincount(inv, minlength=ng).astype(float)
    if ak:
        Xa = norm(group_mean(X, inv, ng))
        sim = Xa @ Xa.T; np.fill_diagonal(sim, -np.inf)
        nb = np.argsort(-sim, 1)[:, :ak]
        Wa = np.zeros((ng, ng)); rows = np.repeat(np.arange(ng), ak)
        Wa[rows, nb.ravel()] = np.clip(sim[rows, nb.ravel()], 0, None) ** a_pow
        Wa = Wa / Wa.sum(1, keepdims=True)
    def post(Z):
        Pr = softmax(Z); M = group_mean(Pr, inv, ng) / cnt[:, None]
        if ak: M = (1 - a_alpha) * M + a_alpha * (Wa @ M)
        Z = Z + w_art * np.log(M[inv] + 1e-12)
        return sinkhorn(softmax(Z), iters=bal)
    Q = post(Z0)
    for t in range(n_em):
        Z = Z0 + w_img * kappa * X @ norm(Q.T @ X).T
        ll = year_loglik(Q, yv, has, "gauss", min_sd); Z[has] += w_year * ll[has]
        Q = post(Z)
    return Q
print("ref", ev(method2)[:2], flush=True)
for ak, al in itertools.product([3, 5, 10], [0.2, 0.4, 0.6]):
    m, sd, r = ev(method2, ak=ak, a_alpha=al); print(f"artist-knn k {ak} alpha {al}: {m:.2f} ± {sd:.2f}", flush=True)
