exec(open(r"C:\Users\UOS\AppData\Local\Temp\claude\e9745c7d9cc8e818\640aecb1-43d1-43b0-bb4e-18574eab0b01\scratchpad\ex.py").read())
import itertools
GRID = np.arange(1200, 2031, 1.0)
def year_loglik(Q, yv, has, model="gauss", min_sd=25.0, bw=10.0, floor=1e-3):
    wq = Q[has]; yy = yv[has]
    if model == "gauss":
        m = (wq * yy[:, None]).sum(0) / wq.sum(0)
        sd = np.sqrt((wq * (yy[:, None] - m) ** 2).sum(0) / wq.sum(0)); sd = np.maximum(sd, min_sd)
        ll = -0.5 * ((yv[:, None] - m) / sd) ** 2 - np.log(sd)
    else:  # weighted KDE on a yearly grid, mixed with a flat floor
        yi = np.clip(np.round(yy).astype(int) - 1200, 0, len(GRID) - 1)
        H = np.zeros((len(GRID), Q.shape[1])); np.add.at(H, yi, wq)
        ker = np.exp(-0.5 * (np.arange(-60, 61) / bw) ** 2)
        from scipy.signal import fftconvolve
        H = np.stack([np.convolve(H[:, c], ker, mode="same") for c in range(H.shape[1])], 1)
        H = H / H.sum(0, keepdims=True)
        H = (1 - floor) * H + floor / len(GRID)
        ll = np.log(H[np.clip(np.round(yv).astype(int) - 1200, 0, len(GRID) - 1)])
    ll = ll - ll.max(1, keepdims=True)
    return ll
def method(S, X, idx, w_con=0.25, w_art=3.0, bal=3, n_em=5, kappa=20.0, w_img=0.5, w_year=1.0, year_model="gauss",
           min_sd=25.0, bw=10.0, floor=1e-3, extra=None, w_extra=0.0, year_src="fill"):
    Z0 = np.log(S + 1e-12) + w_con * lse_concepts(X)
    if extra is not None and w_extra: Z0 = Z0 + w_extra * extra
    own, fill, inv, ng = artist_years(idx)
    yv = fill if year_src == "fill" else own; has = yv > 0
    cnt = np.bincount(inv, minlength=ng).astype(float)
    def post(Z):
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
            ll = year_loglik(Q, yv, has, year_model, min_sd, bw, floor)
            Z[has] += w_year * ll[has]
        Q = post(Z)
    return Q
