exec(open(r"C:\Users\UOS\AppData\Local\Temp\claude\e9745c7d9cc8e818\640aecb1-43d1-43b0-bb4e-18574eab0b01\scratchpad\ex.py").read())
def lse_concepts(X, scale=100.0):
    sim = scale * X @ CE.T
    out = np.zeros((len(X), C))
    for c in range(C):
        m = sim[:, CO == c]; mx = m.max(1)
        out[:, c] = np.log(np.exp(m - mx[:, None]).mean(1)) + mx
    return out
def norm(v): return v / np.linalg.norm(v, axis=-1, keepdims=True)

def method(S, X, idx, w_con=0.5, w_art=5.0, balance=1, n_em=0, kappa=30.0, w_img=1.0, art_in_em=True, art_mode="prob", lam=1.0):
    Z0 = np.log(S + 1e-12) + w_con * lse_concepts(X)
    Z = Z0.copy()
    def art(Z):
        if w_art == 0: return Z
        if art_mode == "prob":
            M,_ = artist_mean(softmax(Z), idx); return Z + w_art * np.log(M + 1e-12)
        M,_ = artist_mean(Z, idx); return Z + w_art * M
    Q = softmax(art(Z))
    if balance: Q = sinkhorn(Q, iters=balance)
    for t in range(n_em):
        mu = norm(Q.T @ X)                      # class prototypes in image space
        Zi = kappa * X @ mu.T
        Z = lam * Z0 + w_img * Zi
        Q = softmax(art(Z) if art_in_em else Z)
        if balance: Q = sinkhorn(Q, iters=balance)
    return Q
import itertools
for n_em, kappa, w_img, lam in itertools.product([3, 10], [20, 50], [0.5, 1.0], [1.0]):
    m, sd, r = ev(method, w_con=0.5, w_art=5, balance=3, n_em=n_em, kappa=kappa, w_img=w_img, lam=lam)
    print(f"em {n_em} kappa {kappa} wimg {w_img}: {m:.2f} ± {sd:.2f}", flush=True)
