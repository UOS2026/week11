exec(open(r"C:\Users\UOS\AppData\Local\Temp\claude\e9745c7d9cc8e818\640aecb1-43d1-43b0-bb4e-18574eab0b01\scratchpad\m2.py").read())
z = np.load(r"C:\Users\UOS\AppData\Local\Temp\claude\e9745c7d9cc8e818\640aecb1-43d1-43b0-bb4e-18574eab0b01\scratchpad\work\results\clip_refinement_w11\my_text_embeddings.npz")
ARTISTS = np.unique(D["artist"]); pos = {a: i for i, a in enumerate(ARTISTS)}
E_st = np.concatenate([z[f"artist_style_{j:03d}"] for j in range(10)]).astype(np.float32).reshape(len(ARTISTS), C, 512)
E_by = z["artist_by_000"].astype(np.float32)
def styled_logits(X, idx):
    ai = np.array([pos[a] for a in A[idx]])
    return 100 * np.einsum("nd,ncd->nc", X, E_st[ai])
def styled_tt(idx):   # text-text: which style word keeps the artist prompt closest to itself
    ai = np.array([pos[a] for a in A[idx]])
    return np.einsum("nd,ncd->nc", E_by[ai], E_st[ai])
for s, idx, X, S, y in pools():
print("ref", ev(method, w_con=0.25, w_img=0.5, w_art=3)[:2])
for w in [0.1, 0.25, 0.5]:
    m, sd, r = ev(lambda S,X,idx,w=w: method(S,X,idx, w_con=0.25, w_img=0.5, w_art=3, extra=styled_logits(X, idx), w_extra=w)); print(f"+styled w {w}: {m:.2f} ± {sd:.2f}", flush=True)
    m, sd, r = ev(lambda S,X,idx,w=w: method(S,X,idx, w_con=0.25, w_img=0.5, w_art=3, extra=styled_logits(X, idx) - np.log(S+1e-12), w_extra=w)); print(f"+styled-base w {w}: {m:.2f} ± {sd:.2f}", flush=True)
