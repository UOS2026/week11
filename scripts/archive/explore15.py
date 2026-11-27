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
    sl = styled_logits(X, idx); tt = styled_tt(idx)
    print(s, "styled img alone", round(100*bacc(sl.argmax(1), y),1), "| styled tt alone", round(100*bacc(tt.argmax(1), y),1),
          "| styled - by-artist-centered", round(100*bacc((sl - sl.mean(1,keepdims=True)).argmax(1), y),1), "| vanilla", round(100*bacc(S.argmax(1), y),1))
