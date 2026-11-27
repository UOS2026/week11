exec(open(r"C:\Users\UOS\AppData\Local\Temp\claude\e9745c7d9cc8e818\640aecb1-43d1-43b0-bb4e-18574eab0b01\scratchpad\m2.py").read())
z = np.load(r"C:\Users\UOS\AppData\Local\Temp\claude\e9745c7d9cc8e818\640aecb1-43d1-43b0-bb4e-18574eab0b01\scratchpad\work\results\clip_refinement_w11\my_text_embeddings.npz")
ARTISTS = np.unique(D["artist"]); E_by = z["artist_by_000"].astype(np.float32)
assert len(E_by) == len(ARTISTS)
pos = {a: i for i, a in enumerate(ARTISTS)}
art_tt = E_by @ T.T          # text-text cosine [n_artists, C]
print("tt cos range", art_tt.min(), art_tt.max(), art_tt.std(1).mean())
def art_feat(idx, mode="z"):
    v = art_tt[[pos[a] for a in A[idx]]]
    if mode == "z": v = (v - v.mean(1, keepdims=True)) / v.std(1, keepdims=True)
    return v
# alone, artist-level text prior accuracy
for s, idx, X, S, y in pools():
    print(s, "artist text prior alone bAcc", round(100*bacc(art_feat(idx).argmax(1), y),1))
for w in [0.5, 1, 2, 4]:
    m, sd, r = ev(lambda S,X,idx,w=w: method(S,X,idx, art_extra=art_feat(idx), w_art_extra=w)); print(f"artist tt z w {w}: {m:.2f} ± {sd:.2f}", [round(v,1) for v in r], flush=True)
