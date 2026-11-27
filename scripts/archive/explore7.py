exec(open(r"C:\Users\UOS\AppData\Local\Temp\claude\e9745c7d9cc8e818\640aecb1-43d1-43b0-bb4e-18574eab0b01\scratchpad\ex.py").read())
import re
# title / filename analysis (style folder stripped)
fn = D["image_filename"]
base = np.array([f.split("/", 1)[1] for f in fn])
print(base[:5])
# does artist slug appear at start of basename?
slug_ok = np.mean([b.split("_",1)[0].replace("-"," ") == a for b, a in zip(base, A)])
print("artist slug match frac", slug_ok)
titles = np.array([b.split("_",1)[1].rsplit(".",1)[0] if "_" in b else b for b in base])
print(titles[np.random.RandomState(0).choice(len(titles), 25)])
# artists spanning styles across whole dataset (analysis)
df = pd.DataFrame({"a": A, "y": L})
g = df.groupby("a")["y"].agg(lambda v: len(set(v)))
print("artists:", len(g), "multi-style artists:", (g>1).sum())
top = df.groupby("a").size().sort_values(ascending=False).head(15)
print(top)
# artist-mean embedding zero-shot accuracy at artist level (val seed 42), majority label as artist label
idx = SPL[42]["val"]; X = D["image_embeddings"][idx]; y = L[idx]; a = A[idx]
codes, inv = np.unique(a, return_inverse=True)
Xm = np.zeros((len(codes), 512)); np.add.at(Xm, inv, X); Xm /= np.linalg.norm(Xm, axis=1, keepdims=True)
ya = np.array([np.bincount(y[inv==k]).argmax() for k in range(len(codes))])
pa = (Xm @ T.T).argmax(1)
print("artist-level zero-shot acc (mean emb):", (pa==ya).mean(), "image-level bacc by propagating:", bacc(pa[inv], y))
