exec(open(r"C:\Users\UOS\AppData\Local\Temp\claude\e9745c7d9cc8e818\640aecb1-43d1-43b0-bb4e-18574eab0b01\scratchpad\ex.py").read())
import re
fn = D["image_filename"]
base = np.array([f.split("/", 1)[1] for f in fn])
titles = np.array([b.split("_",1)[1].rsplit(".",1)[0] if "_" in b else b for b in base])
def year_of(t):
    ys = [int(m) for m in re.findall(r"(?<!\d)(1[2-9]\d\d|20[0-2]\d)(?!\d)", t)]
    return ys[-1] if ys else -1
yr = np.array([year_of(t) for t in titles])
print("has year:", (yr>0).mean())
for c in range(C):
    m = (L==c) & (yr>0)
    print(f"{CN[c]:24s} n={np.sum(L==c):5d} with year {m.sum()/max(1,(L==c).sum()):.2f}  q10/50/90 {np.percentile(yr[m],[10,50,90]) if m.any() else '-'}")
# artist-level: fraction of artists with at least one dated work
df = pd.DataFrame({"a":A, "y":yr})
print("artists with >=1 dated work:", (df.groupby('a')['y'].max()>0).mean())
