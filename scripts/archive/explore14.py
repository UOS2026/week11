exec(open(r"C:\Users\UOS\AppData\Local\Temp\claude\e9745c7d9cc8e818\640aecb1-43d1-43b0-bb4e-18574eab0b01\scratchpad\m2.py").read())
import time
t0=time.time()
rows=[]
for wc, wi, kap, wy, wa in itertools.product([0.25, 0.5, 1.0], [0.25, 0.5, 1.0], [20], [0.5, 1.0], [3, 5]):
    m, sd, r = ev(method, w_con=wc, w_img=wi, kappa=kap, w_year=wy, w_art=wa)
    rows.append(dict(w_con=wc, w_img=wi, w_year=wy, w_art=wa, mean=m, sd=sd, min=min(r)))
df = pd.DataFrame(rows).sort_values("mean", ascending=False)
print(df.head(12).round(2).to_string(), time.time()-t0)
