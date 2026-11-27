exec(open(r"C:\Users\UOS\AppData\Local\Temp\claude\e9745c7d9cc8e818\640aecb1-43d1-43b0-bb4e-18574eab0b01\scratchpad\m3.py").read())
print("gauss ref", ev(method)[:2], flush=True)
for bw, fl, wy in itertools.product([5, 10, 20], [1e-3, 1e-2], [0.5, 1.0]):
    m, sd, r = ev(method, year_model="kde", bw=bw, floor=fl, w_year=wy); print(f"kde bw {bw} floor {fl} wy {wy}: {m:.2f} ± {sd:.2f}", flush=True)
