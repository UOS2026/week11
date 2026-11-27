exec(open(r"C:\Users\UOS\AppData\Local\Temp\claude\e9745c7d9cc8e818\640aecb1-43d1-43b0-bb4e-18574eab0b01\scratchpad\m2.py").read())
print("ref:", ev(method)[:2], flush=True)
for wk, k in itertools.product([0.5, 1.0, 2.0], [10, 20]):
    m, sd, r = ev(method, w_knn=wk, k=k); print(f"knn w {wk} k {k}: {m:.2f} ± {sd:.2f}", flush=True)
for wa in [2, 3, 8]:
    m, sd, r = ev(method, w_art=wa); print(f"art {wa}: {m:.2f} ± {sd:.2f}", flush=True)
for bal in [1, 10, 0]:
    m, sd, r = ev(method, bal=bal); print(f"bal {bal}: {m:.2f} ± {sd:.2f}", flush=True)
for ne in [2, 10, 20]:
    m, sd, r = ev(method, n_em=ne); print(f"n_em {ne}: {m:.2f} ± {sd:.2f}", flush=True)
