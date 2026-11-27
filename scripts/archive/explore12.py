exec(open(r"C:\Users\UOS\AppData\Local\Temp\claude\e9745c7d9cc8e818\640aecb1-43d1-43b0-bb4e-18574eab0b01\scratchpad\m2.py").read())
_sk = sinkhorn
for gamma in [0.0, 0.25, 0.5]:
    def sinkhorn(P, iters=50, target=None, power=1.0, gamma=gamma):
        n, c = P.shape
        # estimate prior with EM-free proxy: column mean of P, then flatten by gamma
        pri = P.mean(0) ** gamma; pri /= pri.sum()
        return _sk(P, iters=iters, target=pri)
    m, sd, r = ev(method); print(f"gamma {gamma}: {m:.2f} ± {sd:.2f}", [round(v,1) for v in r], flush=True)
