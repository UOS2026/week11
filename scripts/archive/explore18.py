exec(open(r"C:\Users\UOS\AppData\Local\Temp\claude\e9745c7d9cc8e818\640aecb1-43d1-43b0-bb4e-18574eab0b01\scratchpad\m3.py").read())
def zs(X, center_img=False, center_txt=False, scale=100.0):
    Xc = norm(X - X.mean(0)) if center_img else X
    Tc = norm(T - T.mean(0)) if center_txt else T
    return scale * Xc @ Tc.T
for ci, ct in [(0,0),(1,0),(0,1),(1,1)]:
    r = [100*bacc(zs(X, ci, ct).argmax(1), y) for s, idx, X, S, y in pools()]
    print("zero-shot center img", ci, "txt", ct, round(np.mean(r),2))
# method with centered zero-shot logits replacing log S
_m = method
for ci, ct, sc in [(1,0,100),(1,0,50),(1,1,50),(1,1,100)]:
    def f(S, X, idx, ci=ci, ct=ct, sc=sc):
        Snew = softmax(zs(X, ci, ct, sc)); return _m(Snew, X, idx)
    m, sd, r = ev(f); print(f"method on centered zs img{ci} txt{ct} scale {sc}: {m:.2f} ± {sd:.2f}", flush=True)
