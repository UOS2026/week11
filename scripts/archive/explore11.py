exec(open(r"C:\Users\UOS\AppData\Local\Temp\claude\e9745c7d9cc8e818\640aecb1-43d1-43b0-bb4e-18574eab0b01\scratchpad\m2.py").read())
rec = []
for s, idx, X, S, y in pools():
    Q = method(S, X, idx); p = Q.argmax(1)
    rec.append([100*(p[y==c]==c).mean() for c in range(C)] + [100*bacc(p,y)])
    if s == 42:
        cm = pd.crosstab(pd.Series(y, name="true").map(lambda c: CN[c][:10]), pd.Series(p, name="pred").map(lambda c: CN[c][:6]))
        print(cm.to_string())
df = pd.DataFrame(rec, columns=[c[:12] for c in CN] + ["bAcc"], index=SEEDS).round(1)
print(df.T.to_string())
