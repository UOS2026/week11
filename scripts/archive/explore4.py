exec(open(r"C:\Users\UOS\AppData\Local\Temp\claude\e9745c7d9cc8e818\640aecb1-43d1-43b0-bb4e-18574eab0b01\scratchpad\ex.py").read())
print("vanilla", ev(lambda S,X,idx: S)[:2])
# 1) artist aggregation of log-probs
for w in [0.5, 1, 2, 5, 1e3]:
    def f(S,X,idx,w=w):
        Z = np.log(S + 1e-12); M,_ = artist_mean(Z, idx); return Z + w*M
    print("artist logmean w", w, ev(f)[:2])
for w in [1, 5, 1e3]:
    def f(S,X,idx,w=w):
        M,_ = artist_mean(S, idx); return np.log(S+1e-12) + w*np.log(M+1e-12)
    print("artist probmean w", w, ev(f)[:2])
# 2) balancing
for it in [1, 3, 10, 50]:
    print("sinkhorn uniform it", it, ev(lambda S,X,idx,it=it: sinkhorn(S, iters=it))[:2])
for pw in [0.3, 0.5]:
    print("sinkhorn power", pw, ev(lambda S,X,idx,pw=pw: sinkhorn(S, iters=50, power=pw))[:2])
# 3) concept evidence
def concept_logits(X, agg="mean"):
    sim = 100 * X @ CE.T
    out = np.zeros((len(X), C))
    for c in range(C):
        m = sim[:, CO == c]
        out[:, c] = m.mean(1) if agg == "mean" else (np.log(np.exp(m - m.max(1, keepdims=True)).mean(1)) + m.max(1))
    return out
for w in [0.25, 0.5, 1, 2]:
    for agg in ["mean", "lse"]:
        print("concept", agg, w, ev(lambda S,X,idx,w=w,agg=agg: np.log(S+1e-12) + w*concept_logits(X, agg))[:2])
print("concept alone", ev(lambda S,X,idx: concept_logits(X))[:2])
