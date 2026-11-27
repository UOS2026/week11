exec(open(r"C:\Users\UOS\AppData\Local\Temp\claude\e9745c7d9cc8e818\640aecb1-43d1-43b0-bb4e-18574eab0b01\scratchpad\m3.py").read())
for s, idx, X, S, y in pools():
    Q = method(S, X, idx); p = Q.argmax(1)
    a = A[idx]; codes, inv = np.unique(a, return_inverse=True)
    maj = np.array([np.bincount(y[inv == k], minlength=C).argmax() for k in range(len(codes))])
    pm = np.array([np.bincount(p[inv == k], minlength=C).argmax() for k in range(len(codes))])
    within_artist_const = np.mean([len(set(p[inv == k])) == 1 for k in range(len(codes))])
    oracle_art = maj[inv]
    print(s, f"bAcc {100*bacc(p,y):.1f} | artist-majority oracle bAcc {100*bacc(oracle_art,y):.1f} | artist-level acc {np.mean(pm==maj):.2f} "
          f"(weighted by images {np.mean(pm[inv]==maj[inv]):.2f}) | artists predicted constant {within_artist_const:.2f}")
