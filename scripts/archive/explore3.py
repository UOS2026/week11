import sys
sys.path.insert(0, r"C:\Users\UOS\school\AILab\week11\scripts")
import lab, numpy as np
ns = lab.load(r"C:\Users\UOS\AppData\Local\Temp\claude\e9745c7d9cc8e818\640aecb1-43d1-43b0-bb4e-18574eab0b01\scratchpad\work")
D = ns["DATA"]; S = D["zero_shot_scores"]; X = D["image_embeddings"]; T = D["class_text_embeddings"]
print("row sums:", S.sum(1)[:5], S.sum(1).min(), S.sum(1).max())
cos = X @ T.T
for s in [50, 100, 100.0]:
    P = ns["softmax"](s*cos)
    print(s, np.abs(P - S).max(), np.abs(P-S).mean())
ent = ns["entropy"](ns["softmax"](S)) / np.log(15)
print("CGPR gate u (entropy of softmax(prob)) quantiles:", np.quantile(ent, [0, .1, .5, .9, 1]))
ent2 = ns["entropy"](S) / np.log(15)
print("entropy of prob itself quantiles:", np.quantile(ent2, [0, .1, .5, .9, 1]))
print("argmax same as cos:", (cos.argmax(1) == S.argmax(1)).mean())
