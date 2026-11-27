import sys; sys.path.insert(0, r"C:\Users\UOS\school\AILab\week11\scripts")
import numpy as np, harness, shutil
ns = harness.load(r"C:\Users\UOS\school\AILab\week11\work", text_cache=r"C:\Users\UOS\school\AILab\week11\text_cache\my_text_embeddings.npz")
D = ns["DATA"]; C = ns["NUM_CLASSES"]; enc = ns["encode_texts"]
names = [str(n) for n in D["prompt_class_names"]]
TEMPL = ["a painting in the style of {}", "a {} painting", "an artwork in the style of {}", "{} style painting", "a famous {} artwork",
         "a {} style artwork", "{} art", "an example of {} art", "a painting from the {} movement", "a {} work of art",
         "a reproduction of a {} painting", "a {} oil painting", "a detail of a {} painting", "a {} masterpiece",
         "a canvas painted in the {} style", "fine art in the {} style", "a museum painting, {}", "{}"]
E = enc([t.format(n) for t in TEMPL for n in names], cache_key="templates18").reshape(len(TEMPL), C, -1)
ph = [str(p) for p in D["concept_phrases"]]; own = D["concept_owner"]
E2 = enc([f"a {names[own[i]]} painting with {ph[i]}" for i in range(len(ph))], cache_key="dclip150")
shutil.copy(r"C:\Users\UOS\school\AILab\week11\work\results\clip_refinement_w11\my_text_embeddings.npz", r"C:\Users\UOS\school\AILab\week11\text_cache\my_text_embeddings.npz")
np.savez(r"C:\Users\UOS\AppData\Local\Temp\claude\e9745c7d9cc8e818\640aecb1-43d1-43b0-bb4e-18574eab0b01\scratchpad\prompt_embs.npz", E=E, E2=E2)
L = ns["LABELS"]; bacc = ns["balanced_accuracy"]; norm = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
def vb(Tc):
    return np.mean([100*bacc((D["image_embeddings"][ns["SPLITS"][s]["val"]] @ Tc.T).argmax(1), L[ns["SPLITS"][s]["val"]]) for s in ns["SEEDS"]])
print("given 5 templates:", vb(D["class_text_embeddings"]))
print("first 5 re-encoded:", vb(norm(E[:5].mean(0))))
print("all 18:", vb(norm(E.mean(0))))
for j, t in enumerate(TEMPL): print(f"  single '{t}': {vb(norm(E[j])):.2f}")
Ed = np.stack([norm(norm(E2[own == c]).mean(0)) for c in range(C)])
print("dclip mean:", vb(Ed))
print("dclip + 5 templates:", vb(norm(norm(E[:5].mean(0)) + Ed)))
