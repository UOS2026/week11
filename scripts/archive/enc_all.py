exec(open(r"C:\Users\UOS\AppData\Local\Temp\claude\e9745c7d9cc8e818\640aecb1-43d1-43b0-bb4e-18574eab0b01\scratchpad\ex.py").read())
import lab, time, text_prompts as tp
exec(compile(lab.cells()[14], "<cell 14>", "exec"), ns)
encode_texts = ns["encode_texts"]
def chunked(strings, key, size=1024):
    out = []
    for j, s in enumerate(range(0, len(strings), size)):
        t0 = time.time()
        out.append(encode_texts(strings[s:s+size], cache_key=f"{key}_{j:03d}"))
        print(key, j, len(strings[s:s+size]), f"{time.time()-t0:.1f}s", flush=True)
    return np.concatenate(out)
artists = np.unique(D["artist"])
by, styled = tp.artist_prompts(artists, [str(s) for s in D["prompt_class_names"]])
print(by[:3], styled[:3], len(styled))
titles = tp.title_prompts(D["image_filename"])
print(titles[:3])
E_by = chunked(by, "artist_by")
E_st = chunked(styled, "artist_style")
E_ti = chunked(titles, "title")
np.savez(r"C:\Users\UOS\AppData\Local\Temp\claude\e9745c7d9cc8e818\640aecb1-43d1-43b0-bb4e-18574eab0b01\scratchpad\text_embs.npz", artists=artists, by=E_by, styled=E_st.reshape(len(artists), C, -1), titles=E_ti)
print("done")
