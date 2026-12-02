# MORE TEST ANALYSIS — after the single Test run; reads the saved Test predictions only
import io

METHODS = list(REFINERS)
test_pred = {m: {s: np.load(artifact_name(m, "test", s))["predictions"] for s in SEEDS} for m in METHODS}

# 1) per-style recall, mean over seeds
rec = {m: np.mean([[100 * (test_pred[m][s][LABELS[SPLITS[s]["test"]] == c] == c).mean()
                    for c in range(NUM_CLASSES)] for s in SEEDS], axis=0) for m in METHODS}
recall_df = pd.DataFrame(rec, index=CLASS_NAMES)
recall_df["Ours - best baseline"] = recall_df["Your Method"] - recall_df[["Vanilla CLIP", "CGPR"]].max(axis=1)
print("Per-style Test recall (%), mean over five seeds")
display(recall_df.round(1))

fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw={"width_ratios": [1.1, 1]})
ypos = np.arange(NUM_CLASSES)
for k, m in enumerate(METHODS):
    axes[0].barh(ypos + (k - 1) * 0.27, recall_df[m], height=0.27, label=m)
axes[0].set_yticks(ypos)
axes[0].set_yticklabels(CLASS_NAMES, fontsize=8)
axes[0].invert_yaxis()
axes[0].set_xlabel("Test recall (%), mean of 5 seeds")
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.3, axis="x")

# 2) confusion matrix of our method, summed over seeds
cm = np.zeros((NUM_CLASSES, NUM_CLASSES))
for s in SEEDS:
    np.add.at(cm, (LABELS[SPLITS[s]["test"]], test_pred["Your Method"][s]), 1)
cm_norm = cm / cm.sum(axis=1, keepdims=True)
im = axes[1].imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
short = [c.replace("Northern ", "N. ").replace("Italian ", "It. ").replace("Abstract Expressionism", "Abstract Expr.")
         .replace("Post Impressionism", "Post-Impr.").replace("Art Nouveau Modern", "Art Nouveau") for c in CLASS_NAMES]
axes[1].set_xticks(range(NUM_CLASSES))
axes[1].set_xticklabels(short, rotation=70, fontsize=7)
axes[1].set_yticks(range(NUM_CLASSES))
axes[1].set_yticklabels(short, fontsize=7)
for i in range(NUM_CLASSES):
    for j in range(NUM_CLASSES):
        if cm_norm[i, j] >= 0.08:
            axes[1].text(j, i, f"{100 * cm_norm[i, j]:.0f}", ha="center", va="center", fontsize=6,
                         color="white" if cm_norm[i, j] > 0.5 else "black")
axes[1].set_xlabel("predicted")
axes[1].set_ylabel("true")
axes[1].set_title("Your Method, Test, 5 seeds summed (row %)", fontsize=9)
plt.tight_layout()
plt.show()

# 3) CGPR graph diagnostics, and accuracy on paintings with / without a year in the title
print("CGPR graph diagnostics (Validation vs Test pools):")
display(pd.DataFrame(CGPR_DIAGNOSTICS).T.round(2))
YEAR = np.array([title_year(f) for f in DATA["image_filename"]])     # same parser as the method
rows = []
for s in SEEDS:
    idx = SPLITS[s]["test"]
    _, g = np.unique(DATA["artist"][idx], return_inverse=True)
    dated_artist = np.bincount(g, weights=YEAR[idx] > 0)[g] > 0
    groups = {"own title year": YEAR[idx] > 0,
              "no year, artist has dated works": (YEAR[idx] <= 0) & dated_artist,
              "no year anywhere for the artist": (YEAR[idx] <= 0) & ~dated_artist}
    for m in METHODS:
        ok = test_pred[m][s] == LABELS[idx]
        for name, mask in groups.items():
            rows.append({"method": m, "group": name, "seed": s, "n": int(mask.sum()), "accuracy": 100 * ok[mask].mean()})
year_df = (pd.DataFrame(rows).groupby(["group", "method"]).agg(paintings=("n", "sum"), accuracy=("accuracy", "mean"))
           .unstack("method"))
print("Plain accuracy (%) by year information (Test, mean over seeds)")
display(year_df.round(1))

# 4) accuracy by artist size (Test, all seeds pooled)
rows = []
for s in SEEDS:
    idx = SPLITS[s]["test"]
    _, g = np.unique(DATA["artist"][idx], return_inverse=True)
    size = np.bincount(g)[g]
    for m in METHODS:
        ok = test_pred[m][s] == LABELS[idx]
        for lo, hi in [(1, 5), (6, 20), (21, 60), (61, 10**6)]:
            mask = (size >= lo) & (size <= hi)
            rows.append({"method": m, "paintings per artist": f"{lo:02d}-{hi:02d}" if hi < 10**6 else f"{lo}+",
                         "seed": s, "n": int(mask.sum()), "accuracy": 100 * ok[mask].mean()})
size_df = (pd.DataFrame(rows).groupby(["paintings per artist", "method"])
           .agg(paintings=("n", "sum"), accuracy=("accuracy", "mean")).unstack("method"))
print("Plain accuracy (%) by how many paintings the artist has in the Test pool (mean over seeds)")
display(size_df.round(1))

# 5) thumbnails: fixed by our method vs still wrong (seed 42)
s = SEEDS[0]
idx = SPLITS[s]["test"]
pos = {int(i): r for r, i in enumerate(idx)}
thumb_row = {int(i): k for k, i in enumerate(DATA["thumbnail_index"])}
thumb_ids = [i for i in thumb_row if i in pos]          # thumbnails that are in this pool
van, ours = test_pred["Vanilla CLIP"][s], test_pred["Your Method"][s]
conf = DATA["zero_shot_scores"].max(axis=1)              # Vanilla CLIP confidence
fixed = sorted([i for i in thumb_ids if van[pos[i]] != LABELS[i] and ours[pos[i]] == LABELS[i]], key=lambda i: -conf[i])
wrong = sorted([i for i in thumb_ids if ours[pos[i]] != LABELS[i]], key=lambda i: -conf[i])
print(f"seed {s}, {len(thumb_ids)} thumbnails in the pool: Vanilla right {sum(van[pos[i]] == LABELS[i] for i in thumb_ids)}, "
      f"ours right {sum(ours[pos[i]] == LABELS[i] for i in thumb_ids)}, fixed by ours {len(fixed)}, "
      f"broken by ours {sum(van[pos[i]] == LABELS[i] and ours[pos[i]] != LABELS[i] for i in thumb_ids)}")


def show(ids, title):
    if not ids:
        print(f"(no thumbnails for: {title})")
        return
    fig, axes = plt.subplots(1, len(ids), figsize=(3.0 * len(ids), 3.9))
    for ax, i in zip(np.atleast_1d(axes), ids):
        ax.imshow(np.array(Image.open(io.BytesIO(bytes(DATA["thumbnail_jpeg"][thumb_row[i]])))))
        ax.axis("off")
        yr = YEAR[i] if YEAR[i] > 0 else "-"
        ax.set_title(f"{DATA['artist'][i]} ({yr})\ntrue: {CLASS_NAMES[LABELS[i]]}\n"
                     f"vanilla: {CLASS_NAMES[van[pos[i]]]}\nours: {CLASS_NAMES[ours[pos[i]]]}", fontsize=7.5)
    fig.suptitle(title, fontsize=10)
    plt.tight_layout()
    plt.show()
    for i in ids:
        print(f"  {DATA['image_filename'][i].split('/', 1)[1]}")


show(fixed[:6], "Vanilla CLIP wrong -> our method right (most confident Vanilla mistakes)")
show(wrong[:6], "Our method still wrong (highest Vanilla confidence)")
