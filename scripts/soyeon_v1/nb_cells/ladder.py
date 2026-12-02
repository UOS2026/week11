# OUR VALIDATION-ONLY EXPERIMENTS — ablation ladder, sensitivity, learned year model (no Test labels)
import copy


def val_bacc(config):
    out = []
    for seed in SEEDS:
        idx = SPLITS[seed]["val"]
        F = custom_refine(DATA["zero_shot_scores"][idx], DATA["image_embeddings"][idx], f"val_{seed}", config)
        out.append(100 * balanced_accuracy(np.asarray(F).argmax(axis=1), LABELS[idx]))
    return out


_final_diag = copy.deepcopy(MY_DIAGNOSTICS)
LADDER = [
    ("Vanilla CLIP (everything off)", dict(w_concept=0, w_artist=0, sinkhorn_iters=0, em_steps=0)),
    ("+ class balance (Sinkhorn x3)", dict(w_concept=0, w_artist=0, em_steps=0)),
    ("+ artist pooling (w_artist 3)", dict(w_concept=0, em_steps=0)),
    ("+ concept log-mean-exp (0.25)", dict(em_steps=0)),
    ("+ EM: image prototypes", dict(w_year=0)),
    ("+ EM: year Gaussian = FINAL", dict()),
]
rows = []
for name, change in LADDER:
    r = val_bacc({**FINAL_CONFIG, **change})
    rows.append({"step": name, **{f"seed {s}": v for s, v in zip(SEEDS, r)},
                 "mean": np.mean(r), "std": np.std(r, ddof=1)})
ladder_df = pd.DataFrame(rows)
print("Ablation ladder — Validation balanced accuracy (%)")
display(ladder_df.round(2))

# one knob at a time around the final setting
SENSITIVITY = {
    "w_artist": [0, 1, 2, 3, 4, 6],
    "sinkhorn_iters": [0, 1, 3, 10],
    "w_year": [0, 0.5, 1.0, 1.5, 2.0],
    "year_min_sd": [10, 25, 40],
    "w_image": [0, 0.25, 0.5, 1.0],
    "w_concept": [0, 0.25, 0.5, 1.0],
    "em_steps": [0, 2, 5, 10],
}
sens = []
for key, values in SENSITIVITY.items():
    for v in values:
        r = val_bacc({**FINAL_CONFIG, key: v})
        sens.append({"knob": key, "value": v, "final": v == FINAL_CONFIG[key],
                     "mean": np.mean(r), "std": np.std(r, ddof=1), "min seed": np.min(r)})
sens_df = pd.DataFrame(sens)
print("\nSensitivity — change one knob, keep the rest at FINAL_CONFIG (Validation, %)")
display(sens_df.round(2))

MY_DIAGNOSTICS.clear()
MY_DIAGNOSTICS.update(_final_diag)                    # keep the diagnostics of the final run

# what the EM learned about years, without labels (final setting, Validation pools)
years = pd.DataFrame({f"seed {s}": MY_DIAGNOSTICS[f"val_{s}"]["year mean per style"] for s in SEEDS},
                     index=CLASS_NAMES)
years["sd (seed 42)"] = MY_DIAGNOSTICS["val_42"]["year sd per style"]
print("\nYear Gaussian per style estimated by EM from pseudo-labels (Validation pools)")
display(years)
print("\nPool statistics used by our method (Validation):")
display(pd.DataFrame({k: {m: v for m, v in d.items() if "per style" not in m}
                      for k, d in MY_DIAGNOSTICS.items() if k.startswith("val")}).T.round(1))

fig, ax = plt.subplots(figsize=(8, 3.6))
ax.barh(ladder_df["step"][::-1], ladder_df["mean"][::-1], xerr=ladder_df["std"][::-1], color="#4C72B0")
for y, (m, s) in enumerate(zip(ladder_df["mean"][::-1], ladder_df["std"][::-1])):
    ax.text(m + s + 0.5, y, f"{m:.1f}", va="center", fontsize=9)
ax.set_xlabel("Validation balanced accuracy (%), mean ± std over 5 seeds")
ax.set_xlim(0, 80)
ax.grid(alpha=0.3, axis="x")
plt.tight_layout()
plt.show()
