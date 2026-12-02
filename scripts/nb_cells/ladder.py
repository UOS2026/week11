# TEAM VALIDATION COMPARISON — every number here is Validation balanced accuracy (%); no Test labels
import copy


def team_val(cfg, stages=("v2", "v3", "v4", "v5", "v6")):
    out = {k: [] for k in stages}
    for seed in SEEDS:
        idx = SPLITS[seed]["val"]
        res = team_refine(DATA["zero_shot_scores"][idx], DATA["image_embeddings"][idx],
                          DATA["artist"][idx].astype(str), DATA["image_filename"][idx], cfg, stages=tuple(stages))
        for k in stages:
            out[k].append(100 * balanced_accuracy(res[k].argmax(axis=1), LABELS[idx]))
    return out


live = team_val(FINAL_CONFIG)
vrec = pd.DataFrame(validation_records)
base_val = {m: [100 * vrec[(vrec.Method == m) & (vrec.Seed == s)]["Balanced Accuracy"].iloc[0] for s in SEEDS]
            for m in ("Vanilla CLIP", "CGPR")}

# Validation scores recorded on each branch (per seed 42..46). The myeonghee-branch rows V2..V6 are
# recomputed above and must match the branch to the last digit.
BRANCH = {
    "kmj V1": [59.23, 60.73, 59.54, 60.77, 57.41],
    "myeonghee V1": [63.863605661512615, 60.05889636456345, 58.68328350986739, 62.65960160091115, 59.11791330391994],
    "dongyun v13": [66.01943165961012, 64.71265862894208, 64.06173613781682, 66.1817974084763, 66.87608009584544],
    "soyeon": [64.47049856331284, 66.02982309487146, 63.71877500697914, 68.78377237649093, 69.65874866570759],
    "myeonghee V2 per-seed": [67.67088208886638, 71.01115438912184, 67.92942418671869, 71.25695240786841, 71.92863474935503],
    "myeonghee V5 + art-history dates": [68.78107470404854, 72.2890547961282, 67.84315068215318, 70.33069781467735, 71.39320811082764],
    "myeonghee V6 + art-history dates": [69.22058481065811, 72.10053618692528, 68.19484095271143, 70.66646896625718, 70.95576086231901],
}
RECORDED = {"v2": [67.41148623413196, 69.49077427119266, 67.17299203892647, 70.34979094743377, 69.69023497952142],
            "v3": [68.26554349960168, 70.62717737117985, 67.54044081661424, 70.61967570878114, 70.37025693204032],
            "v4": [68.48987024822006, 70.81624133704742, 67.63142540088813, 70.71673678268967, 70.75310345890394],
            "v5": [68.55436787980257, 70.79357451708529, 67.6885461085479, 70.67627625321721, 70.77815208463126],
            "v6": [68.92981707625519, 70.90483371213867, 67.98878198533428, 71.11107470138339, 70.67723866145130]}
for k in RECORDED:
    np.testing.assert_allclose(live[k], RECORDED[k], atol=1e-9)
print("V2..V6 recomputed here = branch records (max |diff| "
      f"{max(abs(a - b) for k in RECORDED for a, b in zip(live[k], RECORDED[k])):.1e})")

rows = [
    ("baseline", "Vanilla CLIP", "zero-shot as is", base_val["Vanilla CLIP"], "yes"),
    ("baseline", "CGPR", "concept-masked k-NN propagation", base_val["CGPR"], "yes"),
    ("김명준", "kmj", "centring + concept-enriched classes + artist mixing + balance", BRANCH["kmj V1"], "yes"),
    ("조명희", "myeonghee V1", "first version", BRANCH["myeonghee V1"], "yes"),
    ("김동윤", "dongyun v13", "text evidence + artist graph ensembles (per-seed configs)", BRANCH["dongyun v13"], "yes"),
    ("박소연", "soyeon", "artist pooling + Sinkhorn + title-year EM", BRANCH["soyeon"], "yes"),
    ("조명희", "myeonghee V2", "soyeon + dongyun ideas, shared config", live["v2"], "yes"),
    ("조명희", "myeonghee V2 per-seed", "V2 family, config chosen per seed", BRANCH["myeonghee V2 per-seed"], "yes"),
    ("조명희", "myeonghee V3", "+ artist-name / painter-prompt evidence", live["v3"], "yes"),
    ("조명희", "myeonghee V4", "+ evidence from other artists", live["v4"], "yes"),
    ("조명희", "myeonghee V5 course data", "+ class-mass correction", live["v5"], "yes"),
    ("조명희", "myeonghee V6 course data", "+ career messages along dated works", live["v6"], "yes"),
    ("조명희", "myeonghee V5 + dates", "V5 + hand-written movement year table", BRANCH["myeonghee V5 + art-history dates"], "no: external year table"),
    ("조명희", "myeonghee V6 + dates", "V6 + hand-written movement year table", BRANCH["myeonghee V6 + art-history dates"], "no: external year table"),
]
team_df = pd.DataFrame([{"member": m, "branch / version": b, "what": w, **{f"seed {s}": v for s, v in zip(SEEDS, r)},
                         "mean": np.mean(r), "min seed": np.min(r), "allowed inputs only": ok}
                        for m, b, w, r, ok in rows])
print("\nValidation balanced accuracy (%) of every candidate")
display(team_df.round(2))

# selection: among candidates that use only the allowed inputs, keep those within 0.1 pp of the best
# mean, then take the highest worst seed (the same rule soyeon's branch used for its own settings)
ok = team_df[team_df["allowed inputs only"] == "yes"]
near = ok[ok["mean"] >= ok["mean"].max() - 0.1]
pick = near.sort_values("min seed", ascending=False).iloc[0]
print("\nwithin 0.1 pp of the best allowed mean:")
display(near[["branch / version", "mean", "min seed"]].round(3))
print(f"-> selected: {pick['branch / version']} (mean {pick['mean']:.2f}, worst seed {pick['min seed']:.2f})")
assert pick["branch / version"] == "myeonghee V6 course data"

# what each V2 ingredient is worth: switch one off, keep the rest (V2 only, as on the branch)
def drop(cfg, names):
    c = copy.deepcopy(cfg)
    for m in c["v2"]["members"]:
        for n in names:
            m["config"][n] = 0.0
    return c


abl = [("V2 as selected", live["v2"])]
for label, names in [("- artist pooling", ["artist"]), ("- title-year likelihood", ["temporal"]),
                     ("- paintings-per-artist weight", ["artist_fit"]), ("- image prototypes", ["image"]),
                     ("- concept / text evidence", ["concept", "semantic", "prompt", "artist_text", "start_sem"])]:
    abl.append((label, team_val(drop(FINAL_CONFIG, names), stages=("v2",))["v2"]))
abl_df = pd.DataFrame([{"V2 change": k, "mean": np.mean(v), "vs V2": np.mean(v) - np.mean(live["v2"]),
                        "min seed": np.min(v)} for k, v in abl])
print("\nOne V2 ingredient switched off (Validation, %)")
display(abl_df.round(2))

steps = ["Vanilla CLIP", "CGPR", "soyeon", "dongyun v13", "V2", "V3", "V4", "V5", "V6 (final)"]
vals = [base_val["Vanilla CLIP"], base_val["CGPR"], BRANCH["soyeon"], BRANCH["dongyun v13"],
        live["v2"], live["v3"], live["v4"], live["v5"], live["v6"]]
fig, ax = plt.subplots(figsize=(8, 3.8))
m_, s_ = [np.mean(v) for v in vals], [np.std(v, ddof=1) for v in vals]
ax.barh(steps[::-1], m_[::-1], xerr=s_[::-1], color=["#C44E52"] + ["#4C72B0"] * (len(steps) - 1))
for y, (m, s) in enumerate(zip(m_[::-1], s_[::-1])):
    ax.text(m + s + 0.5, y, f"{m:.2f}", va="center", fontsize=9)
ax.set_xlabel("Validation balanced accuracy (%), mean ± std over 5 seeds")
ax.set_xlim(0, 82)
ax.grid(alpha=0.3, axis="x")
plt.tight_layout()
plt.show()
