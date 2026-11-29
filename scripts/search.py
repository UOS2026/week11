"""Run the fixed baselines and compare refinements on the five Validation pools."""
import argparse
from itertools import product
import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

from threadpoolctl import threadpool_limits


def first_round():
    for center, artist, concept in product((0., .55, 1., 1.25), (0., .48, .8, 1.), (0., .15, .35, .65)):
        yield "evidence+artist", dict(center=center, artist=artist, concept=concept)
    for center, artist, balance, mode in product((0., .7, 1.), (.65, .9), (.15, .36, .65),
                                                 ("logits", "adaptive", "reliable", "probability")):
        yield "prior calibration", dict(center=center, artist=artist, balance=balance, artist_mode=mode)
    for view, graph, center, artist in product(("centered", "joint", "white"), (.55, .85), (.65, 1.), (0., .8)):
        yield "graph restart", dict(center=center, artist=artist, graph=graph, view=view, concept=.22, steps=4)
    for artist, prototype, count in product((.55, .8, .95), (.3, .55, .8), (12, 35, 80)):
        yield "pseudo-prototypes", dict(center=.8, concept=.2, artist=artist, prototype=prototype, proto_count=count)


def candidates(stage, seed):
    if stage == "v1":
        yield from first_round()
    else:
        from further_search import later_round
        yield from later_round(stage, seed)


def open_lab():
    tree = json.loads(Path("AILAB_w11_updated.ipynb").read_text(encoding="utf-8"))
    source = lambda idx: "".join(tree["cells"][idx]["source"])
    scope = {"__name__": "_ailab_w11"}
    for idx in (10, 12, 16):
        exec(compile(source(idx), f"original_cell_{idx}.py", "exec"), scope)
    before = source(18).split("def custom_refine(", 1)[0]
    after = "CGPR_DIAGNOSTICS = {}" + source(18).split("CGPR_DIAGNOSTICS = {}", 1)[1]
    custom = Path("refinement.py").read_text(encoding="utf-8")
    exec(compile(before + custom + "\n\n" + after, "w11_refinement.py", "exec"), scope)
    exec(compile(source(20), "original_harness.py", "exec"), scope)
    return scope, source(22)


def main(stage):
    folder = Path("results") / stage
    folder.mkdir(parents=True, exist_ok=True)
    scope, baselines = open_lab()
    data, splits, labels = (scope[key] for key in ("DATA", "SPLITS", "LABELS"))
    pd = scope["pd"]
    if stage == "v1":
        with threadpool_limits(limits=1):
            exec(compile(baselines, "fixed_baselines.py", "exec"), scope)
        pd.DataFrame(scope["validation_records"]).to_csv(folder / "baselines.csv", index=False)
        pd.DataFrame(scope["CGPR_DIAGNOSTICS"]).T.to_csv(folder / "cgpr_diagnostics.csv")
    rows, best = [], {}
    for seed in scope["SEEDS"]:
        idx = splits[seed]["val"]
        X, scores, truth = data["image_embeddings"][idx], data["zero_shot_scores"][idx], labels[idx]
        seen = set()
        seed_rows = []
        with threadpool_limits(limits=1):
            for family, config in candidates(stage, seed):
                encoded = json.dumps(config, sort_keys=True)
                if encoded in seen:
                    continue
                seen.add(encoded)
                refined = scope["custom_refine"](scores, X, f"val_{seed}", config)
                assert refined.shape == scores.shape and scope["np"].isfinite(refined).all()
                score = 100 * scope["balanced_accuracy"](refined.argmax(1), truth)
                seed_rows.append({"Seed": seed, "Family": family, "Validation bAcc (%)": score, "Config": encoded})
        best_row = max(seed_rows, key=lambda row: row["Validation bAcc (%)"])
        best[seed] = json.loads(best_row["Config"])
        rows.extend(seed_rows)
        rank = pd.DataFrame(seed_rows).groupby("Family")["Validation bAcc (%)"].max().round(2)
        print(stage, "seed", seed, "best", best_row, "by family", rank.to_dict(), flush=True)
        pd.DataFrame(rows).to_csv(folder / "validation_candidates.csv", index=False)
        (folder / "selected_configs.json").write_text(json.dumps(best, indent=2), encoding="utf-8")
    print(stage, "COMPLETE", len(rows), "mean best", pd.DataFrame(rows).groupby("Seed")["Validation bAcc (%)"].max().mean(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", nargs="+")
    for stage in parser.parse_args().stages:
        main(stage)
