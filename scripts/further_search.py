"""Later rounds carry forward scores and select new candidates on Validation."""
import csv
from itertools import combinations, product
import json
from pathlib import Path


def prior_rows(stage, seed):
    with (Path("results") / stage / "validation_candidates.csv").open(newline="", encoding="utf-8") as file:
        return sorted(
            (r for r in csv.DictReader(file) if int(r["Seed"]) == seed),
            key=lambda r: float(r["Validation bAcc (%)"]), reverse=True,
        )


def later_round(stage, seed):
    stage_number = int(stage[1:])
    prior = prior_rows(f"v{stage_number-1}", seed)
    winner = json.loads(prior[0]["Config"])
    yield "previous selection", winner
    if stage == "v2":
        families = sorted({row["Family"] for row in prior})
        anchors = [json.loads(next(row["Config"] for row in prior if row["Family"] == family)) for family in families]
        for candidate in anchors:
            for strength, regularizer, top, steps in product((.3, .65), (.15, .8), (30, 120), (1, 3)):
                yield "pseudo discriminant", dict(candidate, discriminant=strength, ridge_regularizer=regularizer,
                                                   pseudo_top=top, pseudo_steps=steps)
        for candidate in [winner, *anchors]:
            for local, artist, count in product((.35, .8), (.25, .65), (8, 25)):
                yield "within-artist graph", dict(candidate, local_artist=local, artist=artist, artist_neighbors=count)
        for center, class_scale, concept, mode in product((.7, 1., 1.2), (.35, .85), (.15, .4),
                                                         ("standard", "top", "mean")):
            yield "contrastive concept aggregation", dict(winner, center=center, class_scale=class_scale,
                                                          concept=concept, concept_mode=mode)
    elif stage == "v3":
        anchors = [winner, dict(artist=.85, center=1., concept=.2), dict(center=1., artist=.7, local_artist=.4)]
        for base in anchors:
            for prompt, mode, strength, match in product((0., .4, .8), ("mean", "first", "top"),
                                                         (0., 2.5, 7.), ("exact", "alias")):
                if not strength and match == "alias" or not prompt and mode != "mean":
                    continue
                yield "new CLIP prompts and dictionary artist cues", dict(base, prompt=prompt, prompt_mode=mode,
                                                                          dictionary_artist=strength, dictionary_mode=match)
        for balance, phrase, prompt in product((.15, .4, .7), (0., .2, .45), (.2, .55, .9)):
            yield "balanced fused evidence", dict(winner, balance=balance, concept=phrase, prompt=prompt,
                                                  dictionary_artist=4., dictionary_mode="alias")
    elif stage == "v4":
        for artist, center, concept_mode in product((.95, 1.25, 1.75), (.8, 1.15, 1.45),
                                                    ("top", "mean", "standard")):
            yield "stronger same-artist voting", dict(winner, artist=artist, center=center, concept_mode=concept_mode)
        for amount, mode, artist in product((.08, .2, .42, .67), ("class", "description", "both"), (.8, 1.35)):
            yield "frozen artist metadata text", dict(winner, artist_text=amount, artist_text_mode=mode, artist=artist)
        for weight, neighbors, artist in product((.22, .55, .8), (5, 12, 25), (.8, 1.3)):
            yield "inter-artist graph", dict(winner, artist_graph=weight, artist_graph_neighbors=neighbors,
                                            artist=artist)
    elif stage == "v5":
        for mode, amount, temperature, prior in product(("votes", "top_evidence", "reliable", "logits"),
                                                        (1.05, 1.7), (1., 2.), (0., .2, .5)):
            yield "robust artist voting and equal-artist prior", dict(winner, artist_mode=mode, artist=amount,
                                                                       temperature=temperature, balance=prior,
                                                                       artist_balance=.75 if prior else 0.)
        for strength, top, ridge in product((.12, .35, .55), (25, 70, 180), (.18, .65)):
            yield "metadata-seeded pseudo-discriminant", dict(winner, discriminant=strength,
                                                              pseudo_top=top, ridge_regularizer=ridge, pseudo_steps=2)
        for q, strength, scale in product((.15, .85, .95), (.5, 1.2), (0., .65)):
            yield "rank-robust logit calibration", dict(winner, score_quantile=q, quantile_strength=strength,
                                                        class_scale=scale)
    elif stage == "v6":
        anchors = [winner, dict(artist=1.35, center=1.2), dict(artist=1.35, center=1.2, prompt=.55, concept=.3)]
        for base in anchors:
            for weight, mode, balance in product((.15, .4, .7, 1.), ("mean", "top"), (0., .25, .55)):
                yield "visual reference prompts", dict(base, example_prompt=weight, example_mode=mode, balance=balance)
    elif stage == "v7":
        anchors = []
        for i in range(1, 7):
            rows = prior_rows(f"v{i}", seed)
            unique = next(row for row in rows if row["Family"] != "previous selection")
            candidate = json.loads(unique["Config"])
            if candidate not in anchors:
                anchors.append(candidate)
        if winner not in anchors:
            anchors.append(winner)
        for length in (2, 3, 4):
            for combo in combinations(anchors, length):
                yield "complementary evidence ensemble", {"ensemble": list(combo)}
        yield "all-refinement ensemble", {"ensemble": anchors}
    elif stage == "v8":
        ensembles = [json.loads(row["Config"])["ensemble"] for row in prior
                     if "ensemble" in json.loads(row["Config"])][:5]
        for group, mode, balance in product(ensembles, ("ranks", "reliability", "robust", "mean"), (0., .06, .18)):
            yield "adaptive ensemble calibration", dict(ensemble=group, ensemble_mode=mode, ensemble_balance=balance)
        base = json.loads(prior_rows("v6", seed)[0]["Config"])
        for artist, local, balance in product((.9, 1.35, 2.3), (.0, .2, .4), (.12, .3, .6)):
            yield "artist-scale robustness", dict(base, artist=artist, local_artist=local,
                                                  artist_neighbors=20, balance=balance, artist_balance=.5)
    elif stage == "v9":
        baseline = json.loads(prior_rows("v6", seed)[0]["Config"])
        for base in (winner, baseline):
            for weight, pieces, temperature in product((.12, .28, .48), (2, 4), (.08, .18)):
                yield "multi-prototype mixture", dict(base, mixture_weight=weight, mixture_pieces=pieces,
                                                       mixture_temperature=temperature)
    elif stage == "v10":
        baseline = json.loads(prior_rows("v6", seed)[0]["Config"])
        for base, weight, group_weight in product((winner, baseline), (.08, .18, .32, .5), (0., .5, .85)):
            yield "title-only text evidence", dict(base, title_weight=weight, title_pool=group_weight)
    elif stage == "v11":
        plain = json.loads(prior_rows("v6", seed)[0]["Config"])
        for base, weight, mode, artist in product((plain, dict(artist=1.25, center=1.15, example_prompt=.3)),
                                                  (.1, .22, .4, .65), ("references", "references+description"),
                                                  (1., 1.45)):
            yield "artist-caption retrieval", dict(base, artist_text=weight, artist_text_mode=mode, artist=artist)
        for balance, scale in product((.08, .22, .4), (0., .55, 1.)):
            yield "prior and class spread blend", dict(plain, balance=balance, class_scale=scale)
    elif stage == "v12":
        anchors = [winner]
        caption = json.loads(next(row["Config"] for row in prior if row["Family"] == "artist-caption retrieval"))
        for option in (caption, json.loads(prior_rows("v10", seed)[0]["Config"]),
                       json.loads(prior_rows("v6", seed)[0]["Config"])):
            if option not in anchors:
                anchors.append(option)
        for length in range(2, len(anchors)+1):
            for group in combinations(anchors, length):
                for mode, balance in product(("mean", "reliability", "ranks"), (.0, .12)):
                    yield "cross-modal evidence ensemble", dict(ensemble=list(group),
                                                                 ensemble_mode=mode, ensemble_balance=balance)
        for weight, bias in product((.12, .25, .4, .56), (0., .18, .4)):
            yield "artist-caption balance check", dict(caption, artist_text=weight, balance=bias)
    elif stage == "v13":
        caption = next(row for row in prior_rows("v11", seed) if row["Family"] == "artist-caption retrieval")
        base = json.loads(caption["Config"])
        for weight, penalty in product((.12, .3, .52, .75), (.35, 1.4, 5.)):
            modified = dict(base, axis_weight=weight, axis_damping=penalty)
            yield "text covariance decorrelation", modified
            yield "text axes with prior evidence", {
                "ensemble": [winner, modified], "ensemble_mode": "mean", "ensemble_balance": .04,
            }
    else:
        raise ValueError(stage)
