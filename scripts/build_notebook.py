"""Build the standalone w11 notebook from the recorded Validation search."""
import argparse
import base64
import csv
import json
from pathlib import Path
from statistics import mean
from uuid import uuid4


THEMES = {
    1: "Artist pooling, prior calibration, graph restart and artist-diverse pseudo-prototypes",
    2: "Within-artist graphs, shared-covariance pseudo-label discriminants and concept contrasts",
    3: "New CLIP descriptions and artist mentions from the supplied concept dictionary",
    4: "Between-artist graph and independent CLIP artist metadata embeddings",
    5: "Robust voting, equal-artist marginals, quantile calibration and pseudo-evidence",
    6: "Visual artist-reference prompts with image-to-text similarity",
    7: "Ensembles of complementary refiners selected on Validation",
    8: "Reliability-weighted, robust and percentile-rank ensembles",
    9: "Soft pseudo-label refinement with multiple visual prototypes per style",
    10: "Painting-title text evidence, excluding the style directory",
    11: "Artist-caption retrieval in the frozen CLIP text space",
    12: "Cross-modal ensembles of artist-caption, title and visual refiners",
    13: "Decorrelated style axes from variation among concept phrases",
}


def code(source):
    return {"cell_type": "code", "id": uuid4().hex[:8], "metadata": {}, "source": source.splitlines(keepends=True),
            "outputs": [], "execution_count": None}


def build(stage):
    results = Path("results")
    scripts = Path("scripts") if Path("scripts/AILAB_w11_updated.ipynb").is_file() else Path(".")
    source = scripts / "AILAB_w11_updated.ipynb"
    nb = json.loads(source.read_text(encoding="utf-8"))
    original = ["".join(c["source"]) for c in nb["cells"]]
    configs = json.loads((results / stage / "selected_configs.json").read_text(encoding="utf-8"))
    embedded = ["import base64, io\n\ndef unpack_feature_table(encoded):\n"
                "    return np.load(io.BytesIO(base64.b64decode(encoded)), allow_pickle=False)\n"]
    for name, fields, constant in (
        ("prompt_features.npz", ("embeddings", "names"), "PROMPT_FEATURES"),
        ("artist_text_features.npz", ("artists", "evidence"), "ARTIST_TEXT_FEATURES"),
        ("example_prompt_features.npz", ("embeddings", "names"), "EXAMPLE_PROMPT_FEATURES"),
    ):
        path = Path(name)
        if path.is_file():
            b64 = base64.b64encode(path.read_bytes()).decode("ascii")
            embedded.append(f"with unpack_feature_table({b64!r}) as features:\n")
            embedded.append(f"    {constant} = tuple(features[key] for key in {fields!r})\n")
    if '"title_weight"' in json.dumps(configs):
        b64 = base64.b64encode(Path("title_text_features.npz").read_bytes()).decode("ascii")
        embedded.append(f"with unpack_feature_table({b64!r}) as features:\n")
        embedded.append("    TITLE_TEXT_FEATURES = (features['evidence'].astype(np.float32),)\n")
    embedded.append("if 'PROMPT_FEATURES' in globals():\n"
                    "    PROMPT_FEATURES = PROMPT_FEATURES[0].astype(np.float32), PROMPT_FEATURES[1]\n"
                    "if 'ARTIST_TEXT_FEATURES' in globals():\n"
                    "    ARTIST_TEXT_FEATURES = ARTIST_TEXT_FEATURES[0], ARTIST_TEXT_FEATURES[1].astype(np.float32)\n"
                    "if 'EXAMPLE_PROMPT_FEATURES' in globals():\n"
                    "    EXAMPLE_PROMPT_FEATURES = EXAMPLE_PROMPT_FEATURES[0].astype(np.float32), EXAMPLE_PROMPT_FEATURES[1]\n")
    core = (scripts / "refinement.py").read_text(encoding="utf-8")
    before = original[18].split("def custom_refine(", 1)[0]
    after = "CGPR_DIAGNOSTICS = {}" + original[18].split("CGPR_DIAGNOSTICS = {}", 1)[1]
    nb["cells"][18]["source"] = (before + "".join(embedded) + "\n\n" + core + "\n\n" + after).splitlines(keepends=True)
    nb["cells"][24]["source"] = [
        f"# Frozen from {stage} Validation search.\n",
        "CUSTOM_CONFIGS = " + repr({int(seed): value for seed, value in configs.items()}) + "\n",
        "assert set(CUSTOM_CONFIGS) == set(SEEDS)\n",
    ]
    trials = []
    for i in range(1, int(stage[1:]) + 1):
        with (results / f"v{i}" / "validation_candidates.csv").open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        scores = [max(float(row["Validation bAcc (%)"]) for row in rows if int(row["Seed"]) == seed)
                  for seed in range(42, 47)]
        trials.append((f"v{i}", THEMES[i], len(rows), round(mean(scores), 3)))
    summary = (
        "# Validation search history. Each candidate was scored on all applicable Validation data.\n"
        f"trials = {trials!r}\n"
        "display(pd.DataFrame(trials, columns=['Round', 'Methods tested', 'Seed-config evaluations', 'Selected mean bAcc (%)']))\n"
        f"expected_val = np.array({scores!r})\n"
        "restored_val = val_df[val_df.Method == 'Your Method'].sort_values('Seed')['Balanced Accuracy'].to_numpy() * 100\n"
        "assert np.allclose(restored_val, expected_val, atol=1e-8, rtol=0), 'Frozen Validation selection did not reproduce'\n"
    )
    setup = (
        "from matplotlib_inline.backend_inline import set_matplotlib_formats\n"
        "set_matplotlib_formats('jpeg', pil_kwargs={'quality': 75})\n"
        "plt.rcParams['figure.dpi'] = 85\n"
    )
    nb["cells"].insert(26, code(summary))
    nb["cells"].insert(11, code(setup))
    for idx in (10, 12, 14, 16, 20, 22, 25, 27, 29, 31):
        assert any("".join(c["source"]) == original[idx] for c in nb["cells"])
    nb["metadata"]["w11"] = {"selected_round": stage, "test_evaluated": False}
    nb["metadata"].setdefault("kernelspec", {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"})
    path = Path("AILAB_w11_vfinal.ipynb")
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(path, "size", path.stat().st_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage")
    build(parser.parse_args().stage)
