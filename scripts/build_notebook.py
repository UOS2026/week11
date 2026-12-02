"""Build the Lab #11 notebook from the instructor's AILAB_w11_updated.ipynb.

Changed cells: team members; the provided refiners cell (only custom_refine() replaced,
see nbcells.refine_cell); CUSTOM_CONFIGS (final settings); the Results Report.
Added: §2.4 team text features (encode_texts), §2.5 team refinement library (myeonghee V2-V6),
§3.1.1 method description, §4.2 Validation-only team comparison and selection,
§5.2 extra qualitative/quantitative analysis after the Test cell.
Everything else — including FINAL TEST EVALUATION — stays byte-identical (asserted).

usage: python scripts/build_notebook.py <final_config.json> <out.ipynb> [--prefinal]
  --prefinal: stop before §5 (Validation only: baselines + Your Method, never Test)
"""
import copy
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lab  # noqa: E402
import nbcells  # noqa: E402

CELLS = HERE / "nb_cells"
TEAM = """### Team Members

**Please write your student ID and name below.**

<h2><span style="color:blue">
[2021440014] [김명준] (팀장)<br> [2020440016] [김동윤]<br> [2022440126] [조명희]<br> [2024440057] [박소연]
</span></h2>"""


def src(cell):
    return "".join(cell["source"])


def set_src(cell, text):
    lines = text.split("\n")
    cell["source"] = [l + "\n" for l in lines[:-1]] + ([lines[-1]] if lines[-1] else [])


def new_cell(kind, text):
    c = {"cell_type": kind, "metadata": {}, "source": []}      # nbformat 4.4: no cell ids
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    set_src(c, text.rstrip())
    return c


def read(name):
    return (CELLS / name).read_text(encoding="utf-8")


def configs_literal(cfg):
    import pprint
    body = pprint.pformat(cfg, width=110, sort_dicts=False)
    return ("import copy\n\n"
            "# FINAL (Validation-selected in §4.2): myeonghee V6, course data only. One shared setting\n"
            "# for all five seeds; v2..v6 are the settings of each stage of team_refine() (§2.5).\n"
            f"FINAL_CONFIG = {body}\n"
            "CUSTOM_CONFIGS = {seed: copy.deepcopy(FINAL_CONFIG) for seed in SEEDS}\n")


def main():
    cfg_path, out_path = Path(sys.argv[1]), Path(sys.argv[2])
    prefinal = "--prefinal" in sys.argv
    nb = json.load(open(lab.NB, encoding="utf-8"))
    cells = nb["cells"]
    orig = copy.deepcopy(cells)
    find = lambda marker: [i for i, c in enumerate(cells) if marker in src(c)]

    (i_team,) = find("### Team Members")
    set_src(cells[i_team], TEAM)

    (i_ref,) = find("# PROVIDED BASELINES; EDIT custom_refine() ONLY")
    set_src(cells[i_ref], nbcells.refine_cell())

    (i_cfg,) = find("CUSTOM_CONFIGS = {seed: dict() for seed in SEEDS}")
    s = src(orig[i_cfg])
    a = s.index("CUSTOM_CONFIGS = {seed: dict() for seed in SEEDS}")
    b = s.index("assert set(CUSTOM_CONFIGS)")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    set_src(cells[i_cfg], s[:a] + configs_literal(cfg) + s[b:])

    (i_rep,) = find("## 6. Results Report")
    report = HERE / "report.md"
    if report.exists():
        set_src(cells[i_rep], report.read_text(encoding="utf-8").rstrip())

    changed = {i_team, i_ref, i_cfg, i_rep}
    for i, c in enumerate(orig):
        if i not in changed:
            assert cells[i]["source"] == c["source"], f"cell {i} changed"
    (i_final,) = find("# FINAL TEST EVALUATION — DO NOT MODIFY")
    final_source = copy.deepcopy(orig[i_final]["source"])

    # insertions, bottom-up so indices stay valid
    (i_look,) = find("# LOOK AT YOUR OWN HITS AND MISSES")
    cells[i_look + 1:i_look + 1] = [new_cell("markdown", read("qual.md")), new_cell("code", read("qual.py"))]
    (i_sec5,) = find("## 5. Final Test Evaluation")
    cells[i_sec5:i_sec5] = [new_cell("markdown", read("ladder.md")), new_cell("code", read("ladder.py"))]
    (i_ref2,) = find("# PROVIDED BASELINES; EDIT custom_refine() ONLY")
    cells.insert(i_ref2 + 1, new_cell("markdown", read("method.md")))
    (i_enc,) = find("def encode_texts(strings, cache_key=None):")
    cells[i_enc + 1:i_enc + 1] = [new_cell("markdown", read("text.md")), new_cell("code", nbcells.text_cell()),
                                  new_cell("markdown", read("lib.md")), new_cell("code", nbcells.lib_cell())]

    (i_final2,) = find("# FINAL TEST EVALUATION — DO NOT MODIFY")
    assert cells[i_final2]["source"] == final_source

    for c in cells:
        if c["cell_type"] == "code":
            c["outputs"], c["execution_count"] = [], None
    if prefinal:
        (i_sec5,) = find("## 5. Final Test Evaluation")
        nb["cells"] = cells[:i_sec5]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(nb, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("wrote", out_path, len(nb["cells"]), "cells")


if __name__ == "__main__":
    main()
