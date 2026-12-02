"""Insert the Results Report, our explanation cells and two references into the executed final notebook.

Only markdown cells change; every code cell and output is asserted identical to
final/team_v6/run/AILAB_w11_final_executed.ipynb (the single run that evaluated Test).
usage: python scripts/finalize.py <out.ipynb>
"""
import copy, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "final" / "team_v6" / "run" / "AILAB_w11_final_executed.ipynb"
EXTRA_REFS = """6. M. Cuturi, [*Sinkhorn Distances: Lightspeed Computation of Optimal Transport*](https://arxiv.org/abs/1306.0895), NeurIPS 2013.
7. M. Zanella, B. Gérin, and I. Ben Ayed, [*Boosting Vision-Language Models with Transduction*](https://arxiv.org/abs/2406.01837), NeurIPS 2024."""


def set_src(cell, text):
    lines = text.split("\n")
    cell["source"] = [l + "\n" for l in lines[:-1]] + ([lines[-1]] if lines[-1] else [])


nb = json.load(open(SRC, encoding="utf-8"))
orig = copy.deepcopy(nb)
cells = nb["cells"]
src = lambda c: "".join(c["source"])
(i_rep,) = [i for i, c in enumerate(cells) if src(c).startswith("## 6. Results Report")]
set_src(cells[i_rep], (ROOT / "scripts" / "report.md").read_text(encoding="utf-8").rstrip())
# our explanation cells, re-read from nb_cells/ (markdown only)
for head, name in [("### 2.4 팀 텍스트 근거", "text.md"), ("### 2.5 팀 보정 라이브러리", "lib.md"),
                   ("#### 3.1.1 최종 방법", "method.md"), ("### 4.2 팀원 방법 비교", "ladder.md"),
                   ("### 5.2 Test 결과 더 보기", "qual.md")]:
    (i_md,) = [i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and src(c).startswith(head)]
    set_src(cells[i_md], (ROOT / "scripts" / "nb_cells" / name).read_text(encoding="utf-8").rstrip())
(i_ref,) = [i for i, c in enumerate(cells) if src(c).startswith("### References")]
set_src(cells[i_ref], src(cells[i_ref]).rstrip() + "\n" + EXTRA_REFS)
# the instructor notebook is nbformat 4.4 (no cell ids); drop the ids our build added
if nb.get("nbformat_minor", 0) < 5:
    for c in cells:
        c.pop("id", None)
    for c in orig["cells"]:
        c.pop("id", None)
for a, b in zip(orig["cells"], cells):
    if a["cell_type"] == "code":
        assert a == b, "a code cell or its output changed"
out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
json.dump(nb, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("wrote", out)
