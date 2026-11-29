"""Execute the final notebook with the supplied Test cell guarded to one attempt."""
import json
import os
from pathlib import Path
import sys
import time
from zipfile import ZipFile, ZIP_DEFLATED

import nbformat
from nbclient import NotebookClient


EXPORT = """
test_df.to_csv(OUTPUT_ROOT / 'test_per_seed.csv', index=False)
val_df.to_csv(OUTPUT_ROOT / 'validation_per_seed.csv', index=False)
pivot.to_csv(OUTPUT_ROOT / 'test_comparison.csv')
summary.to_csv(OUTPUT_ROOT / 'test_summary.csv', index=False)
with (OUTPUT_ROOT / 'final_score.json').open('w', encoding='utf-8') as handle:
    json.dump({'test_bacc': float(pivot['Your Method'].mean()),
               'improvement_pp': float(pivot['Improvement (pp)'].mean())}, handle)
"""

EXAMPLE_EXPORT = """
examples = []
for group, kind in [(_hits, 'correct'), (_misses, 'wrong')]:
    if group:
        j = max(group, key=lambda k: _confidence[k])
        image_id = _shown[j]
        examples.append(dict(case=kind, author=str(DATA['artist'][image_id]),
                             filename=str(DATA['image_filename'][image_id]),
                             truth=CLASS_NAMES[_truth[j]], prediction=CLASS_NAMES[_guess[j]],
                             clip_confidence=float(_confidence[j])))
pd.DataFrame(examples).to_csv(OUTPUT_ROOT / 'qualitative_examples.csv', index=False)
"""


def export_cell(client, notebook, source):
    notebook.cells.append(nbformat.v4.new_code_cell(source))
    try:
        client.execute_cell(notebook.cells[-1], len(notebook.cells)-1)
    finally:
        notebook.cells.pop()


def main():
    target = Path(sys.argv[1]).resolve()
    os.chdir(target.parent)
    output = Path("results/clip_refinement_w11")
    marker = output / "final_attempt.json"
    if marker.exists():
        raise RuntimeError("The final Test already started. Inspect the saved outputs.")
    notebook = nbformat.read(target, as_version=4)
    starter = nbformat.read("AILAB_w11_updated.ipynb", as_version=4)
    assert not notebook.metadata.w11.test_evaluated
    test_cell = next(cell for cell in notebook.cells if cell.source.startswith("# FINAL TEST EVALUATION"))
    assert test_cell.source == starter.cells[29].source and not test_cell.outputs
    started = time.time()
    client = NotebookClient(notebook, timeout=1800, kernel_name="python3", allow_errors=False)
    with client.setup_kernel():
        for position, cell in enumerate(notebook.cells):
            if cell.cell_type != "code":
                continue
            test = cell is test_cell
            if test:
                nbformat.write(notebook, target)
                with marker.open("x", encoding="utf-8") as file:
                    json.dump({"phase": "started", "notebook": target.name}, file)
            print("Running", position, cell.source.splitlines()[0], flush=True)
            try:
                client.execute_cell(cell, position)
            finally:
                nbformat.write(notebook, target)
            if test:
                export_cell(client, notebook, EXPORT)
                notebook.metadata.w11.test_evaluated = True
                nbformat.write(notebook, target)
            if cell.source.startswith("# LOOK AT YOUR OWN HITS AND MISSES"):
                export_cell(client, notebook, EXAMPLE_EXPORT)
    marker.write_text(json.dumps({"phase": "complete", "notebook": target.name,
                                  "seconds": time.time()-started}), encoding="utf-8")
    with ZipFile("w11_final_artifacts.zip", "w", compression=ZIP_DEFLATED) as archive:
        archive.write(target, target.name)
        for path in output.iterdir():
            if path.is_file():
                archive.write(path, str(path))
    print("COMPLETE", (output / "final_score.json").read_text(), flush=True)


if __name__ == "__main__":
    main()
