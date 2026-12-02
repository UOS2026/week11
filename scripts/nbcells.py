"""Build the edited cells from the provided notebook text + our code files."""
from pathlib import Path
import lab

HERE = Path(__file__).resolve().parent


def refine_cell():
    """Cell 18 with only the body of custom_refine() replaced."""
    src = lab.cells()[18]
    start = src.index("def custom_refine(")
    stop = src.index("\n\n\nCGPR_DIAGNOSTICS = {}")
    new = (HERE / "refine_code.py").read_text(encoding="utf-8").rstrip("\n")
    return src[:start] + new + src[stop:]


def text_cell():
    return (HERE / "team_text.py").read_text(encoding="utf-8").rstrip("\n")


def lib_cell():
    return (HERE / "team_lib.py").read_text(encoding="utf-8").rstrip("\n")
