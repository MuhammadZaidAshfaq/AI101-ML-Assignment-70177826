import nbformat as nbf
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

HEADER = '''import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))
warnings.filterwarnings("ignore")
from common import *

set_seed()
R = Results(reset=True)
print("random seed:", SEED)'''


def build(folder, name, title, sections, header=HEADER, citations=None, setup=None):
    nb = nbf.v4.new_notebook()
    cells = [
        nbf.v4.new_markdown_cell(f"# {title}\n\nAI-101 Introduction to Artificial Intelligence | Zaid Ashfaq | 70177826\n\nRun this notebook from top to bottom. Every number in the report is read from the `results.json` this notebook writes."),
    ]
    if citations:
        cells.append(nbf.v4.new_markdown_cell(
            "## Citations\n\nDataset, papers and libraries used in this notebook. The same list appears in the "
            "report's References section.\n\n" + "\n".join(f"{i + 1}. {c}" for i, c in enumerate(citations)) +
            "\n\nNo public notebook or repository was copied; any adapted snippet is cited at the point of use."))
    if setup:
        cells.append(nbf.v4.new_markdown_cell(
            "## Environment setup\n\nRun this first on Google Colab or a Kaggle GPU notebook "
            "(*Runtime -> Change runtime type -> T4 GPU*). Skip it if the packages are already "
            "installed locally."))
        cells.append(nbf.v4.new_code_cell(setup))
    cells.append(nbf.v4.new_code_cell(header))
    for heading, codes in sections:
        cells.append(nbf.v4.new_markdown_cell(f"## {heading}"))
        for c in codes:
            cells.append(nbf.v4.new_code_cell(c.strip("\n")))
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    }
    out = ROOT / folder
    for sub in ("figures", "report/source", "data"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    nbf.write(nb, out / name)
    print("wrote", folder + "/" + name, len(nb.cells), "cells")
