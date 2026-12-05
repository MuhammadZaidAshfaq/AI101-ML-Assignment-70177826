"""Build a self-contained Colab version of a Pool C notebook.

    python tools/make_colab_notebook.py C1

The repository notebooks import `common.py` and `seq2seq.py` from the repo root, which
assumes the repo has been cloned. This script emits a single `.ipynb` that carries those
two modules inline (read from the real files, so the two can never drift) and needs nothing
but a GPU runtime. Upload it straight to Colab with File -> Upload notebook.

The last cell zips `results.json` and `figures/` so the run's output can be downloaded in
one click and dropped back into the task folder, where `tools/report.py` turns it into the
report PDF.
"""
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "tools" / "colab"

FOLDERS = {"C1": ("C1_EN_UR_Translation", "C1_notebook.ipynb"),
           "C2": ("C2_News_Summarisation", "C2_notebook.ipynb"),
           "C3": ("C3_Image_Captioning", "C3_notebook.ipynb")}

PIP = {
    "C1": '!pip -q install "transformers>=4.40" datasets sacrebleu sentencepiece',
    "C2": '!pip -q install "transformers>=4.40" datasets evaluate rouge-score accelerate',
    "C3": '!pip -q install nltk huggingface_hub',
}


def data_setup(task):
    """The dataset download for a task that needs one before any other cell runs.

    C1 and C2 pull theirs through the datasets library inside the notebook itself, so only
    C3 has a file here. It is the same snippet the repository notebook uses, read from disk
    rather than copied, so the two cannot drift.
    """
    f = ROOT / "tools" / "data_setup" / f"{task}.py"
    return f.read_text().rstrip() if f.exists() else ""


def bootstrap(task):
    """A cell that recreates the two shared modules on the Colab filesystem."""
    common = (ROOT / "common.py").read_text()
    seq2seq = (ROOT / "seq2seq.py").read_text()
    body = [
        f"# Self-contained setup for {task} -- no repository clone needed.",
        PIP[task],
        "",
        "# The two shared modules from the repository, written out verbatim so this notebook",
        "# runs standalone. They are generated from common.py and seq2seq.py by",
        "# tools/make_colab_notebook.py, so they cannot drift from the committed versions.",
        "from pathlib import Path",
        "",
        'Path("common.py").write_text(r"""' + common + '""")',
        "",
        'Path("seq2seq.py").write_text(r"""' + seq2seq + '""")',
        "",
        data_setup(task),
        "",
        "import torch",
        'print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available()',
        '      else "NONE - set Runtime > Change runtime type > T4 GPU, then run this cell again")',
    ]
    return "\n".join(body)


FINISH = '''# Package the run output for download: results.json plus every figure.
import shutil, json
from pathlib import Path

assert Path("results.json").exists(), "results.json is missing - did every cell above run?"
keys = list(json.loads(Path("results.json").read_text()))
print("results.json keys:", keys)
assert "facts" in keys, "the final analysis cell has not run yet"

shutil.make_archive("{task}_output", "zip", ".", "figures")
# add results.json to the same archive
import zipfile
with zipfile.ZipFile("{task}_output.zip", "a") as z:
    z.write("results.json")
print("\\nwrote {task}_output.zip")

try:
    from google.colab import files
    files.download("{task}_output.zip")
except Exception as e:
    print("Download it from the file browser on the left instead:", e)
'''


def build(task):
    folder, name = FOLDERS[task]
    nb = nbf.read(ROOT / folder / name, 4)
    cells = list(nb.cells)

    # The repo notebook's own setup cell assumes a clone; replace it with the standalone one.
    setup_idx = next(i for i, c in enumerate(cells)
                     if c.cell_type == "code" and "Colab / Kaggle setup" in c.source)
    cells[setup_idx] = nbf.v4.new_code_cell(bootstrap(task))

    # sys.path.insert(0, parent) is for the repo layout; here the modules sit alongside.
    for c in cells:
        if c.cell_type == "code":
            c.source = c.source.replace(
                'sys.path.insert(0, str(Path.cwd().parent))',
                'sys.path.insert(0, str(Path.cwd()))')
            c.outputs = []
            c.execution_count = None

    cells.append(nbf.v4.new_markdown_cell(
        "## Download the output\n\nThis packages `results.json` and `figures/` into one zip. "
        "Drop its contents into the task folder in the repository and run "
        "`python tools/report.py " + task + "` to build the report."))
    cells.append(nbf.v4.new_code_cell(FINISH.format(task=task)))

    nb.cells = cells
    nb.metadata["accelerator"] = "GPU"
    nb.metadata["colab"] = {"provenance": [], "gpuType": "T4"}
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / f"{task}_colab.ipynb"
    nbf.write(nb, dest)
    kb = dest.stat().st_size / 1024
    print(f"wrote {dest.relative_to(ROOT)}  ({len(cells)} cells, {kb:.0f} KB)")
    return dest


if __name__ == "__main__":
    for t in (sys.argv[1:] or ["C1"]):
        build(t.upper())
