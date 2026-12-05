# AI-101 Machine Learning Assignment — Three Data Modalities

| | |
|---|---|
| **Name** | Zaid Ashfaq |
| **Roll No.** | 70177826 |
| **Section** | BSRAI |
| **Course** | AI-101 Introduction to Artificial Intelligence, Fall 2026 |
| **Instructor** | Dr. Muhammad Awais |

All nine tasks are attempted. The three graded tasks, one per pool, are **A1**, **B1** and **C1**;
the remaining six count towards the bonus.

## Tasks

| Task | Title | Notebook | Report | Graded |
|---|---|---|---|---|
| A1 | Breast cancer diagnosis | [notebook](A1_Breast_Cancer/A1_notebook.ipynb) | [PDF](A1_Breast_Cancer/report/70177826_A1_Report.pdf) | **graded (Pool A)** |
| A2 | Concrete compressive strength | [notebook](A2_Concrete_Strength/A2_notebook.ipynb) | [PDF](A2_Concrete_Strength/report/70177826_A2_Report.pdf) | bonus |
| A3 | Dry bean variety recognition | [notebook](A3_Dry_Bean/A3_notebook.ipynb) | [PDF](A3_Dry_Bean/report/70177826_A3_Report.pdf) | bonus |
| B1 | Fraudulent job postings | [notebook](B1_Fake_Job_Postings/B1_notebook.ipynb) | [PDF](B1_Fake_Job_Postings/report/70177826_B1_Report.pdf) | **graded (Pool B)** |
| B2 | Wine critic scores | [notebook](B2_Wine_Reviews/B2_notebook.ipynb) | [PDF](B2_Wine_Reviews/report/70177826_B2_Report.pdf) | bonus |
| B3 | Clothing review star ratings | [notebook](B3_Clothing_Reviews/B3_notebook.ipynb) | [PDF](B3_Clothing_Reviews/report/70177826_B3_Report.pdf) | bonus |
| C1 | English → Urdu translation | [notebook](C1_EN_UR_Translation/C1_notebook.ipynb) | [PDF](C1_EN_UR_Translation/report/70177826_C1_Report.pdf) | **graded (Pool C)** |
| C2 | BBC news summarisation | [notebook](C2_News_Summarisation/C2_notebook.ipynb) | [PDF](C2_News_Summarisation/report/70177826_C2_Report.pdf) | bonus |
| C3 | Image captioning | [notebook](C3_Image_Captioning/C3_notebook.ipynb) | [PDF](C3_Image_Captioning/report/70177826_C3_Report.pdf) | bonus |

## Current status

| Task | Notebook run | Report built | Where it ran |
|---|---|---|---|
| A1, A2, A3 | yes | yes | CPU |
| B1, B2, B3 | yes | yes | CPU |
| C1 | yes | yes | Google Colab, Tesla T4 |
| C2 | yes | yes | Google Colab, Tesla T4 |
| C3 | yes | yes | Google Colab, Tesla T4 |

All nine tasks have been run and all nine reports are built. The three graded tasks are
A1, B1 and C1; the other six are the bonus.

Pool C downloads its datasets and pretrained models from Hugging Face and needs a GPU, so it
runs on Google Colab or a Kaggle GPU notebook rather than locally. No task needs an API token
or a credential of any kind. The self-contained Colab versions are in `tools/colab/` and can be
opened straight from GitHub.

## How to run

```bash
python -m venv .venv && source .venv/bin/activate    # Python 3.11
pip install -r requirements.txt
```

Then, for any task:

1. Follow `<task folder>/data/README.md` to fetch that task's dataset. Datasets are never
   committed.
2. Run the notebook from top to bottom. It writes its metrics to `<task folder>/results.json`
   and its figures to `<task folder>/figures/`.
3. Build the report: `python tools/report.py A1` (or no argument to build every task that has
   a `results.json`). The PDF lands in `<task folder>/report/70177826_<TASK>_Report.pdf`.

Pool A and Pool B run on a laptop CPU. Pool C needs a GPU — use Google Colab
(*Runtime → Change runtime type → T4 GPU*) or a Kaggle GPU notebook, and report the hardware
and training time in the notebook output, which the report picks up automatically.

## Reports are generated from the notebook output

Every number printed in a report PDF is read from the `results.json` that the notebook wrote
on its last run. No figure is typed into the report by hand, so a report cannot disagree with
the notebook that produced it. Rerunning a notebook and rebuilding its report is the only way
to change a number.

The report text lives in `tools/prose/<TASK>.py` and the shared LaTeX template in
`tools/report.py` (A4, double column, 10 pt).

C1's ten-example table is built the same way. Urdu needs contextual joining and right-to-left
reordering, which matplotlib cannot do and `pdflatex` cannot typeset, so
`tools/examples_figure.py` reads the examples out of `results.json`, lays them out as HTML and
prints them to a vector PDF through headless Chromium in Noto Nastaliq Urdu. `tools/report.py`
runs it automatically when it builds C1, so the table can never drift from the run that
produced it.

## Repository layout

```
AI101-ML-Assignment-70177826/
├── README.md
├── AI_DISCLOSURE.md
├── requirements.txt
├── .gitignore
├── common.py                 shared seed, results writer, figure helper
├── seq2seq.py                shared encoder-decoder with attention (Pool C)
├── tools/
│   ├── report.py             builds a report PDF from a results.json
│   ├── examples_figure.py    typesets C1's Urdu examples table (see tools/fonts/)
│   ├── prose/<TASK>.py       the written sections of each report
│   ├── nbgen.py, tasks_*.py  the generators that produced the notebooks
│   └── smoke_*.py, check_reports.py   test harnesses (see below)
└── <TASK folder>/
    ├── <TASK>_notebook.ipynb executed, with outputs
    ├── results.json          metrics written by the notebook
    ├── figures/
    ├── report/
    │   ├── 70177826_<TASK>_Report.pdf
    │   └── source/           the .tex source of the report
    └── data/README.md        how to download the dataset
```

## Reproducibility

`random_state=42` throughout: NumPy, Python's `random`, scikit-learn splits and estimators, and
PyTorch (including CUDA). Every scaler, encoder, vectoriser, imputer and tokeniser vocabulary is
fitted on the training split only, inside a `Pipeline` or on cached training data, so nothing
from validation or test reaches the fitted parameters. Each test set is evaluated exactly once,
after all tuning is finished.

## Tests

The notebooks were checked before being run on real data:

- `tools/smoke_a.py` and `tools/smoke_b.py` execute the tabular notebooks end to end against
  synthetic data with the same schema, in a throwaway directory, to prove the code runs.
- `tools/check_reports.py` builds all nine reports in a throwaway copy of this repository, so
  template errors surface without fabricated numbers ever touching a real `results.json`.

Synthetic data is only ever used by those harnesses, never by a submitted notebook or report.

## AI use

See [AI_DISCLOSURE.md](AI_DISCLOSURE.md). Each report also ends with its own disclosure section.
