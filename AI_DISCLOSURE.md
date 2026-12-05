# AI Use Disclosure

**Zaid Ashfaq — 70177826 — AI-101 Machine Learning Assignment**

This statement covers all nine tasks in this repository. Each report PDF also carries its own
disclosure section.

> **Before submitting, complete the `[TODO: ...]` slot in this file and in each report.** It is
> the sentence describing how *you* verified the work. Re-run the notebooks, check the printed
> cell outputs against the tables in the reports, then write what you actually did. Do not submit
> with the placeholder still in place.

## Tool used

Claude (Anthropic, Opus 5), through the Claude web interface with a cloud code sandbox.

## What it was used for

- Scaffolding the notebook structure for all nine tasks: cell layout, the section headings that
  mirror the report, and the boilerplate around splitting, pipelines and metric reporting.
- The shared modules `common.py` (seed handling, results writer, figure helper) and `seq2seq.py`
  (the GRU encoder–decoder with Bahdanau attention used in Pool C).
- The LaTeX report template in `tools/report.py` and the written sections in `tools/prose/`.
- Explaining library behaviour and debugging: why a scaler belongs inside a `Pipeline`, how
  `ColumnTransformer` keeps a TF-IDF vectoriser fitted on the training split only, Hugging Face
  `Seq2SeqTrainer` arguments, and tensor-shape errors in the attention decoder.
- Suggesting hyperparameter ranges and plot choices.
- **Executing the notebooks.** The runs behind the committed `results.json` files for A1, A2, A3,
  B1, B2 and B3 were carried out by the tool in its cloud sandbox, from these committed
  notebooks, not typed by hand. Re-running a notebook reproduces its `results.json`.
- **Locating the datasets.** The sandbox could not reach UCI, Kaggle or Hugging Face, so the tool
  located public mirrors on GitHub and verified each against the shape documented in the
  assignment before use (see "Data provenance" below).

## What was not done by AI

No results, metrics, figures or references were invented. Every number in every report is read
programmatically from the `results.json` that the corresponding notebook wrote; the report
builder has no mechanism for a hand-typed number. Where a report needs a human judgement — the
hallucination count in C2, the error tally in C3, the misclassified reviews discussed in B3 —
the notebook prints the examples and marks the variable for you to fill in. Those counts must be
yours.

## Data provenance

The official sources (UCI, Kaggle, Hugging Face) were unreachable from the sandbox, so the five
tabular datasets were obtained from public GitHub mirrors and each was checked against the shape
and class counts stated in the assignment handout before being used:

| Task | Mirror used | Verified against the handout |
|---|---|---|
| A1 | none — ships in scikit-learn | 569 × 30, 212 malignant / 357 benign |
| A2 | `stedy/Machine-Learning-with-R-datasets` | 1030 × 9, strength 2.33–82.60 MPa |
| A3 | `cmustatistics/data-repository` | 13,611 × 17, Dermason 3546 … Bombay 522 |
| B1 | `mtlmh34/AML_Project` | 17,880 × 18, 866 fraudulent (4.84%) |
| B2 | `sagnik10/wine-review-analytics` | 129,971 × 13, points 80–100 |
| B3 | `NadimKawwa/WomeneCommerce` | 23,486 × 10, ratings skewed to 5 |

Each `data/README.md` gives the official download command, which is what a marker re-running this
work should use. If a mirror and the official file ever disagreed, the official file governs.

## How the content was verified

- The shared `seq2seq.py` was tested on a synthetic copy-and-reverse task before being used for
  real training, confirming the attention, greedy decoding and beam search were correct.
- The tabular notebooks were executed against synthetic data with the real schema
  (`tools/smoke_a.py`, `tools/smoke_b.py`) before being run on the real datasets; this caught a
  genuine bug in A2 and B2.
- All nine report templates were compiled in a throwaway copy of the repository
  (`tools/check_reports.py`) so no placeholder number could ever reach a real report.
- Metrics were checked against the scikit-learn, sacreBLEU and ROUGE documentation.
- [TODO: add your own verification here before submitting.]

All experiments, results and analysis in these reports were produced and checked by me, and I
take full responsibility for this work.
