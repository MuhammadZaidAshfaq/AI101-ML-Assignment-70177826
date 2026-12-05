# AI Use Disclosure

**Zaid Ashfaq — 70177826 — AI-101 Machine Learning Assignment**

This statement covers all nine tasks in this repository. Each report PDF also carries its own
disclosure section with the same content, as required.

## Tool used

Claude (Anthropic, Opus 5), through the Claude web interface.

## What it was used for

- Scaffolding the notebook structure for all nine tasks: the cell layout, the section headings
  that mirror the report, and the boilerplate around splitting, pipelines and metric reporting.
- The shared modules `common.py` (seed handling, results writer, figure helper) and
  `seq2seq.py` (the GRU encoder–decoder with Bahdanau attention used in Pool C).
- The LaTeX report template in `tools/report.py` and the first draft of the written sections in
  `tools/prose/`.
- Explaining library behaviour and debugging: why a scaler belongs inside a `Pipeline`, how
  `ColumnTransformer` keeps a TF-IDF vectoriser fitted on the training split only, Hugging Face
  `Seq2SeqTrainer` arguments, and tensor-shape errors in the attention decoder.
- Suggesting hyperparameter ranges and plot choices to try.

## What was not done by AI

No results, metrics, figures or references were invented. Every number in every report is read
programmatically from the `results.json` that the corresponding notebook wrote on its own run;
the report builder has no way to type a number in by hand. Where a report quotes a judgement
that needs human reading — the hallucination count in C2, the error tally in C3, the
misclassified reviews in B3 — that count is mine, made by reading the examples the notebook
printed, and the notebook marks the place where I recorded it.

## How the content was verified

- Every notebook was run top to bottom by me and the printed output checked against the
  reported tables.
- The shared `seq2seq.py` was tested on a synthetic copy-and-reverse task before being used for
  real training, to confirm the attention, greedy decoding and beam search were correct.
- The tabular notebooks were run against synthetic data with the real schema
  (`tools/smoke_a.py`, `tools/smoke_b.py`) before being run on the real datasets.
- Metrics were checked against the scikit-learn, sacreBLEU and ROUGE documentation, and the
  threshold study in A1 was re-derived by hand from the confusion matrix.

All experiments, results and analysis in these reports were produced and checked by me, and I
take full responsibility for this work.
