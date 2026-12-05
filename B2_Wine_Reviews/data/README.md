# Data for B2 - Wine Reviews (WineEnthusiast)

Needs a Kaggle API token (`~/.kaggle/kaggle.json`):

```bash
pip install kaggle
kaggle datasets download -d zynicide/wine-reviews --unzip -p data/
```

Expected file: `data/winemag-data-130k-v2.csv` (the notebook reads it with `index_col=0`).

Source: <https://www.kaggle.com/datasets/zynicide/wine-reviews> (CC BY-NC-SA 4.0).

The dataset itself is **not** committed to this repository (see the root `.gitignore`).

## Mirror actually used for the committed run

The official host above was unreachable from the sandbox that produced the committed
`results.json`, so the file was taken from this public GitHub mirror:

    https://github.com/sagnik10/wine-review-analytics (winemag-data-130k-v2.csv)

It was checked against the shape stated in the assignment handout before use: 129,971 rows x 13 columns, points 80-100, price missing 6.9%.

**Use the official command above when reproducing this work.** The mirror is recorded only so the
provenance of the committed numbers is traceable; if the two ever disagree, the official file
governs.
