# Data for B2 - Wine Reviews (WineEnthusiast)

Needs a Kaggle API token (`~/.kaggle/kaggle.json`):

```bash
pip install kaggle
kaggle datasets download -d zynicide/wine-reviews --unzip -p data/
```

Expected file: `data/winemag-data-130k-v2.csv` (the notebook reads it with `index_col=0`).

Source: <https://www.kaggle.com/datasets/zynicide/wine-reviews> (CC BY-NC-SA 4.0).

The dataset itself is **not** committed to this repository (see the root `.gitignore`).
