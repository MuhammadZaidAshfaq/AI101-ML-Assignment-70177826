# Data for B3 - Women's E-Commerce Clothing Reviews

Needs a Kaggle API token (`~/.kaggle/kaggle.json`):

```bash
pip install kaggle
kaggle datasets download -d nicapotato/womens-ecommerce-clothing-reviews --unzip -p data/
```

Expected file: `data/Womens Clothing E-Commerce Reviews.csv` (read with `index_col=0`).

Source: <https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews> (CC0).

The dataset itself is **not** committed to this repository (see the root `.gitignore`).

## Mirror actually used for the committed run

The official host above was unreachable from the sandbox that produced the committed
`results.json`, so the file was taken from this public GitHub mirror:

    https://github.com/NadimKawwa/WomeneCommerce (Womens Clothing E-Commerce Reviews.csv)

It was checked against the shape stated in the assignment handout before use: 23,486 rows x 10 columns, ratings 1:842 2:1565 3:2871 4:5077 5:13131.

**Use the official command above when reproducing this work.** The mirror is recorded only so the
provenance of the committed numbers is traceable; if the two ever disagree, the official file
governs.
