# Data for C3 - Flickr8k

Needs a Kaggle API token (`~/.kaggle/kaggle.json`):

```bash
pip install kaggle
kaggle datasets download -d adityajn105/flickr8k --unzip -p data/
```

Expected layout:

```
data/
  Images/        <- 8,091 .jpg files
  captions.txt   <- image,caption
```

The notebook caches CNN features as `data/feats_resnet50.npy` and `data/feats_effb0.npy`; both are gitignored. Source: <https://www.kaggle.com/datasets/adityajn105/flickr8k>. Needs a GPU for feature extraction.

The dataset itself is **not** committed to this repository (see the root `.gitignore`).
