# Data for C3 - Flickr8k

8,091 images with five human captions each (40,455 in total). The notebook downloads it
itself, from a Hugging Face mirror that needs no credentials:

```python
from huggingface_hub import hf_hub_download   # repo: shivangibithel/Flickr8k
```

It unpacks to exactly this layout:

```
data/
  Images/        <- 8,091 .jpg files
  captions.txt   <- image,caption   (one row per caption)
```

| Source | Needs | Note |
|---|---|---|
| [`shivangibithel/Flickr8k`](https://huggingface.co/datasets/shivangibithel/Flickr8k) | nothing | what the notebook uses; `captions.txt` is byte-for-byte the Kaggle file |
| [`adityajn105/flickr8k`](https://www.kaggle.com/datasets/adityajn105/flickr8k) | a Kaggle API token | the original; `kaggle datasets download -d adityajn105/flickr8k --unzip -p data/` |

Flickr8k is distributed for research use; the images are Flickr photographs held by their
respective owners.

The notebook caches CNN features as `data/feats_resnet50.npy` and `data/feats_effb0.npy`.
Neither those nor the dataset are committed (see the root `.gitignore`). Feature extraction
needs a GPU.
