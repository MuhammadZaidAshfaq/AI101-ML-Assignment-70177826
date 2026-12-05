# Data for C1 - OPUS-100 English-Urdu

Downloaded on the fly by the `datasets` library, no manual step:

```bash
pip install datasets transformers sacrebleu sentencepiece
```
```python
from datasets import load_dataset
ds = load_dataset("Helsinki-NLP/opus-100", "en-ur")
```

The pretrained comparison model `Helsinki-NLP/opus-mt-en-ur` is fetched the same way.

Source: <https://huggingface.co/datasets/Helsinki-NLP/opus-100> (CC BY 4.0). Needs a GPU: use Colab (Runtime -> Change runtime type -> T4 GPU) or a Kaggle GPU notebook.

The dataset itself is **not** committed to this repository (see the root `.gitignore`).
