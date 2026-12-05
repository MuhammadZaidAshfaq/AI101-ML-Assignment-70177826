# Data for C2 - XSum (Extreme Summarisation, BBC)

Downloaded on the fly by the `datasets` library:

```bash
pip install datasets transformers evaluate rouge-score
```
```python
from datasets import load_dataset
ds = load_dataset("EdinburghNLP/xsum")
```

If the loader asks for `trust_remote_code=True`, pass it. The notebook samples 20k/1k/1k from the official splits with seed 42.

Source: <https://huggingface.co/datasets/EdinburghNLP/xsum>. Needs a GPU for the t5-small fine-tune.

The dataset itself is **not** committed to this repository (see the root `.gitignore`).
