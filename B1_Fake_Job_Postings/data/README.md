# Data for B1 - Real or Fake Job Posting Prediction (EMSCAD)

Needs a Kaggle API token (`~/.kaggle/kaggle.json`):

```bash
pip install kaggle
kaggle datasets download -d shivamb/real-or-fake-fake-jobposting-prediction --unzip -p data/
```

Expected file: `data/fake_job_postings.csv`. On Kaggle Notebooks use **Add Input** instead and point `DATA` at `/kaggle/input/...`.

Source: <https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction> (CC BY-NC-SA 4.0).

The dataset itself is **not** committed to this repository (see the root `.gitignore`).
