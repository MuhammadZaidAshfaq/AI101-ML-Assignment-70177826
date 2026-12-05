# Data for B1 - Real or Fake Job Posting Prediction (EMSCAD)

Needs a Kaggle API token (`~/.kaggle/kaggle.json`):

```bash
pip install kaggle
kaggle datasets download -d shivamb/real-or-fake-fake-jobposting-prediction --unzip -p data/
```

Expected file: `data/fake_job_postings.csv`. On Kaggle Notebooks use **Add Input** instead and point `DATA` at `/kaggle/input/...`.

Source: <https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction> (CC BY-NC-SA 4.0).

The dataset itself is **not** committed to this repository (see the root `.gitignore`).

## Mirror actually used for the committed run

The official host above was unreachable from the sandbox that produced the committed
`results.json`, so the file was taken from this public GitHub mirror:

    https://github.com/mtlmh34/AML_Project (fake_job_postings.csv.zip)

It was checked against the shape stated in the assignment handout before use: 17,880 rows x 18 columns, 866 fraudulent (4.84%).

**Use the official command above when reproducing this work.** The mirror is recorded only so the
provenance of the committed numbers is traceable; if the two ever disagree, the official file
governs.
