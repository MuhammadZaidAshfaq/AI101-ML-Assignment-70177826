# Running Pool C (C1, C2, C3) on a free GPU

Pool A and Pool B run on a CPU and are already done. Pool C needs a GPU and downloads models
and datasets from Hugging Face and Kaggle, so it has to run on Google Colab or a Kaggle
notebook. Each Pool C notebook now opens with an **Environment setup** cell that installs the
packages and prints which GPU you got.

## Google Colab

1. Open <https://colab.research.google.com> → **File → New notebook**.
2. **Runtime → Change runtime type → T4 GPU → Save.** Do this before running anything; the
   setup cell prints `GPU: NONE` if you forget.
3. In the first cell:

   ```python
   !git clone https://github.com/MuhammadZaidAshfaq/AI101-ML-Assignment-70177826.git
   %cd AI101-ML-Assignment-70177826/C1_EN_UR_Translation
   ```

4. **File → Open notebook → GitHub tab**, paste the repo URL, and open `C1_notebook.ipynb`.
   Alternatively run `%run` nothing — just open the notebook from the cloned folder in the file
   browser on the left.
5. Run the Environment setup cell, then run the rest top to bottom.
6. When it finishes, download `results.json` and the `figures/` folder, drop them into the task
   folder in your local clone, and build the report:

   ```bash
   python tools/report.py C1
   ./tools/commit_task.sh C1
   ```

Colab disconnects idle sessions, so keep the tab open. C1 and C2 each take roughly an hour on a
T4; C3 is faster once the CNN features are cached.

## Kaggle notebooks

1. <https://www.kaggle.com/code> → **New Notebook**.
2. **Settings → Accelerator → GPU** (needs phone verification once).
3. For C3, use **Add Input** and search for `adityajn105/flickr8k` instead of using the Kaggle
   API; then set `DATA = Path("/kaggle/input/flickr8k")` at the top of the data cell.
4. Otherwise the steps are the same as Colab.

## Task-specific notes

**C1 — English → Urdu.** The setup cell installs `fonts-noto-core` so the ten example
translations render as readable Urdu in the figure the report embeds. If the font is still
missing the notebook says so and writes `figures/examples_c1.csv`; paste a screenshot of that
into the report instead. Expect the pretrained MarianMT model to beat the from-scratch GRU by a
wide margin — the report discusses why, including possible training-data contamination.

**C2 — XSum summarisation.** After generating summaries, the notebook prints 20 of Model 2's
outputs next to their articles and sets `MANUAL_HALLUCINATIONS` to an automatic proxy count.
**Read those 20 yourself and overwrite that number** before building the report. The automatic
proxy over-counts, because it flags paraphrase as fabrication.

**C3 — Image captioning.** Feature extraction for 8,091 images runs once and is cached to
`data/feats_resnet50.npy` and `data/feats_effb0.npy`; both are gitignored. Near the end the
notebook prints six captions and leaves an `ERRORS` dictionary (counting, colour, action,
gendered assumption) at zero — **fill in your own tally** from those six before building the
report.

Those two counts and the C1 error reading are the parts of the assignment that are meant to be
your judgement, not a computed number. The notebooks mark every place where that applies.

## Saving the hardware and timing

The brief asks you to state the platform, GPU and training time. The notebooks capture all three
automatically (`torch.cuda.get_device_name` plus wall-clock timers) and the report prints them
in the Methodology section, so there is nothing to type in by hand.
