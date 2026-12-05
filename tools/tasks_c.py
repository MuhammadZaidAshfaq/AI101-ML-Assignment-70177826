from nbgen import build

SETUP_C1 = r"""# Colab / Kaggle setup for C1 -- run this first on a GPU runtime
!pip -q install "transformers>=4.40" datasets sacrebleu sentencepiece
!apt-get -qq install fonts-noto-core > /dev/null   # Urdu glyphs for the examples figure
import matplotlib.font_manager as fm; fm._load_fontmanager(try_read_cache=False)

# This notebook imports common.py and seq2seq.py from the repository root, so run it from
# inside the task folder:
#   !git clone https://github.com/MuhammadZaidAshfaq/AI101-ML-Assignment-70177826.git
#   %cd AI101-ML-Assignment-70177826/C1_EN_UR_Translation
import torch
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available()
      else "NONE - switch to Runtime > Change runtime type > T4 GPU")
"""

SETUP_C2 = r"""# Colab / Kaggle setup for C2 -- run this first on a GPU runtime
!pip -q install "transformers>=4.40" datasets evaluate rouge-score accelerate

#   !git clone https://github.com/MuhammadZaidAshfaq/AI101-ML-Assignment-70177826.git
#   %cd AI101-ML-Assignment-70177826/C2_News_Summarisation
import torch
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available()
      else "NONE - switch to Runtime > Change runtime type > T4 GPU")
"""

SETUP_C3 = r"""# Colab / Kaggle setup for C3 -- run this first on a GPU runtime
!pip -q install kaggle nltk

# Flickr8k comes from Kaggle. On Colab, upload your kaggle.json first:
#   from google.colab import files; files.upload()
#   !mkdir -p ~/.kaggle && cp kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
#   !kaggle datasets download -d adityajn105/flickr8k --unzip -p data/
# On a Kaggle notebook use Add Input instead and set DATA = Path("/kaggle/input/flickr8k").
#
#   !git clone https://github.com/MuhammadZaidAshfaq/AI101-ML-Assignment-70177826.git
#   %cd AI101-ML-Assignment-70177826/C3_Image_Captioning
import torch
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available()
      else "NONE - switch to Runtime > Change runtime type > T4 GPU")
"""

HEADER_C = '''import sys, warnings, time
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))
warnings.filterwarnings("ignore")
from common import *
from seq2seq import *

import numpy as np, pandas as pd, matplotlib.pyplot as plt
import torch
plt.rcParams.update({"figure.dpi": 110, "font.size": 8})

set_seed()
R = Results(reset=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GPU = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only"
print("random seed:", SEED, "| device:", DEVICE, "|", GPU)
R.set("hardware", GPU)'''


def c1():
    S = []
    S.append(("1-3. Introduction, problem statement and dataset", [
        '''from collections import Counter
import re
from datasets import load_dataset          # pip install datasets

N_TRAIN_POOL = 100_000       # cleaned down to the subset used for training
ds = load_dataset("Helsinki-NLP/opus-100", "en-ur")
train_raw = ds["train"].select(range(min(N_TRAIN_POOL, len(ds["train"]))))
val_raw, test_raw = ds["validation"], ds["test"]
print({k: len(v) for k, v in ds.items()})
print("working pool:", len(train_raw), "| validation:", len(val_raw), "| test:", len(test_raw))'''
    ]))

    S.append(("3. Cleaning, with counts reported after every filter", [
        '''URDU = re.compile(r"[\\u0600-\\u06FF]")

def to_pairs(split):
    return [(ex["translation"]["en"].strip(), ex["translation"]["ur"].strip()) for ex in split]

def clean(pairs, max_tok=30, max_ratio=3.0, dedup=True, require_urdu=True, log=None):
    steps, out, seen = [], [], set()
    n = len(pairs); steps.append(["Raw pairs", n, 0])
    stage = [(e, u) for e, u in pairs if e and u]
    steps.append(["Remove empty sides", len(stage), n - len(stage)]); n = len(stage)
    if dedup:
        tmp = []
        for e, u in stage:
            if (e, u) not in seen:
                seen.add((e, u)); tmp.append((e, u))
        stage = tmp
        steps.append(["Remove duplicate pairs", len(stage), n - len(stage)]); n = len(stage)
    if require_urdu:
        stage = [(e, u) for e, u in stage if URDU.search(u)]
        steps.append(["Target must contain Urdu script", len(stage), n - len(stage)]); n = len(stage)
    stage = [(e, u) for e, u in stage if len(e.split()) <= max_tok and len(u.split()) <= max_tok]
    steps.append([f"Drop sentences longer than {max_tok} tokens", len(stage), n - len(stage)]); n = len(stage)
    stage = [(e, u) for e, u in stage
             if 1 / max_ratio <= (len(e.split()) + 1) / (len(u.split()) + 1) <= max_ratio]
    steps.append([f"Drop length ratio > {max_ratio:g}", len(stage), n - len(stage)])
    if log is not None:
        log.extend(steps)
    return stage

log = []
train = clean(to_pairs(train_raw), log=log)
val = clean(to_pairs(val_raw))
test_pairs = to_pairs(test_raw)       # the official test set is scored as published
print(pd.DataFrame(log, columns=["filter", "pairs left", "removed"]).to_string(index=False))
print("train:", len(train), " validation:", len(val), " test:", len(test_pairs))
R.set("extra_tables", [{"caption": "Cleaning the training pool: pairs remaining after each filter.",
                        "cols": ["Filter", "Pairs left", "Removed"], "rows": log, "better": []}])'''
    ]))

    S.append(("4. Dataset statistics, tokenisation and the vocabularies", [
        '''def tok_en(s):
    return re.findall(r"\\w+|[^\\w\\s]", s.lower())

def tok_ur(s):
    return s.split()

src_tr = [tok_en(e) for e, _ in train]
tgt_tr = [tok_ur(u) for _, u in train]
src_va = [tok_en(e) for e, _ in val]
tgt_va = [tok_ur(u) for _, u in val]
src_te = [tok_en(e) for e, _ in test_pairs]

# Word-level tokenisation with a capped vocabulary: with ~30-token sentences and a 16k cap the
# OOV rate stays low, the embedding table stays small enough to train on one free GPU, and the
# attention heat-map stays readable because each column is a real word.
# Vocabulary cap scales with hardware: the output softmax is the dominant cost on a CPU.
SRC_MAX, TGT_MAX, MIN_FREQ = (16000, 16000, 2) if torch.cuda.is_available() else (8000, 8000, 3)
src_vocab = Vocab(Counter(t for s in src_tr for t in s), SRC_MAX, MIN_FREQ)
tgt_vocab = Vocab(Counter(t for s in tgt_tr for t in s), TGT_MAX, MIN_FREQ)
oov_src = src_vocab.oov_rate(src_te)
oov_tgt = tgt_vocab.oov_rate([tok_ur(u) for _, u in test_pairs])
len_en = [len(s) for s in src_tr]; len_ur = [len(s) for s in tgt_tr]
print(f"English vocab {len(src_vocab)}  Urdu vocab {len(tgt_vocab)}")
print(f"OOV on test: English {oov_src * 100:.2f}%  Urdu {oov_tgt * 100:.2f}%")
print(f"mean/median length  English {np.mean(len_en):.1f}/{np.median(len_en):.0f}"
      f"  Urdu {np.mean(len_ur):.1f}/{np.median(len_ur):.0f}")

R.set("stats", [
    ["Training pairs (after cleaning)", len(train)],
    ["Validation / test pairs", f"{len(val)} / {len(test_pairs)}"],
    ["Mean / median length (English)", f"{np.mean(len_en):.1f} / {np.median(len_en):.0f} tokens"],
    ["Mean / median length (Urdu)", f"{np.mean(len_ur):.1f} / {np.median(len_ur):.0f} tokens"],
    ["Vocabulary (English / Urdu)", f"{len(src_vocab)} / {len(tgt_vocab)}"],
    ["OOV rate on test (English / Urdu)", f"{oov_src * 100:.2f}% / {oov_tgt * 100:.2f}%"],
    ["Tokenisation", f"word level, min_freq={MIN_FREQ}, cap {SRC_MAX}"],
])''',
        '''fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
ax[0].hist(len_en, bins=30, alpha=0.65, color="0.3", label="English")
ax[0].hist(len_ur, bins=30, alpha=0.65, color="0.7", label="Urdu")
ax[0].set_xlabel("sentence length (tokens)"); ax[0].set_ylabel("pairs")
ax[0].set_title("Sentence lengths after cleaning"); ax[0].legend(fontsize=6)
ax[1].scatter(len_en[:4000], len_ur[:4000], s=2, alpha=0.2, color="0.3")
ax[1].set_xlabel("English tokens"); ax[1].set_ylabel("Urdu tokens")
ax[1].set_title("Urdu output is usually a little longer")
plt.tight_layout(); savefig(fig, "eda"); plt.show()
R.set("figs", {"eda": "figures/eda.png"})'''
    ]))

    S.append(("5. Model 1: GRU encoder-decoder with Bahdanau attention (trained here)", [
        '''X_tr = [src_vocab.encode(s) for s in src_tr]
Y_tr = [tgt_vocab.encode(s) for s in tgt_tr]
X_va = [src_vocab.encode(s) for s in src_va]
Y_va = [tgt_vocab.encode(s) for s in tgt_va]
X_te = [src_vocab.encode(s) for s in src_te]

# GPU settings follow the brief's intent; the CPU fallback shrinks the network so training
# finishes in hours rather than days. The hardware actually used is reported automatically.
if torch.cuda.is_available():
    EMB, HID, BS, LR, EPOCHS, PATIENCE, DROPOUT = 256, 512, 64, 1e-3, 20, 3, 0.3
else:
    EMB, HID, BS, LR, EPOCHS, PATIENCE, DROPOUT = 128, 256, 64, 2e-3, 12, 2, 0.2
    torch.set_num_threads(max(1, __import__('os').cpu_count()))
model = Seq2Seq(len(src_vocab), len(tgt_vocab), EMB, HID, DROPOUT).to(DEVICE)
print(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")
hist = fit(model, (X_tr, Y_tr), (X_va, Y_va), DEVICE, epochs=EPOCHS, bs=BS, lr=LR,
           patience=PATIENCE, ckpt="best_gru.pt")
print(f"trained {hist['epochs_run']} epochs in {hist['minutes']:.1f} min on {GPU}")

R.set("params", [
    ["GRU + Bahdanau attention (Model 1)",
     f"embedding {EMB}; hidden {HID}; dropout {DROPOUT}; Adam lr {LR}; batch {BS}; teacher forcing 1.0",
     f"{hist['epochs_run']} epochs (early stopping, patience {PATIENCE}), best val loss {hist['best_val']:.4f}"],
    ["MarianMT opus-mt-en-ur (Model 2)", "pretrained, evaluated as published", "beam search, num_beams=4"],
])
R.set("params_note", f"Model 1 trained on {GPU} for {hist['minutes']:.1f} minutes. Early stopping on validation loss. random_state=42.")
loss_curve(hist, title="Model 1 training curve"); plt.show()
R.update("figs", {"loss": "figures/loss.png"})'''
    ]))

    S.append(("6. Decoding: greedy against beam search, and the pretrained MarianMT baseline", [
        '''import sacrebleu          # pip install sacrebleu

refs = [u for _, u in test_pairs]

def detok(ids):
    return " ".join(tgt_vocab.decode(ids))

t0 = time.time()
greedy_out = []
for i in range(0, len(X_te), 64):
    chunk = X_te[i:i + 64]
    s = pad_batch(chunk, DEVICE)
    greedy_out += [detok(o) for o in model.greedy(s, (s != PAD).sum(1), max_len=50)]
print(f"greedy decoding done in {time.time() - t0:.0f}s")

t0 = time.time()
beam_out = []
for x in X_te:
    s = pad_batch([x], DEVICE)
    beam_out.append(detok(model.beam(s, (s != PAD).sum(1), k=4, max_len=50)))
print(f"beam search (k=4) done in {time.time() - t0:.0f}s")''',
        '''from transformers import MarianMTModel, MarianTokenizer

MT = "Helsinki-NLP/opus-mt-en-ur"
mtok = MarianTokenizer.from_pretrained(MT)
mmodel = MarianMTModel.from_pretrained(MT).to(DEVICE).eval()
srcs = [e for e, _ in test_pairs]
marian_out = []
with torch.no_grad():
    for i in range(0, len(srcs), 32):
        b = mtok(srcs[i:i + 32], return_tensors="pt", padding=True, truncation=True, max_length=64).to(DEVICE)
        gen = mmodel.generate(**b, num_beams=4, max_length=64)
        marian_out += mtok.batch_decode(gen, skip_special_tokens=True)
print("MarianMT done:", len(marian_out), "translations")''',
        '''def score(hyp):
    return (sacrebleu.corpus_bleu(hyp, [refs]).score, sacrebleu.corpus_chrf(hyp, [refs]).score)

rows = []
for name, hyp in [("Model 1: GRU + attention, greedy", greedy_out),
                  ("Model 1: GRU + attention, beam k=4", beam_out),
                  ("Model 2: MarianMT (pretrained)", marian_out)]:
    b, c = score(hyp)
    rows.append([name, b, c])
    print(f"{name:40s} BLEU {b:6.2f}  chrF {c:6.2f}")
R.set("results", table(["System", "sacreBLEU", "chrF"], rows, [None, "max", "max"]))
R.set("results_caption", f"Scores on the {len(test_pairs)} official OPUS-100 en-ur test pairs. Best value in bold.")'''
    ]))

    S.append(("6.1 BLEU by source-length bucket and the attention heat-map", [
        '''buckets = [(1, 5), (6, 10), (11, 20), (21, 100)]
bucket_rows, bucket = [], {}
for lo, hi in buckets:
    idx = [i for i, s in enumerate(src_te) if lo <= len(s) <= hi]
    if not idx:
        continue
    lab = f"{lo}-{hi if hi < 100 else '30+'}"
    r = [refs[i] for i in idx]
    b1 = sacrebleu.corpus_bleu([beam_out[i] for i in idx], [r]).score
    b2 = sacrebleu.corpus_bleu([marian_out[i] for i in idx], [r]).score
    bucket[lab] = [b1, b2, len(idx)]
    bucket_rows.append([lab, len(idx), b1, b2])
R.set("extra_tables", R.d["extra_tables"] + [{
    "caption": "BLEU by source-sentence length: Model 1 (beam) against the pretrained MarianMT.",
    "cols": ["Source length (tokens)", "n", "Model 1 BLEU", "MarianMT BLEU"], "rows": bucket_rows, "better": []}])
print(bucket_rows)''',
        '''show = [i for i, s in enumerate(src_te) if 4 <= len(s) <= 9][:2]
fig, axs = plt.subplots(1, 3, figsize=(9.6, 3.0))
ep = range(1, len(hist["train"]) + 1)
axs[0].plot(ep, hist["train"], "k-o", ms=3, label="train")
axs[0].plot(ep, hist["val"], "0.5", ls="--", marker="s", ms=3, label="validation")
axs[0].set_xlabel("epoch"); axs[0].set_ylabel("cross-entropy loss")
axs[0].set_title("Model 1 training curve", fontsize=8); axs[0].legend(fontsize=6)
ax = axs[1:]
for a, i in zip(ax, show):
    s = pad_batch([X_te[i]], DEVICE)
    out, att = model.greedy(s, (s != PAD).sum(1), max_len=20, return_att=True)
    toks_out = tgt_vocab.decode(out[0])[:12] or ["<empty>"]
    A = att[0, :len(toks_out), :len(src_te[i])].cpu().numpy()
    a.imshow(A, cmap="gray_r", aspect="auto")
    a.set_xticks(range(len(src_te[i]))); a.set_xticklabels(src_te[i], rotation=90, fontsize=6)
    a.set_yticks(range(len(toks_out))); a.set_yticklabels(range(1, len(toks_out) + 1), fontsize=6)
    a.set_ylabel("output position"); a.set_title("Attention over the source", fontsize=8)
plt.tight_layout(); savefig(fig, "key"); plt.show()
R.update("figs", {"key": "figures/key.png"})
R.set("fig_captions", {
    "eda": "Sentence-length distributions after cleaning and English against Urdu length per pair.",
    "key": "Left: training and validation loss for Model 1, stopped early on validation loss. Centre and right: attention weights for two test sentences, with output positions numbered because Urdu script does not render in this template.",
    "loss": "Training and validation loss for Model 1."})'''
    ]))

    S.append(("6.2 Error analysis over ten examples", [
        '''unk_rate = float(np.mean([h.count("<unk>") > 0 for h in beam_out]))

def repeats(h):
    w = h.split()
    return any(w[i] == w[i + 1] == w[i + 2] for i in range(len(w) - 2)) if len(w) > 2 else False

rep_rate = float(np.mean([repeats(h) for h in beam_out]))
empty_rate = float(np.mean([len(h.split()) == 0 for h in beam_out]))
len_ratio = float(np.mean([len(h.split()) / max(len(r.split()), 1) for h, r in zip(beam_out, refs)]))
print(f"outputs containing <unk>: {unk_rate * 100:.1f}%  with a 3-gram repeat: {rep_rate * 100:.1f}%"
      f"  empty: {empty_rate * 100:.1f}%  mean length ratio vs reference: {len_ratio:.2f}")

examples = [{"source": srcs[i], "reference": refs[i], "model1": beam_out[i], "marian": marian_out[i]}
            for i in range(0, min(len(srcs), 2000), 200)][:10]
pd.DataFrame(examples).to_csv("figures/examples_c1.csv", index=False)

# Render the table as an image. pdflatex cannot typeset Urdu, so the report embeds this PNG.
import matplotlib.font_manager as fm
urdu = None
for cand in ["Noto Nastaliq Urdu", "Noto Naskh Arabic", "Jameel Noori Nastaleeq", "Nafees Nastaleeq"]:
    try:
        fm.findfont(cand, fallback_to_default=False)
        urdu = cand
        break
    except Exception:
        continue
if urdu is None:
    print("No Urdu font found. On Colab run:  !apt-get -qq install fonts-noto-core fonts-nafees")
    print("then re-run this cell; otherwise paste a screenshot of examples_c1.csv into the report.")
else:
    print("using font:", urdu)

def shape(s):
    """Urdu is right-to-left; matplotlib does not reorder, so reverse for display."""
    return s[::-1]

fig, ax = plt.subplots(figsize=(13, 0.62 * len(examples) + 0.9))
ax.axis("off")
cells = [[e["source"][:58],
          shape(e["reference"][:48]), shape(e["model1"][:48]), shape(e["marian"][:48])]
         for e in examples]
tb = ax.table(cellText=cells, colLabels=["Source (English)", "Reference (Urdu)",
                                         "Model 1 (beam)", "Model 2 MarianMT"],
              cellLoc="left", loc="center")
tb.auto_set_font_size(False); tb.set_fontsize(7); tb.scale(1, 1.5)
for (r, c), cell in tb.get_celld().items():
    if c > 0 and urdu:
        cell.get_text().set_fontfamily(urdu)
    if r == 0:
        cell.get_text().set_fontweight("bold")
ax.set_title("Ten test translations", fontsize=9)
savefig(fig, "examples"); plt.show()
R.update("figs", {"examples": "figures/examples.png"})
R.update("fig_captions", {"examples": "Ten test sentences with the reference, Model 1 (beam k=4) and MarianMT. Urdu is rendered as an image because pdflatex cannot typeset Nastaliq."})
R.set("examples", examples)''',
        '''R.set("facts", dict(
    bleu_greedy=rows[0][1], chrf_greedy=rows[0][2],
    bleu_beam=rows[1][1], chrf_beam=rows[1][2],
    bleu_marian=rows[2][1], chrf_marian=rows[2][2],
    beam_gain=rows[1][1] - rows[0][1], gap=rows[2][1] - rows[1][1],
    gap_ratio=(rows[2][1] / rows[1][1]) if rows[1][1] > 0 else float("nan"),
    unk_rate=unk_rate, rep_rate=rep_rate, empty_rate=empty_rate, len_ratio=len_ratio,
    bucket=bucket, n_train=len(train), n_test=len(test_pairs),
    oov_src=float(oov_src), oov_tgt=float(oov_tgt),
    src_vocab=len(src_vocab), tgt_vocab=len(tgt_vocab),
    minutes=hist["minutes"], epochs=hist["epochs_run"], hardware=GPU,
    removed_total=log[0][1] - log[-1][1],
))
print("results.json written")'''
    ]))
    build("C1_EN_UR_Translation", "C1_notebook.ipynb",
          "C1 - English-to-Urdu Neural Machine Translation", S, header=HEADER_C, setup=SETUP_C1, citations=[
        'B. Zhang, P. Williams, I. Titov and R. Sennrich, "Improving massively multilingual neural machine translation and zero-shot translation (OPUS-100)", ACL 2020. Dataset: https://huggingface.co/datasets/Helsinki-NLP/opus-100 (CC BY 4.0).',
        'J. Tiedemann and S. Thottingal, "OPUS-MT: Building open translation services for the world", EAMT 2020. Model: https://huggingface.co/Helsinki-NLP/opus-mt-en-ur',
        'D. Bahdanau, K. Cho and Y. Bengio, "Neural machine translation by jointly learning to align and translate", ICLR 2015.',
        'M. Post, "A call for clarity in reporting BLEU scores", WMT 2018 (sacreBLEU).',
    ])


def c2():
    S = []
    S.append(("1-3. Introduction, problem statement and dataset", [
        '''from collections import Counter
import re
from datasets import load_dataset

ds = load_dataset("EdinburghNLP/xsum")
train = ds["train"].shuffle(seed=SEED).select(range(20_000))
val = ds["validation"].shuffle(seed=SEED).select(range(1_000))
test = ds["test"].shuffle(seed=SEED).select(range(1_000))
print({k: len(v) for k, v in ds.items()})
print("subsets:", len(train), len(val), len(test))'''
    ]))

    S.append(("4. Dataset statistics: length, compression and novel bigrams", [
        '''def words(s):
    return re.findall(r"\\w+", s.lower())

art_len = [len(words(x)) for x in train["document"][:5000]]
sum_len = [len(words(x)) for x in train["summary"][:5000]]
comp = [a / max(s, 1) for a, s in zip(art_len, sum_len)]

def novel_bigrams(doc, summ):
    d = words(doc); s = words(summ)
    db = {(d[i], d[i + 1]) for i in range(len(d) - 1)}
    sb = [(s[i], s[i + 1]) for i in range(len(s) - 1)]
    return np.mean([b not in db for b in sb]) if sb else np.nan

nov = np.nanmean([novel_bigrams(d, s) for d, s in zip(train["document"][:2000], train["summary"][:2000])])
print(f"article words  mean {np.mean(art_len):.0f}  median {np.median(art_len):.0f}  p95 {np.percentile(art_len, 95):.0f}")
print(f"summary words  mean {np.mean(sum_len):.1f}  median {np.median(sum_len):.0f}  p95 {np.percentile(sum_len, 95):.0f}")
print(f"compression ratio (median) {np.median(comp):.1f}x   novel bigrams in the summary {nov * 100:.1f}%")

R.set("stats", [
    ["Articles (train / validation / test)", f"{len(train)} / {len(val)} / {len(test)}"],
    ["Article words: mean / median / p95", f"{np.mean(art_len):.0f} / {np.median(art_len):.0f} / {np.percentile(art_len, 95):.0f}"],
    ["Summary words: mean / median / p95", f"{np.mean(sum_len):.1f} / {np.median(sum_len):.0f} / {np.percentile(sum_len, 95):.0f}"],
    ["Median compression ratio", f"{np.median(comp):.1f}x"],
    ["Novel bigrams in the summary (%)", f"{nov * 100:.1f}"],
    ["Source", "XSum (BBC), sampled from the official splits with seed 42"],
])''',
        '''fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.4))
ax[0].hist(np.clip(art_len, 0, 1200), bins=40, color="0.45")
ax[0].set_xlabel("words per article"); ax[0].set_ylabel("articles"); ax[0].set_title("Article length")
ax[1].hist(sum_len, bins=30, color="0.45")
ax[1].set_xlabel("words per summary"); ax[1].set_title("Summaries are one sentence")
ax[2].hist(np.clip(comp, 0, 80), bins=40, color="0.45")
ax[2].set_xlabel("compression ratio"); ax[2].set_title(f"Median {np.median(comp):.0f}x compression")
plt.tight_layout(); savefig(fig, "eda"); plt.show()
R.set("figs", {"eda": "figures/eda.png"})'''
    ]))

    S.append(("5. Baseline (Lead-1) and Model 1: LSTM/GRU encoder-decoder with attention", [
        '''import evaluate
rouge = evaluate.load("rouge")
refs_test = list(test["summary"])

def lead1(doc):
    parts = re.split(r"(?<=[.!?])\\s+", doc.strip())
    return parts[0] if parts else doc[:200]

lead_out = [lead1(d) for d in test["document"]]
lead_scores = rouge.compute(predictions=lead_out, references=refs_test)
print("Lead-1:", {k: round(v * 100, 2) for k, v in lead_scores.items()})''',
        '''SRC_LEN, TGT_LEN, VOCAB = 400, 40, 30000
src_tr = [words(d)[:SRC_LEN] for d in train["document"]]
tgt_tr = [words(s)[:TGT_LEN] for s in train["summary"]]
src_va = [words(d)[:SRC_LEN] for d in val["document"]]
tgt_va = [words(s)[:TGT_LEN] for s in val["summary"]]
src_te = [words(d)[:SRC_LEN] for d in test["document"]]

vocab = Vocab(Counter(t for s in src_tr + tgt_tr for t in s), VOCAB, 2)
print("shared vocabulary:", len(vocab), " OOV on test articles:", round(vocab.oov_rate(src_te) * 100, 2), "%")
X_tr = [vocab.encode(s) for s in src_tr]; Y_tr = [vocab.encode(s) for s in tgt_tr]
X_va = [vocab.encode(s) for s in src_va]; Y_va = [vocab.encode(s) for s in tgt_va]
X_te = [vocab.encode(s) for s in src_te]''',
        '''EMB, HID, BS, LR, EPOCHS, PATIENCE, DROPOUT = 256, 512, 16, 1e-3, 15, 2, 0.3
model = Seq2Seq(len(vocab), len(vocab), EMB, HID, DROPOUT).to(DEVICE)
print(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")
hist = fit(model, (X_tr, Y_tr), (X_va, Y_va), DEVICE, epochs=EPOCHS, bs=BS, lr=LR,
           patience=PATIENCE, ckpt="best_seq2seq.pt")
loss_curve(hist, title="Model 1 training curve"); plt.show()
R.update("figs", {"loss": "figures/loss.png"})
print(f"trained {hist['epochs_run']} epochs in {hist['minutes']:.1f} min on {GPU}")''',
        '''m1_out = []
for x in X_te:
    s = pad_batch([x], DEVICE)
    m1_out.append(" ".join(vocab.decode(model.beam(s, (s != PAD).sum(1), k=4, max_len=TGT_LEN, no_repeat=3))))
m1_scores = rouge.compute(predictions=m1_out, references=refs_test)
print("Model 1:", {k: round(v * 100, 2) for k, v in m1_scores.items()})'''
    ]))

    S.append(("5. Model 2: fine-tuned t5-small", [
        '''from transformers import (AutoTokenizer, AutoModelForSeq2SeqLM, DataCollatorForSeq2Seq,
                          Seq2SeqTrainer, Seq2SeqTrainingArguments)

CKPT, EPOCHS_T5 = "t5-small", 3
tok = AutoTokenizer.from_pretrained(CKPT)
t5 = AutoModelForSeq2SeqLM.from_pretrained(CKPT)

def prep(batch):
    x = tok(["summarize: " + d for d in batch["document"]], max_length=512, truncation=True)
    x["labels"] = tok(text_target=batch["summary"], max_length=64, truncation=True)["input_ids"]
    return x

cols = train.column_names
tt, tv = train.map(prep, batched=True, remove_columns=cols), val.map(prep, batched=True, remove_columns=cols)

args = Seq2SeqTrainingArguments(output_dir="t5_xsum", num_train_epochs=EPOCHS_T5,
                                per_device_train_batch_size=8, per_device_eval_batch_size=8,
                                learning_rate=3e-4, weight_decay=0.01, seed=SEED,
                                eval_strategy="epoch", save_strategy="no",
                                predict_with_generate=True, logging_steps=200,
                                fp16=torch.cuda.is_available(), report_to=[])
trainer = Seq2SeqTrainer(model=t5, args=args, train_dataset=tt, eval_dataset=tv,
                         data_collator=DataCollatorForSeq2Seq(tok, model=t5))
t0 = time.time()
trainer.train()
t5_minutes = (time.time() - t0) / 60
print(f"fine-tuned t5-small for {EPOCHS_T5} epochs in {t5_minutes:.1f} min")''',
        '''t5.eval()
m2_out = []
with torch.no_grad():
    for i in range(0, len(test), 16):
        b = tok(["summarize: " + d for d in test["document"][i:i + 16]], return_tensors="pt",
                padding=True, truncation=True, max_length=512).to(t5.device)
        g = t5.generate(**b, num_beams=4, max_length=48, no_repeat_ngram_size=3)
        m2_out += tok.batch_decode(g, skip_special_tokens=True)
m2_scores = rouge.compute(predictions=m2_out, references=refs_test)
print("Model 2:", {k: round(v * 100, 2) for k, v in m2_scores.items()})

R.set("params", [
    ["Lead-1 baseline", "none", "first sentence of the article"],
    ["Model 1: GRU + attention",
     f"embedding {EMB}; hidden {HID}; Adam lr {LR}; batch {BS}; input {SRC_LEN} / output {TGT_LEN} tokens; vocab {len(vocab)}",
     f"{hist['epochs_run']} epochs (early stopping, patience {PATIENCE}); beam 4, no_repeat_ngram 3"],
    ["Model 2: t5-small fine-tuned",
     f"lr 3e-4; batch 8; {EPOCHS_T5} epochs; input 512 / output 64 tokens",
     f"beam 4, no_repeat_ngram_size 3; {t5_minutes:.0f} min on {GPU}"],
])
R.set("params_note", f"Both trained models ran on {GPU}. Model 1 took {hist['minutes']:.1f} min, t5-small {t5_minutes:.1f} min. random_state=42.")'''
    ]))

    S.append(("6.1 Results", [
        '''def pct(d):
    return [d["rouge1"] * 100, d["rouge2"] * 100, d["rougeL"] * 100]

rows, gen_len = [], {}
for name, sc, out in [("Lead-1 baseline", lead_scores, lead_out),
                      ("Model 1: GRU + attention", m1_scores, m1_out),
                      ("Model 2: t5-small (fine-tuned)", m2_scores, m2_out)]:
    L = float(np.mean([len(o.split()) for o in out]))
    gen_len[name] = L
    rows.append([name] + pct(sc) + [L])
    print(f"{name:34s} R1 {rows[-1][1]:5.2f}  R2 {rows[-1][2]:5.2f}  RL {rows[-1][3]:5.2f}  len {L:.1f}")
R.set("results", table(["System", "ROUGE-1", "ROUGE-2", "ROUGE-L", "Avg. words"],
                       rows, [None, "max", "max", "max", None]))
R.set("results_caption", f"ROUGE F1 (x100) on the same {len(test)} XSum test articles. Best value in bold.")''',
        '''fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8))
x = np.arange(3); w = 0.26
for k, (name, sc) in enumerate([("Lead-1", lead_scores), ("Model 1", m1_scores), ("Model 2", m2_scores)]):
    ax[0].bar(x + (k - 1) * w, pct(sc), w, label=name, color=["0.75", "0.5", "0.25"][k])
ax[0].set_xticks(x); ax[0].set_xticklabels(["ROUGE-1", "ROUGE-2", "ROUGE-L"])
ax[0].set_ylabel("F1 x 100"); ax[0].set_title("Summarisation quality"); ax[0].legend(fontsize=6)
ax[1].hist([len(o.split()) for o in m2_out], bins=20, color="0.45")
ax[1].set_xlabel("words in the generated summary"); ax[1].set_ylabel("articles")
ax[1].set_title("Model 2 output length")
plt.tight_layout(); savefig(fig, "key"); plt.show()
R.update("figs", {"key": "figures/key.png"})
R.set("fig_captions", {"eda": "Article length, summary length and the compression ratio of the XSum sample.",
                       "key": "ROUGE comparison of the three systems and the output-length distribution of the fine-tuned t5-small.",
                       "loss": "Training and validation loss for Model 1."})'''
    ]))

    S.append(("6.2 Hallucination audit of 20 summaries, truncation cost and repetition", [
        '''# Proxy audit: a content word in the summary that never appears in the article is a candidate
# hallucination. Read the 20 printed pairs yourself and record the manual count below.
import string
STOP = set("the a an of to in on for and or is was were be been with at by from as that this it its "
           "has have had will would could should he she they we you i his her their our your not".split())

def unsupported(doc, summ):
    d = set(words(doc))
    return [w for w in words(summ) if w not in d and w not in STOP and not w.isdigit() and len(w) > 3]

audit = []
for i in range(20):
    u = unsupported(test["document"][i], m2_out[i])
    audit.append({"i": i, "summary": m2_out[i], "unsupported_tokens": u})
    print(f"[{i}] {m2_out[i]}\\n     unsupported: {u}\\n")
auto_flag = sum(1 for a in audit if a["unsupported_tokens"])
print(f"{auto_flag}/20 generated summaries contain at least one content word absent from the article.")
MANUAL_HALLUCINATIONS = auto_flag   # <-- overwrite with your own reading of the 20 summaries above''',
        '''trunc = float(np.mean([len(words(d)) > SRC_LEN for d in test["document"]]))
lost = float(np.mean([max(0, len(words(d)) - SRC_LEN) / max(len(words(d)), 1) for d in test["document"]]))

def has_repeat(h, n=3):
    w = h.split()
    g = [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]
    return len(g) != len(set(g))

rep_m1 = float(np.mean([has_repeat(o) for o in m1_out]))
rep_m2 = float(np.mean([has_repeat(o) for o in m2_out]))
print(f"{trunc * 100:.1f}% of test articles are longer than {SRC_LEN} tokens; "
      f"on average {lost * 100:.1f}% of each article is cut")
print(f"repeated 3-grams: Model 1 {rep_m1 * 100:.1f}%  Model 2 {rep_m2 * 100:.1f}%")

examples = [{"article": " ".join(test["document"][i].split()[:45]) + " ...",
             "reference": test["summary"][i], "model1": m1_out[i], "model2": m2_out[i]}
            for i in range(5)]
pd.DataFrame(examples).to_csv("figures/examples_c2.csv", index=False)
R.set("examples_table", {
    "caption": "Five test articles with the reference summary and both models' output (truncated to fit).",
    "cols": ["Reference", "Model 1 (GRU + attention)", "Model 2 (t5-small)"],
    "rows": [[e["reference"][:62], e["model1"][:62], e["model2"][:62]] for e in examples],
    "better": []})

R.set("facts", dict(
    lead_r1=rows[0][1], lead_r2=rows[0][2], lead_rl=rows[0][3],
    m1_r1=rows[1][1], m1_r2=rows[1][2], m1_rl=rows[1][3],
    m2_r1=rows[2][1], m2_r2=rows[2][2], m2_rl=rows[2][3],
    gen_len={k: float(v) for k, v in gen_len.items()},
    novel_bigrams=float(nov * 100), median_compression=float(np.median(comp)),
    hallucinations=int(MANUAL_HALLUCINATIONS), auto_flag=int(auto_flag),
    trunc_share=trunc, lost_share=lost, rep_m1=rep_m1, rep_m2=rep_m2,
    src_len=SRC_LEN, n_train=len(train), n_test=len(test), vocab=len(vocab),
    minutes_m1=hist["minutes"], minutes_m2=float(t5_minutes), epochs_m1=hist["epochs_run"],
    hardware=GPU, examples=examples,
))
print("results.json written")'''
    ]))
    build("C2_News_Summarisation", "C2_notebook.ipynb",
          "C2 - Abstractive Summarisation of BBC News Articles", S, header=HEADER_C, setup=SETUP_C2, citations=[
        'S. Narayan, S. B. Cohen and M. Lapata, "Don\'t give me the details, just the summary! Topic-aware convolutional neural networks for extreme summarization", EMNLP 2018. Dataset: https://huggingface.co/datasets/EdinburghNLP/xsum',
        'C. Raffel et al., "Exploring the limits of transfer learning with a unified text-to-text transformer (T5)", JMLR 21, pp. 1-67, 2020.',
        'C.-Y. Lin, "ROUGE: A package for automatic evaluation of summaries", Text Summarization Branches Out, 2004.',
        'D. Bahdanau, K. Cho and Y. Bengio, "Neural machine translation by jointly learning to align and translate", ICLR 2015.',
    ])


def c3():
    S = []
    S.append(("1-3. Introduction, problem statement and dataset", [
        '''from collections import Counter, defaultdict
import re, random
from PIL import Image

# Download: kaggle datasets download -d adityajn105/flickr8k --unzip -p data/
DATA = Path("data")
IMG_DIR = DATA / "Images"
CAP_FILE = DATA / "captions.txt"
need_data(CAP_FILE, "Download adityajn105/flickr8k into data/ (Images/ and captions.txt).")
caps = pd.read_csv(CAP_FILE)
caps.columns = ["image", "caption"]
print(len(caps), "captions for", caps.image.nunique(), "images")
caps.head(3)'''
    ]))

    S.append(("2. Preprocessing and the split BY IMAGE (all five captions stay together)", [
        '''def clean_caption(s):
    s = s.lower().translate(str.maketrans("", "", "!\\"#$%&()*+,-./:;<=>?@[\\\\]^_`{|}~"))
    return re.findall(r"[a-z]+", s)

caps["tokens"] = caps["caption"].map(clean_caption)
caps = caps[caps["tokens"].str.len() > 0].reset_index(drop=True)

images = sorted(caps.image.unique())
rng = random.Random(SEED)
rng.shuffle(images)
tr_img = set(images[:6000]); va_img = set(images[6000:7000]); te_img = set(images[7000:])
print("images  train / validation / test:", len(tr_img), len(va_img), len(te_img))
assert not (tr_img & te_img) and not (tr_img & va_img)

cap_len = caps["tokens"].str.len()
MIN_FREQ = 5
all_counter = Counter(t for toks in caps[caps.image.isin(tr_img)]["tokens"] for t in toks)
vocab_before = len(all_counter)
vocab = Vocab(all_counter, None, MIN_FREQ)
print(f"vocabulary: {vocab_before} distinct words -> {len(vocab)} after min_freq={MIN_FREQ}")
print("most frequent:", [w for w, _ in all_counter.most_common(10)])
print(f"caption length mean {cap_len.mean():.1f}  median {cap_len.median():.0f}  p95 {np.percentile(cap_len, 95):.0f}")

R.set("stats", [
    ["Images (train / validation / test)", f"{len(tr_img)} / {len(va_img)} / {len(te_img)}"],
    ["Captions in total", len(caps)],
    ["Captions per image", f"{len(caps) / caps.image.nunique():.1f}"],
    ["Caption length: mean / median / p95", f"{cap_len.mean():.1f} / {cap_len.median():.0f} / {np.percentile(cap_len, 95):.0f}"],
    ["Vocabulary before / after min_freq=5", f"{vocab_before} / {len(vocab)}"],
    ["Split", "by image, so all five captions of an image stay in one set"],
    ["Encoder", "frozen ImageNet-pretrained CNN, features cached"],
])''',
        '''fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
ax[0].hist(cap_len, bins=range(0, 40), color="0.45")
ax[0].set_xlabel("words per caption"); ax[0].set_ylabel("captions"); ax[0].set_title("Caption length")
common = all_counter.most_common(15)
ax[1].barh([w for w, _ in common][::-1], [c for _, c in common][::-1], color="0.45")
ax[1].set_xlabel("occurrences"); ax[1].set_title("Most frequent words")
plt.tight_layout(); savefig(fig, "eda"); plt.show()
R.set("figs", {"eda": "figures/eda.png"})'''
    ]))

    S.append(("3. Encoder: frozen ResNet-50 features, cached once", [
        '''import torch.nn as nn
from torchvision import models, transforms

tfm = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
                          transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
encoder = nn.Sequential(*list(resnet.children())[:-1]).to(DEVICE).eval()
for p in encoder.parameters():
    p.requires_grad = False

CACHE = Path("data/feats_resnet50.npy")
if CACHE.exists():
    feats = {k: v for k, v in zip(images, np.load(CACHE))}
else:
    out, t0 = [], time.time()
    with torch.no_grad():
        for i in range(0, len(images), 64):
            batch = torch.stack([tfm(Image.open(IMG_DIR / f).convert("RGB")) for f in images[i:i + 64]]).to(DEVICE)
            out.append(encoder(batch).squeeze(-1).squeeze(-1).cpu().numpy())
    arr = np.concatenate(out)
    np.save(CACHE, arr)
    feats = {k: v for k, v in zip(images, arr)}
    print(f"cached {arr.shape} features in {(time.time() - t0) / 60:.1f} min")
FEAT_DIM = next(iter(feats.values())).shape[0]
print("feature dimension:", FEAT_DIM)'''
    ]))

    S.append(("4. Model 1: merge architecture (image feature + caption prefix LSTM)", [
        '''MAX_LEN = int(np.percentile(cap_len, 95)) + 2

def make_split(img_set):
    X, Y = [], []
    sub = caps[caps.image.isin(img_set)]
    for img, toks in zip(sub.image, sub.tokens):
        X.append(img)
        Y.append(vocab.encode(list(toks)[:MAX_LEN]))
    return X, Y

tr_x, tr_y = make_split(tr_img)
va_x, va_y = make_split(va_img)
print("caption pairs  train:", len(tr_x), " validation:", len(va_x), " max length:", MAX_LEN)

class MergeCaptioner(nn.Module):
    def __init__(self, vocab_size, feat_dim=FEAT_DIM, emb=256, hid=512, dropout=0.3):
        super().__init__()
        self.img = nn.Sequential(nn.Dropout(dropout), nn.Linear(feat_dim, emb), nn.ReLU())
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=PAD)
        self.lstm = nn.LSTM(emb, hid, batch_first=True)
        self.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(hid + emb, hid), nn.ReLU(),
                                nn.Linear(hid, vocab_size))

    def forward(self, f, seq):
        im = self.img(f)
        out, _ = self.lstm(self.emb(seq))
        im = im.unsqueeze(1).expand(-1, out.size(1), -1)
        return self.fc(torch.cat([out, im], dim=-1))

    @torch.no_grad()
    def generate(self, f, max_len=MAX_LEN, k=1):
        self.eval()
        beams = [(0.0, [BOS])]
        for _ in range(max_len):
            cand = []
            for sc, seq in beams:
                if seq[-1] == EOS:
                    cand.append((sc, seq)); continue
                s = torch.tensor([seq], device=f.device)
                lp = torch.log_softmax(self(f, s)[0, -1], dim=-1)
                top = lp.topk(k)
                for v, i in zip(top.values.tolist(), top.indices.tolist()):
                    cand.append((sc + v, seq + [i]))
            cand.sort(key=lambda x: x[0] / (len(x[1]) ** 0.7), reverse=True)
            beams = cand[:k]
            if all(b[1][-1] == EOS for b in beams):
                break
        best = beams[0][1][1:]
        return best[: best.index(EOS)] if EOS in best else best'''
    ]))

    S.append(("4. Training loop (shared by both models)", [
        '''import torch.nn.functional as F

def batches(X, Y, bs, shuffle=True):
    idx = list(range(len(X)))
    if shuffle:
        random.Random(SEED).shuffle(idx)
    return [idx[i:i + bs] for i in range(0, len(idx), bs)]

def epoch_pass(m, X, Y, bs, opt=None):
    train = opt is not None
    m.train(train)
    tot = n = 0
    for b in batches(X, Y, bs, shuffle=train):
        f = torch.tensor(np.stack([feats[X[i]] for i in b]), dtype=torch.float32, device=DEVICE)
        seq = pad_batch([Y[i] for i in b], DEVICE)
        with torch.set_grad_enabled(train):
            logits = m(f, seq[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), seq[:, 1:].reshape(-1), ignore_index=PAD)
        if train:
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 5.0); opt.step()
        tot += loss.item() * len(b); n += len(b)
    return tot / n

def train_model(m, tag, epochs=15, bs=128, lr=1e-3, patience=3):
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    h = {"train": [], "val": []}
    best, bad, t0 = np.inf, 0, time.time()
    for ep in range(1, epochs + 1):
        trl = epoch_pass(m, tr_x, tr_y, bs, opt)
        val = epoch_pass(m, va_x, va_y, bs)
        h["train"].append(trl); h["val"].append(val)
        print(f"[{tag}] epoch {ep:02d}  train {trl:.4f}  val {val:.4f}", flush=True)
        if val < best - 1e-4:
            best, bad = val, 0
            torch.save(m.state_dict(), f"best_{tag}.pt")
        else:
            bad += 1
            if bad >= patience:
                print("early stopping"); break
    m.load_state_dict(torch.load(f"best_{tag}.pt", map_location=DEVICE))
    h["minutes"] = (time.time() - t0) / 60; h["epochs_run"] = len(h["train"]); h["best_val"] = best
    return h

EMB, HID, BS, LR = 256, 512, 128, 1e-3
m1 = MergeCaptioner(len(vocab), FEAT_DIM, EMB, HID).to(DEVICE)
h1 = train_model(m1, "merge", bs=BS, lr=LR)'''
    ]))

    S.append(("5. Model 2: the same decoder on a different CNN backbone (EfficientNet-B0)", [
        '''eff = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
eff_enc = nn.Sequential(eff.features, nn.AdaptiveAvgPool2d(1)).to(DEVICE).eval()
for p in eff_enc.parameters():
    p.requires_grad = False

CACHE2 = Path("data/feats_effb0.npy")
if CACHE2.exists():
    arr2 = np.load(CACHE2)
else:
    out = []
    with torch.no_grad():
        for i in range(0, len(images), 64):
            batch = torch.stack([tfm(Image.open(IMG_DIR / f).convert("RGB")) for f in images[i:i + 64]]).to(DEVICE)
            out.append(eff_enc(batch).squeeze(-1).squeeze(-1).cpu().numpy())
    arr2 = np.concatenate(out); np.save(CACHE2, arr2)
feats_resnet = feats
feats = {k: v for k, v in zip(images, arr2)}
FEAT_DIM2 = arr2.shape[1]
print("EfficientNet-B0 feature dimension:", FEAT_DIM2)

m2 = MergeCaptioner(len(vocab), FEAT_DIM2, EMB, HID).to(DEVICE)
h2 = train_model(m2, "effb0", bs=BS, lr=LR)
feats_eff = feats
feats = feats_resnet          # restore the default for anything below

R.set("params", [
    ["Model 1: ResNet-50 + merge LSTM",
     f"embedding {EMB}; hidden {HID}; dropout 0.3; Adam lr {LR}; batch {BS}; max caption {MAX_LEN}",
     f"{h1['epochs_run']} epochs (early stopping, patience 3), best val loss {h1['best_val']:.4f}"],
    ["Model 2: EfficientNet-B0 + same decoder",
     f"identical decoder, feature dimension {FEAT_DIM2}",
     f"{h2['epochs_run']} epochs, best val loss {h2['best_val']:.4f}"],
    ["Decoding", "greedy (k=1) against beam search k=3 and k=5", "reported for both models"],
])
R.set("params_note", f"Both CNN encoders are frozen ImageNet models and their features are cached, so only the decoder is trained. {GPU}; Model 1 {h1['minutes']:.1f} min, Model 2 {h2['minutes']:.1f} min. random_state=42.")''',
        '''fig, ax = plt.subplots(figsize=(3.4, 2.4))
for h, lab, st in [(h1, "Model 1 (ResNet-50)", "-"), (h2, "Model 2 (EfficientNet-B0)", "--")]:
    ax.plot(range(1, len(h["train"]) + 1), h["train"], "k" + st, lw=1, label=lab + " train")
    ax.plot(range(1, len(h["val"]) + 1), h["val"], "0.5", ls=st, lw=1, label=lab + " val")
ax.set_xlabel("epoch"); ax.set_ylabel("cross-entropy loss"); ax.legend(fontsize=5)
ax.set_title("Training curves", fontsize=8)
savefig(fig, "loss"); plt.show()
R.update("figs", {"loss": "figures/loss.png"})'''
    ]))

    S.append(("6.1 Corpus BLEU-1..4 against all five references, greedy and beam", [
        '''from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
sm = SmoothingFunction().method1

test_images = sorted(te_img)
refs_by_img = defaultdict(list)
for img, toks in zip(caps.image, caps.tokens):
    if img in te_img:
        refs_by_img[img].append(list(toks))

def caption_all(model, feat_table, k):
    out = {}
    for img in test_images:
        f = torch.tensor(feat_table[img][None, :], dtype=torch.float32, device=DEVICE)
        out[img] = vocab.decode(model.generate(f, k=k))
    return out

def bleu_scores(hyps):
    refs = [refs_by_img[i] for i in test_images]
    cand = [hyps[i] for i in test_images]
    return [corpus_bleu(refs, cand, weights=w, smoothing_function=sm)
            for w in [(1, 0, 0, 0), (0.5, 0.5, 0, 0), (1 / 3, 1 / 3, 1 / 3, 0), (0.25,) * 4]]

rows, hyp_store = [], {}
for mname, model, ftab in [("Model 1 (ResNet-50)", m1, feats_resnet), ("Model 2 (EfficientNet-B0)", m2, feats_eff)]:
    for k, dec in [(1, "greedy"), (3, "beam k=3"), (5, "beam k=5")]:
        hyps = caption_all(model, ftab, k)
        b = bleu_scores(hyps)
        distinct = len({w for h in hyps.values() for w in h})
        hyp_store[(mname, dec)] = hyps
        rows.append([f"{mname}, {dec}"] + [100 * x for x in b] + [distinct])
        print(f"{mname:28s} {dec:9s} BLEU-1..4 " + " ".join(f"{100 * x:5.2f}" for x in b) +
              f"  distinct words {distinct}")

R.set("results", table(["System", "BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "Distinct words"],
                       rows, [None, "max", "max", "max", "max", "max"]))
R.set("results_caption", f"Corpus BLEU (x100) against all five references on the {len(test_images)} test images. Best value in bold.")'''
    ]))

    S.append(("6.2 Six examples, three good and three poor", [
        '''best_key = max(hyp_store, key=lambda kk: bleu_scores(hyp_store[kk])[3])
hyps = hyp_store[best_key]
print("best system:", best_key)

from nltk.translate.bleu_score import sentence_bleu
per_img = {i: sentence_bleu(refs_by_img[i], hyps[i], smoothing_function=sm) for i in test_images}
ranked = sorted(test_images, key=lambda i: -per_img[i])
good, poor = ranked[:3], ranked[-3:]

fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.4))
for a, img in zip(axes.ravel(), good + poor):
    a.imshow(Image.open(IMG_DIR / img).convert("RGB")); a.axis("off")
    a.set_title(" ".join(hyps[img])[:58], fontsize=5.5)
axes[0, 0].set_ylabel("good"); axes[1, 0].set_ylabel("poor")
plt.tight_layout(); savefig(fig, "key"); plt.show()
R.update("figs", {"key": "figures/key.png"})
R.set("fig_captions", {"eda": "Caption-length distribution and the most frequent words in the training captions.",
                       "key": "Three well-captioned and three poorly captioned test images with the generated caption.",
                       "loss": "Training and validation loss for both captioning models."})

examples = [{"image": i, "generated": " ".join(hyps[i]), "reference": " ".join(refs_by_img[i][0]),
             "sentence_bleu": round(per_img[i], 4), "group": g}
            for g, grp in [("good", good), ("poor", poor)] for i in grp]
pd.DataFrame(examples).to_csv("figures/examples_c3.csv", index=False)'''
    ]))

    S.append(("6.2 Generic captions, distinct words and a quick error tally", [
        '''greedy_rows = [r for r in rows if "greedy" in r[0]]
beam5_rows = [r for r in rows if "k=5" in r[0]]
first3 = Counter(tuple(h[:3]) for h in hyps.values())
print("most common three-word openings:", first3.most_common(5))
mean_len = float(np.mean([len(h) for h in hyps.values()]))

ERRORS = {"counting": 0, "colour": 0, "action": 0, "gendered assumption": 0}
for e in examples:
    print(e["group"], "|", e["generated"], " || ref:", e["reference"])
# Read the six printed captions and fill in ERRORS with your own tally before writing the report.

R.set("extra_tables", [{"caption": "Decoding comparison for the better backbone: BLEU-4 and caption variety.",
                        "cols": ["Decoding", "BLEU-4", "Distinct words"],
                        "rows": [[r[0].split(", ")[1], r[4], r[5]] for r in rows if best_key[0] in r[0]],
                        "better": []}])
R.set("facts", dict(
    best=f"{best_key[0]}, {best_key[1]}",
    bleu=[rows[[r[0] for r in rows].index(f"{best_key[0]}, {best_key[1]}")][j] for j in range(1, 5)],
    greedy_b4=greedy_rows[0][4], beam5_b4=beam5_rows[0][4],
    distinct_greedy=greedy_rows[0][5], distinct_beam5=beam5_rows[0][5],
    m1_b4=rows[0][4], m2_b4=rows[3][4],
    mean_caption_len=mean_len, top_openings=[list(k) for k, _ in first3.most_common(3)],
    opening_share=float(first3.most_common(1)[0][1] / len(hyps)),
    vocab=len(vocab), vocab_before=int(vocab_before),
    n_test_images=len(test_images), n_train_images=len(tr_img),
    minutes_m1=h1["minutes"], minutes_m2=h2["minutes"], hardware=GPU,
    errors=ERRORS, examples=examples,
))
print("results.json written")'''
    ]))
    build("C3_Image_Captioning", "C3_notebook.ipynb",
          "C3 - Image Captioning with a CNN Encoder and an LSTM Decoder", S, header=HEADER_C, setup=SETUP_C3, citations=[
        'M. Hodosh, P. Young and J. Hockenmaier, "Framing image description as a ranking task (Flickr8k)", JAIR 47, pp. 853-899, 2013. Dataset: https://www.kaggle.com/datasets/adityajn105/flickr8k',
        'M. Tanti, A. Gatt and K. P. Camilleri, "Where to put the image in an image caption generator", Natural Language Engineering 24(3), pp. 467-489, 2018 (merge architecture).',
        'K. He, X. Zhang, S. Ren and J. Sun, "Deep residual learning for image recognition", CVPR 2016 (ResNet-50 encoder).',
        'K. Papineni, S. Roukos, T. Ward and W.-J. Zhu, "BLEU: a method for automatic evaluation of machine translation", ACL 2002.',
    ])


if __name__ == "__main__":
    c1()
    c2()
    c3()
