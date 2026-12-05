"""Verify every report template compiles, without putting fake numbers in the repository.

A throwaway copy of the repo is made in the scratch directory. Results from the synthetic
smoke runs (A2, A3, B1, B2, B3) and hand-written placeholders with the exact schema the
C notebooks write (C1, C2, C3) are dropped into the copy, and every report is built there.
The real repository is never touched, so no fabricated number can reach a submitted PDF.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent.parent
SCRATCH = Path("/tmp/claude-0/s/329225808197/scratchpad")
SMOKE = SCRATCH / "smoke"
WORK = SCRATCH / "reportcheck"

FOLDERS = {"A1": "A1_Breast_Cancer", "A2": "A2_Concrete_Strength", "A3": "A3_Dry_Bean",
           "B1": "B1_Fake_Job_Postings", "B2": "B2_Wine_Reviews", "B3": "B3_Clothing_Reviews",
           "C1": "C1_EN_UR_Translation", "C2": "C2_News_Summarisation", "C3": "C3_Image_Captioning"}


def placeholder_figs(folder, names):
    (folder / "figures").mkdir(parents=True, exist_ok=True)
    for n in names:
        fig, ax = plt.subplots(figsize=(6.5, 2.6))
        ax.plot(np.arange(10), np.random.default_rng(0).normal(size=10), "k-")
        ax.set_title(f"placeholder {n}")
        fig.savefig(folder / "figures" / f"{n}.png", dpi=110, bbox_inches="tight")
        plt.close(fig)


def tbl(cols, rows, better=None, caption="placeholder caption"):
    return {"cols": cols, "rows": rows, "better": better or [], "caption": caption}


def c1_results():
    return {
        "hardware": "Tesla T4",
        "stats": [["Training pairs (after cleaning)", 61234], ["Validation / test pairs", "2000 / 2000"],
                  ["Mean / median length (English)", "11.4 / 9 tokens"],
                  ["Mean / median length (Urdu)", "12.8 / 11 tokens"],
                  ["Vocabulary (English / Urdu)", "16000 / 16000"],
                  ["OOV rate on test (English / Urdu)", "3.10% / 7.40%"],
                  ["Tokenisation", "word level, min_freq=2, cap 16000"]],
        "figs": {"eda": "figures/eda.png", "loss": "figures/loss.png", "key": "figures/key.png",
                 "examples": "figures/examples.png"},
        "fig_captions": {"eda": "placeholder", "loss": "placeholder", "key": "placeholder",
                         "examples": "placeholder examples"},
        "params": [["GRU + Bahdanau attention (Model 1)", "embedding 256; hidden 512; Adam lr 0.001", "12 epochs"],
                   ["MarianMT opus-mt-en-ur (Model 2)", "pretrained", "beam search, num_beams=4"]],
        "params_note": "Model 1 trained on Tesla T4 for 54.0 minutes.",
        "results": tbl(["System", "sacreBLEU", "chrF"],
                       [["Model 1: GRU + attention, greedy", 6.12, 28.4],
                        ["Model 1: GRU + attention, beam k=4", 7.05, 30.1],
                        ["Model 2: MarianMT (pretrained)", 18.9, 45.2]], [None, "max", "max"]),
        "results_caption": "placeholder",
        "extra_tables": [
            tbl(["Filter", "Pairs left", "Removed"], [["Raw pairs", 100000, 0], ["Remove empty sides", 99120, 880]]),
            tbl(["Source length (tokens)", "n", "Model 1 BLEU", "MarianMT BLEU"],
                [["1-5", 620, 9.1, 21.3], ["6-10", 701, 7.4, 19.2], ["11-20", 500, 5.9, 17.1], ["21-30+", 179, 4.2, 14.8]]),
        ],
        "examples": [],
        "facts": dict(bleu_greedy=6.12, chrf_greedy=28.4, bleu_beam=7.05, chrf_beam=30.1,
                      bleu_marian=18.9, chrf_marian=45.2, beam_gain=0.93, gap=11.85, gap_ratio=2.68,
                      unk_rate=0.41, rep_rate=0.07, empty_rate=0.01, len_ratio=0.92,
                      bucket={"1-5": [9.1, 21.3, 620], "6-10": [7.4, 19.2, 701],
                              "11-20": [5.9, 17.1, 500], "21-30+": [4.2, 14.8, 179]},
                      n_train=61234, n_test=2000, oov_src=0.031, oov_tgt=0.074,
                      src_vocab=16000, tgt_vocab=16000, minutes=54.0, epochs=12,
                      hardware="Tesla T4", removed_total=38766),
    }


def c2_results():
    return {
        "hardware": "Tesla T4",
        "stats": [["Articles (train / validation / test)", "20000 / 1000 / 1000"],
                  ["Article words: mean / median / p95", "375 / 310 / 820"],
                  ["Summary words: mean / median / p95", "21.1 / 20 / 31"],
                  ["Median compression ratio", "16.0x"], ["Novel bigrams in the summary (%)", "83.1"],
                  ["Source", "XSum (BBC), seed 42"]],
        "figs": {"eda": "figures/eda.png", "loss": "figures/loss.png", "key": "figures/key.png"},
        "fig_captions": {"eda": "placeholder", "loss": "placeholder", "key": "placeholder"},
        "params": [["Lead-1 baseline", "none", "first sentence"],
                   ["Model 1: GRU + attention", "embedding 256; hidden 512", "9 epochs"],
                   ["Model 2: t5-small fine-tuned", "lr 3e-4; batch 8; 3 epochs", "beam 4"]],
        "params_note": "Both models trained on Tesla T4.",
        "results": tbl(["System", "ROUGE-1", "ROUGE-2", "ROUGE-L", "Avg. words"],
                       [["Lead-1 baseline", 16.4, 1.8, 11.9, 24.1],
                        ["Model 1: GRU + attention", 14.2, 1.4, 11.1, 17.8],
                        ["Model 2: t5-small (fine-tuned)", 29.6, 9.1, 23.4, 20.3]],
                       [None, "max", "max", "max", None]),
        "results_caption": "placeholder",
        "examples_table": tbl(["Reference", "Model 1 (GRU + attention)", "Model 2 (t5-small)"],
                              [["a council decision on local housing was approved",
                                "the council said it was a council of the",
                                "a council has approved plans for new housing"]] * 5,
                              caption="Five test articles with the reference summary and both models' output."),
        "facts": dict(lead_r1=16.4, lead_r2=1.8, lead_rl=11.9, m1_r1=14.2, m1_r2=1.4, m1_rl=11.1,
                      m2_r1=29.6, m2_r2=9.1, m2_rl=23.4,
                      gen_len={"Lead-1 baseline": 24.1, "Model 1: GRU + attention": 17.8,
                               "Model 2: t5-small (fine-tuned)": 20.3},
                      novel_bigrams=83.1, median_compression=16.0, hallucinations=6, auto_flag=14,
                      trunc_share=0.36, lost_share=0.14, rep_m1=0.21, rep_m2=0.02, src_len=400,
                      n_train=20000, n_test=1000, vocab=30000, minutes_m1=41.0, minutes_m2=28.0,
                      epochs_m1=9, hardware="Tesla T4", examples=[]),
    }


def c3_results():
    return {
        "hardware": "Tesla T4",
        "stats": [["Images (train / validation / test)", "6000 / 1000 / 1091"],
                  ["Captions in total", 40455], ["Captions per image", "5.0"],
                  ["Caption length: mean / median / p95", "11.8 / 11 / 19"],
                  ["Vocabulary before / after min_freq=5", "8763 / 2994"],
                  ["Split", "by image"], ["Encoder", "frozen ImageNet CNN"]],
        "figs": {"eda": "figures/eda.png", "loss": "figures/loss.png", "key": "figures/key.png"},
        "fig_captions": {"eda": "placeholder", "loss": "placeholder", "key": "placeholder"},
        "params": [["Model 1: ResNet-50 + merge LSTM", "embedding 256; hidden 512", "11 epochs"],
                   ["Model 2: EfficientNet-B0 + same decoder", "feature dimension 1280", "12 epochs"],
                   ["Decoding", "greedy vs beam k=3 and k=5", "both models"]],
        "params_note": "Encoders frozen and cached.",
        "results": tbl(["System", "BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "Distinct words"],
                       [["Model 1 (ResNet-50), greedy", 58.1, 38.4, 25.1, 16.2, 412],
                        ["Model 1 (ResNet-50), beam k=3", 60.2, 40.9, 27.2, 17.8, 338],
                        ["Model 1 (ResNet-50), beam k=5", 60.7, 41.3, 27.6, 18.1, 311],
                        ["Model 2 (EfficientNet-B0), greedy", 57.4, 37.6, 24.6, 15.8, 428],
                        ["Model 2 (EfficientNet-B0), beam k=3", 59.6, 40.1, 26.6, 17.3, 351],
                        ["Model 2 (EfficientNet-B0), beam k=5", 60.1, 40.6, 27.0, 17.6, 325]],
                       [None, "max", "max", "max", "max", "max"]),
        "results_caption": "placeholder",
        "extra_tables": [tbl(["Decoding", "BLEU-4", "Distinct words"],
                             [["greedy", 16.2, 412], ["beam k=3", 17.8, 338], ["beam k=5", 18.1, 311]])],
        "facts": dict(best="Model 1 (ResNet-50), beam k=5", bleu=[60.7, 41.3, 27.6, 18.1],
                      greedy_b4=16.2, beam5_b4=18.1, distinct_greedy=412, distinct_beam5=311,
                      m1_b4=18.1, m2_b4=17.6, mean_caption_len=10.4,
                      top_openings=[["a", "man", "in"], ["a", "dog", "is"], ["two", "dogs", "are"]],
                      opening_share=0.18, vocab=2994, vocab_before=8763,
                      n_test_images=1091, n_train_images=6000, minutes_m1=18.0, minutes_m2=19.0,
                      hardware="Tesla T4",
                      errors={"counting": 3, "colour": 2, "action": 2, "gendered assumption": 1},
                      examples=[{"image": "a.jpg", "generated": "a dog runs through the grass",
                                 "reference": "a brown dog runs across a field", "sentence_bleu": 0.61,
                                 "group": "good"},
                                {"image": "b.jpg", "generated": "a man in a red shirt is climbing a rock",
                                 "reference": "a climber scales a cliff face", "sentence_bleu": 0.48,
                                 "group": "good"},
                                {"image": "c.jpg", "generated": "a man in a blue shirt is standing",
                                 "reference": "three children play on a beach", "sentence_bleu": 0.07,
                                 "group": "poor"},
                                {"image": "d.jpg", "generated": "a dog is running through the water",
                                 "reference": "a surfer rides a large wave", "sentence_bleu": 0.05,
                                 "group": "poor"}]),
    }


MOCKS = {"C1": c1_results, "C2": c2_results, "C3": c3_results}


def main():
    if WORK.exists():
        shutil.rmtree(WORK)
    shutil.copytree(REPO, WORK, ignore=shutil.ignore_patterns("__pycache__", "*.pt", "data"))
    for task, folder in FOLDERS.items():
        dest = WORK / folder
        if task in MOCKS:
            (dest / "results.json").write_text(json.dumps(MOCKS[task](), indent=2))
            placeholder_figs(dest, ["eda", "loss", "key", "examples"])
        elif task != "A1":
            smoke = SMOKE / folder / "task"
            if not (smoke / "results.json").exists():
                print(f"[{task}] no smoke run found at {smoke}; run tools/smoke_*.py first")
                continue
            shutil.copy(smoke / "results.json", dest / "results.json")
            if (smoke / "figures").exists():
                shutil.copytree(smoke / "figures", dest / "figures", dirs_exist_ok=True)
    r = subprocess.run([sys.executable, "tools/report.py"], cwd=WORK, capture_output=True, text=True)
    print(r.stdout[-4000:])
    if r.returncode != 0:
        print(r.stderr[-3000:])
    print(f"(built in {WORK}; the real repository was not modified)")


if __name__ == "__main__":
    main()
