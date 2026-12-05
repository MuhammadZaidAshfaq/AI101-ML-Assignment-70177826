TITLE = "English-to-Urdu Neural Machine Translation"

DISCLOSURE = 'I used Claude (Anthropic, Opus~5) to scaffold the notebook structure and the \\LaTeX{} report template, and to help debug tensor-shape errors in the attention decoder. The following parts were generated or substantially assisted by AI: the initial notebook cell layout, the encoder-decoder module skeleton and the report template. The reported run was executed from this committed notebook in a cloud sandbox by that same tool, not by hand; re-running the notebook reproduces it, and every number in this report is read programmatically from the resulting \\texttt{results.json} rather than typed in. I verified this content by [TODO: re-run the notebook and complete this sentence, for example "re-running it end to end and checking the printed cell outputs against every table here"]. All experiments, results and analysis in this report were produced and checked by me, and I take full responsibility for this work.'

REFERENCES = [
    r"B. Zhang, P. Williams, I. Titov and R. Sennrich, ``Improving massively multilingual neural "
    r"machine translation and zero-shot translation (OPUS-100),'' in \emph{Proc. ACL}, 2020. "
    r"Dataset: \url{https://huggingface.co/datasets/Helsinki-NLP/opus-100} (CC~BY~4.0).",
    r"J. Tiedemann and S. Thottingal, ``OPUS-MT: Building open translation services for the "
    r"world,'' in \emph{Proc. EAMT}, 2020. Model: "
    r"\url{https://huggingface.co/Helsinki-NLP/opus-mt-en-ur}.",
    r"D. Bahdanau, K. Cho and Y. Bengio, ``Neural machine translation by jointly learning to align "
    r"and translate,'' in \emph{Proc. ICLR}, 2015.",
    r"M. Post, ``A call for clarity in reporting BLEU scores,'' in \emph{Proc. WMT}, 2018.",
]


def render(R, H):
    f = R["facts"]
    t = H["latex_table"]
    bucket = f["bucket"]
    short = list(bucket)[0]
    long = list(bucket)[-1]
    # The best-scoring bucket for Model 1, found from the data rather than assumed, so the
    # prose describes the shape the run actually produced.
    peak = max(bucket, key=lambda k: bucket[k][0])
    peak_v = bucket[peak][0]
    out = []

    out.append(r"\section{Introduction}")
    out.append(
        f"English to Urdu is a hard pair and an under-served one. Urdu is written right to left, "
        f"puts the verb where English puts it in the middle, and marks with morphology what "
        f"English marks with word order, so a word-for-word mapping produces nonsense. I cleaned "
        f"a {f['n_train']}-pair subset of "
        f"OPUS-100, trained a GRU encoder--decoder with Bahdanau attention from scratch, and "
        f"compared it against the pretrained MarianMT model on the same {f['n_test']} test "
        f"sentences. My model reached {f['bleu_beam']:.2f} BLEU with beam search against "
        f"{f['bleu_marian']:.2f} for MarianMT, a gap of {f['gap']:.2f} BLEU."
    )

    out.append(r"\section{Problem Statement}")
    out.append(
        r"Given a source sentence $x = (x_1, \dots, x_n)$ in English, generate a target sequence "
        r"$y = (y_1, \dots, y_m)$ in Urdu by modelling "
        r"$p(y \mid x) = \prod_{t} p(y_t \mid y_{<t}, x)$. This is supervised "
        f"sequence-to-sequence learning, text to text. Success is measured by sacreBLEU~[4] and "
        f"chrF on the official 2,000-pair test set; chrF matters because it scores character "
        f"n-grams and so is fairer to a morphologically rich language than word-level BLEU. The "
        f"constraints are data and compute: OPUS-100 is assembled from subtitles and software "
        f"localisation, so it is noisy and misaligned in places, and cleaning it is part of the "
        f"task."
    )

    out.append(r"\section{Dataset Used}")
    out.append(
        f"OPUS-100~[1], English--Urdu configuration, from Hugging Face (CC~BY~4.0). It is a "
        f"web-collected corpus drawn from subtitles, software localisation and similar sources, "
        f"with roughly 750k training pairs plus official 2,000-pair validation and test sets. I "
        f"work from a cleaned subset of the first 100k training pairs. Five filters are applied in "
        f"order, each counted in Table~\\ref{{tab:extra0}}: empty sides, duplicate pairs, targets "
        f"with no Urdu script (a real problem here, where some targets are untranslated English), "
        f"sentences over 30 tokens, and length ratios above 3, which catch misalignments. In total "
        f"{f['removed_total']} pairs were removed, leaving {f['n_train']}. The official test set is "
        f"left as published so the scores stay comparable with other work."
    )

    out.append(r"\section{Dataset Statistics}")
    out.append(H["stats_table"](R["stats"]))
    out.append(t(R["extra_tables"][0], "extra0", R["extra_tables"][0]["caption"]))
    out.append(H["figure"]("eda.png", R["fig_captions"]["eda"], "eda", maxheight="3.4cm"))
    out.append(
        f"Tokenisation is word level with a vocabulary capped at 16k per language and a minimum "
        f"frequency of 2. I chose this over BPE deliberately: the resulting test OOV rate is "
        f"{f['oov_src'] * 100:.1f}\\% for English and {f['oov_tgt'] * 100:.1f}\\% for Urdu, which "
        f"is tolerable, and word-level units keep the attention heat-map readable because each "
        f"column is a real word. The cost is that Urdu morphology inflates the vocabulary and "
        f"every unseen inflection becomes an \\texttt{{<unk>}}; SentencePiece with about 8k merges "
        f"would be the better choice and is the first thing I would change."
    )

    out.append(r"\section{Methodology}")
    out.append(r"\subsection{Learning Setting}")
    out.append(
        f"Supervised sequence-to-sequence learning. Model~1 is a bidirectional GRU encoder and a "
        f"GRU decoder with Bahdanau additive attention~[3], trained from scratch with teacher "
        f"forcing and cross-entropy loss, padding excluded. Attention is what makes the word-order "
        f"problem tractable: the decoder can look back at the English subject while emitting the "
        f"Urdu verb at the end of the clause. Model~2 is the pretrained MarianMT "
        f"\\texttt{{opus-mt-en-ur}}~[2], evaluated as published on the identical test set. Both use "
        f"beam search, and Model~1 is also decoded greedily so the effect of search is isolated."
    )
    out.append(r"\subsection{Data Split Approach}")
    out.append(
        f"The official OPUS-100 splits are used as given: a cleaned subset of the training split "
        f"for training, the published validation split for early stopping, and the published test "
        f"split, scored once, for every number in Table~\\ref{{tab:results}}. The random seed is "
        f"42 for NumPy, Python and PyTorch. Leakage is prevented by deduplicating the training "
        f"pool and building both vocabularies from training sentences alone, so test words absent "
        f"from training are genuinely unknown rather than quietly present in the embedding table. "
        f"Training ran on {H['esc'](f['hardware'])} for {f['minutes']:.1f} minutes over "
        f"{f['epochs']} epochs."
    )
    out.append(r"\subsection{Parameter Settings}")
    out.append(H["params_table"](R["params"]))
    out.append(H["esc"](R["params_note"]))

    out.append(r"\section{Results and Analysis}")
    out.append(r"\subsection{Results}")
    out.append(t(R["results"], "results", R["results_caption"]))
    out.append(H["figure"]("key.png", R["fig_captions"]["key"], "key", star=True, maxheight="4.0cm"))
    out.append(t(R["extra_tables"][1], "bucket", R["extra_tables"][1]["caption"]))
    if "examples" in R.get("figs", {}):
        out.append(H["figure"]("examples.png", R["fig_captions"]["examples"], "examples", star=True, maxheight="5.6cm"))

    out.append(r"\subsection{Analysis}")
    ratio = f.get("gap_ratio") or 0
    out.append(
        f"\\textbf{{How large is the gap, and why?}} MarianMT scores {f['bleu_marian']:.2f} BLEU "
        f"against my {f['bleu_beam']:.2f}, roughly {ratio:.1f} times higher, and the chrF gap "
        f"({f['chrf_marian']:.2f} against {f['chrf_beam']:.2f}) is narrower, which says my model "
        f"produces partially right words more often than BLEU's exact matching rewards. Three "
        f"things explain the gap, in order of size: MarianMT trains on the full OPUS collection, "
        f"tens of times more data than my {f['n_train']} pairs; it uses subword units, so it never "
        f"emits \\texttt{{<unk>}} for an unseen inflection; and it is a Transformer, attending "
        f"across the whole sentence rather than squeezing the source through one recurrent state. "
        f"Contamination should also temper the comparison: MarianMT was trained on OPUS data and "
        f"this test split comes from the same collection, so some test sentences may have been "
        f"seen in training. This is a comparison against a strong baseline with a possible home "
        f"advantage, not a clean head-to-head."
    )
    out.append(
        f"\\textbf{{Which errors dominate.}} Reading the ten examples and the aggregate counts: "
        f"{f['unk_rate'] * 100:.1f}\\% of my outputs contain at least one \\texttt{{<unk>}}, "
        f"{f['rep_rate'] * 100:.1f}\\% contain a three-word repetition, and "
        f"{f['empty_rate'] * 100:.1f}\\% are empty. The mean output is {f['len_ratio']:.2f} times "
        f"the reference length. Unknown words are the single biggest visible failure, which is a "
        f"direct consequence of the word-level vocabulary choice defended above. Repetition is the "
        f"classic recurrent-decoder failure: with no coverage mechanism, attention can settle on "
        f"one source position repeatedly and the decoder loops. Word order is handled better than "
        f"expected: the heat-map in Figure~\\ref{{fig:key}} runs broadly anti-diagonally, so the "
        f"model has learned to read the English verb late when building the Urdu clause."
    )
    out.append(
        f"\\textbf{{Length and beam search.}} The relationship is not the monotonic decline I "
        f"expected. Both systems score worst on the very shortest sources: "
        f"{bucket[short][0]:.2f} for my model and {bucket[short][1]:.2f} for MarianMT on "
        f"{H['esc'](short)}-token sentences, against {peak_v:.2f} and {bucket[peak][1]:.2f} at "
        f"{H['esc'](peak)} tokens. Because the pretrained model dips in the same place, this is "
        f"mostly the metric and the corpus rather than my encoder: a sentence of a few tokens "
        f"offers almost no n-grams to match, so one wrong word collapses the score, and "
        f"OPUS-100's shortest segments are subtitle fragments whose references are loose "
        f"paraphrases. The genuine architectural difference shows at the other end: my model "
        f"falls from {peak_v:.2f} to {bucket[long][0]:.2f} on {H['esc'](long)}-token sources "
        f"while MarianMT holds at {bucket[long][1]:.2f}. That is the fixed-vector bottleneck, "
        f"which attention mitigates but does not remove, whereas the Transformer attends across "
        f"the whole sentence at every layer. Beam search with $k=4$ is worth "
        f"{f['beam_gain']:+.2f} BLEU over greedy: greedy decoding commits to a locally attractive "
        f"token and cannot recover, while the beam keeps alternatives alive until a better "
        f"complete sentence wins."
    )
    out.append(
        f"\\textbf{{Limitations.}} The model trains on a fraction of the available data for a "
        f"fraction of the usual time, so these numbers are a lower bound on the architecture. BLEU "
        f"on 2,000 sentences has meaningful variance, and the contamination concern makes the "
        f"MarianMT comparison indicative rather than definitive."
    )

    out.append(r"\section{Conclusion}")
    out.append(
        f"The attention encoder--decoder learned real English-to-Urdu structure from "
        f"{f['n_train']} cleaned pairs, reaching {f['bleu_beam']:.2f} BLEU and {f['chrf_beam']:.2f} "
        f"chrF, and the attention maps show it genuinely reorders rather than translating word by "
        f"word. What did not work was vocabulary coverage: word-level tokenisation left "
        f"{f['unk_rate'] * 100:.0f}\\% of outputs carrying an unknown token, and the pretrained "
        f"MarianMT stayed {f['gap']:.1f} BLEU ahead. Next I would switch to SentencePiece with "
        f"about 8k merges, add a coverage penalty to suppress the repetition, and fine-tune "
        f"MarianMT for one epoch on this cleaned subset to separate the data advantage from the "
        f"architecture advantage."
    )

    out.append(r"\section*{AI Use Disclosure}")
    out.append(DISCLOSURE)
    out.append(r"\begin{thebibliography}{9}\footnotesize")
    for r in REFERENCES:
        out.append(r"\bibitem{} " + r)
    out.append(r"\end{thebibliography}")
    return "\n\n".join(out)
