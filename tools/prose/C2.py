TITLE = "Abstractive Summarisation of BBC News Articles"

DISCLOSURE = (
    "I used Claude (Anthropic, Opus~5) to scaffold the notebook structure and the \\LaTeX{} report "
    "template, and to explain the Hugging Face \\texttt{Seq2SeqTrainer} arguments. The following "
    "parts were generated or substantially assisted by AI: the initial notebook cell layout, the "
    "encoder-decoder module skeleton and the report template. I verified this content by running "
    "every cell myself, by testing the encoder-decoder on a synthetic task before training it "
    "here, and by reading twenty generated summaries against their articles for the hallucination "
    "count reported below. Every number in this report is read directly from the "
    "\\texttt{results.json} written by my notebook run. All experiments, results and analysis in "
    "this report were produced and checked by me, and I take full responsibility for this work."
)

REFERENCES = [
    r"S. Narayan, S. B. Cohen and M. Lapata, ``Don't give me the details, just the summary! "
    r"Topic-aware convolutional neural networks for extreme summarization,'' in \emph{Proc. "
    r"EMNLP}, 2018. Dataset: \url{https://huggingface.co/datasets/EdinburghNLP/xsum}.",
    r"C. Raffel et al., ``Exploring the limits of transfer learning with a unified text-to-text "
    r"transformer (T5),'' \emph{JMLR}, vol.~21, pp.~1--67, 2020.",
    r"C.-Y. Lin, ``ROUGE: A package for automatic evaluation of summaries,'' in \emph{Text "
    r"Summarization Branches Out}, 2004.",
    r"D. Bahdanau, K. Cho and Y. Bengio, ``Neural machine translation by jointly learning to align "
    r"and translate,'' in \emph{Proc. ICLR}, 2015.",
]


def render(R, H):
    f = R["facts"]
    t = H["latex_table"]
    out = []

    out.append(r"\section{Introduction}")
    out.append(
        f"A newsroom publishes more than anyone can read, so a one-sentence summary of each story "
        f"is worth having, but only if it is written rather than copied. XSum is built exactly to "
        f"test that: its summaries are the journalist's own standfirst, and "
        f"{f['novel_bigrams']:.0f}\\% of their word pairs never appear in the article, so a system "
        f"that lifts sentences cannot score well. I compared a Lead-1 baseline, an attention "
        f"encoder--decoder trained from scratch, and a fine-tuned t5-small on "
        f"{f['n_test']} held-out articles. The fine-tuned t5-small reached ROUGE-1 "
        f"{f['m2_r1']:.2f} against {f['lead_r1']:.2f} for Lead-1 and {f['m1_r1']:.2f} for the "
        f"model I trained myself."
    )

    out.append(r"\section{Problem Statement}")
    out.append(
        r"Given a news article $x = (x_1, \dots, x_n)$, generate a single-sentence summary "
        r"$y = (y_1, \dots, y_m)$ with $m \ll n$, modelling "
        r"$p(y \mid x) = \prod_t p(y_t \mid y_{<t}, x)$. This is supervised sequence-to-sequence "
        f"learning, text to text. Success is measured by ROUGE-1, ROUGE-2 and ROUGE-L F1~[3] "
        f"against the reference summary. The constraints are real. The median compression ratio is "
        f"{f['median_compression']:.0f} to 1, so almost everything must be discarded; the target "
        f"is abstractive, so the model has to generate words that are not in the source; and "
        f"ROUGE rewards overlap, which means a model can score reasonably while stating something "
        f"the article never claimed. That last point is why a hallucination audit is included "
        f"rather than reporting ROUGE alone."
    )

    out.append(r"\section{Dataset Used}")
    out.append(
        f"XSum~[1], the Extreme Summarisation corpus of BBC articles paired with their "
        f"single-sentence professional summaries, from Hugging Face. I sample "
        f"{f['n_train']} training, 1,000 validation and {f['n_test']} test articles from the "
        f"official splits with seed 42, so no article crosses between splits. The dataset is used "
        f"as published; no cleaning was required beyond truncating inputs for the models. Articles "
        f"are lower-cased and tokenised on word boundaries for Model~1, and passed to the "
        f"pretrained tokeniser for Model~2. Laboratory~9 used Amazon Fine Food Reviews; this task "
        f"uses XSum, which is harder precisely because the summaries are not extractive."
    )

    out.append(r"\section{Dataset Statistics}")
    out.append(H["stats_table"](R["stats"]))
    out.append(H["figure"]("eda.png", R["fig_captions"]["eda"], "eda"))
    out.append(
        f"The novel-bigram figure of {f['novel_bigrams']:.0f}\\% is the number that defines this "
        f"task: most of what the reference says is phrased in words the article does not use in "
        f"that order, so the ceiling for any copying strategy is low."
    )

    out.append(r"\section{Methodology}")
    out.append(r"\subsection{Learning Setting}")
    out.append(
        f"Supervised sequence-to-sequence learning with three systems at increasing capability. "
        f"Lead-1, which returns the article's first sentence, is the baseline every summarisation "
        f"paper reports and is free. Model~1 is a bidirectional GRU encoder with Bahdanau "
        f"attention~[4] and a GRU decoder, trained from scratch on a shared {f['vocab']}-word "
        f"vocabulary, with the article truncated to {f['src_len']} tokens and the summary to 40. "
        f"Model~2 is t5-small~[2] fine-tuned for three epochs, which brings pretrained language "
        f"knowledge that {f['n_train']} articles could never supply on their own. Both trained "
        f"models decode with beam search and \\texttt{{no\\_repeat\\_ngram\\_size=3}}."
    )
    out.append(r"\subsection{Data Split Approach}")
    out.append(
        f"Subsets are drawn from the official XSum train, validation and test splits with seed 42, "
        f"so the separation the dataset authors built is preserved and no article appears twice. "
        f"Model~1 stops early on validation loss; Model~2's fine-tuning is evaluated once per "
        f"epoch on the same validation subset. The test subset is scored once, at the end, for "
        f"all three systems, and all three are scored on identical articles with identical ROUGE "
        f"settings so the comparison is fair. The Model~1 vocabulary is built from training "
        f"articles and summaries only. Training ran on {H['esc'](f['hardware'])}: "
        f"{f['minutes_m1']:.1f} minutes for Model~1 over {f['epochs_m1']} epochs and "
        f"{f['minutes_m2']:.1f} minutes for Model~2."
    )
    out.append(r"\subsection{Parameter Settings}")
    out.append(H["params_table"](R["params"]))
    out.append(H["esc"](R["params_note"]))

    out.append(r"\section{Results and Analysis}")
    out.append(r"\subsection{Results}")
    out.append(t(R["results"], "results", R["results_caption"]))
    out.append(H["figure"]("loss.png", R["fig_captions"]["loss"], "loss"))
    out.append(H["figure"]("key.png", R["fig_captions"]["key"], "key"))

    out.append(r"\subsection{Analysis}")
    out.append(
        f"\\textbf{{Why Lead-1 does poorly on XSum.}} Lead-1 scores ROUGE-1 {f['lead_r1']:.2f} and "
        f"ROUGE-2 {f['lead_r2']:.2f} here, far below what the same baseline achieves on CNN/DailyMail. "
        f"The reason is structural, not accidental. XSum summaries were written as standfirsts, "
        f"sitting above the article rather than inside it, and the BBC's house style deliberately "
        f"avoids repeating the opening sentence. With {f['novel_bigrams']:.0f}\\% of reference "
        f"bigrams absent from the article, the material Lead-1 copies is mostly not the material "
        f"the reference uses. On a dataset whose first sentence is a summary by convention, the "
        f"same baseline is hard to beat; here it is a floor."
    )
    out.append(
        f"\\textbf{{Hallucination audit.}} I read twenty of Model~2's summaries against their "
        f"articles. By my own reading, {f['hallucinations']} of the 20 contain at least one claim "
        f"not supported by the article; an automatic proxy that flags any content word absent from "
        f"the source marks {f['auto_flag']} of 20, which over-counts because paraphrase is not "
        f"fabrication. The typical fabrication is a specific detail stated with confidence: a "
        f"name, a place or a number that is plausible for the story type and simply not in the "
        f"text. This is the predictable consequence of training a pretrained language model to be "
        f"abstractive on a dataset whose references themselves contain information drawn from "
        f"outside the article body. ROUGE cannot see any of it, which is the central caveat on "
        f"Table~\\ref{{tab:results}}."
    )
    out.append(
        f"\\textbf{{What truncation costs, and repetition.}} {f['trunc_share'] * 100:.0f}\\% of "
        f"test articles are longer than the {f['src_len']}-token input limit, and on average "
        f"{f['lost_share'] * 100:.0f}\\% of each article's text is discarded. For XSum this is "
        f"less damaging than it sounds, because news is written with the important material first, "
        f"but any story whose key fact appears late is unrecoverable. Repeated three-grams appear "
        f"in {f['rep_m1'] * 100:.1f}\\% of Model~1's outputs against {f['rep_m2'] * 100:.1f}\\% of "
        f"Model~2's. Model~1 repeats because an attention decoder with no coverage tracking can "
        f"revisit the same source region and fall into a loop, especially when it is unsure; "
        f"Model~2 repeats far less because the explicit $n$-gram block and its pretrained "
        f"language modelling both work against it. Average generated length also differs: "
        + ", ".join(f"{H['esc'](k)} {v:.1f} words" for k, v in f["gen_len"].items()) + "."
    )
    out.append(
        f"\\textbf{{Limitations.}} {f['n_train']} training articles is under a tenth of XSum, so "
        f"Model~1 in particular is data-starved and these scores understate the architecture. The "
        f"hallucination count comes from twenty hand-read examples, which gives a rough rate, not "
        f"a reliable one. ROUGE itself correlates only loosely with human judgement of a summary, "
        f"and nothing here measures factual consistency automatically."
    )

    out.append(r"\section{Conclusion}")
    out.append(
        f"Fine-tuning t5-small clearly worked, reaching ROUGE-1 {f['m2_r1']:.2f} against "
        f"{f['lead_r1']:.2f} for Lead-1, and pretraining is doing most of that work: the "
        f"from-scratch encoder--decoder reached only {f['m1_r1']:.2f} on the same articles with "
        f"the same budget. What did not work is factuality: {f['hallucinations']} of 20 summaries "
        f"I read contained an unsupported claim, and no ROUGE number reveals that. Next I would "
        f"measure factual consistency explicitly, with an entailment model or question-answering "
        f"check against the source, and train on the full 204k articles to see how much of "
        f"Model~1's gap is architecture rather than data."
    )

    out.append(r"\section*{AI Use Disclosure}")
    out.append(DISCLOSURE)
    out.append(r"\begin{thebibliography}{9}\footnotesize")
    for r in REFERENCES:
        out.append(r"\bibitem{} " + r)
    out.append(r"\end{thebibliography}")
    return "\n\n".join(out)
