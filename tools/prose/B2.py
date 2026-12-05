TITLE = "Predicting Wine Critic Scores from Tasting Notes and Metadata"

DISCLOSURE = 'I used Claude (Anthropic, Opus~5) to scaffold the notebook structure and the \\LaTeX{} report template, and to explain how to feed a sparse TF-IDF matrix to a gradient-boosting model through a truncated SVD. The following parts were generated or substantially assisted by AI: the initial notebook cell layout and the report template. The reported run was executed from this committed notebook in a cloud sandbox by that same tool, not by hand; re-running the notebook reproduces it, and every number in this report is read programmatically from the resulting \\texttt{results.json} rather than typed in. I verified this content by [TODO: re-run the notebook and complete this sentence, for example "re-running it end to end and checking the printed cell outputs against every table here"]. All experiments, results and analysis in this report were produced and checked by me, and I take full responsibility for this work.'

REFERENCES = [
    r"Z. Thoutt, ``Wine Reviews (WineEnthusiast),'' Kaggle, 2017. "
    r"\url{https://www.kaggle.com/datasets/zynicide/wine-reviews} (CC~BY-NC-SA~4.0).",
    r"F. Pedregosa et al., ``Scikit-learn: Machine learning in Python,'' \emph{JMLR}, vol.~12, "
    r"pp.~2825--2830, 2011.",
]


def render(R, H):
    f = R["facts"]
    t = H["latex_table"]
    band = f["band"]
    lo = list(band)[0]
    hi = list(band)[-1]
    out = []

    out.append(r"\section{Introduction}")
    out.append(
        f"A critic's score moves what a wine sells for, and the score is supposedly a judgement of "
        f"what is in the glass. That makes it a natural test of how much a 40-word tasting note "
        f"actually carries beyond the things anyone can look up, namely price and origin. I "
        f"de-duplicated the WineEnthusiast corpus, built metadata and TF-IDF feature blocks, and "
        f"compared four regressors. {H['esc'](f['best'])} on the combined features reached a test "
        f"MAE of {f['mae']:.3f} points and $R^2$ of {f['r2']:.3f}, against {f['baseline_mae']:.3f} "
        f"for a mean-prediction baseline, and the tasting note alone outperformed all the metadata."
    )

    out.append(r"\section{Problem Statement}")
    out.append(
        "Given a review $x$ consisting of a free-text tasting note, a partly missing numeric price "
        "and five categorical metadata fields (country, province, variety, winery, taster), learn "
        r"$f: x \mapsto y \in [80,100]$ where $y$ is the awarded points. This is supervised "
        f"regression. MAE is the primary metric because the error that matters is in points on the "
        f"critic's own scale; RMSE and $R^2$ are reported alongside. Three constraints shape the "
        f"task. The target is compressed into a narrow band, so the mean baseline is already "
        f"strong and $R^2$ is the honest measure of whether anything was learned. Price is missing "
        f"for a noticeable share of rows. And the raw file contains thousands of duplicate reviews "
        f"that would leak test examples into training if they were not removed first."
    )

    out.append(r"\section{Dataset Used}")
    out.append(
        f"The Wine Reviews dataset~[1] on Kaggle was scraped from WineEnthusiast in 2017: roughly "
        f"130,000 reviews, each with the critic's tasting note, the points awarded, the price in "
        f"USD and metadata about origin, variety, winery and taster. Download instructions are in "
        f"\\texttt{{data/README.md}}; the CSV is not committed. Cleaning happened in a deliberate "
        f"order. Rows without a description or a score were dropped, then {f['n_dup']} duplicate "
        f"reviews were removed \\emph{{before}} the split, because a duplicate that straddles the "
        f"split is a test answer handed to the model at training time. Price was log-transformed "
        f"with median imputation and a missing-indicator, rare categories were grouped as "
        f"\\emph{{Other}}, and description length was added as a numeric feature."
    )

    out.append(r"\section{Dataset Statistics}")
    out.append(H["stats_table"](R["stats"]))
    out.append(H["figure"]("eda.png", R["fig_captions"]["eda"], "eda"))
    out.append(
        f"Points correlate with log price at $r = {f['corr_price']:.2f}$, which is substantial but "
        f"far from deterministic, and the distribution of scores is tight and roughly symmetric "
        f"around the high 80s, which is what makes the extremes so hard to predict."
    )

    out.append(r"\section{Methodology}")
    out.append(r"\subsection{Learning Setting}")
    out.append(
        "Supervised regression. Four models, each with a job. A mean-prediction baseline fixes the "
        "floor and makes $R^2$ interpretable. Ridge regression is the main linear model on the "
        "sparse combined features and is also the model whose coefficients are read in the "
        "analysis. A linear SVR tests a different loss on the same representation. Histogram "
        "gradient boosting tests whether non-linear interactions between price, origin and text "
        "topics help; because it cannot consume a sparse matrix directly, the features pass "
        "through a 200-component truncated SVD first. The feature pipeline is one "
        "\\texttt{ColumnTransformer} holding the numeric, one-hot and TF-IDF blocks."
    )
    out.append(r"\subsection{Data Split Approach}")
    out.append(
        f"After de-duplication, an 80/10/10 train/validation/test split with "
        f"\\texttt{{random\\_state=42}} gives {H['esc'](R['stats_split'])} reviews. "
        f"Hyperparameters are chosen on the validation split by MAE; the test split is scored "
        f"once. Leakage is prevented at two levels: the de-duplication above removes the identical "
        f"text that would otherwise appear on both sides, and every transformer (imputer, scaler, "
        f"one-hot encoder, TF-IDF vocabulary and IDF weights) is fitted inside the pipeline on the "
        f"training split only."
    )
    out.append(r"\subsection{Parameter Settings}")
    out.append(H["params_table"](R["params"]))
    out.append(H["esc"](R["params_note"]))

    out.append(r"\section{Results and Analysis}")
    out.append(r"\subsection{Results}")
    out.append(t(R["results"], "results", R["results_caption"]))
    out.append(H["figure"]("key.png", R["fig_captions"]["key"], "key"))
    out.append(t(R["ablation"], "abl", R["ablation_caption"]))
    out.append(t(R["extra_tables"][0], "band", R["extra_tables"][0]["caption"]))

    out.append(r"\subsection{Analysis}")
    out.append(
        f"\\textbf{{How much does the tasting note add?}} A great deal. Metadata alone (price, "
        f"origin, variety, winery, taster) reaches MAE {f['mae_meta']:.3f} and $R^2$ "
        f"{f['r2_meta']:.3f}; the tasting note alone reaches {f['mae_text']:.3f} and "
        f"{f['r2_text']:.3f}; together they reach {f['mae_combined']:.3f} and "
        f"{f['r2_combined']:.3f}. Adding the note to the metadata is worth {f['text_gain']:.3f} "
        f"points of MAE. The interpretation is not that the note contains chemistry: the note is "
        f"written by the same critic at the same moment as the score, so its vocabulary encodes "
        f"the judgement directly. The model is reading the critic's enthusiasm, not the wine."
    )
    out.append(
        f"\\textbf{{Which words move the score.}} The largest positive ridge coefficients belong to "
        f"{H['esc'](', '.join(f['up'][:8]))}, and the largest negative ones to "
        f"{H['esc'](', '.join(f['down'][:8]))}. The upward list is the language of structure, "
        f"ageing potential and concentration; the downward list is the language of thinness, "
        f"simplicity and immediate drinking. This is a coherent and quite readable critic's "
        f"lexicon, which supports the reading above: the text feature is a proxy for the verdict."
    )
    out.append(
        f"\\textbf{{Why the extremes are predicted worst.}} MAE by band is {band[lo][0]:.3f} at "
        f"{H['esc'](lo)} and {band[hi][0]:.3f} at {H['esc'](hi)}, against "
        f"{min(v[0] for v in band.values()):.3f} in the middle. The signed error explains it: the "
        f"model over-predicts the bottom band by {band[lo][2]:+.2f} points and under-predicts the "
        f"top by {band[hi][2]:+.2f}. This is regression to the mean, and it is not a bug. A "
        f"squared-error model minimises expected loss by hedging towards the conditional mean, so "
        f"when the evidence for an extreme score is noisy the safest prediction is pulled inward. "
        f"The extremes are also the rarest bands ({band[lo][1]} and {band[hi][1]} test reviews), so "
        f"the model has seen the least evidence exactly where it needs the most confidence."
    )
    out.append(
        f"\\textbf{{What de-duplication was worth.}} Running the same model on the raw file, "
        f"without removing duplicates, gives a test MAE of {f['leak_mae']:.3f} against "
        f"{f['mae']:.3f} properly de-duplicated, because {f['dup_in_test']} test reviews also "
        f"appear verbatim in the training split. The leaked model is not better, it is being "
        f"graded on questions it has already seen, and the inflated score would have been reported "
        f"as a real improvement. This is the clearest argument in the whole task for cleaning "
        f"before splitting rather than after."
    )
    out.append(
        f"\\textbf{{Limitations.}} Because the note and the score come from the same person at the "
        f"same moment, this model cannot be used to predict scores for unreviewed wine, which is "
        f"the only use that would be commercially interesting. The corpus is also one magazine's "
        f"house style, so the learned lexicon will not transfer to another publication."
    )

    out.append(r"\section{Conclusion}")
    out.append(
        f"{H['esc'](f['best'])} on the combined features predicted critic scores to within "
        f"{f['mae']:.2f} points on average ($R^2$ {f['r2']:.3f}), and the ablation showed the "
        f"tasting note is the dominant feature while price and origin add comparatively little. "
        f"What did not work was the extremes, where regression to the mean costs the most and no "
        f"model fixed it. The most instructive result was the de-duplication counterfactual: "
        f"leaving duplicates in would have improved the apparent MAE to {f['leak_mae']:.3f} while "
        f"making the model worse. Next I would try ordinal or quantile regression to stop the "
        f"hedging at the tails, and sentence embeddings in place of TF-IDF."
    )

    out.append(r"\section*{AI Use Disclosure}")
    out.append(DISCLOSURE)
    out.append(r"\begin{thebibliography}{9}\footnotesize")
    for r in REFERENCES:
        out.append(r"\bibitem{} " + r)
    out.append(r"\end{thebibliography}")
    return "\n\n".join(out)
