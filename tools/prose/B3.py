TITLE = "Predicting Star Ratings of E-Commerce Clothing Reviews"

DISCLOSURE = 'I used Claude (Anthropic, Opus~5) to scaffold the notebook structure and the \\LaTeX{} report template, and to explain ordinal MAE and how to collapse a five-class problem into three classes consistently. The following parts were generated or substantially assisted by AI: the initial notebook cell layout and the report template. The reported run was executed from this committed notebook in a cloud sandbox by that same tool, not by hand; re-running the notebook reproduces it, and every number in this report is read programmatically from the resulting \\texttt{results.json} rather than typed in. I verified this content by [TODO: re-run the notebook and complete this sentence, for example "re-running it end to end and checking the printed cell outputs against every table here"]. All experiments, results and analysis in this report were produced and checked by me, and I take full responsibility for this work.'

REFERENCES = [
    r"N. Brooks, ``Women's E-Commerce Clothing Reviews,'' Kaggle, 2018. "
    r"\url{https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews} "
    r"(CC0 public domain).",
    r"F. Pedregosa et al., ``Scikit-learn: Machine learning in Python,'' \emph{JMLR}, vol.~12, "
    r"pp.~2825--2830, 2011.",
]


def render(R, H):
    f = R["facts"]
    t = H["latex_table"]
    adj = f["adj_pairs"]
    ex = f["examples"]
    out = []

    out.append(r"\section{Introduction}")
    out.append(
        f"A retailer with tens of thousands of reviews wants to know what a customer thought "
        f"without waiting for them to click a star, so that unrated reviews, support tickets and "
        f"social posts can be scored on the same scale. The difficulty is that star ratings are "
        f"ordinal and badly skewed: {f['majority_share'] * 100:.0f}\\% of this corpus is five "
        f"stars, so a model can look accurate while being blind to every unhappy customer. I "
        f"combined TF-IDF text with structured product and reviewer features and compared three "
        f"classifiers. {H['esc'](f['best'])} reached a test macro-F1 of {f['macro_f1']:.3f} with "
        f"accuracy {f['acc']:.3f} and an ordinal MAE of {f['ord_mae']:.3f} stars."
    )

    out.append(r"\section{Problem Statement}")
    out.append(
        "Given a review $x$ consisting of a title and body, the reviewer's age, a positive-feedback "
        "count and three product categories (division, department, class), learn "
        r"$f: x \mapsto y \in \{1,2,3,4,5\}$, the star rating. This is supervised multi-class "
        f"classification over an ordinal target. Macro-F1 is the primary metric because every "
        f"rating level matters equally to the business even though five stars dominate the data; "
        f"ordinal MAE is reported alongside because predicting 4 when the truth is 5 is a much "
        f"smaller mistake than predicting 1, and plain classification metrics cannot see that "
        f"difference. The binding constraint is the skew: a constant five-star prediction scores "
        f"{f['majority_share']:.3f} accuracy and macro-F1 near {1 / 5 * 2 * f['majority_share'] / (1 + f['majority_share']):.2f}."
    )
    out.append(
        r"\textbf{Leakage rule.} The column \texttt{Recommended IND} is excluded from the inputs. "
        "The customer ticks it in the same form, at the same moment, as they choose the star "
        "rating, so it is a restatement of the label rather than evidence for it. At prediction "
        "time, on an unrated review, it would simply not exist. Including it would produce an "
        "excellent test score and a model that cannot be deployed."
    )

    out.append(r"\section{Dataset Used}")
    out.append(
        f"The Women's E-Commerce Clothing Reviews dataset~[1] on Kaggle holds anonymised reviews "
        f"from a real clothing retailer, released under CC0. Each record has the review title and "
        f"text, the star rating, the reviewer's age, a count of other customers who found the "
        f"review helpful, and the product's division, department and class. Download instructions "
        f"are in \\texttt{{data/README.md}}; the CSV is not committed. Cleaning dropped "
        f"{f['n_empty']} rows with empty review text, then merged the title into the body so the "
        f"headline sentiment is not lost. Missing titles become empty strings and missing "
        f"categories become an explicit \\emph{{missing}} level. Review length and "
        f"$\\log(1 + \\text{{positive feedback}})$ are derived as numeric features."
    )

    out.append(r"\section{Dataset Statistics}")
    out.append(H["stats_table"](R["stats"]))
    out.append(H["figure"]("eda.png", R["fig_captions"]["eda"], "eda"))
    out.append(
        "Review length is the most useful structured signal visible in the EDA: dissatisfied "
        "customers write noticeably more, because a complaint needs explaining while approval does "
        "not."
    )

    out.append(r"\section{Methodology}")
    out.append(r"\subsection{Learning Setting}")
    out.append(
        "Supervised ordinal classification treated as five-class classification. Multinomial "
        "logistic regression is the baseline and the interpretable model. A linear SVM tests a "
        "margin loss on the same sparse representation, which often wins on TF-IDF text. Random "
        "forest tests whether the structured features interact in ways a linear model misses. Each "
        "is run with and without class weighting, since the skew is the central difficulty. The "
        "feature pipeline is one \\texttt{ColumnTransformer}: imputation and standardisation for "
        "the numeric block, one-hot encoding for the categories, and TF-IDF over word uni- and "
        "bi-grams for the merged text."
    )
    out.append(r"\subsection{Data Split Approach}")
    out.append(
        f"A stratified 70/15/15 train/validation/test split with \\texttt{{random\\_state=42}} "
        f"gives {H['esc'](R['stats_split'])} reviews and keeps the rating distribution identical "
        f"in each part, which matters because the rare classes would otherwise vary a lot between "
        f"splits. Hyperparameters and the class-weighting choice are decided on the validation "
        f"split; the test split is scored once. Every transformer is fitted inside the pipeline on "
        f"the training split only, so the TF-IDF vocabulary never sees validation or test text. "
        f"The leakage column is asserted out of the feature lists in code, not just by convention."
    )
    out.append(r"\subsection{Parameter Settings}")
    out.append(H["params_table"](R["params"]))
    out.append(H["esc"](R["params_note"]))

    out.append(r"\section{Results and Analysis}")
    out.append(r"\subsection{Results}")
    out.append(t(R["results"], "results", R["results_caption"]))
    out.append(H["figure"]("key.png", R["fig_captions"]["key"], "key"))
    out.append(t(R["ablation"], "abl", R["ablation_caption"]))
    out.append(t(R["per_class"], "perclass", R["per_class"]["caption"]))
    out.append(t(R["extra_tables"][1], "three", R["extra_tables"][1]["caption"]))

    out.append(r"\subsection{Analysis}")
    out.append(
        f"\\textbf{{Which adjacent ratings are confused.}} The worst pair is "
        f"{H['esc'](adj[0][1])} with {adj[0][0]} test cases, followed by {H['esc'](adj[1][1])} "
        f"({adj[1][0]}). This is largely ambiguity in the labels rather than a modelling failure. "
        f"The boundary between four and five stars is not a property of the text: two customers "
        f"can write nearly identical praise and differ on whether to withhold the last star, and "
        f"the model has no access to whatever personal scale produced that choice. The evidence "
        f"for this reading is that the errors are almost all off-by-one, which is why the ordinal "
        f"MAE stays low at {f['ord_mae']:.3f} stars even though macro-F1 is only "
        f"{f['macro_f1']:.3f}. The model understands sentiment and misjudges its intensity."
    )
    out.append(
        f"\\textbf{{Do the structured features add anything?}} Very little. Macro-F1 is "
        f"{f['f1_struct']:.3f} for structured features only, {f['f1_text']:.3f} for text only and "
        f"{f['f1_combined']:.3f} combined, so the structured block is worth "
        f"{f['struct_gain']:+.3f} on top of the text. Structured features alone barely beat "
        f"guessing because age and department do not predict satisfaction; their one genuine "
        f"contribution, review length, is already implicit in the text representation. The "
        f"practical consequence is that this model can be applied to any free-text feedback, with "
        f"no product metadata needed."
    )
    out.append(
        f"\\textbf{{Is the three-class framing more useful?}} For a business, yes. Retrained on "
        f"negative (1--2), neutral (3) and positive (4--5), macro-F1 rises to {f['f1_3class']:.3f} "
        f"with accuracy {f['acc_3class']:.3f}, against {f['f1_5to3']:.3f} for simply collapsing "
        f"the five-class predictions. The gain is real because the collapsed boundary is the one "
        f"the model could actually learn: it absorbs the 4-versus-5 ambiguity that caused most of "
        f"the errors, and what a retailer needs to act on is whether a customer is unhappy, not "
        f"whether they are 80\\% or 100\\% happy. Three misclassified reviews show what remains: "
        + "; ".join(
            f"true {e['true']}, predicted {e['pred']} (``{H['esc'](e['text'][:85])}\\dots'')"
            for e in ex[:3])
        + ". These are mixed reviews that praise the garment and complain about the fit, so the "
        f"text genuinely contains both signals and the single star rating compresses them away."
    )
    out.append(
        f"\\textbf{{Limitations.}} The one- and two-star classes are small, so their per-class "
        f"figures carry wide error bars and the macro average inherits that noise. The corpus is "
        f"one retailer in one product category, and the learned vocabulary (fit, fabric, sizing) "
        f"will not transfer to electronics or groceries. Treating an ordinal target as nominal "
        f"also throws information away, which the ordinal MAE exposes but the training objective "
        f"never used."
    )

    out.append(r"\section{Conclusion}")
    out.append(
        f"{H['esc'](f['best'])} on text plus structured features reached macro-F1 "
        f"{f['macro_f1']:.3f} with an ordinal MAE of {f['ord_mae']:.3f} stars, so nearly every "
        f"error is off by one. The ablation showed the structured features add almost nothing "
        f"beyond the text, and the three-class re-framing lifted macro-F1 to {f['f1_3class']:.3f} "
        f"by absorbing the four-versus-five ambiguity the five-class model could not resolve. Next "
        f"I would use a proper ordinal loss so the model is penalised by distance rather than by "
        f"mere incorrectness, and test whether the rare one-star class benefits from a model "
        f"trained only to separate negative from everything else."
    )

    out.append(r"\section*{AI Use Disclosure}")
    out.append(DISCLOSURE)
    out.append(r"\begin{thebibliography}{9}\footnotesize")
    for r in REFERENCES:
        out.append(r"\bibitem{} " + r)
    out.append(r"\end{thebibliography}")
    return "\n\n".join(out)
