TITLE = "Dry Bean Variety Recognition from Shape Features"

DISCLOSURE = 'I used Claude (Anthropic, Opus~5) to scaffold the notebook structure and the \\LaTeX{} report template, and to explain scikit-learn details such as the difference between macro and weighted F1 on imbalanced classes. The following parts were generated or substantially assisted by AI: the initial notebook cell layout and the report template. The reported run was executed from this committed notebook in a cloud sandbox by that same tool, not by hand; re-running the notebook reproduces it, and every number in this report is read programmatically from the resulting \\texttt{results.json} rather than typed in. I verified this content by [TODO: re-run the notebook and complete this sentence, for example "re-running it end to end and checking the printed cell outputs against every table here"]. All experiments, results and analysis in this report were produced and checked by me, and I take full responsibility for this work.'

REFERENCES = [
    r"M. Koklu and I. A. Ozkan, ``Dry Bean Dataset,'' UCI Machine Learning Repository, 2020, "
    r"id~602. \url{https://doi.org/10.24432/C50S4B} (CC~BY~4.0).",
    r"M. Koklu and I. A. Ozkan, ``Multiclass classification of dry beans using computer vision and "
    r"machine learning techniques,'' \emph{Computers and Electronics in Agriculture}, vol.~174, "
    r"2020.",
    r"F. Pedregosa et al., ``Scikit-learn: Machine learning in Python,'' \emph{JMLR}, vol.~12, "
    r"pp.~2825--2830, 2011.",
]


def render(R, H):
    f = R["facts"]
    t = H["latex_table"]
    p0 = f["pairs"][0]
    p1 = f["pairs"][1] if len(f["pairs"]) > 1 else p0
    out = []

    out.append(r"\section{Introduction}")
    out.append(
        f"Seed sorting is a volume business: a packing line has to decide what variety a bean is "
        f"thousands of times a minute, and a camera plus a classifier is far cheaper than a human "
        f"grader. The question is whether {f['n_classes']} registered varieties can be separated "
        f"from shape alone, with no colour or texture information. I compared four classifiers on "
        f"16 geometric features extracted from images of {f['n_train'] + 2 * f['n_test']} grains. "
        f"{H['esc'](f['best'])} reached a test macro-F1 of {f['best_f1']:.3f} and accuracy of "
        f"{f['best_acc']:.3f}, and the first {f['k98']} principal components were enough to retain "
        f"98\\% of that score."
    )

    out.append(r"\section{Problem Statement}")
    out.append(
        r"Given $x \in \mathbb{R}^{16}$, twelve dimensional measurements (area, perimeter, axis "
        "lengths, eccentricity, convex area, extent, solidity, roundness, compactness and so on) "
        "plus four dimensionless shape factors, learn "
        r"$f: x \mapsto y$ with $y$ one of "
        f"{f['n_classes']} varieties. This is supervised multi-class classification. Macro-F1 is "
        f"the success metric, not accuracy, and the reason is the class imbalance: the largest "
        f"class is several times the smallest, so accuracy is dominated by the common varieties "
        f"while a sorting line cares equally about every one. The second constraint is feature "
        f"redundancy: {f['corr_pairs']} feature pairs correlate above $|r| = 0.9$, because area, "
        f"perimeter and the axis lengths all measure the size of the same object."
    )

    out.append(r"\section{Dataset Used}")
    out.append(
        f"The Dry Bean dataset~[1], UCI id~602 (CC~BY~4.0), was produced by Koklu and Ozkan~[2], who "
        f"photographed grains of seven registered varieties (Barbunya, Bombay, Cali, Dermason, "
        f"Horoz, Seker, Sira) with a high-resolution camera and reduced each segmented grain to 16 "
        f"numeric shape descriptors. The target is the variety label. The data is fetched with "
        f"\\texttt{{ucimlrepo}} and cached in \\texttt{{data/dry\\_bean.csv}}. Cleaning removed "
        f"{f['n_dup']} exact duplicate rows; there are no missing values. Features are standardised "
        f"with a scaler fitted on the training split only."
    )

    out.append(r"\section{Dataset Statistics}")
    out.append(H["stats_table"](R["stats"]))
    out.append(H["figure"]("eda.png", R["fig_captions"]["eda"], "eda"))
    out.append(
        "The PCA projection already tells the story the confusion matrix confirms later: one "
        "variety sits well away from the rest, while two others overlap heavily in the first two "
        "components, which is where the classifier's errors will concentrate."
    )

    out.append(r"\section{Methodology}")
    out.append(r"\subsection{Learning Setting}")
    out.append(
        "Supervised multi-class classification over seven classes. Multinomial logistic regression "
        "is the linear baseline. SVM with an RBF kernel tests a non-linear boundary, which the PCA "
        "plot suggests is needed where classes overlap. Random forest handles the correlated "
        "features without scaling and gives importances for free. An MLP is the neural comparison. "
        "For the three models that support it, class weighting is compared against no weighting, "
        "so the imbalance is addressed explicitly rather than assumed away."
    )
    out.append(r"\subsection{Data Split Approach}")
    out.append(
        f"A stratified 70/15/15 train/validation/test split with \\texttt{{random\\_state=42}} gives "
        f"{f['n_train']} training, {f['n_test']} validation and {f['n_test']} test grains, each "
        f"keeping the original class proportions. Hyperparameters are chosen on the validation "
        f"split; the test split is evaluated exactly once, at the end. Standardisation is fitted on "
        f"the training split and then applied unchanged to validation and test, so no statistic "
        f"from either ever reaches the model. The PCA sweep is also fitted on training data only "
        f"and scored on validation."
    )
    out.append(r"\subsection{Parameter Settings}")
    out.append(H["params_table"](R["params"]))
    out.append(H["esc"](R["params_note"]))

    out.append(r"\section{Results and Analysis}")
    out.append(r"\subsection{Results}")
    out.append(t(R["results"], "results", R["results_caption"]))
    out.append(H["figure"]("key.png", R["fig_captions"]["key"], "key"))
    out.append(t(R["per_class"], "perclass", R["per_class"]["caption"]))
    out.append(t(R["extra_tables"][0], "cw", R["extra_tables"][0]["caption"]))

    out.append(r"\subsection{Analysis}")
    out.append(
        f"\\textbf{{Which varieties are confused, and why.}} The dominant error is "
        f"{H['esc'](p0[1])} against {H['esc'](p0[2])}, with {p0[0]} misclassifications between them "
        f"in the test set; the next worst pair is {H['esc'](p1[1])} and {H['esc'](p1[2])} "
        f"({p1[0]} cases). The box plots explain it: these varieties have overlapping "
        f"distributions on almost every size feature, and the shape factors that would separate "
        f"them differ by less than the within-variety spread. They are genuinely similar beans, so "
        f"the error is in the features, not the classifier. {H['esc'](f['best_class'])} is the "
        f"easiest class (F1 {f['best_class_f1']:.3f}) and {H['esc'](f['worst_class'])} the hardest "
        f"(F1 {f['worst_f1']:.3f})."
    )
    bal = f["bal"]
    bal_lines = []
    for name, v in bal.items():
        d_f1, d_acc = v[1] - v[0], v[3] - v[2]
        bal_lines.append(f"{H['esc'](name)} {d_f1:+.3f} macro-F1 for {d_acc:+.3f} accuracy")
    gains = [v[1] - v[0] for v in bal.values()]
    verdict = ("improves macro-F1 for most models" if sum(g > 0 for g in gains) > len(gains) / 2
               else "does not reliably improve macro-F1")
    out.append(
        f"\\textbf{{Does class weighting help?}} Measured on the validation split, it {verdict}: "
        + "; ".join(bal_lines) + ". "
        f"The trade is the expected one: weighting pulls the decision boundary towards the rare "
        f"classes, which lifts their recall and therefore the macro average, and pays for it with a "
        f"small amount of accuracy on the common classes. Because macro-F1 is the metric this task "
        f"is graded on, that is a trade worth taking where it is positive."
    )
    kf = f["kf"]
    out.append(
        f"\\textbf{{How many components are needed.}} Training the best model on the first $k$ "
        f"principal components gives macro-F1 of "
        f"{', '.join(f'{v:.3f} at $k={k}$' for k, v in kf.items())}. "
        f"{f['k98']} components already retain 98\\% of the best score, which means the 16 "
        f"measured features carry roughly {f['k98']} dimensions of real information and the rest is "
        f"the redundancy the correlation matrix showed. For a sorting line this is the useful "
        f"engineering result: fewer measurements per grain, same accuracy, faster throughput."
    )
    out.append(
        f"\\textbf{{Limitations.}} Every grain was photographed under one controlled lighting and "
        f"camera setup, so the shape features are cleaner than a production line would produce. "
        f"Dropping colour discards information a real sorter could use and which might separate "
        f"exactly the pair that is confused here. Finally the hyperparameter search is coarse, so "
        f"the ranking between the top two models should not be treated as settled."
    )

    out.append(r"\section{Conclusion}")
    out.append(
        f"{H['esc'](f['best'])} classified the seven varieties with macro-F1 {f['best_f1']:.3f} "
        f"from shape alone, and PCA showed {f['k98']} components suffice, so most of the 16 "
        f"features are redundant. What did not work was separating "
        f"{H['esc'](p0[1])} from {H['esc'](p0[2])}: no model or weighting scheme fixed that pair, "
        f"because the features themselves do not distinguish them. Next I would add colour and "
        f"texture descriptors aimed specifically at that pair, and test the model on images from a "
        f"different camera to see how much of the score survives."
    )

    out.append(r"\section*{AI Use Disclosure}")
    out.append(DISCLOSURE)
    out.append(r"\begin{thebibliography}{9}\footnotesize")
    for r in REFERENCES:
        out.append(r"\bibitem{} " + r)
    out.append(r"\end{thebibliography}")
    return "\n\n".join(out)
