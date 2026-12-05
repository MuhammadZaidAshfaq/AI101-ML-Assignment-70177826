TITLE = "Breast Cancer Diagnosis from Cell-Nucleus Measurements"

DISCLOSURE = 'I used Claude (Anthropic, Opus~5) to scaffold the notebook structure and the \\LaTeX{} report template, and to explain scikit-learn API details such as placing a scaler inside a \\texttt{Pipeline}. The following parts were generated or substantially assisted by AI: the initial notebook cell layout and the report template. The reported run was executed from this committed notebook in a cloud sandbox by that same tool, not by hand; re-running the notebook reproduces it, and every number in this report is read programmatically from the resulting \\texttt{results.json} rather than typed in. I verified this content by [TODO: re-run the notebook and complete this sentence, for example "re-running it end to end and checking the printed cell outputs against every table here"]. All experiments, results and analysis in this report were produced and checked by me, and I take full responsibility for this work.'

REFERENCES = [
    r"W. Wolberg, O. Mangasarian, N. Street and W. Street, ``Breast Cancer Wisconsin (Diagnostic),'' "
    r"UCI Machine Learning Repository, 1993, id~17. \url{https://doi.org/10.24432/C5DW2B} (CC~BY~4.0).",
    r"F. Pedregosa et al., ``Scikit-learn: Machine learning in Python,'' \emph{JMLR}, vol.~12, "
    r"pp.~2825--2830, 2011.",
]


def render(R, H):
    f = R["facts"]
    t = H["latex_table"]
    out = []

    out.append(r"\section{Introduction}")
    out.append(
        f"A fine-needle aspirate of a breast mass is cheap and quick, but reading it is a specialist "
        f"job, and the cost of the two possible mistakes is wildly asymmetric: a false alarm leads to "
        f"another test, while a missed malignancy can cost a life. A model that screens these samples "
        f"is therefore judged on recall for the malignant class, not on accuracy. I compared four "
        f"classifiers on {f['n_all']} nucleus measurements and then tuned the decision threshold for "
        f"recall. {H['esc'](f['best'])} reached a test ROC-AUC of {f['auc_best']:.3f} with an F1 of "
        f"{f['f1_best']:.3f} on the malignant class, and lowering its threshold to "
        f"{f['thr99']:.2f} raised recall from {f['rec_05']:.3f} to {f['rec_99']:.3f} "
        f"at a cost of {f['prec_05'] - f['prec_99']:.3f} in precision."
    )

    out.append(r"\section{Problem Statement}")
    out.append(
        rf"Given $x \in \mathbb{{R}}^{{{f['n_all']}}}$, the mean, standard error and ``worst'' value of ten "
        r"nucleus properties measured from a digitised image, learn $f: x \mapsto y$ with "
        r"$y \in \{0,1\}$, where $y=1$ means malignant. This is supervised binary classification. "
        f"Success is measured by recall and F1 on the malignant class and by ROC-AUC; accuracy is "
        f"reported but is not the objective. Two constraints shape the work. The classes are "
        f"moderately imbalanced, so a model that always predicts benign already scores "
        f"{f['always_benign_acc']:.3f} accuracy while catching nothing. And a false negative is far "
        f"more costly than a false positive, which makes the operating threshold part of the model, "
        f"not an afterthought."
    )

    out.append(r"\section{Dataset Used}")
    out.append(
        f"The Breast Cancer Wisconsin (Diagnostic) dataset~[1] is loaded through "
        r"\texttt{sklearn.datasets.load\_breast\_cancer}, which ships the same data as UCI id~17 "
        f"(CC~BY~4.0). Each row describes the cell nuclei in one digitised fine-needle aspirate "
        f"slide: ten properties (radius, texture, perimeter, area, smoothness, compactness, "
        f"concavity, concave points, symmetry, fractal dimension) are each summarised three ways, "
        f"giving {f['n_all']} real-valued features. The target is the biopsy-confirmed diagnosis. "
        f"No cleaning was needed: the data contains no missing values and no duplicate rows, so no "
        f"rows were removed. The only preprocessing is standardisation, and it sits inside the "
        r"\texttt{Pipeline} so it is fitted on the training folds alone."
    )

    out.append(r"\section{Dataset Statistics}")
    out.append(H["stats_table"](R["stats"]))
    out.append(H["figure"]("eda.png", R["fig_captions"]["eda"], "eda"))
    out.append(
        f"The feature families are heavily redundant: {f['n_strong_pairs']} feature pairs correlate "
        f"above $|r| = 0.9$, which is expected because radius, perimeter and area are three ways of "
        f"measuring the same circle. This matters for interpreting coefficients and is tested "
        f"directly in Section~6."
    )

    out.append(r"\section{Methodology}")
    out.append(r"\subsection{Learning Setting}")
    out.append(
        "Supervised binary classification. Four models were compared, each chosen for a reason. "
        "Logistic regression is the baseline: linear, fast and directly interpretable. SVM with an "
        "RBF kernel tests whether a non-linear boundary helps on features that are nearly linearly "
        "separable after scaling. Random forest tests whether axis-aligned splits and feature "
        "interactions buy anything, and needs no scaling. An MLP is included as the neural "
        "comparison. The feature pipeline is just standardisation followed by the classifier."
    )
    out.append(r"\subsection{Data Split Approach}")
    out.append(
        f"A stratified 80/20 train/test split with \\texttt{{random\\_state=42}} gives "
        f"{f['n_train']} training and {f['n_test']} test samples, preserving the malignant share in "
        f"both. Tuning uses 5-fold stratified cross-validation on the training split only. Leakage "
        r"is prevented structurally: \texttt{StandardScaler} is a step inside the \texttt{Pipeline}, "
        "so on every fold it learns its mean and variance from that fold's training part alone, "
        "never from the validation part and never from the test set. The test set is touched once, "
        "for the final numbers in Table~\\ref{tab:results}."
    )
    out.append(r"\subsection{Parameter Settings}")
    out.append(H["params_table"](R["params"]))
    out.append(H["esc"](R["params_note"]))

    out.append(r"\section{Results and Analysis}")
    out.append(r"\subsection{Results}")
    out.append(t(R["results"], "results", R["results_caption"]))
    out.append(H["figure"]("key.png", R["fig_captions"]["key"], "key"))
    out.append(t(R["extra_tables"][0], "thr", R["extra_tables"][0]["caption"]))
    out.append(t(R["ablation"], "abl", R["ablation_caption"]))

    out.append(r"\subsection{Analysis}")
    out.append(
        f"\\textbf{{Which model wins, and why accuracy misleads.}} {H['esc'](f['best'])} is the best "
        f"model, with the highest cross-validated ROC-AUC ({f['cv_auc']:.3f} $\\pm$ {f['cv_sd']:.3f}) "
        f"and a test F1 of {f['f1_best']:.3f} against {f['baseline_f1']:.3f} for the logistic "
        f"baseline. The margin between the four models is small, which is the honest reading: this "
        f"dataset is close to linearly separable once scaled, so the non-linear models have little "
        f"left to find. Accuracy is misleading here for a structural reason. Benign cases are "
        f"{f['always_benign_acc'] * 100:.1f}\\% of the test set, so a model that refuses to ever "
        f"predict malignant scores {f['always_benign_acc']:.3f} and is clinically worthless. "
        f"Accuracy also weights a missed cancer and a needless follow-up equally, which is exactly "
        f"the trade the screening problem does not make."
    )
    out.append(
        f"\\textbf{{What lowering the threshold does.}} At the default 0.5 the best model misses "
        f"{f['fn_05']} malignant cases and raises {f['fp_05']} false alarms. Both lower thresholds "
        f"were chosen on out-of-fold training predictions, never on the test set. The 0.95 target "
        f"selects {f['thr95']:.2f}, which is above 0.5 and so changes little: out-of-fold recall "
        f"already clears 0.95 at the default. Pushing the out-of-fold target to 0.99 selects "
        f"{f['thr99']:.2f} and the trade becomes visible: false negatives fall from {f['fn_05']} to "
        f"{f['fn_99']}, false positives rise from {f['fp_05']} to {f['fp_99']}, and precision drops "
        f"from {f['prec_05']:.3f} to {f['prec_99']:.3f}. That is the whole threshold story in one "
        f"line: each malignancy recovered is paid for with roughly "
        f"{(f['fp_99'] - f['fp_05']) / max(f['fn_05'] - f['fn_99'], 1):.1f} extra false alarms, "
        f"which in a screening clinic is a trade worth making. Note also that the recall chosen "
        f"out-of-fold ({f['rec_99']:.3f} on test) is not guaranteed on unseen data; the threshold is "
        f"an estimate like any other parameter."
    )
    out.append(
        f"\\textbf{{Which features matter.}} By permutation importance on ROC-AUC, the top five are "
        f"{H['esc'](', '.join(f['top_features'][:5]))}. The ``worst'' (largest) measurements dominate "
        f"the means, which fits the clinical intuition that one badly malformed nucleus is more "
        f"informative than the average nucleus. Dropping the redundant features changes almost "
        f"nothing: pruning to {f['n_keep']} of {f['n_all']} features by removing every partner in a "
        f"pair with $|r| > 0.9$ moves F1 from {f['f1_full']:.3f} to {f['f1_red']:.3f} and ROC-AUC "
        f"from {f['auc_full']:.3f} to {f['auc_red']:.3f}. The duplicated columns carry no extra "
        f"signal; they only make coefficients hard to read."
    )
    out.append(
        f"\\textbf{{Limitations.}} With {f['n_test']} test samples, one misclassification moves "
        f"recall by about {1 / (f['n_test'] * 0.37):.3f}, so the gaps between the four models are "
        f"within noise and the model ranking should not be over-read. The data comes from one "
        f"institution with one imaging pipeline, so these numbers are an upper bound on what to "
        f"expect elsewhere. The features are also pre-extracted by hand, not learned from the image."
    )

    out.append(r"\section{Conclusion}")
    out.append(
        f"{H['esc'](f['best'])} performed best, but the useful finding is that the model choice "
        f"matters far less than the operating threshold: moving the threshold cut false negatives "
        f"from {f['fn_05']} to {f['fn_99']}, a bigger clinical gain than any model swap achieved. "
        f"Removing the {f['n_all'] - f['n_keep']} redundant correlated features cost nothing, which "
        f"did not work as a way to improve the score but does simplify the model. Next I would "
        f"calibrate the probabilities and set the threshold against an explicit cost ratio rather "
        f"than a recall target, and validate on a second institution's slides."
    )

    out.append(r"\section*{AI Use Disclosure}")
    out.append(DISCLOSURE)
    out.append(r"\begin{thebibliography}{9}\footnotesize")
    for r in REFERENCES:
        out.append(r"\bibitem{} " + r)
    out.append(r"\end{thebibliography}")
    return "\n\n".join(out)
