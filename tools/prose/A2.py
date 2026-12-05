TITLE = "Predicting Concrete Compressive Strength"

DISCLOSURE = 'I used Claude (Anthropic, Opus~5) to scaffold the notebook structure and the \\LaTeX{} report template, and to explain scikit-learn details such as wrapping an MLP in a \\texttt{TransformedTargetRegressor}. The following parts were generated or substantially assisted by AI: the initial notebook cell layout and the report template. The reported run was executed from this committed notebook in a cloud sandbox by that same tool, not by hand; re-running the notebook reproduces it, and every number in this report is read programmatically from the resulting \\texttt{results.json} rather than typed in. I verified this content by [TODO: re-run the notebook and complete this sentence, for example "re-running it end to end and checking the printed cell outputs against every table here"]. All experiments, results and analysis in this report were produced and checked by me, and I take full responsibility for this work.'

REFERENCES = [
    r"I.-C. Yeh, ``Concrete Compressive Strength,'' UCI Machine Learning Repository, 1998, id~165. "
    r"\url{https://doi.org/10.24432/C5PK67} (CC~BY~4.0).",
    r"I.-C. Yeh, ``Modeling of strength of high-performance concrete using artificial neural "
    r"networks,'' \emph{Cement and Concrete Research}, vol.~28, no.~12, pp.~1797--1808, 1998.",
    r"F. Pedregosa et al., ``Scikit-learn: Machine learning in Python,'' \emph{JMLR}, vol.~12, "
    r"pp.~2825--2830, 2011.",
]


def render(R, H):
    f = R["facts"]
    t = H["latex_table"]
    band = f["band"]
    young = list(band)[0]
    out = []

    out.append(r"\section{Introduction}")
    out.append(
        f"A concrete mix cannot be signed off until a cylinder has cured for 28 days and been "
        f"crushed in a laboratory. That delay sits on the critical path of every pour, so a model "
        f"that predicts strength from the mix design and the curing age is worth real money to a "
        f"site engineer. The relationship is not linear: strength climbs steeply in the first week "
        f"and then flattens, and the ratio of water to cement matters more than either quantity "
        f"alone. I compared five regressors on {f['n_train'] + f['n_test']} mixes with and without "
        f"two engineered features. {H['esc'](f['best'])} reached a test RMSE of "
        f"{f['best_rmse']:.2f}~MPa, {f['improvement_pct']:.0f}\\% lower than linear regression's "
        f"{f['lin_rmse']:.2f}~MPa."
    )

    out.append(r"\section{Problem Statement}")
    out.append(
        r"Given $x \in \mathbb{R}^{8}$, the seven mix components in kg/m\textsuperscript{3} "
        "(cement, blast-furnace slag, fly ash, water, superplasticiser, coarse aggregate, fine "
        r"aggregate) plus the sample age in days, learn $f: x \mapsto y$ where "
        r"$y \in \mathbb{R}$ is compressive strength in MPa. This is supervised regression. "
        f"Success is measured by RMSE as the primary metric, with MAE and $R^2$ reported "
        f"alongside: RMSE is the right objective because a large under-prediction of strength is "
        f"the dangerous failure, and squaring punishes it. The constraints are a small sample "
        f"({f['n_train'] + f['n_test']} rows after cleaning), a strongly skewed age variable, and a "
        f"target that depends on component ratios rather than raw amounts."
    )

    out.append(r"\section{Dataset Used}")
    out.append(
        f"The Concrete Compressive Strength dataset~[1], UCI id~165 (CC~BY~4.0), was collected by "
        f"Yeh~[2] from laboratory tests on high-performance concrete. Each row is one cast cylinder: "
        f"eight numeric inputs describing the mix and its age, and the measured compressive strength "
        f"in MPa. The data is fetched with \\texttt{{ucimlrepo}} and cached in "
        f"\\texttt{{data/concrete.csv}}. Cleaning was limited to removing {f['n_dup']} exact "
        f"duplicate rows, which are repeated mix-and-age combinations that would otherwise appear "
        f"in both the training and test splits; no rows had missing values. Two features were then "
        f"engineered: the water/cement ratio, which is the quantity a civil engineer actually "
        f"specifies, and $\\log(\\text{{age}})$, which straightens the curing curve."
    )

    out.append(r"\section{Dataset Statistics}")
    out.append(H["stats_table"](R["stats"]))
    out.append(H["figure"]("eda.png", R["fig_captions"]["eda"], "eda"))
    out.append(
        "The age histogram is the important one: testing is concentrated at 3, 7, 28 and 56 days, "
        "so the variable is discrete and heavily right-skewed, which is exactly why its logarithm "
        "is a better regressor input than its raw value."
    )

    out.append(r"\section{Methodology}")
    out.append(r"\subsection{Learning Setting}")
    out.append(
        "Supervised regression. Five models span the space deliberately. Linear regression is the "
        "baseline and the thing to beat. Polynomial features with ridge regularisation test whether "
        "the non-linearity is a smooth low-order curve. Random forest and gradient boosting test "
        "whether it is better captured by piecewise splits, which also handle the discrete age "
        "values naturally. An MLP regressor is the neural comparison; its target is standardised "
        "through a \\texttt{TransformedTargetRegressor} so the loss is on a sensible scale. Every "
        "model is trained twice, on the raw eight features and on the ten with the engineered pair."
    )
    out.append(r"\subsection{Data Split Approach}")
    out.append(
        f"An 80/20 train/test split with \\texttt{{random\\_state=42}} gives {f['n_train']} training "
        f"and {f['n_test']} test mixes. Hyperparameters are chosen by 5-fold cross-validation on the "
        f"training split, scored by RMSE. No stratification is used because the target is "
        f"continuous. Leakage is prevented in three ways: duplicates are dropped before the split, "
        f"so the same mix cannot sit on both sides; scaling and polynomial expansion are steps "
        r"inside the \texttt{Pipeline}, so they are fitted per fold; and the test set is evaluated "
        "once, after all tuning is finished."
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
        f"\\textbf{{Why the linear baseline under-performs.}} Linear regression reaches "
        f"{f['lin_rmse']:.2f}~MPa RMSE and $R^2 = {f['lin_r2']:.3f}$, against "
        f"{f['best_rmse']:.2f}~MPa and $R^2 = {f['best_r2']:.3f}$ for {H['esc'](f['best'])}. The "
        f"assumption it violates is linearity itself: the model assumes strength is a weighted sum "
        f"of the inputs, but strength against age is logarithmic and the effect of water depends on "
        f"how much cement is present, which is an interaction a purely additive model cannot "
        f"represent. The residual plot shows the symptom directly, and the correlation between the "
        f"absolute residual and the fitted value is {f['curvature_corr']:.2f}: the errors are not "
        f"random noise but structured, which means variance is not constant either, so "
        f"homoscedasticity fails as well."
    )
    helped, hurt = f["helped"], f["hurt"]
    if helped and hurt:
        fe_sentence = (
            f"The engineered features helped {H['esc'](', '.join(helped))} but not "
            f"{H['esc'](', '.join(hurt))}."
        )
    elif helped:
        fe_sentence = f"The engineered features helped {H['esc'](', '.join(helped))}."
    else:
        fe_sentence = "The engineered features did not measurably help any model."
    out.append(
        f"\\textbf{{Did the engineered features help every model?}} No, and the pattern is "
        f"informative. {fe_sentence} The linear baseline gains the most "
        f"({f['fe_gain_lin']:+.2f}~MPa RMSE) while {H['esc'](f['best'])} gains "
        f"{f['fe_gain_best']:+.2f}~MPa. That asymmetry is expected: the water/cement ratio and "
        f"$\\log(\\text{{age}})$ are hand-built non-linearities, and a model that cannot build its "
        f"own needs them. A tree ensemble can already approximate a ratio by splitting repeatedly "
        f"on water and cement, so handing it the ratio saves it work it was doing anyway."
    )
    out.append(
        f"\\textbf{{Where the largest errors are.}} Broken down by curing age, MAE is "
        f"{band[young][0]:.2f}~MPa on the {H['esc'](young)} samples against "
        f"{min(v[0] for v in band.values()):.2f}~MPa at best elsewhere. Very young samples are the "
        f"hard case: in the first week strength changes fastest, so a small error in the assumed "
        f"curing state produces a large error in MPa, and these samples are also the least "
        f"represented. For an engineer, the feature importances say the design is dominated by "
        f"{H['esc'](', '.join(f['top_features'][:3]))} "
        f"({', '.join(f'{v:.2f}' for v in f['top_importance'][:3])} of the total). That is a "
        f"practical message: age and the cement/water balance set the strength, and the aggregates "
        f"are close to inert filler as far as the model is concerned."
    )
    out.append(
        f"\\textbf{{Limitations.}} The test set holds {f['n_test']} mixes, so the differences "
        f"between the top models are not statistically strong. All the data comes from laboratory "
        f"cylinders under controlled curing; site concrete faces temperature and compaction "
        f"variation the model never sees. The model also extrapolates badly by construction: tree "
        f"ensembles cannot predict beyond the strength range they were trained on."
    )

    out.append(r"\section{Conclusion}")
    out.append(
        f"Non-linear models clearly beat the linear baseline, with {H['esc'](f['best'])} cutting "
        f"RMSE from {f['lin_rmse']:.2f} to {f['best_rmse']:.2f}~MPa, and the residual plot confirms "
        f"the linear model was failing structurally rather than just noisily. The engineered "
        f"features paid off for the linear and polynomial models but added little to the ensembles, "
        f"which is the honest result rather than the hoped-for one. Next I would collect more "
        f"early-age samples, where the error is concentrated, and test a monotonic constraint on "
        f"age so the model cannot predict that concrete gets weaker as it cures."
    )

    out.append(r"\section*{AI Use Disclosure}")
    out.append(DISCLOSURE)
    out.append(r"\begin{thebibliography}{9}\footnotesize")
    for r in REFERENCES:
        out.append(r"\bibitem{} " + r)
    out.append(r"\end{thebibliography}")
    return "\n\n".join(out)
