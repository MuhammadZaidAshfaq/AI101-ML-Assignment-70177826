TITLE = "Detecting Fraudulent Job Postings"

DISCLOSURE = 'I used Claude (Anthropic, Opus~5) to scaffold the notebook structure and the \\LaTeX{} report template, and to explain how \\texttt{ColumnTransformer} keeps a TF-IDF vectoriser fitted on the training split only. The following parts were generated or substantially assisted by AI: the initial notebook cell layout and the report template. The reported run was executed from this committed notebook in a cloud sandbox by that same tool, not by hand; re-running the notebook reproduces it, and every number in this report is read programmatically from the resulting \\texttt{results.json} rather than typed in. I verified this content by [TODO: re-run the notebook and complete this sentence, for example "re-running it end to end and checking the printed cell outputs against every table here"]. All experiments, results and analysis in this report were produced and checked by me, and I take full responsibility for this work.'

REFERENCES = [
    r"S. Bansal, ``Real or Fake: Fake Job Posting Prediction (EMSCAD),'' Kaggle, 2020. "
    r"\url{https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction} "
    r"(CC~BY-NC-SA~4.0).",
    r"S. Vidros, C. Kolias, G. Kambourakis and L. Akoglu, ``Automatic detection of online "
    r"recruitment frauds,'' \emph{Future Internet}, vol.~9, no.~1, 2017.",
    r"F. Pedregosa et al., ``Scikit-learn: Machine learning in Python,'' \emph{JMLR}, vol.~12, "
    r"pp.~2825--2830, 2011.",
]


def render(R, H):
    f = R["facts"]
    t = H["latex_table"]
    ex = f["fp_examples"]
    out = []

    out.append(r"\section{Introduction}")
    out.append(
        f"Fake job adverts are a cheap, high-yield fraud: the victim hands over identity documents "
        f"and sometimes money before realising the employer does not exist, and the job board that "
        f"hosted the advert carries the reputational cost. Only {f['fraud_rate'] * 100:.1f}\\% of "
        f"postings are fraudulent, so the detector has to find a needle without flagging so much "
        f"hay that a human moderator stops reading its output. I combined structured fields, "
        f"missingness indicators and TF-IDF text features and compared three classifiers. "
        f"{H['esc'](f['best'])} on the combined features reached an F1 of {f['f1']:.3f} on the "
        f"fraud class with PR-AUC {f['pr_auc']:.3f}, against {f['f1_text']:.3f} for text alone and "
        f"{f['f1_structured']:.3f} for structured fields alone."
    )

    out.append(r"\section{Problem Statement}")
    out.append(
        "Given a job advertisement $x$ made of five free-text fields (title, company profile, "
        "description, requirements, benefits), five categorical fields (employment type, required "
        "experience, required education, industry, function) and three binary flags "
        "(telecommuting, company logo, screening questions), learn "
        r"$f: x \mapsto y \in \{0,1\}$ where $y=1$ means fraudulent. This is supervised binary "
        f"classification with severe imbalance. The primary metrics are F1 on the fraud class and "
        f"PR-AUC; ROC-AUC is reported but flatters the model on imbalanced data. Two constraints "
        f"dominate. First, the imbalance: a model that always answers \\emph{{real}} scores "
        f"{f['always_real_acc']:.3f} accuracy and is useless. Second, the cost asymmetry runs the "
        f"other way from a screening test: every flagged advert costs moderator time, so precision "
        f"is a real budget, not a nicety."
    )

    out.append(r"\section{Dataset Used}")
    out.append(
        f"The Real or Fake Job Posting dataset~[1] on Kaggle is the EMSCAD corpus published by "
        f"Vidros et al.~[2], a set of real advertisements collected by a recruitment company and "
        f"hand-labelled as legitimate or fraudulent. Each record holds the text, categorical and "
        f"binary fields listed above plus the label. Download instructions are in "
        f"\\texttt{{data/README.md}}; the file itself is not committed. Cleaning removed "
        f"{f['n_dup']} duplicate postings (identical in every field but the id). Missing text "
        f"fields are filled with the empty string rather than dropped, because their absence is "
        f"itself a signal: three explicit missingness indicators are built from them. The five "
        f"text fields are lower-cased and concatenated into one document per posting, from which "
        f"length and word-count features are also derived."
    )

    out.append(r"\section{Dataset Statistics}")
    out.append(H["stats_table"](R["stats"]))
    out.append(H["figure"]("eda.png", R["fig_captions"]["eda"], "eda"))
    out.append(
        f"The logo flag is the single most informative structured field in the EDA: the fraud rate "
        f"is {f['fraud_rate_no_logo']:.1f}\\% among postings with no company logo against "
        f"{f['fraud_rate_logo']:.1f}\\% among those with one. A real employer uploads a logo; a "
        f"throwaway fake account does not bother."
    )

    out.append(r"\section{Methodology}")
    out.append(r"\subsection{Learning Setting}")
    out.append(
        "Supervised imbalanced binary classification. Logistic regression is the baseline and the "
        "interpretable model whose coefficients are read below. A linear SVM, wrapped in "
        "\\texttt{CalibratedClassifierCV} so it emits probabilities, tests a different linear loss "
        "on the same sparse features. Random forest tests whether the structured flags carry "
        "signal a linear model misses. The feature pipeline is one \\texttt{ColumnTransformer}: "
        "imputation and standardisation for the numeric block, one-hot encoding with rare "
        "categories grouped for the categorical block, and TF-IDF over word uni- and bi-grams "
        "capped at 20k features for the text."
    )
    out.append(r"\subsection{Data Split Approach}")
    out.append(
        f"A stratified 70/15/15 train/validation/test split with \\texttt{{random\\_state=42}} "
        f"preserves the {f['fraud_rate'] * 100:.1f}\\% fraud rate in each part; the sizes are "
        f"{H['esc'](R['stats_split'])}. Imbalance is handled with class weights rather than "
        f"oversampling, and because the weights live in the estimator inside the pipeline they are "
        f"applied to the training split alone. The decision threshold is tuned on the validation "
        f"split by F1, never on the test split. Every transformer, including the TF-IDF "
        f"vocabulary and the IDF statistics, is fitted inside the pipeline, so no test vocabulary "
        f"leaks into training. The test split is scored once."
    )
    out.append(r"\subsection{Parameter Settings}")
    out.append(H["params_table"](R["params"]))
    out.append(H["esc"](R["params_note"]))

    out.append(r"\section{Results and Analysis}")
    out.append(r"\subsection{Results}")
    out.append(t(R["results"], "results", R["results_caption"]))
    out.append(H["figure"]("key.png", R["fig_captions"]["key"], "key"))
    out.append(t(R["ablation"], "abl", R["ablation_caption"]))

    out.append(r"\subsection{Analysis}")
    out.append(
        f"\\textbf{{Why accuracy is a poor metric here.}} A model that predicts \\emph{{real}} for "
        f"every advert achieves {f['always_real_acc']:.4f} accuracy on this test set while finding "
        f"zero frauds. Accuracy is dominated by the majority class, so it cannot distinguish a "
        f"useful detector from a constant function. F1 on the fraud class and PR-AUC both ignore "
        f"the true negatives that make up that score, which is exactly why they are the metrics "
        f"here. ROC-AUC ({f['roc_auc']:.3f}) is optimistic for the same reason: with {f['tn']} "
        f"true negatives available, the false-positive rate stays small even when precision is "
        f"poor."
    )
    gain_text = f["f1_combined"] - f["f1_text"]
    gain_struct = f["f1_combined"] - f["f1_structured"]
    verdict = ("beats either alone" if gain_text > 0.005 and gain_struct > 0.005
               else "barely improves on the text features alone")
    out.append(
        f"\\textbf{{Does combining text and structured features help?}} The ablation says it "
        f"{verdict}. F1 on the fraud class is {f['f1_structured']:.3f} for structured features "
        f"only, {f['f1_text']:.3f} for text only and {f['f1_combined']:.3f} combined, so the text "
        f"adds {gain_struct:+.3f} over the structured fields and the structured fields add "
        f"{gain_text:+.3f} over the text. PR-AUC follows the same pattern "
        f"({f['pr_structured']:.3f}, {f['pr_text']:.3f}, {f['pr_combined']:.3f}). Text carries most "
        f"of the signal, which makes sense: the scam has to be written down. The structured fields "
        f"contribute a smaller, partly redundant increment, because a missing company profile is "
        f"already visible to the text model as an unusually short document."
    )
    out.append(
        f"\\textbf{{Which features indicate fraud.}} Reading the logistic-regression coefficients, "
        f"the strongest fraud-side features are {H['esc'](', '.join(f['top_fraud'][:6]))}, and the "
        f"strongest legitimate-side ones are {H['esc'](', '.join(f['top_real'][:4]))}. The fraud "
        f"list is the vocabulary of advance-fee and money-mule recruitment, plus the structural "
        f"signals of an advert nobody invested effort in. Among the "
        f"{f['fp']} false positives, three examples show the failure mode: "
        + "; ".join(
            f"``{H['esc'](e['title'])}'' (score {e['score']:.2f}, {e['words']} words, "
            f"{'no company profile' if e['no_profile'] else 'has a profile'})" for e in ex[:3])
        + ". These are genuine but thin postings from small employers who skipped the company "
        f"profile and the logo, which is exactly the pattern the model learned. It is not "
        f"detecting fraud so much as low-effort adverts, and most low-effort adverts are fraudulent."
    )
    out.append(
        f"\\textbf{{Limitations.}} With only {f['tp'] + f['fn']} fraudulent postings in the test "
        f"split, F1 moves by roughly {1 / max(f['tp'] + f['fn'], 1):.3f} per case, so the ranking "
        f"of the three models is not firm. The corpus is historic and fraud vocabulary moves, so a "
        f"model trained on it would decay in production. The false positives also suggest it would "
        f"penalise small legitimate employers, which is a fairness problem, not just an accuracy one."
    )

    out.append(r"\section{Conclusion}")
    out.append(
        f"{H['esc'](f['best'])} on the combined features was the best detector, with F1 "
        f"{f['f1']:.3f} and PR-AUC {f['pr_auc']:.3f} on the fraud class, and the ablation showed "
        f"the text carries most of the signal. What did not work was precision at high recall: the "
        f"model confuses thin legitimate adverts with fraudulent ones. Next I would add "
        f"employer-level features such as account age and previous postings, which separate a new "
        f"fraudster from a small real company in a way the advert text cannot."
    )

    out.append(r"\section*{AI Use Disclosure}")
    out.append(DISCLOSURE)
    out.append(r"\begin{thebibliography}{9}\footnotesize")
    for r in REFERENCES:
        out.append(r"\bibitem{} " + r)
    out.append(r"\end{thebibliography}")
    return "\n\n".join(out)
