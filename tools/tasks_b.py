from nbgen import build

IMPORTS = '''import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import TfidfVectorizer
plt.rcParams.update({"figure.dpi": 110, "font.size": 8})'''

KAGGLE_NOTE = '''# If the CSV is not already in data/, download it with the Kaggle API:
#   pip install kaggle   (and put kaggle.json in ~/.kaggle/)
#   kaggle datasets download -d {slug} --unzip -p data/
# data/README.md in this folder repeats these steps.'''


def b1():
    S = []
    S.append(("1-3. Introduction, problem statement and dataset", [
        IMPORTS + '''
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (precision_score, recall_score, f1_score, roc_auc_score,
                             average_precision_score, confusion_matrix, precision_recall_curve)''',
        KAGGLE_NOTE.format(slug="shivamb/real-or-fake-fake-jobposting-prediction") + '''
DATA = Path("data")
csv = next(DATA.glob("*.csv"), None)
need_data(csv or DATA / "fake_job_postings.csv", "Download shivamb/real-or-fake-fake-jobposting-prediction into data/.")
df = pd.read_csv(csv)
n_raw = len(df)
df = df.drop_duplicates(subset=[c for c in df.columns if c != "job_id"]).reset_index(drop=True)
n_dup = n_raw - len(df)
print(f"rows: {n_raw} -> {len(df)} ({n_dup} duplicate postings removed)")
print("fraudulent:", int(df.fraudulent.sum()), f"({df.fraudulent.mean() * 100:.2f}%)")
df.head(3)'''
    ]))

    S.append(("4. Dataset statistics and EDA", [
        '''TEXT_COLS = ["title", "company_profile", "description", "requirements", "benefits"]
CAT_COLS = ["employment_type", "required_experience", "required_education", "industry", "function"]
FLAG_COLS = ["telecommuting", "has_company_logo", "has_questions"]

miss = (df.isna().mean() * 100).round(1).sort_values(ascending=False)
print("missing values per column (%):")
print(miss.head(10))

for c in TEXT_COLS:
    df[c] = df[c].fillna("")
df["text"] = df[TEXT_COLS].agg(" ".join, axis=1).str.lower()
df["text_len"] = df["text"].str.len()
df["word_count"] = df["text"].str.split().str.len()
df["no_profile"] = (df["company_profile"].str.strip() == "").astype(int)
df["no_requirements"] = (df["requirements"].str.strip() == "").astype(int)
df["no_benefits"] = (df["benefits"].str.strip() == "").astype(int)
y = df["fraudulent"].values
print("median word count  real:", int(df.loc[y == 0, "word_count"].median()),
      " fraud:", int(df.loc[y == 1, "word_count"].median()))''',
        '''logo = df.groupby("has_company_logo")["fraudulent"].mean() * 100
emp = (df.groupby("employment_type")["fraudulent"].mean() * 100).sort_values(ascending=False)
print("fraud rate by has_company_logo (%):"); print(logo.round(2))
print("fraud rate by employment_type (%):"); print(emp.round(2))

fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.5))
ax[0].bar(["real", "fraud"], [int((y == 0).sum()), int(y.sum())], color=["0.7", "0.3"])
ax[0].set_yscale("log"); ax[0].set_ylabel("postings (log)"); ax[0].set_title("Class balance")
for lab, m, c in [("real", y == 0, "0.7"), ("fraud", y == 1, "0.3")]:
    ax[1].hist(np.log1p(df.loc[m, "word_count"]), bins=40, density=True, alpha=0.65, color=c, label=lab)
ax[1].set_xlabel("log(1 + word count)"); ax[1].set_ylabel("density")
ax[1].set_title("Text length by class"); ax[1].legend(fontsize=6)
ax[2].bar([str(i) for i in logo.index], logo.values, color="0.45")
ax[2].set_xlabel("has_company_logo"); ax[2].set_ylabel("fraud rate (%)")
ax[2].set_title("Missing logo signals fraud")
plt.tight_layout(); savefig(fig, "eda"); plt.show()

R.set("stats", [
    ["Samples (after cleaning)", f"{len(df)} ({n_dup} duplicates removed)"],
    ["Features (numeric / categorical / text)", f"{len(FLAG_COLS) + 5} / {len(CAT_COLS)} / {len(TEXT_COLS)}"],
    ["Target: classes", "fraudulent (1) vs real (0)"],
    ["Class distribution", f"{int(y.sum())} fraudulent ({y.mean() * 100:.2f}%) of {len(df)}"],
    ["Missing values: worst column (%)", f"{miss.index[0]} {miss.iloc[0]:.1f}"],
    ["Median words per posting (real / fraud)", f"{int(df.loc[y == 0, 'word_count'].median())} / {int(df.loc[y == 1, 'word_count'].median())}"],
    ["Train / validation / test", "70 / 15 / 15 stratified (filled in below)"],
])
R.set("figs", {"eda": "figures/eda.png"})'''
    ]))

    S.append(("5.2 Stratified 70/15/15 split", [
        '''NUM_COLS = FLAG_COLS + ["text_len", "word_count", "no_profile", "no_requirements", "no_benefits"]
for c in CAT_COLS:
    df[c] = df[c].fillna("missing")

tr, tmp = train_test_split(df, test_size=0.30, stratify=y, random_state=SEED)
va, te = train_test_split(tmp, test_size=0.50, stratify=tmp["fraudulent"], random_state=SEED)
ytr, yva, yte = tr.fraudulent.values, va.fraudulent.values, te.fraudulent.values
print("train / validation / test:", len(tr), len(va), len(te))
print("fraud share:", round(ytr.mean(), 4), round(yva.mean(), 4), round(yte.mean(), 4))
R.set("stats_split", f"{len(tr)} / {len(va)} / {len(te)}")'''
    ]))

    S.append(("5.1 Feature pipeline: structured, text and combined", [
        '''def structured_block():
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30), CAT_COLS),
    ])

def text_block():
    return ColumnTransformer([
        ("tfidf", TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=3,
                                  sublinear_tf=True, stop_words="english"), "text"),
    ])

def combined_block():
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30), CAT_COLS),
        ("tfidf", TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=3,
                                  sublinear_tf=True, stop_words="english"), "text"),
    ])

BLOCKS = {"structured only": structured_block, "text only": text_block, "combined": combined_block}
# Every transformer lives inside the Pipeline, so each one is fitted on the training split alone.'''
    ]))

    S.append(("5.3 Models, class weighting and threshold chosen on the validation split", [
        '''def model_zoo():
    return {
        "Logistic Regression": (LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED),
                                {"C": [0.1, 1, 10]}),
        "Linear SVM": (CalibratedClassifierCV(LinearSVC(class_weight="balanced", random_state=SEED), cv=3),
                       {"estimator__C": [0.01, 0.1, 1]}),
        "Random Forest": (RandomForestClassifier(n_estimators=400, class_weight="balanced_subsample",
                                                 n_jobs=-1, random_state=SEED),
                          {"max_depth": [None, 30], "min_samples_leaf": [1, 3]}),
    }

def set_params(est, p):
    from sklearn.base import clone
    e = clone(est)
    e.set_params(**p)
    return e

def scores(yt, prob, thr):
    pred = (prob >= thr).astype(int)
    return dict(precision=precision_score(yt, pred, zero_division=0), recall=recall_score(yt, pred),
                f1=f1_score(yt, pred), pr_auc=average_precision_score(yt, prob),
                roc_auc=roc_auc_score(yt, prob))

def best_threshold(yv, prob):
    p, r, t = precision_recall_curve(yv, prob)
    f1 = 2 * p * r / np.clip(p + r, 1e-9, None)
    return float(t[max(0, int(np.nanargmax(f1)) - 1)])

from sklearn.model_selection import ParameterGrid
trained, params_rows = {}, []
for mname, (est, grid) in model_zoo().items():
    best_f1, best_cfg = -1, None
    for p in ParameterGrid(grid):
        pipe = Pipeline([("feat", combined_block()), ("clf", set_params(est, p))]).fit(tr, ytr)
        pv = pipe.predict_proba(va)[:, 1]
        f1v = f1_score(yva, (pv >= best_threshold(yva, pv)).astype(int))
        if f1v > best_f1:
            best_f1, best_cfg = f1v, p
    trained[mname] = best_cfg
    params_rows.append([mname, "; ".join(f"{k.split('__')[-1]} in {v}" for k, v in grid.items()),
                        "; ".join(f"{k.split('__')[-1]}={v}" for k, v in best_cfg.items()) or "-"])
    print(f"{mname:22s} {best_cfg}  validation F1 {best_f1:.4f}")

R.set("params", params_rows)
R.set("params_note", "All models use balanced class weights. The decision threshold is picked on the validation split by F1 for the fraud class; TF-IDF uses word uni- and bi-grams capped at 20k features. random_state=42.")'''
    ]))

    S.append(("6.1 Results and the structured / text / combined ablation", [
        '''rows, ab_rows, fitted = [], [], {}
for mname, cfg in trained.items():
    est = set_params(model_zoo()[mname][0], cfg)
    pipe = Pipeline([("feat", combined_block()), ("clf", est)]).fit(tr, ytr)
    thr = best_threshold(yva, pipe.predict_proba(va)[:, 1])
    s = scores(yte, pipe.predict_proba(te)[:, 1], thr)
    fitted[mname] = (pipe, thr)
    rows.append([mname, s["precision"], s["recall"], s["f1"], s["pr_auc"], s["roc_auc"]])
    print(f"{mname:22s} thr {thr:.3f}  F1 {s['f1']:.4f}  PR-AUC {s['pr_auc']:.4f}")

R.set("results", table(["Model", "Precision", "Recall", "F1 (fraud)", "PR-AUC", "ROC-AUC"],
                       rows, [None, "max", "max", "max", "max", "max"]))
R.set("results_caption", "Test-set results for the fraud class, combined features. Best value in bold.")

best_name = max(range(len(rows)), key=lambda i: rows[i][3])
best_name = rows[best_name][0]
print("best model:", best_name)''',
        '''for bname, block in BLOCKS.items():
    est = set_params(model_zoo()[best_name][0], trained[best_name])
    pipe = Pipeline([("feat", block()), ("clf", est)]).fit(tr, ytr)
    thr = best_threshold(yva, pipe.predict_proba(va)[:, 1])
    s = scores(yte, pipe.predict_proba(te)[:, 1], thr)
    ab_rows.append([bname, s["precision"], s["recall"], s["f1"], s["pr_auc"]])
    print(f"{bname:18s} F1 {s['f1']:.4f}  PR-AUC {s['pr_auc']:.4f}")

R.set("ablation", table(["Feature set", "Precision", "Recall", "F1 (fraud)", "PR-AUC"],
                        ab_rows, [None, "max", "max", "max", "max"]))
R.set("ablation_caption", f"Mandatory ablation: {best_name} trained on structured features only, text only and both, evaluated on the same test set.")''',
        '''pipe, thr = fitted[best_name]
prob = pipe.predict_proba(te)[:, 1]
pred = (prob >= thr).astype(int)
cm = confusion_matrix(yte, pred)
p, r, _ = precision_recall_curve(yte, prob)

fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.9))
ax[0].plot(r, p, "k-", lw=1.2)
ax[0].axhline(yte.mean(), color="0.6", ls=":", lw=1)
ax[0].set_xlabel("recall"); ax[0].set_ylabel("precision")
ax[0].set_title(f"Precision-recall: {best_name} (AP = {average_precision_score(yte, prob):.3f})")
sns.heatmap(cm, annot=True, fmt="d", cmap="gray_r", cbar=False, ax=ax[1],
            xticklabels=["real", "fraud"], yticklabels=["real", "fraud"])
ax[1].set_xlabel("predicted"); ax[1].set_ylabel("actual"); ax[1].set_title("Confusion matrix (test)")
plt.tight_layout(); savefig(fig, "key"); plt.show()
R.update("figs", {"key": "figures/key.png"})
R.set("fig_captions", {"eda": "Class balance on a log scale, text length by class, and fraud rate against the company-logo flag.",
                       "key": "Precision-recall curve and confusion matrix for the best model at the validation-chosen threshold."})'''
    ]))

    S.append(("6.2 Analysis: indicative features and false positives", [
        '''lr = Pipeline([("feat", combined_block()),
               ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", C=1, random_state=SEED))]).fit(tr, ytr)
names = lr.named_steps["feat"].get_feature_names_out()
coef = lr.named_steps["clf"].coef_[0]
order = np.argsort(coef)
top_fraud = [(names[i].split("__")[-1], float(coef[i])) for i in order[::-1][:10]]
top_real = [(names[i].split("__")[-1], float(coef[i])) for i in order[:6]]
print("most fraud-indicative:", [t[0] for t in top_fraud])
print("most real-indicative :", [t[0] for t in top_real])''',
        '''fp_idx = np.where((pred == 1) & (yte == 0))[0][:3]
fp_examples = [{"title": str(te.iloc[i]["title"])[:70],
                "score": float(prob[i]),
                "no_profile": int(te.iloc[i]["no_profile"]),
                "logo": int(te.iloc[i]["has_company_logo"]),
                "words": int(te.iloc[i]["word_count"])} for i in fp_idx]
for e in fp_examples:
    print(e)

tn, fp, fn, tp = cm.ravel()
ab = {r[0]: r for r in ab_rows}
R.set("facts", dict(
    best=best_name, thr=float(thr),
    precision=rows[[r[0] for r in rows].index(best_name)][1],
    recall=rows[[r[0] for r in rows].index(best_name)][2],
    f1=rows[[r[0] for r in rows].index(best_name)][3],
    pr_auc=rows[[r[0] for r in rows].index(best_name)][4],
    roc_auc=rows[[r[0] for r in rows].index(best_name)][5],
    f1_structured=ab["structured only"][3], f1_text=ab["text only"][3], f1_combined=ab["combined"][3],
    pr_structured=ab["structured only"][4], pr_text=ab["text only"][4], pr_combined=ab["combined"][4],
    always_real_acc=float(1 - yte.mean()), fraud_rate=float(y.mean()),
    tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn),
    top_fraud=[t[0] for t in top_fraud], top_real=[t[0] for t in top_real],
    fp_examples=fp_examples, n_test=int(len(te)), n_dup=n_dup,
    fraud_rate_no_logo=float(df.loc[df.has_company_logo == 0, "fraudulent"].mean() * 100),
    fraud_rate_logo=float(df.loc[df.has_company_logo == 1, "fraudulent"].mean() * 100),
))
print("results.json written")'''
    ]))
    build("B1_Fake_Job_Postings", "B1_notebook.ipynb", "B1 - Detecting Fraudulent Job Postings", S, citations=[
        'S. Bansal, "Real or Fake: Fake Job Posting Prediction (EMSCAD)", Kaggle, 2020. https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction (CC BY-NC-SA 4.0).',
        'S. Vidros, C. Kolias, G. Kambourakis and L. Akoglu, "Automatic detection of online recruitment frauds", Future Internet 9(1), 2017.',
        'F. Pedregosa et al., "Scikit-learn: Machine learning in Python", JMLR 12, pp. 2825-2830, 2011.',
    ])


def b2():
    S = []
    S.append(("1-3. Introduction, problem statement and dataset", [
        IMPORTS + '''
from sklearn.linear_model import Ridge, SGDRegressor
from sklearn.svm import LinearSVR
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score''',
        KAGGLE_NOTE.format(slug="zynicide/wine-reviews") + '''
DATA = Path("data")
csv = DATA / "winemag-data-130k-v2.csv"
need_data(csv, "Download zynicide/wine-reviews into data/ (file winemag-data-130k-v2.csv).")
df = pd.read_csv(csv, index_col=0)
n_raw = len(df)
df = df.dropna(subset=["description", "points"])
n_nodesc = n_raw - len(df)
df = df.drop_duplicates(subset=["description"]).reset_index(drop=True)
n_dup = n_raw - n_nodesc - len(df)
print(f"rows: {n_raw} -> {len(df)}  ({n_nodesc} without description/points, {n_dup} duplicate reviews)")
print("points range:", df.points.min(), "-", df.points.max())
print("price missing:", f"{df.price.isna().mean() * 100:.1f}%")'''
    ]))

    S.append(("4. Dataset statistics and EDA", [
        '''df["log_price"] = np.log(df["price"])
df["price_missing"] = df["price"].isna().astype(int)
df["desc_len"] = df["description"].str.split().str.len()
m = df["log_price"].notna()
print("corr(points, log price) =", round(np.corrcoef(df.loc[m, "log_price"], df.loc[m, "points"])[0, 1], 3))
print("corr(points, description length) =", round(np.corrcoef(df["desc_len"], df["points"])[0, 1], 3))
print("top countries:"); print(df.country.value_counts().head(10))
print("top varieties:"); print(df.variety.value_counts().head(10))''',
        '''fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.5))
ax[0].hist(df["points"], bins=range(80, 102), color="0.45")
ax[0].set_xlabel("points"); ax[0].set_ylabel("reviews"); ax[0].set_title("Scores cluster at 86-90")
ax[1].hist(df.loc[m, "log_price"], bins=50, color="0.45")
ax[1].set_xlabel("log(price, USD)"); ax[1].set_title("log(price) is roughly normal")
band = pd.cut(df["points"], [79, 84, 89, 94, 100], labels=["80-84", "85-89", "90-94", "95-100"])
sns.boxplot(x=band, y=df["desc_len"], color="0.8", fliersize=1, ax=ax[2])
ax[2].set_xlabel("points band"); ax[2].set_ylabel("words in tasting note")
ax[2].set_title("Better wines get longer notes")
plt.tight_layout(); savefig(fig, "eda"); plt.show()

R.set("stats", [
    ["Samples (after cleaning)", f"{len(df)} ({n_dup} duplicate reviews removed)"],
    ["Features (numeric / categorical / text)", "3 / 5 / 1"],
    ["Target range (points)", f"{int(df.points.min())} - {int(df.points.max())}"],
    ["Target mean +- sd", f"{df.points.mean():.2f} +- {df.points.std():.2f}"],
    ["Price missing (%)", f"{df.price.isna().mean() * 100:.1f}"],
    ["Mean words per tasting note", f"{df.desc_len.mean():.1f}"],
    ["Train / validation / test", "80 / 10 / 10 (filled in below)"],
])
R.set("figs", {"eda": "figures/eda.png"})'''
    ]))

    S.append(("5.2 De-duplicate first, then split 80/10/10", [
        '''CAT_COLS = ["country", "province", "variety", "winery", "taster_name"]
NUM_COLS = ["log_price", "price_missing", "desc_len"]
for c in CAT_COLS:
    df[c] = df[c].fillna("missing")

tr, tmp = train_test_split(df, test_size=0.20, random_state=SEED)
va, te = train_test_split(tmp, test_size=0.50, random_state=SEED)
ytr, yva, yte = tr.points.values, va.points.values, te.points.values
print("train / validation / test:", len(tr), len(va), len(te))
R.set("stats_split", f"{len(tr)} / {len(va)} / {len(te)}")'''
    ]))

    S.append(("5.1 Feature blocks (metadata, text, combined)", [
        '''def meta_block():
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50), CAT_COLS),
    ])

def text_block():
    return ColumnTransformer([("tfidf", TfidfVectorizer(max_features=50000, ngram_range=(1, 2),
                                                        min_df=3, sublinear_tf=True), "description")])

def combined_block():
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50), CAT_COLS),
        ("tfidf", TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=3, sublinear_tf=True), "description"),
    ])

BLOCKS = {"metadata only": meta_block, "text only": text_block, "combined": combined_block}'''
    ]))

    S.append(("5.3 Models tuned on the validation split", [
        '''from sklearn.base import clone
from sklearn.model_selection import ParameterGrid

def model_zoo():
    return {
        "Mean baseline": (DummyRegressor(strategy="mean"), {}),
        "Ridge": (Ridge(random_state=SEED), {"alpha": [0.5, 1, 5, 20]}),
        "Linear SVR": (LinearSVR(random_state=SEED, max_iter=5000), {"C": [0.1, 0.5, 1]}),
        "Hist Gradient Boosting": (HistGradientBoostingRegressor(random_state=SEED),
                                   {"max_iter": [300, 600], "learning_rate": [0.05, 0.1]}),
    }

def rmse(a, b):
    return float(np.sqrt(mean_squared_error(a, b)))

def densify(X):
    return X.toarray() if hasattr(X, "toarray") else X

def make_pipe(name, est, block):
    steps = [("feat", block())]
    if name == "Hist Gradient Boosting":
        from sklearn.decomposition import TruncatedSVD
        steps.append(("svd", TruncatedSVD(n_components=200, random_state=SEED)))
    steps.append(("reg", est))
    return Pipeline(steps)

chosen, params_rows = {}, []
for mname, (est, grid) in model_zoo().items():
    best_mae, best_cfg = np.inf, {}
    for p in (list(ParameterGrid(grid)) or [{}]):
        e = clone(est).set_params(**p)
        pipe = make_pipe(mname, e, combined_block).fit(tr, ytr)
        mae = mean_absolute_error(yva, pipe.predict(va))
        if mae < best_mae:
            best_mae, best_cfg = mae, p
    chosen[mname] = best_cfg
    params_rows.append([mname, "; ".join(f"{k} in {v}" for k, v in grid.items()) or "no hyperparameters",
                        "; ".join(f"{k}={v}" for k, v in best_cfg.items()) or "-"])
    print(f"{mname:24s} {best_cfg}  validation MAE {best_mae:.4f}")

R.set("params", params_rows)
R.set("params_note", "Selected on the validation split by MAE. TF-IDF: word uni- and bi-grams, 50k features, min_df=3. Gradient boosting sees the sparse matrix through a 200-component truncated SVD. random_state=42.")'''
    ]))

    S.append(("6.1 Results and the metadata / text / combined ablation", [
        '''rows, preds = [], {}
for mname, cfg in chosen.items():
    e = clone(model_zoo()[mname][0]).set_params(**cfg)
    pipe = make_pipe(mname, e, combined_block).fit(tr, ytr)
    p = pipe.predict(te); preds[mname] = p
    rows.append([mname, mean_absolute_error(yte, p), rmse(yte, p), r2_score(yte, p)])
    print(f"{mname:24s} MAE {rows[-1][1]:.4f}  RMSE {rows[-1][2]:.4f}  R2 {rows[-1][3]:.4f}")

R.set("results", table(["Model", "MAE", "RMSE", "R2"], rows, [None, "min", "min", "max"]))
R.set("results_caption", "Test-set results in points, combined features. Best value in bold.")
best_name = min(rows, key=lambda r: r[1])[0]
print("best model:", best_name)''',
        '''ab_rows = []
for bname, block in BLOCKS.items():
    e = clone(model_zoo()[best_name][0]).set_params(**chosen[best_name])
    pipe = make_pipe(best_name, e, block).fit(tr, ytr)
    p = pipe.predict(te)
    ab_rows.append([bname, mean_absolute_error(yte, p), rmse(yte, p), r2_score(yte, p)])
    print(f"{bname:16s} MAE {ab_rows[-1][1]:.4f}  R2 {ab_rows[-1][3]:.4f}")
R.set("ablation", table(["Feature set", "MAE", "RMSE", "R2"], ab_rows, [None, "min", "min", "max"]))
R.set("ablation_caption", f"Mandatory ablation: {best_name} on metadata only, tasting note only and both.")''',
        '''bp = preds[best_name]
resid = yte - bp
bands = pd.cut(yte, [79, 84, 89, 94, 100], labels=["80-84", "85-89", "90-94", "95-100"])
band_rows, band = [], {}
for b in bands.categories:
    msk = np.asarray(bands == b)
    if msk.sum() == 0:
        continue
    mae_b = float(np.mean(np.abs(resid[msk])))
    bias = float(np.mean(bp[msk] - yte[msk]))
    band[str(b)] = [mae_b, int(msk.sum()), bias]
    band_rows.append([str(b), int(msk.sum()), mae_b, bias])
R.set("extra_tables", [{"caption": "Test MAE and mean signed error by points band; the sign shows regression to the mean.",
                        "cols": ["Points band", "n", "MAE", "Mean error"], "rows": band_rows, "better": []}])
print(band_rows)

fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.9))
ax[0].scatter(bp, resid, s=3, alpha=0.3, color="0.3"); ax[0].axhline(0, color="k", lw=0.9)
ax[0].set_xlabel("predicted points"); ax[0].set_ylabel("residual")
ax[0].set_title(f"Residuals: {best_name}")
ax[1].bar([r[0] for r in band_rows], [r[2] for r in band_rows], color="0.45")
ax[1].set_xlabel("points band"); ax[1].set_ylabel("MAE")
ax[1].set_title("Error is largest at the extremes")
plt.tight_layout(); savefig(fig, "key"); plt.show()
R.update("figs", {"key": "figures/key.png"})
R.set("fig_captions", {"eda": "Score distribution, log price distribution and tasting-note length by points band.",
                       "key": "Residual plot for the best model and test MAE by points band."})'''
    ]))

    S.append(("6.2 Analysis: which words move the score, and the de-duplication counterfactual", [
        '''ridge = make_pipe("Ridge", Ridge(alpha=chosen["Ridge"].get("alpha", 1), random_state=SEED), combined_block).fit(tr, ytr)
names = ridge.named_steps["feat"].get_feature_names_out()
coef = ridge.named_steps["reg"].coef_
order = np.argsort(coef)
up = [names[i].split("__")[-1] for i in order[::-1][:10]]
down = [names[i].split("__")[-1] for i in order[:10]]
print("push the score up  :", up)
print("push the score down:", down)''',
        '''# What would have happened without de-duplication: rebuild the raw frame, split WITH duplicates,
# and score the same model. Duplicate reviews land in both splits and inflate the result.
raw = pd.read_csv(csv, index_col=0).dropna(subset=["description", "points"])
raw["log_price"] = np.log(raw["price"]); raw["price_missing"] = raw["price"].isna().astype(int)
raw["desc_len"] = raw["description"].str.split().str.len()
for c in CAT_COLS:
    raw[c] = raw[c].fillna("missing")
rtr, rte = train_test_split(raw, test_size=0.10, random_state=SEED)
e = clone(model_zoo()[best_name][0]).set_params(**chosen[best_name])
leaky = make_pipe(best_name, e, combined_block).fit(rtr, rtr.points.values)
lp = leaky.predict(rte)
leak_mae = mean_absolute_error(rte.points.values, lp)
dup_in_test = int(rte["description"].isin(rtr["description"]).sum())
print(f"with duplicates left in: test MAE {leak_mae:.4f} vs {min(r[1] for r in rows):.4f} de-duplicated")
print(f"{dup_in_test} of {len(rte)} test reviews also appear in the training split")

ab = {r[0]: r for r in ab_rows}
best_row = [r for r in rows if r[0] == best_name][0]
base_row = [r for r in rows if r[0] == "Mean baseline"][0]
R.set("facts", dict(
    best=best_name, mae=best_row[1], rmse=best_row[2], r2=best_row[3],
    baseline_mae=base_row[1], baseline_rmse=base_row[2],
    mae_meta=ab["metadata only"][1], mae_text=ab["text only"][1], mae_combined=ab["combined"][1],
    r2_meta=ab["metadata only"][3], r2_text=ab["text only"][3], r2_combined=ab["combined"][3],
    text_gain=ab["metadata only"][1] - ab["combined"][1],
    up=up, down=down, band=band, leak_mae=float(leak_mae), dup_in_test=dup_in_test,
    n_dup=int(n_dup), n_test=int(len(te)), n_train=int(len(tr)),
    corr_price=float(np.corrcoef(df.loc[m, "log_price"], df.loc[m, "points"])[0, 1]),
))
print("results.json written")'''
    ]))
    build("B2_Wine_Reviews", "B2_notebook.ipynb", "B2 - Predicting Wine Critic Scores from Tasting Notes and Metadata", S, citations=[
        'Z. Thoutt, "Wine Reviews (WineEnthusiast)", Kaggle, 2017. https://www.kaggle.com/datasets/zynicide/wine-reviews (CC BY-NC-SA 4.0).',
        'F. Pedregosa et al., "Scikit-learn: Machine learning in Python", JMLR 12, pp. 2825-2830, 2011.',
    ])


def b3():
    S = []
    S.append(("1-3. Introduction, problem statement and dataset", [
        IMPORTS + '''
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.base import clone
from sklearn.model_selection import ParameterGrid
from sklearn.metrics import (accuracy_score, f1_score, recall_score, confusion_matrix,
                             precision_recall_fscore_support, mean_absolute_error)''',
        KAGGLE_NOTE.format(slug="nicapotato/womens-ecommerce-clothing-reviews") + '''
DATA = Path("data")
csv = DATA / "Womens Clothing E-Commerce Reviews.csv"
if not csv.exists():
    csv = next(DATA.glob("*.csv"), csv)
need_data(csv, "Download nicapotato/womens-ecommerce-clothing-reviews into data/.")
df = pd.read_csv(csv, index_col=0)
n_raw = len(df)
df = df[df["Review Text"].notna() & (df["Review Text"].str.strip() != "")].reset_index(drop=True)
n_empty = n_raw - len(df)
print(f"rows: {n_raw} -> {len(df)} ({n_empty} rows with empty review text dropped)")
print(df["Rating"].value_counts().sort_index())
# Leakage rule: "Recommended IND" is filled in by the same customer at the same moment as the
# rating, so it is not available at prediction time. It is never used as an input below.
LEAK_COL = "Recommended IND"'''
    ]))

    S.append(("4. Dataset statistics and EDA", [
        '''df["Title"] = df["Title"].fillna("")
df["text"] = (df["Title"] + " " + df["Review Text"]).str.strip()
df["review_len"] = df["text"].str.split().str.len()
df["log_feedback"] = np.log1p(df["Positive Feedback Count"])
for c in ["Division Name", "Department Name", "Class Name"]:
    df[c] = df[c].fillna("missing")
y = df["Rating"].values
print("mean review length by rating:")
print(df.groupby("Rating")["review_len"].mean().round(1))
print("mean rating by department:")
print(df.groupby("Department Name")["Rating"].mean().round(3).sort_values())''',
        '''fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.5))
counts = df["Rating"].value_counts().sort_index()
ax[0].bar(counts.index.astype(str), counts.values, color="0.45")
ax[0].set_xlabel("star rating"); ax[0].set_ylabel("reviews"); ax[0].set_title("Ratings skew to 5 stars")
sns.boxplot(x=df["Rating"], y=df["review_len"], color="0.8", fliersize=1, ax=ax[1])
ax[1].set_xlabel("rating"); ax[1].set_ylabel("words"); ax[1].set_title("Unhappy reviewers write more")
ax[2].hist(df["Age"], bins=40, color="0.45")
ax[2].set_xlabel("reviewer age"); ax[2].set_title("Age distribution")
plt.tight_layout(); savefig(fig, "eda"); plt.show()

R.set("stats", [
    ["Samples (after cleaning)", f"{len(df)} ({n_empty} empty reviews dropped)"],
    ["Features (numeric / categorical / text)", "3 / 3 / 1 (title + body merged)"],
    ["Target: classes", "star rating 1-5 (ordinal)"],
    ["Class distribution", ", ".join(f"{k}: {v}" for k, v in counts.items())],
    ["Majority class share (%)", f"{counts.max() / counts.sum() * 100:.1f}"],
    ["Mean words per review", f"{df.review_len.mean():.1f}"],
    ["Train / validation / test", "70 / 15 / 15 stratified (filled in below)"],
])
R.set("figs", {"eda": "figures/eda.png"})'''
    ]))

    S.append(("5.2 Stratified 70/15/15 split", [
        '''NUM_COLS = ["Age", "log_feedback", "review_len"]
CAT_COLS = ["Division Name", "Department Name", "Class Name"]
assert LEAK_COL not in NUM_COLS + CAT_COLS

tr, tmp = train_test_split(df, test_size=0.30, stratify=y, random_state=SEED)
va, te = train_test_split(tmp, test_size=0.50, stratify=tmp["Rating"], random_state=SEED)
ytr, yva, yte = tr.Rating.values, va.Rating.values, te.Rating.values
print("train / validation / test:", len(tr), len(va), len(te))
R.set("stats_split", f"{len(tr)} / {len(va)} / {len(te)}")'''
    ]))

    S.append(("5.1 Feature blocks", [
        '''def struct_block():
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20), CAT_COLS),
    ])

def text_block():
    return ColumnTransformer([("tfidf", TfidfVectorizer(max_features=30000, ngram_range=(1, 2),
                                                        min_df=2, sublinear_tf=True), "text")])

def combined_block():
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20), CAT_COLS),
        ("tfidf", TfidfVectorizer(max_features=30000, ngram_range=(1, 2), min_df=2, sublinear_tf=True), "text"),
    ])

BLOCKS = {"structured only": struct_block, "text only": text_block, "combined": combined_block}'''
    ]))

    S.append(("5.3 Models, class weighting and tuning on the validation split", [
        '''def model_zoo():
    return {
        "Logistic Regression": (LogisticRegression(max_iter=3000, random_state=SEED),
                                {"C": [0.5, 1, 5], "class_weight": [None, "balanced"]}),
        "Linear SVM": (LinearSVC(random_state=SEED, max_iter=5000),
                       {"C": [0.05, 0.2, 1], "class_weight": [None, "balanced"]}),
        "Random Forest": (RandomForestClassifier(n_estimators=400, n_jobs=-1, random_state=SEED),
                          {"max_depth": [None, 40], "class_weight": [None, "balanced_subsample"]}),
    }

chosen, params_rows, cw_rows = {}, [], []
for mname, (est, grid) in model_zoo().items():
    best_f1, best_cfg, per_cw = -1, None, {}
    for p in ParameterGrid(grid):
        pipe = Pipeline([("feat", combined_block()), ("clf", clone(est).set_params(**p))]).fit(tr, ytr)
        pv = pipe.predict(va)
        f1v, accv = f1_score(yva, pv, average="macro"), accuracy_score(yva, pv)
        cw = str(p.get("class_weight"))
        if cw not in per_cw or f1v > per_cw[cw][0]:
            per_cw[cw] = (f1v, accv)
        if f1v > best_f1:
            best_f1, best_cfg = f1v, p
    chosen[mname] = best_cfg
    params_rows.append([mname, "; ".join(f"{k} in {v}" for k, v in grid.items()),
                        "; ".join(f"{k}={v}" for k, v in best_cfg.items())])
    keys = [k for k in per_cw if k != "None"]
    cw_rows.append([mname, per_cw["None"][0], per_cw[keys[0]][0], per_cw["None"][1], per_cw[keys[0]][1]])
    print(f"{mname:22s} {best_cfg}  validation macro-F1 {best_f1:.4f}")

R.set("params", params_rows)
R.set("params_note", "Chosen on the validation split by macro-F1. Recommended IND is excluded as an input (leakage rule). TF-IDF: uni- and bi-grams, 30k features. random_state=42.")
R.set("extra_tables", [{"caption": "Class weighting on the validation split (best configuration for each setting).",
                        "cols": ["Model", "Macro-F1 none", "Macro-F1 balanced", "Acc. none", "Acc. balanced"],
                        "rows": cw_rows, "better": []}])'''
    ]))

    S.append(("6.1 Results, ordinal MAE and the ablation", [
        '''def ord_mae(yt, yp):
    return float(np.mean(np.abs(np.asarray(yp, float) - np.asarray(yt, float))))

rows, preds = [], {}
for mname, cfg in chosen.items():
    pipe = Pipeline([("feat", combined_block()),
                     ("clf", clone(model_zoo()[mname][0]).set_params(**cfg))]).fit(tr, ytr)
    p = pipe.predict(te); preds[mname] = p
    rows.append([mname, accuracy_score(yte, p), f1_score(yte, p, average="macro"),
                 f1_score(yte, p, average="weighted"), ord_mae(yte, p)])
    print(f"{mname:22s} acc {rows[-1][1]:.4f}  macro-F1 {rows[-1][2]:.4f}  ordinal MAE {rows[-1][4]:.4f}")

R.set("results", table(["Model", "Accuracy", "Macro-F1", "Weighted-F1", "Ordinal MAE"],
                       rows, [None, "max", "max", "max", "min"]))
R.set("results_caption", "Test-set results over the five star ratings. Best value in bold.")
best_name = max(rows, key=lambda r: r[2])[0]
bp = preds[best_name]
print("best model:", best_name)''',
        '''ab_rows = []
for bname, block in BLOCKS.items():
    pipe = Pipeline([("feat", block()),
                     ("clf", clone(model_zoo()[best_name][0]).set_params(**chosen[best_name]))]).fit(tr, ytr)
    p = pipe.predict(te)
    ab_rows.append([bname, accuracy_score(yte, p), f1_score(yte, p, average="macro"), ord_mae(yte, p)])
    print(f"{bname:18s} macro-F1 {ab_rows[-1][2]:.4f}")
R.set("ablation", table(["Feature set", "Accuracy", "Macro-F1", "Ordinal MAE"],
                        ab_rows, [None, "max", "max", "min"]))
R.set("ablation_caption", f"Mandatory ablation: {best_name} on structured features only, text only and both.")''',
        '''def to3(v):
    return np.where(np.asarray(v) <= 2, 0, np.where(np.asarray(v) == 3, 1, 2))

pipe3 = Pipeline([("feat", combined_block()),
                  ("clf", clone(model_zoo()[best_name][0]).set_params(**chosen[best_name]))]).fit(tr, to3(ytr))
p3 = pipe3.predict(te)
f1_3 = f1_score(to3(yte), p3, average="macro")
acc_3 = accuracy_score(to3(yte), p3)
f1_5to3 = f1_score(to3(yte), to3(bp), average="macro")
print(f"3-class retrained: macro-F1 {f1_3:.4f}  acc {acc_3:.4f}")
print(f"5-class predictions collapsed to 3 classes: macro-F1 {f1_5to3:.4f}")
R.set("extra_tables", R.d["extra_tables"] + [{
    "caption": "Re-framing the task as negative (1-2) / neutral (3) / positive (4-5).",
    "cols": ["Framing", "Accuracy", "Macro-F1"],
    "rows": [["5-class predictions collapsed to 3", accuracy_score(to3(yte), to3(bp)), f1_5to3],
             ["Retrained directly on 3 classes", acc_3, f1_3]], "better": []}])''',
        '''cm = confusion_matrix(yte, bp, labels=[1, 2, 3, 4, 5])
pr, rc, f1c, sup = precision_recall_fscore_support(yte, bp, labels=[1, 2, 3, 4, 5])
R.set("per_class", {"caption": f"Per-class test results for {best_name}.",
                    "cols": ["Rating", "Precision", "Recall", "F1", "Support"],
                    "rows": [[str(k), float(a), float(b), float(c), int(s)]
                             for k, a, b, c, s in zip([1, 2, 3, 4, 5], pr, rc, f1c, sup)], "better": []})
adj = sorted([(int(cm[i, i + 1] + cm[i + 1, i]), f"{i + 1} vs {i + 2}") for i in range(4)], reverse=True)
print("most confused adjacent pairs:", adj[:2])

fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.9))
sns.heatmap(cm, annot=True, fmt="d", cmap="gray_r", cbar=False, ax=ax[0],
            xticklabels=[1, 2, 3, 4, 5], yticklabels=[1, 2, 3, 4, 5], annot_kws={"size": 7})
ax[0].set_xlabel("predicted stars"); ax[0].set_ylabel("actual stars")
ax[0].set_title(f"Confusion matrix: {best_name}")
ax[1].bar([str(i) for i in [1, 2, 3, 4, 5]], rc, color="0.45")
ax[1].set_xlabel("star rating"); ax[1].set_ylabel("recall"); ax[1].set_title("Recall per class")
plt.tight_layout(); savefig(fig, "key"); plt.show()
R.update("figs", {"key": "figures/key.png"})
R.set("fig_captions", {"eda": "Rating distribution, review length per rating and reviewer age distribution.",
                       "key": "5x5 confusion matrix and per-class recall for the best model."})'''
    ]))

    S.append(("6.2 Analysis: three misclassified reviews", [
        '''wrong = np.where(bp != yte)[0]
sev = sorted(wrong, key=lambda i: -abs(int(bp[i]) - int(yte[i])))[:3]
examples = [{"true": int(yte[i]), "pred": int(bp[i]),
             "text": " ".join(str(te.iloc[i]["text"]).split())[:180]} for i in sev]
for e in examples:
    print(e["true"], "->", e["pred"], "|", e["text"][:120])

ab = {r[0]: r for r in ab_rows}
best_row = [r for r in rows if r[0] == best_name][0]
R.set("facts", dict(
    best=best_name, acc=best_row[1], macro_f1=best_row[2], weighted_f1=best_row[3], ord_mae=best_row[4],
    f1_struct=ab["structured only"][2], f1_text=ab["text only"][2], f1_combined=ab["combined"][2],
    acc_struct=ab["structured only"][1], acc_text=ab["text only"][1],
    struct_gain=ab["combined"][2] - ab["text only"][2],
    f1_3class=float(f1_3), acc_3class=float(acc_3), f1_5to3=float(f1_5to3),
    adj_pairs=[[a, b] for a, b in adj[:2]], examples=examples,
    majority_share=float(pd.Series(yte).value_counts(normalize=True).max()),
    n_empty=int(n_empty), n_test=int(len(te)), n_train=int(len(tr)),
    cw=[[r[0], float(r[1]), float(r[2])] for r in cw_rows],
))
print("results.json written")'''
    ]))
    build("B3_Clothing_Reviews", "B3_notebook.ipynb", "B3 - Predicting Star Ratings of E-Commerce Clothing Reviews", S, citations=[
        'N. Brooks, "Women\'s E-Commerce Clothing Reviews", Kaggle, 2018. https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews (CC0).',
        'F. Pedregosa et al., "Scikit-learn: Machine learning in Python", JMLR 12, pp. 2825-2830, 2011.',
    ])


if __name__ == "__main__":
    b1()
    b2()
    b3()
