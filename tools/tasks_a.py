from nbgen import build

IMPORTS = '''import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold, KFold, GridSearchCV, cross_val_predict, cross_val_score, ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.base import clone
from sklearn.inspection import permutation_importance
plt.rcParams.update({"figure.dpi": 110, "font.size": 8})'''


def a1():
    S = []
    S.append(("1-3. Introduction, problem statement and dataset", [
        IMPORTS + '''
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, roc_curve)''',
        '''raw = load_breast_cancer(as_frame=True)
X = raw.data
y = (raw.target == 0).astype(int)   # 1 = malignant (the costly class), 0 = benign
print("shape:", X.shape)
print("malignant:", int(y.sum()), " benign:", int((1 - y).sum()))
print("missing values:", int(X.isna().sum().sum()), " duplicate rows:", int(X.duplicated().sum()))'''
    ]))

    S.append(("4. Dataset statistics and EDA", [
        '''X.describe().T[["mean", "std", "min", "max"]].round(3).head(10)''',
        '''corr = X.corr()
upper = corr.where(np.triu(np.ones(corr.shape), 1).astype(bool))
pairs = upper.stack()
strong = pairs[pairs.abs() > 0.9].sort_values(ascending=False)
print("feature pairs with |r| > 0.9:", len(strong))
print(strong.head(6).round(3))
print("radius-perimeter r =", round(corr.loc["mean radius", "mean perimeter"], 4),
      "| radius-area r =", round(corr.loc["mean radius", "mean area"], 4))''',
        '''fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8), gridspec_kw={"width_ratios": [1, 2.1]})
ax[0].bar(["benign", "malignant"], [int((1 - y).sum()), int(y.sum())], color=["0.7", "0.3"])
for i, v in enumerate([int((1 - y).sum()), int(y.sum())]):
    ax[0].text(i, v + 5, str(v), ha="center", fontsize=7)
ax[0].set_ylabel("samples"); ax[0].set_title("Class distribution")
sns.heatmap(corr, cmap="gray_r", ax=ax[1], cbar_kws={"shrink": 0.75}, xticklabels=False, yticklabels=False)
ax[1].set_title("Feature correlation (30 x 30)")
plt.tight_layout(); savefig(fig, "eda"); plt.show()'''
    ]))

    S.append(("5.2 Data split approach (stratified 80/20, scaling inside the pipeline)", [
        '''Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
print("train:", len(Xtr), " test:", len(Xte))
print("malignant share  train:", round(ytr.mean(), 3), " test:", round(yte.mean(), 3))

R.set("stats", [
    ["Samples (after cleaning)", len(X)],
    ["Features (numeric / categorical / text)", "30 / 0 / 0"],
    ["Target: classes", "malignant (1) vs benign (0)"],
    ["Class distribution", f"{int(y.sum())} malignant / {int((1 - y).sum())} benign ({y.mean() * 100:.1f}% positive)"],
    ["Missing values (%)", f"{X.isna().mean().mean() * 100:.1f}"],
    ["Feature pairs with |r| > 0.9", len(strong)],
    ["Train / validation / test", f"{len(Xtr)} / 5-fold CV on train / {len(Xte)}"],
])
R.set("figs", {"eda": "figures/eda.png"})'''
    ]))

    S.append(("5.1 and 5.3 Models and hyperparameter tuning (5-fold stratified CV, training set only)", [
        '''def pipe(m):
    return Pipeline([("scaler", StandardScaler()), ("clf", m)])

grids = {
    "Logistic Regression": (pipe(LogisticRegression(max_iter=5000, random_state=SEED)),
                            {"clf__C": [0.01, 0.1, 1, 10, 100]}),
    "SVM (RBF)": (pipe(SVC(probability=True, random_state=SEED)),
                  {"clf__C": [0.1, 1, 10, 100], "clf__gamma": ["scale", 0.01, 0.001]}),
    "Random Forest": (pipe(RandomForestClassifier(random_state=SEED, n_jobs=-1)),
                      {"clf__n_estimators": [200, 500], "clf__max_depth": [None, 5, 10]}),
    "MLP": (pipe(MLPClassifier(max_iter=2000, random_state=SEED)),
            {"clf__hidden_layer_sizes": [(32,), (64, 32)], "clf__alpha": [1e-4, 1e-2]}),
}

fitted, cvres, params_rows = {}, {}, []
for name, (p, g) in grids.items():
    gs = GridSearchCV(p, g, cv=cv, scoring="roc_auc", n_jobs=-1).fit(Xtr, ytr)
    fitted[name] = gs.best_estimator_
    i = gs.best_index_
    cvres[name] = (gs.cv_results_["mean_test_score"][i], gs.cv_results_["std_test_score"][i])
    params_rows.append([name,
                        "; ".join(f"{k.split('__')[1]} in {v}" for k, v in g.items()),
                        "; ".join(f"{k.split('__')[1]}={v}" for k, v in gs.best_params_.items())])
    print(f"{name:22s} {gs.best_params_}  CV AUC {cvres[name][0]:.4f} +- {cvres[name][1]:.4f}")

R.set("params", params_rows)
R.set("params_note", "StandardScaler sits inside every Pipeline, so it is fitted on the training folds only. Selection metric: 5-fold stratified CV ROC-AUC. random_state=42 everywhere.")'''
    ]))

    S.append(("6.1 Results on the held-out test set (used once)", [
        '''def probs(est, Xd):
    return est.predict_proba(Xd)[:, 1]

def scores(yt, p, thr=0.5):
    pred = (p >= thr).astype(int)
    return dict(acc=accuracy_score(yt, pred), prec=precision_score(yt, pred, zero_division=0),
                rec=recall_score(yt, pred), f1=f1_score(yt, pred), auc=roc_auc_score(yt, p))

rows, test_scores = [], {}
for name, est in fitted.items():
    s = scores(yte, probs(est, Xte))
    test_scores[name] = s
    rows.append([name, s["acc"], s["prec"], s["rec"], s["f1"], s["auc"],
                 f"{cvres[name][0]:.3f} +- {cvres[name][1]:.3f}"])

R.set("results", table(["Model", "Acc.", "Prec.", "Recall", "F1", "ROC-AUC", "CV ROC-AUC"],
                       rows, [None, "max", "max", "max", "max", "max", None]))
R.set("results_caption", "Test-set results (malignant = positive class). Best value in bold.")
pd.DataFrame(rows, columns=["model", "acc", "prec", "recall", "f1", "auc", "cv"]).round(4)''',
        '''best_name = max(cvres, key=lambda k: cvres[k][0])
best = fitted[best_name]
print("best model by CV ROC-AUC:", best_name)

fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.9))
for name, est in fitted.items():
    fpr, tpr, _ = roc_curve(yte, probs(est, Xte))
    ax[0].plot(fpr, tpr, lw=1.2, label=f"{name} ({test_scores[name]['auc']:.3f})")
ax[0].plot([0, 1], [0, 1], "k:", lw=0.8)
ax[0].set_xlabel("false positive rate"); ax[0].set_ylabel("recall")
ax[0].set_title("ROC curves (test set)"); ax[0].legend(fontsize=6, loc="lower right")
cm = confusion_matrix(yte, (probs(best, Xte) >= 0.5).astype(int))
sns.heatmap(cm, annot=True, fmt="d", cmap="gray_r", cbar=False, ax=ax[1],
            xticklabels=["benign", "malignant"], yticklabels=["benign", "malignant"])
ax[1].set_xlabel("predicted"); ax[1].set_ylabel("actual")
ax[1].set_title(f"Confusion matrix: {best_name} (threshold 0.50)")
plt.tight_layout(); savefig(fig, "key"); plt.show()
R.update("figs", {"key": "figures/key.png"})
R.set("fig_captions", {"eda": "Class distribution and the 30x30 feature correlation matrix; the dark blocks are the radius/perimeter/area families.",
                       "key": "ROC curves for all four models and the confusion matrix of the best model on the test set."})'''
    ]))

    S.append(("6.2 Threshold study: recall on the malignant class >= 0.95", [
        '''oof = cross_val_predict(clone(best), Xtr, ytr, cv=cv, method="predict_proba")[:, 1]
grid_t = np.linspace(0.005, 0.995, 199)

def pick(target):
    ok = [t for t in grid_t if recall_score(ytr, (oof >= t).astype(int)) >= target]
    return float(max(ok)) if ok else float(grid_t[0])

thr95, thr99 = pick(0.95), pick(0.99)
print(f"out-of-fold thresholds: recall>=0.95 -> {thr95:.3f}   recall>=0.99 -> {thr99:.3f}")
print("out-of-fold recall at 0.50 :", round(recall_score(ytr, (oof >= 0.5).astype(int)), 4))

pte = probs(best, Xte)
rows_t = []
for label, t in [("0.50 (default)", 0.5), (f"{thr95:.3f} (OOF recall >= 0.95)", thr95),
                 (f"{thr99:.3f} (OOF recall >= 0.99)", thr99)]:
    pred = (pte >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(yte, pred).ravel()
    rows_t.append([label, recall_score(yte, pred), precision_score(yte, pred, zero_division=0),
                   f1_score(yte, pred), int(fn), int(fp)])
thr = thr99
R.set("extra_tables", [{"caption": f"Threshold study for {best_name} on the test set. Every threshold is chosen from out-of-fold training predictions, never from the test set.",
                        "cols": ["Threshold", "Recall", "Precision", "F1", "FN", "FP"], "rows": rows_t, "better": []}])
pd.DataFrame(rows_t, columns=["threshold", "recall", "precision", "f1", "FN", "FP"]).round(4)'''
    ]))

    S.append(("6.2 Feature importance and the correlated-feature ablation", [
        '''imp = permutation_importance(best, Xte, yte, scoring="roc_auc", n_repeats=20, random_state=SEED)
top = pd.Series(imp.importances_mean, index=X.columns).sort_values(ascending=False).head(5)
print(top.round(4))''',
        '''keep, ctr = [], Xtr.corr().abs()
for c in Xtr.columns:
    if all(ctr.loc[c, k] <= 0.9 for k in keep):
        keep.append(c)
red = clone(best).fit(Xtr[keep], ytr)
s_red = scores(yte, probs(red, Xte[keep]))
s_full = test_scores[best_name]
print(f"kept {len(keep)}/{X.shape[1]} features after dropping |r|>0.9 duplicates")
print("full :", {k: round(v, 4) for k, v in s_full.items()})
print("pruned:", {k: round(v, 4) for k, v in s_red.items()})

R.set("ablation", table(["Feature set", "Features", "Recall", "F1", "ROC-AUC"],
                        [["All features", X.shape[1], s_full["rec"], s_full["f1"], s_full["auc"]],
                         ["Pruned (|r| <= 0.9)", len(keep), s_red["rec"], s_red["f1"], s_red["auc"]]]))
R.set("ablation_caption", f"Dropping strongly correlated features, {best_name} on the same test set.")

R.set("facts", dict(
    best=best_name, cv_auc=cvres[best_name][0], cv_sd=cvres[best_name][1],
    thr95=thr95, thr99=thr99,
    rec_05=rows_t[0][1], prec_05=rows_t[0][2], fn_05=rows_t[0][4], fp_05=rows_t[0][5],
    rec_95=rows_t[1][1], prec_95=rows_t[1][2], fn_95=rows_t[1][4], fp_95=rows_t[1][5],
    rec_99=rows_t[2][1], prec_99=rows_t[2][2], fn_99=rows_t[2][4], fp_99=rows_t[2][5],
    top_features=list(top.index), top_values=[float(v) for v in top.values],
    n_keep=len(keep), n_all=int(X.shape[1]),
    f1_full=s_full["f1"], f1_red=s_red["f1"], auc_full=s_full["auc"], auc_red=s_red["auc"],
    acc_best=s_full["acc"], rec_best=s_full["rec"], auc_best=s_full["auc"], f1_best=s_full["f1"],
    always_benign_acc=float(1 - yte.mean()), n_test=int(len(yte)), n_train=int(len(Xtr)),
    n_strong_pairs=int(len(strong)),
    baseline_f1=test_scores["Logistic Regression"]["f1"], baseline_auc=test_scores["Logistic Regression"]["auc"],
))
print("results.json written")'''
    ]))
    build("A1_Breast_Cancer", "A1_notebook.ipynb", "A1 - Breast Cancer Diagnosis from Cell-Nucleus Measurements", S, citations=[
        'W. Wolberg, O. Mangasarian, N. Street and W. Street, "Breast Cancer Wisconsin (Diagnostic)", UCI Machine Learning Repository, 1993, id 17. https://doi.org/10.24432/C5DW2B (CC BY 4.0). Loaded via `sklearn.datasets.load_breast_cancer`.',
        'F. Pedregosa et al., "Scikit-learn: Machine learning in Python", JMLR 12, pp. 2825-2830, 2011.',
    ])


def a2():
    S = []
    S.append(("1-3. Introduction, problem statement and dataset", [
        IMPORTS + '''
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score''',
        '''DATA = Path("data"); DATA.mkdir(exist_ok=True)
f = DATA / "concrete.csv"
if f.exists():
    df = pd.read_csv(f)
else:
    from ucimlrepo import fetch_ucirepo          # pip install ucimlrepo
    ds = fetch_ucirepo(id=165)
    df = pd.concat([ds.data.features, ds.data.targets], axis=1)
    df.to_csv(f, index=False)
df.columns = ["cement", "slag", "fly_ash", "water", "superplasticizer",
              "coarse_agg", "fine_agg", "age", "strength"]
n_raw = len(df)
df = df.drop_duplicates().reset_index(drop=True)
n_dup = n_raw - len(df)
print(f"rows: {n_raw} -> {len(df)} after removing {n_dup} exact duplicate mixes")
print("missing values:", int(df.isna().sum().sum()))
df.describe().T.round(2)'''
    ]))

    S.append(("4. Dataset statistics and EDA", [
        '''corr_t = df.corr()["strength"].drop("strength").sort_values()
wc = df["water"] / df["cement"]
print(corr_t.round(3))
print("corr(strength, water/cement) =", round(np.corrcoef(wc, df["strength"])[0, 1], 3))
print("age skew =", round(df["age"].skew(), 2))''',
        '''fig, ax = plt.subplots(2, 2, figsize=(7.0, 4.4))
ax[0, 0].hist(df["age"], bins=30, color="0.45")
ax[0, 0].set_xlabel("age (days)"); ax[0, 0].set_ylabel("count")
ax[0, 0].set_title(f"Age is strongly skewed (skew = {df['age'].skew():.2f})")
ax[0, 1].barh(corr_t.index, corr_t.values, color="0.45")
ax[0, 1].axvline(0, color="k", lw=0.8); ax[0, 1].set_xlabel("Pearson r with strength")
ax[0, 1].set_title("Correlation of each input with the target")
ax[1, 0].scatter(df["age"], df["strength"], s=5, color="0.3")
ax[1, 0].set_xscale("log"); ax[1, 0].set_xlabel("age (days, log scale)")
ax[1, 0].set_ylabel("strength (MPa)"); ax[1, 0].set_title("Strength rises with age, then levels off")
ax[1, 1].scatter(wc, df["strength"], s=5, color="0.3")
ax[1, 1].set_xlabel("water / cement ratio"); ax[1, 1].set_ylabel("strength (MPa)")
ax[1, 1].set_title("Strength falls as the mix gets wetter")
plt.tight_layout(); savefig(fig, "eda"); plt.show()'''
    ]))

    S.append(("5.2 Data split and feature engineering", [
        '''def add_fe(d):
    d = d.copy()
    d["wc_ratio"] = d["water"] / d["cement"]
    d["log_age"] = np.log(d["age"])
    return d

train, test = train_test_split(df, test_size=0.2, random_state=SEED)
cv = KFold(5, shuffle=True, random_state=SEED)
ytr, yte = train["strength"].values, test["strength"].values
RAW = [c for c in df.columns if c != "strength"]
FE = RAW + ["wc_ratio", "log_age"]
train_fe, test_fe = add_fe(train), add_fe(test)
print("train:", len(train), " test:", len(test))

R.set("stats", [
    ["Samples (after cleaning)", f"{len(df)} ({n_dup} duplicate mixes removed)"],
    ["Features (numeric / categorical / text)", "8 / 0 / 0, plus 2 engineered"],
    ["Target range (MPa)", f"{df.strength.min():.1f} - {df.strength.max():.1f}"],
    ["Target mean +- sd (MPa)", f"{df.strength.mean():.1f} +- {df.strength.std():.1f}"],
    ["Missing values (%)", f"{df.isna().mean().mean() * 100:.1f}"],
    ["Age: median / max (days)", f"{df.age.median():.0f} / {df.age.max():.0f}"],
    ["Train / validation / test", f"{len(train)} / 5-fold CV on train / {len(test)}"],
])
R.set("figs", {"eda": "figures/eda.png"})'''
    ]))

    S.append(("5.1 and 5.3 Models and tuning (5-fold CV on the training set only)", [
        '''def model_zoo():
    mlp = Pipeline([("sc", StandardScaler()), ("mlp", MLPRegressor(max_iter=3000, random_state=SEED))])
    return {
        "Linear Regression": (Pipeline([("sc", StandardScaler()), ("lr", LinearRegression())]), {}),
        "Polynomial + Ridge": (Pipeline([("poly", PolynomialFeatures(include_bias=False)),
                                         ("sc", StandardScaler()), ("ridge", Ridge(random_state=SEED))]),
                               {"poly__degree": [1, 2, 3], "ridge__alpha": [0.01, 0.1, 1, 10, 100]}),
        "Random Forest": (RandomForestRegressor(random_state=SEED, n_jobs=-1),
                          {"n_estimators": [200, 500], "max_depth": [None, 10, 20], "min_samples_leaf": [1, 2]}),
        "Gradient Boosting": (GradientBoostingRegressor(random_state=SEED),
                              {"n_estimators": [300, 600], "learning_rate": [0.05, 0.1], "max_depth": [3, 5]}),
        "MLP Regressor": (TransformedTargetRegressor(regressor=mlp, transformer=StandardScaler()),
                          {"regressor__mlp__hidden_layer_sizes": [(64, 64), (128, 64)],
                           "regressor__mlp__alpha": [1e-4, 1e-2]}),
    }

def rmse(a, b):
    return float(np.sqrt(mean_squared_error(a, b)))

def run(cols, tag):
    out = {}
    for name, (est, grid) in model_zoo().items():
        if grid:
            gs = GridSearchCV(est, grid, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1)
            gs.fit(train_fe[cols], ytr)
            best, i = gs.best_estimator_, gs.best_index_
            m, s = -gs.cv_results_["mean_test_score"][i], gs.cv_results_["std_test_score"][i]
            space = "; ".join(f"{k.split('__')[-1]} in {v}" for k, v in grid.items())
            chosen = "; ".join(f"{k.split('__')[-1]}={v}" for k, v in gs.best_params_.items())
        else:
            sc = -cross_val_score(est, train_fe[cols], ytr, cv=cv, scoring="neg_root_mean_squared_error")
            best, m, s = est.fit(train_fe[cols], ytr), sc.mean(), sc.std()
            space, chosen = "no hyperparameters", "-"
        pred = best.predict(test_fe[cols])
        out[name] = dict(est=best, cv=(m, s), mae=mean_absolute_error(yte, pred),
                         rmse=rmse(yte, pred), r2=r2_score(yte, pred), pred=pred,
                         space=space, chosen=chosen)
        print(f"{tag:12s} {name:20s} CV RMSE {m:6.3f}  test RMSE {out[name]['rmse']:6.3f}")
    return out

res_raw = run(RAW, "raw 8")
res_fe = run(FE, "with FE")
R.set("params", [[n, r["space"], r["chosen"]] for n, r in res_fe.items()])
R.set("params_note", "Values shown for the engineered-feature runs. Selection metric: 5-fold CV RMSE on the training split; random_state=42.")'''
    ]))

    S.append(("6.1 Results on the test set", [
        '''rows = [[n, f"{r['cv'][0]:.2f} +- {r['cv'][1]:.2f}", r["mae"], r["rmse"], r["r2"]] for n, r in res_fe.items()]
R.set("results", table(["Model", "CV RMSE", "MAE", "RMSE", "R2"], rows,
                       [None, None, "min", "min", "max"]))
R.set("results_caption", "Test-set results in MPa with the engineered features. Best value in bold.")

R.set("ablation", table(["Model", "RMSE raw", "RMSE + FE", "Change"],
                        [[n, res_raw[n]["rmse"], res_fe[n]["rmse"], res_fe[n]["rmse"] - res_raw[n]["rmse"]]
                         for n in res_fe]))
R.set("ablation_caption", "Effect of the two engineered features (water/cement ratio, log age) on test RMSE (MPa); negative change means the features helped.")
pd.DataFrame(rows, columns=["model", "CV RMSE", "MAE", "RMSE", "R2"]).round(3)''',
        '''best_name = min(res_fe, key=lambda n: res_fe[n]["cv"][0])
bp = res_fe[best_name]["pred"]
print("best model by CV RMSE:", best_name)

fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.9))
ax[0].scatter(yte, bp, s=9, color="0.3")
lim = [0, max(yte.max(), bp.max()) + 3]
ax[0].plot(lim, lim, "k--", lw=0.9)
ax[0].set_xlabel("actual strength (MPa)"); ax[0].set_ylabel("predicted (MPa)")
ax[0].set_title(f"Predicted vs actual: {best_name}")
ax[1].scatter(bp, yte - bp, s=9, color="0.3"); ax[1].axhline(0, color="k", lw=0.9)
ax[1].set_xlabel("predicted (MPa)"); ax[1].set_ylabel("residual (MPa)")
ax[1].set_title("Residuals show no remaining trend")
plt.tight_layout(); savefig(fig, "key"); plt.show()
R.update("figs", {"key": "figures/key.png"})
R.set("fig_captions", {"eda": "Age distribution, correlation of each input with strength, and strength against age and water/cement ratio.",
                       "key": "Predicted versus actual strength and the residual plot for the best model."})'''
    ]))

    S.append(("6.2 Analysis: linear baseline, error by age, feature importance", [
        '''lin = res_fe["Linear Regression"]
lin_resid = yte - lin["pred"]
curv = float(np.corrcoef(np.abs(lin_resid), lin["pred"])[0, 1])
print("linear model: RMSE", round(lin["rmse"], 2), " R2", round(lin["r2"], 3))
print("corr(|residual|, prediction) for the linear model =", round(curv, 3))''',
        '''bins = pd.cut(test["age"].values, [0, 7, 28, 90, 400], labels=["1-7 d", "8-28 d", "29-90 d", "> 90 d"])
band_rows, band = [], {}
for b in bins.categories:
    m = np.asarray(bins == b)
    mae_b = float(np.mean(np.abs(yte[m] - bp[m])))
    mae_lin = float(np.mean(np.abs(yte[m] - lin["pred"][m])))
    band[str(b)] = [mae_b, int(m.sum())]
    band_rows.append([str(b), int(m.sum()), mae_lin, mae_b])
R.set("extra_tables", [{"caption": f"Test MAE (MPa) by curing-age band: linear baseline against {best_name}.",
                        "cols": ["Age band", "n", "MAE linear", f"MAE {best_name}"], "rows": band_rows, "better": []}])
print(band_rows)''',
        '''rf = res_fe["Random Forest"]["est"]
imp = pd.Series(rf.feature_importances_, index=FE).sort_values(ascending=False)
print(imp.round(3))
helped = [n for n in res_fe if res_fe[n]["rmse"] < res_raw[n]["rmse"] - 0.05]
hurt = [n for n in res_fe if res_fe[n]["rmse"] > res_raw[n]["rmse"] + 0.05]

R.set("facts", dict(
    best=best_name, best_rmse=res_fe[best_name]["rmse"], best_mae=res_fe[best_name]["mae"],
    best_r2=res_fe[best_name]["r2"], best_cv=res_fe[best_name]["cv"][0],
    lin_rmse=lin["rmse"], lin_mae=lin["mae"], lin_r2=lin["r2"],
    lin_rmse_raw=res_raw["Linear Regression"]["rmse"], curvature_corr=curv,
    improvement_pct=100 * (lin["rmse"] - res_fe[best_name]["rmse"]) / lin["rmse"],
    band=band, top_features=list(imp.index[:3]), top_importance=[float(v) for v in imp.values[:3]],
    helped=helped, hurt=hurt, n_dup=n_dup, n_test=int(len(test)), n_train=int(len(train)),
    fe_gain_lin=res_raw["Linear Regression"]["rmse"] - res_fe["Linear Regression"]["rmse"],
    fe_gain_best=res_raw[best_name]["rmse"] - res_fe[best_name]["rmse"],
))
print("results.json written")'''
    ]))
    build("A2_Concrete_Strength", "A2_notebook.ipynb", "A2 - Predicting Concrete Compressive Strength", S, citations=[
        'I.-C. Yeh, "Concrete Compressive Strength", UCI Machine Learning Repository, 1998, id 165. https://doi.org/10.24432/C5PK67 (CC BY 4.0).',
        'I.-C. Yeh, "Modeling of strength of high-performance concrete using artificial neural networks", Cement and Concrete Research 28(12), pp. 1797-1808, 1998.',
        'F. Pedregosa et al., "Scikit-learn: Machine learning in Python", JMLR 12, pp. 2825-2830, 2011.',
    ])


def a3():
    S = []
    S.append(("1-3. Introduction, problem statement and dataset", [
        IMPORTS + '''
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.decomposition import PCA
from sklearn.feature_selection import f_classif
from sklearn.metrics import (accuracy_score, f1_score, precision_recall_fscore_support,
                             confusion_matrix)''',
        '''DATA = Path("data"); DATA.mkdir(exist_ok=True)
f = DATA / "dry_bean.csv"
if f.exists():
    df = pd.read_csv(f)
else:
    from ucimlrepo import fetch_ucirepo          # pip install ucimlrepo
    ds = fetch_ucirepo(id=602)
    df = pd.concat([ds.data.features, ds.data.targets], axis=1)
    df.to_csv(f, index=False)
n_raw = len(df)
df = df.drop_duplicates().reset_index(drop=True)
n_dup = n_raw - len(df)
target = "Class"
feats = [c for c in df.columns if c != target]
classes = sorted(df[target].unique())
print(f"rows: {n_raw} -> {len(df)} ({n_dup} exact duplicates removed), {len(feats)} features")
print("missing values:", int(df.isna().sum().sum()))
print(df[target].value_counts())'''
    ]))

    S.append(("5.2 Stratified 70/15/15 split, standardisation fitted on the training split only", [
        '''X, y = df[feats].values, df[target].values
Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEED)
Xva, Xte, yva, yte = train_test_split(Xtmp, ytmp, test_size=0.50, stratify=ytmp, random_state=SEED)
scaler = StandardScaler().fit(Xtr)
Ztr, Zva, Zte = scaler.transform(Xtr), scaler.transform(Xva), scaler.transform(Xte)
print("train / validation / test:", len(Xtr), len(Xva), len(Xte))'''
    ]))

    S.append(("4. Dataset statistics and EDA", [
        '''Fv, _ = f_classif(df[feats], df[target])
top5 = pd.Series(Fv, index=feats).sort_values(ascending=False).head(5).index.tolist()
print("five most discriminative features by ANOVA F:", top5)
fig, ax = plt.subplots(1, 5, figsize=(11, 2.6))
for a, c in zip(ax, top5):
    sns.boxplot(data=df, x=target, y=c, ax=a, color="0.8", fliersize=1)
    a.tick_params(axis="x", rotation=90, labelsize=6); a.set_title(c, fontsize=8); a.set_xlabel("")
plt.tight_layout(); savefig(fig, "boxplots"); plt.show()''',
        '''corr = df[feats].corr()
fig, axh = plt.subplots(figsize=(6, 5))
sns.heatmap(corr, cmap="gray_r", ax=axh, xticklabels=True, yticklabels=True)
axh.tick_params(labelsize=5); axh.set_title("Feature correlation (many shape features are redundant)")
plt.tight_layout(); savefig(fig, "correlation"); plt.show()
corr_abs = corr.abs().where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack()
print("feature pairs with |r| > 0.9:", int((corr_abs > 0.9).sum()))''',
        '''pca2 = PCA(2, random_state=SEED).fit(Ztr); P = pca2.transform(Ztr)
counts = df[target].value_counts()
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.9))
ax[0].bar(counts.index, counts.values, color="0.45")
ax[0].tick_params(axis="x", rotation=55, labelsize=6); ax[0].set_ylabel("samples")
ax[0].set_title("Class counts are imbalanced")
markers = ["o", "s", "^", "v", "D", "P", "X"]
for k, c in enumerate(classes):
    m = ytr == c
    ax[1].scatter(P[m, 0], P[m, 1], s=3, marker=markers[k % 7], alpha=0.55, label=c)
ax[1].legend(fontsize=5, markerscale=2.5); ax[1].set_xlabel("PC1"); ax[1].set_ylabel("PC2")
ax[1].set_title(f"PCA of the training set ({pca2.explained_variance_ratio_.sum() * 100:.0f}% variance)")
plt.tight_layout(); savefig(fig, "eda"); plt.show()

R.set("stats", [
    ["Samples (after cleaning)", f"{len(df)} ({n_dup} duplicates removed)"],
    ["Features (numeric / categorical / text)", f"{len(feats)} / 0 / 0"],
    ["Target: classes", "7 bean varieties"],
    ["Class distribution", f"largest {counts.index[0]} {counts.iloc[0]}, smallest {counts.index[-1]} {counts.iloc[-1]}"],
    ["Missing values (%)", f"{df.isna().mean().mean() * 100:.1f}"],
    ["Feature pairs with |r| > 0.9", int((corr_abs > 0.9).sum())],
    ["Train / validation / test", f"{len(Xtr)} / {len(Xva)} / {len(Xte)}"],
])
R.set("figs", {"eda": "figures/eda.png"})'''
    ]))

    S.append(("5.1 and 5.3 Models, class weighting and tuning on the validation set", [
        '''def mk(name, **p):
    return {"Logistic Regression": lambda: LogisticRegression(max_iter=3000, random_state=SEED, **p),
            "SVM (RBF)": lambda: SVC(random_state=SEED, **p),
            "Random Forest": lambda: RandomForestClassifier(random_state=SEED, n_jobs=-1, **p),
            "MLP": lambda: MLPClassifier(max_iter=500, random_state=SEED, **p)}[name]()

spaces = {
    "Logistic Regression": {"C": [0.1, 1, 10, 100], "class_weight": [None, "balanced"]},
    "SVM (RBF)": {"C": [1, 10, 100], "gamma": ["scale", 0.01], "class_weight": [None, "balanced"]},
    "Random Forest": {"n_estimators": [200, 400], "max_depth": [None, 15], "class_weight": [None, "balanced"]},
    "MLP": {"hidden_layer_sizes": [(64,), (128, 64)], "alpha": [1e-4, 1e-2]},
}

chosen, cw_rows = {}, []
for name, sp in spaces.items():
    best_val, best_p, per_cw = -1, None, {}
    for p in ParameterGrid(sp):
        m = mk(name, **p).fit(Ztr, ytr)
        pv = m.predict(Zva)
        f1v, accv = f1_score(yva, pv, average="macro"), accuracy_score(yva, pv)
        cw = p.get("class_weight", "n/a")
        if cw not in per_cw or f1v > per_cw[cw][0]:
            per_cw[cw] = (f1v, accv)
        if f1v > best_val:
            best_val, best_p = f1v, p
    chosen[name] = (best_p, best_val)
    if "class_weight" in sp:
        cw_rows.append([name, per_cw[None][0], per_cw["balanced"][0], per_cw[None][1], per_cw["balanced"][1]])
    print(f"{name:22s} {best_p}  validation macro-F1 {best_val:.4f}")

R.set("params", [[n, "; ".join(f"{k} in {v}" for k, v in spaces[n].items()),
                  "; ".join(f"{k}={v}" for k, v in chosen[n][0].items())] for n in spaces])
R.set("params_note", "Hyperparameters chosen on the validation split by macro-F1; features standardised with a scaler fitted on the training split; random_state=42.")
R.set("extra_tables", [{"caption": "Class weighting compared on the validation split (best configuration for each setting).",
                        "cols": ["Model", "Macro-F1 none", "Macro-F1 balanced", "Acc. none", "Acc. balanced"],
                        "rows": cw_rows, "better": []}])'''
    ]))

    S.append(("6.1 Results on the test set (used once)", [
        '''final, rows, preds = {}, [], {}
for name in spaces:
    m = mk(name, **chosen[name][0]).fit(Ztr, ytr)
    final[name] = m
    p = m.predict(Zte); preds[name] = p
    rows.append([name, accuracy_score(yte, p), f1_score(yte, p, average="macro"),
                 f1_score(yte, p, average="weighted"), chosen[name][1]])
R.set("results", table(["Model", "Accuracy", "Macro-F1", "Weighted-F1", "Val. macro-F1"],
                       rows, [None, "max", "max", "max", None]))
R.set("results_caption", "Test-set results over the seven varieties. Best value in bold.")

best_name = max(spaces, key=lambda n: chosen[n][1])
bp = preds[best_name]
print("best model by validation macro-F1:", best_name)
pr, rc, f1c, sup = precision_recall_fscore_support(yte, bp, labels=classes)
per_class = [[c, float(a), float(b), float(d), int(s)] for c, a, b, d, s in zip(classes, pr, rc, f1c, sup)]
R.set("per_class", {"caption": f"Per-class test results for {best_name}.",
                    "cols": ["Variety", "Precision", "Recall", "F1", "Support"], "rows": per_class, "better": []})
pd.DataFrame(rows, columns=["model", "accuracy", "macro-F1", "weighted-F1", "val macro-F1"]).round(4)''',
        '''cm = confusion_matrix(yte, bp, labels=classes)
off = sorted([(int(cm[i, j] + cm[j, i]), classes[i], classes[j])
              for i in range(len(classes)) for j in range(i + 1, len(classes))], reverse=True)
print("most confused pairs:", off[:3])

ks = [2, 4, 8, 16]
kf = []
for k in ks:
    pca = PCA(k, random_state=SEED).fit(Ztr)
    m = mk(best_name, **chosen[best_name][0]).fit(pca.transform(Ztr), ytr)
    kf.append(f1_score(yva, m.predict(pca.transform(Zva)), average="macro"))
k98 = next((k for k, v in zip(ks, kf) if v >= 0.98 * max(kf)), 16)
print("macro-F1 by k:", dict(zip(ks, np.round(kf, 4))), " -> k for 98% of best:", k98)''',
        '''fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
sns.heatmap(cm, annot=True, fmt="d", cmap="gray_r", cbar=False, ax=ax[0],
            xticklabels=classes, yticklabels=classes, annot_kws={"size": 6})
ax[0].tick_params(labelsize=6); ax[0].set_xlabel("predicted"); ax[0].set_ylabel("actual")
ax[0].set_title(f"Confusion matrix: {best_name}", fontsize=8)
ax[1].plot(ks, kf, "ko-"); ax[1].set_xlabel("number of PCA components k")
ax[1].set_ylabel("validation macro-F1"); ax[1].set_title("Macro-F1 against k")
plt.tight_layout(); savefig(fig, "key"); plt.show()
R.update("figs", {"key": "figures/key.png"})
R.set("fig_captions", {"eda": "Class counts and a 2-D PCA projection of the training set coloured by variety.",
                       "key": "7x7 confusion matrix for the best model and macro-F1 against the number of PCA components."})

R.set("ablation", table(["PCA components k", "Validation macro-F1"],
                        [[str(k), float(v)] for k, v in zip(ks, kf)]))
R.set("ablation_caption", f"{best_name} trained on the first k principal components.")

bal = {r[0]: [float(r[1]), float(r[2]), float(r[3]), float(r[4])] for r in cw_rows}
R.set("facts", dict(
    best=best_name, best_acc=float(accuracy_score(yte, bp)),
    best_f1=float(f1_score(yte, bp, average="macro")),
    best_wf1=float(f1_score(yte, bp, average="weighted")),
    pairs=[[a, b, c] for a, b, c in off[:2]], k98=int(k98),
    kf={str(k): float(v) for k, v in zip(ks, kf)}, bal=bal,
    n_dup=n_dup, n_test=int(len(yte)), n_train=int(len(Xtr)), n_classes=len(classes),
    worst_class=min(per_class, key=lambda r: r[3])[0], worst_f1=min(r[3] for r in per_class),
    best_class=max(per_class, key=lambda r: r[3])[0], best_class_f1=max(r[3] for r in per_class),
    corr_pairs=int((corr_abs > 0.9).sum()),
))
print("results.json written")'''
    ]))
    build("A3_Dry_Bean", "A3_notebook.ipynb", "A3 - Dry Bean Variety Recognition from Shape Features", S, citations=[
        'M. Koklu and I. A. Ozkan, "Dry Bean Dataset", UCI Machine Learning Repository, 2020, id 602. https://doi.org/10.24432/C50S4B (CC BY 4.0).',
        'M. Koklu and I. A. Ozkan, "Multiclass classification of dry beans using computer vision and machine learning techniques", Computers and Electronics in Agriculture 174, 2020.',
        'F. Pedregosa et al., "Scikit-learn: Machine learning in Python", JMLR 12, pp. 2825-2830, 2011.',
    ])


if __name__ == "__main__":
    a1()
    a2()
    a3()
