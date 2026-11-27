import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import (roc_curve, precision_recall_curve, roc_auc_score,
                             average_precision_score, confusion_matrix,
                             ConfusionMatrixDisplay)
from sklearn.model_selection import StratifiedGroupKFold, learning_curve
from lightgbm import LGBMClassifier
from common import load_data, pauc_above_tpr, CAT, SEED

plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

dev, test, features = load_data()
y = dev["target"].values
oof = np.load("results/oof_scores.npy")          # out-of-fold scores from explain_errors.py
assert len(oof) == len(dev), "oof_scores.npy does not match the dev set"


# ---------------- A. Box plots of fold scores ----------------
def load(path, name):
    d = pd.read_csv(path)
    d["model"] = name
    return d


def boxplot(df, order, title, path, metrics=("pAUC", "ROC_AUC", "PR_AUC")):
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.3 * len(metrics), 4.4))
    rng = np.random.RandomState(0)
    for ax, m in zip(axes, metrics):
        data = [df.loc[df.model == k, m].values for k in order]
        ax.boxplot(data, showmeans=True)
        for i, d in enumerate(data, start=1):          # the 5 individual folds as dots
            ax.scatter(i + rng.uniform(-0.08, 0.08, len(d)), d, s=14, alpha=0.7, zorder=3)
        ax.set_xticks(range(1, len(order) + 1))
        ax.set_xticklabels(order, rotation=25, ha="right")
        ax.set_ylabel(m.replace("_", "-") + " (one value per fold)")
        ax.set_title(m.replace("_", "-"))
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


rq1 = pd.concat([
    load("results/baseline_folds.csv", "Majority baseline"),
    load("results/tuned_Logistic_Regression_folds.csv", "Logistic regression"),
    load("results/tuned_Random_Forest_folds.csv", "Random forest"),
    load("results/tuned_LightGBM_folds.csv", "LightGBM")])
boxplot(rq1, ["Majority baseline", "Logistic regression", "Random forest", "LightGBM"],
        "RQ1: metadata models (tuned, nested 5-fold CV)", "results/fig_boxplot_rq1.png")

rq2 = pd.read_csv("results/rq2_folds.csv")
boxplot(rq2, ["Embeddings only", "Metadata only", "Metadata + embeddings"],
        "RQ2: effect of image embeddings (LightGBM, 5-fold CV)", "results/fig_boxplot_rq2.png")
print("Saved box plots")

# ---------------- B. ROC and PR curves (pooled out-of-fold scores) ----------------
fpr, tpr, _ = roc_curve(y, oof)
prec, rec, _ = precision_recall_curve(y, oof)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 4))
a1.plot(fpr, tpr, label=f"LightGBM (AUC = {roc_auc_score(y, oof):.3f})")
a1.plot([0, 1], [0, 1], "--", color="gray", label="Chance")
a1.axhline(0.8, color="red", ls=":", label="80% sensitivity")
a1.fill_between(fpr, 0.8, tpr, where=tpr >= 0.8, color="red", alpha=0.15)
a1.set_xlabel("False positive rate"); a1.set_ylabel("True positive rate (sensitivity)")
a1.set_title("ROC curve"); a1.legend(loc="lower right")

a2.plot(rec, prec, label=f"LightGBM (AP = {average_precision_score(y, oof):.3f})")
a2.axhline(y.mean(), ls="--", color="gray", label=f"No skill ({y.mean():.3f})")
a2.set_xlabel("Recall (sensitivity)"); a2.set_ylabel("Precision")
a2.set_title("Precision-recall curve"); a2.legend(loc="upper right")
fig.tight_layout(); fig.savefig("results/fig_roc_pr.png", dpi=300); plt.close(fig)

# ---------------- C. Confusion matrix at the 80%-sensitivity threshold ----------------
thr = np.quantile(oof[y == 1], 0.20)
cm = confusion_matrix(y, (oof >= thr).astype(int))
fig, ax = plt.subplots(figsize=(4.4, 4))
ConfusionMatrixDisplay(cm, display_labels=["Benign", "Malignant"]).plot(
    ax=ax, values_format="d", cmap="Blues", colorbar=False)
ax.grid(False)
ax.set_title(f"Threshold = {thr:.4f} (80% sensitivity)")
fig.tight_layout(); fig.savefig("results/fig_confusion.png", dpi=300); plt.close(fig)
print("Confusion matrix [[TN, FP], [FN, TP]]:", cm.tolist())

# ---------------- D. RQ3: false alarms per cancer found at real prevalence ----------------
REAL_RATIO = 1019        # benign per malignant in the full dataset: 400,666 / 393
mask = (tpr >= 0.5) & (fpr > 0)
false_alarms = fpr[mask] * REAL_RATIO / tpr[mask]

fig, ax = plt.subplots(figsize=(5.5, 4))
ax.plot(tpr[mask], false_alarms)
ax.set_yscale("log")
print("\nSensitivity | FPR | benign flagged per cancer found (at ~1 cancer per 1,019 benign)")
for s in (0.80, 0.90, 0.95):
    i = np.searchsorted(tpr, s)                    # first operating point with TPR >= s
    fa = fpr[i] * REAL_RATIO / tpr[i]
    ax.scatter(tpr[i], fa, color="red", zorder=3)
    ax.annotate(f"{tpr[i]:.0%}: ~{fa:.0f}", (tpr[i], fa), textcoords="offset points", xytext=(-10, 8))
    print(f"{tpr[i]:.3f} | {fpr[i]:.4f} | {fa:.1f}")
ax.set_xlabel("Sensitivity (share of cancers caught)")
ax.set_ylabel("Benign lesions flagged per cancer found (log scale)")
ax.set_title("Triage cost at real prevalence")
fig.tight_layout(); fig.savefig("results/fig_triage.png", dpi=300); plt.close(fig)

# ---------------- E. Learning curve (LightGBM, metadata, pAUC) ----------------
raw = json.load(open("results/best_params_LightGBM.json"))
best = {k.replace("clf__", ""): v for k, v in raw.items()}
for k in ["n_estimators", "num_leaves", "min_child_samples"]:
    best[k] = int(best[k])
num = [c for c in features if c not in CAT]


def make():
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), CAT)])
    return Pipeline([("prep", prep),
                     ("clf", LGBMClassifier(**best, random_state=SEED, verbose=-1, n_jobs=-1))])


def pauc_scorer(est, X, y_):
    return pauc_above_tpr(y_, est.predict_proba(X)[:, 1])


print("\nRunning learning curve (a few minutes) ...")
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
sizes, tr_sc, va_sc = learning_curve(
    make(), dev[features], y, groups=dev["patient_id"], cv=cv,
    train_sizes=[0.2, 0.4, 0.6, 0.8, 1.0], scoring=pauc_scorer,
    shuffle=True, random_state=SEED, n_jobs=1)

fig, ax = plt.subplots(figsize=(5.5, 4))
for sc, lab in [(tr_sc, "Training"), (va_sc, "Validation")]:
    ax.plot(sizes, sc.mean(axis=1), marker="o", label=lab)
    ax.fill_between(sizes, sc.mean(axis=1) - sc.std(axis=1),
                    sc.mean(axis=1) + sc.std(axis=1), alpha=0.15)
ax.set_xlabel("Number of training lesions"); ax.set_ylabel("pAUC above 80% sensitivity")
ax.set_title("Learning curve (LightGBM, metadata)"); ax.legend()
fig.tight_layout(); fig.savefig("results/fig_learning_curve.png", dpi=300); plt.close(fig)
print("Training pAUC:", tr_sc.mean(axis=1).round(3))
print("Validation pAUC:", va_sc.mean(axis=1).round(3))
print("Done. Figures are in results/")