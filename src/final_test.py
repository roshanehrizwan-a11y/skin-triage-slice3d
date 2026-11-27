import os, glob, json, re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score, roc_curve,
                             precision_recall_curve, confusion_matrix, ConfusionMatrixDisplay)
from lightgbm import LGBMClassifier
from common import load_data, pauc_above_tpr, CAT, SEED

dev, test, features = load_data()
num = [c for c in features if c not in CAT]
emb_cols = [f"emb_{i}" for i in range(1280)]

# ---------- optional: attach image embeddings ----------
def attach(df, E, ids):
    emb = pd.DataFrame(E.astype("float32"), columns=emb_cols)
    emb.insert(0, "isic_id", ids.values)
    out = df.merge(emb, on="isic_id", how="left")      # keeps df's row order
    assert out[emb_cols].isna().sum().sum() == 0, "some images have no embedding"
    return out

test_files = sorted(glob.glob("data/emb_test_*.npy"),
                    key=lambda p: int(re.findall(r"(\d+)\.npy$", p)[0]))
USE_EMB = os.path.exists("data/emb_dev.npy") and len(test_files) > 0
if USE_EMB:
    test_ids = pd.read_csv("splits/test_ids.csv")["isic_id"]
    E_test = np.vstack([np.load(f) for f in test_files])
    assert len(E_test) == len(test_ids), f"{len(E_test)} test embeddings vs {len(test_ids)} ids"
    dev = attach(dev, np.load("data/emb_dev.npy"), pd.read_csv("splits/dev_ids.csv")["isic_id"])
    test = attach(test, E_test, test_ids)
else:
    print("Test embeddings not found -> skipping the metadata + embeddings model")

y_dev, y_test = dev["target"].values, test["target"].values
print(f"Dev: {len(dev)} ({y_dev.sum()} malignant) | Test: {len(test)} ({y_test.sum()} malignant)")

cols = features + (emb_cols if USE_EMB else [])
X_dev, X_test = dev[cols], test[cols]


# ---------- tuned settings from Step 7 ----------
def params(name, int_keys):
    p = json.load(open(f"results/best_params_{name.replace(' ', '_')}.json"))
    p = {k.replace("clf__", ""): v for k, v in p.items()}
    for k in int_keys:
        if p.get(k) is not None:
            p[k] = int(p[k])
    return p

lr_p = params("Logistic Regression", [])
rf_p = params("Random Forest", ["n_estimators", "min_samples_leaf", "max_depth"])
lgb_p = params("LightGBM", ["n_estimators", "num_leaves", "min_child_samples"])


def prep(scale=False, use_meta=True, use_emb=False):
    parts = []
    if use_meta:
        steps = [("imp", SimpleImputer(strategy="median"))]
        if scale:
            steps.append(("sc", StandardScaler()))
        parts.append(("num", Pipeline(steps), num))
        parts.append(("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                                       ("oh", OneHotEncoder(handle_unknown="ignore"))]), CAT))
    if use_emb:
        parts.append(("emb", Pipeline([("sc", StandardScaler()),
                                       ("pca", PCA(n_components=32, random_state=SEED))]), emb_cols))
    return ColumnTransformer(parts)


def lgbm():
    return LGBMClassifier(**lgb_p, random_state=SEED, verbose=-1, n_jobs=-1)

models = {
    "Majority baseline": Pipeline([("prep", prep()), ("clf", DummyClassifier(strategy="most_frequent"))]),
    "Logistic regression": Pipeline([("prep", prep(scale=True)),
                                     ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", **lr_p))]),
    "Random forest": Pipeline([("prep", prep()),
                               ("clf", RandomForestClassifier(class_weight="balanced_subsample",
                                                              n_jobs=-1, random_state=SEED, **rf_p))]),
    "LightGBM (metadata)": Pipeline([("prep", prep()), ("clf", lgbm())]),
}
if USE_EMB:
    models["LightGBM (metadata + embeddings)"] = Pipeline([("prep", prep(use_emb=True)), ("clf", lgbm())])

# ---------- patient-level bootstrap for 95% confidence intervals ----------
patient_idx = [np.asarray(ix) for ix in test.groupby("patient_id").indices.values()]

def boot_ci(s, B=300):
    rng = np.random.RandomState(SEED)
    out = {"pAUC": [], "ROC_AUC": [], "PR_AUC": []}
    for _ in range(B):
        pick = rng.randint(0, len(patient_idx), len(patient_idx))
        idx = np.concatenate([patient_idx[i] for i in pick])
        yy, ss = y_test[idx], s[idx]
        if yy.sum() == 0:
            continue
        out["pAUC"].append(pauc_above_tpr(yy, ss))
        out["ROC_AUC"].append(roc_auc_score(yy, ss))
        out["PR_AUC"].append(average_precision_score(yy, ss))
    return {k: f"[{np.percentile(v, 2.5):.3f}, {np.percentile(v, 97.5):.3f}]" for k, v in out.items()}

# ---------- fit on ALL dev data, score the test set ONCE ----------
scores, rows = {}, []
for name, m in models.items():
    print("Fitting", name, "...")
    m.fit(X_dev, y_dev)
    s = m.predict_proba(X_test)[:, 1]
    scores[name] = s
    row = {"Model": name,
           "pAUC": round(pauc_above_tpr(y_test, s), 4),
           "ROC_AUC": round(roc_auc_score(y_test, s), 4),
           "PR_AUC": round(average_precision_score(y_test, s), 4),
           "F1 (0.5 cutoff)": round(f1_score(y_test, m.predict(X_test), zero_division=0), 4)}
    if name != "Majority baseline":
        ci = boot_ci(s)
        row.update({"pAUC 95% CI": ci["pAUC"], "ROC_AUC 95% CI": ci["ROC_AUC"], "PR_AUC 95% CI": ci["PR_AUC"]})
    rows.append(row)
np.savez("results/test_scores_all.npz",
         names=np.array(list(scores.keys())),
         scores=np.vstack(list(scores.values())))
table = pd.DataFrame(rows)
table.to_csv("results/test_results.csv", index=False)
print("\nTEST SET RESULTS")
print(table.to_string(index=False))

# ---------- RQ3: triage on the test set (LightGBM, metadata) ----------
s = scores["LightGBM (metadata)"]
np.save("results/test_scores_lightgbm.npy", s)

oof = np.load("results/oof_scores.npy")
assert len(oof) == len(dev)
thr = np.quantile(oof[y_dev == 1], 0.20)             # fixed on dev data, before seeing the test set
tn, fp, fn, tp = confusion_matrix(y_test, (s >= thr).astype(int)).ravel()
print(f"\nThreshold fixed on dev = {thr:.4f}")
print(f"Test: caught {tp} of {tp + fn} cancers (sensitivity {tp / (tp + fn):.1%}), "
      f"{fp} benign flagged of {tn + fp} (false positive rate {fp / (tn + fp):.2%})")
print(f"  -> {fp / max(tp, 1):.0f} benign flagged per cancer found; precision {tp / (tp + fp):.2%}")

fpr, tpr, _ = roc_curve(y_test, s)
print("\nOperating points read from the test ROC curve (chosen on test, so optimistic):")
for target in (0.80, 0.90, 0.95):
    i = np.searchsorted(tpr, target)
    flagged, caught = fpr[i] * (y_test == 0).sum(), tpr[i] * y_test.sum()
    print(f"  sensitivity {tpr[i]:.2f}: {flagged:.0f} benign flagged for {caught:.0f} cancers "
          f"-> {flagged / caught:.0f} per cancer found")

# ---------- figures on the test set ----------
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.5, 4))
for name, sc in scores.items():
    if name == "Majority baseline":
        continue
    f_, t_, _ = roc_curve(y_test, sc)
    p_, r_, _ = precision_recall_curve(y_test, sc)
    a1.plot(f_, t_, label=f"{name} ({roc_auc_score(y_test, sc):.3f})")
    a2.plot(r_, p_, label=f"{name} ({average_precision_score(y_test, sc):.3f})")
a1.plot([0, 1], [0, 1], "--", color="gray")
a1.set_xlabel("False positive rate"); a1.set_ylabel("True positive rate"); a1.set_title("ROC (test set)")
a2.axhline(y_test.mean(), ls="--", color="gray")
a2.set_xlabel("Recall"); a2.set_ylabel("Precision"); a2.set_title("Precision-recall (test set)")
a1.legend(fontsize=7, loc="lower right"); a2.legend(fontsize=7, loc="upper right")
fig.tight_layout(); fig.savefig("results/fig_test_roc_pr.png", dpi=300); plt.close(fig)

fig, ax = plt.subplots(figsize=(4.4, 4))
ConfusionMatrixDisplay(confusion_matrix(y_test, (s >= thr).astype(int)),
                       display_labels=["Benign", "Malignant"]).plot(ax=ax, values_format="d",
                                                                     cmap="Blues", colorbar=False)
ax.grid(False); ax.set_title(f"Test set, dev-fixed threshold {thr:.4f}")
fig.tight_layout(); fig.savefig("results/fig_test_confusion.png", dpi=300); plt.close(fig)
print("\nSaved results/test_results.csv and the test figures")