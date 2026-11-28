import json
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import StratifiedGroupKFold
from lightgbm import LGBMClassifier
from common import load_data, CAT, SEED

dev, test, features = load_data()
num = [c for c in features if c not in CAT]

raw = json.load(open("results/best_params_LightGBM.json"))
best = {k.replace("clf__", ""): v for k, v in raw.items()}
for k in ["n_estimators", "num_leaves", "min_child_samples"]:
    best[k] = int(best[k])


def make():
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), CAT)])
    return Pipeline([("prep", prep),
                     ("clf", LGBMClassifier(**best, random_state=SEED, verbose=-1, n_jobs=-1))])


X, y, g = dev[features], dev["target"], dev["patient_id"]

# ---------- A. out-of-fold scores (same 5 patient-level folds) ----------
oof = np.zeros(len(dev))
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
for tr, va in cv.split(X, y, g):
    m = make()
    m.fit(X.iloc[tr], y.iloc[tr])
    oof[va] = m.predict_proba(X.iloc[va])[:, 1]
dev["oof_score"] = oof
np.save("results/oof_scores.npy", oof)

# ---------- B. error analysis at the 80%-sensitivity threshold ----------
mal = dev[dev.target == 1]
ben = dev[dev.target == 0]
thr = np.quantile(mal.oof_score, 0.20)
missed = mal[mal.oof_score < thr].sort_values("oof_score")
caught = mal[mal.oof_score >= thr]
print(f"Threshold (80% sensitivity): {thr:.4f}")
print(f"Missed malignant: {len(missed)} of {len(mal)}")
print(f"Benign lesions flagged (false alarm rate): {(ben.oof_score >= thr).mean():.3%}"
      f"  -> {(ben.oof_score >= thr).sum()} false alarms")

cols = ["age_approx", "clin_size_long_diam_mm", "tbp_lv_areaMM2",
        "tbp_lv_nevi_confidence", "tbp_lv_norm_color", "tbp_lv_norm_border"]
extra = ["tbp_lv_H", "tbp_lv_deltaB", "tbp_lv_minorAxisMM", "tbp_lv_radial_color_std_max"]
cols = cols + extra
print("\nMedian feature values:")
print(pd.DataFrame({"missed": missed[cols].median(), "caught": caught[cols].median(),
                    "all benign": ben[cols].median()}).round(2).to_string())
print("\nBody site share (missed vs caught):")
print(pd.DataFrame({"missed": missed.anatom_site_general.value_counts(normalize=True),
                    "caught": caught.anatom_site_general.value_counts(normalize=True)}).round(2).to_string())

b_sorted = np.sort(ben.oof_score.values)
missed = missed.assign(share_benign_scoring_higher=
                       1 - np.searchsorted(b_sorted, missed.oof_score.values) / len(b_sorted))
keep = ["isic_id", "oof_score", "share_benign_scoring_higher", "age_approx", "sex",
        "anatom_site_general", "clin_size_long_diam_mm", "tbp_lv_nevi_confidence"]
keep = keep + extra
missed[keep].to_csv("results/missed_malignant.csv", index=False)       # no patient IDs
print("\nTen most confidently missed malignant lesions:")
print(missed[keep].head(10).round(3).to_string(index=False))

top_fp = ben.sort_values("oof_score", ascending=False).head(5)
print("\nFive highest-scoring benign lesions (false alarms):")
print(top_fp[keep[:1] + ["oof_score"] + keep[3:]].round(3).to_string(index=False))

# ---------- C. SHAP on a model fit to all dev data ----------
final = make().fit(X, y)
sample = dev.sample(n=5000, random_state=SEED)
Xt = final.named_steps["prep"].transform(sample[features])
Xt = Xt.toarray() if hasattr(Xt, "toarray") else Xt
names = [n.split("__")[-1] for n in final.named_steps["prep"].get_feature_names_out()]

sv = shap.TreeExplainer(final.named_steps["clf"]).shap_values(Xt)
if isinstance(sv, list):
    sv = sv[1]
if getattr(sv, "ndim", 2) == 3:
    sv = sv[:, :, 1]

shap.summary_plot(sv, Xt, feature_names=names, show=False, max_display=15)
plt.tight_layout(); plt.savefig("results/shap_summary.png", dpi=200); plt.close()
shap.summary_plot(sv, Xt, feature_names=names, plot_type="bar", show=False, max_display=15)
plt.tight_layout(); plt.savefig("results/shap_bar.png", dpi=200); plt.close()
print("\nSaved results/shap_summary.png and results/shap_bar.png")