import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, auc, roc_auc_score, average_precision_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

SEED = 42

# Columns that must never be features (identifiers, leaky, or description-only)
DROP = ["isic_id", "patient_id", "target", "image_type", "tbp_tile_type",
        "attribution", "copyright_license", "lesion_id", "iddx_full",
        "iddx_1", "iddx_2", "iddx_3", "iddx_4", "iddx_5",
        "mel_mitotic_index", "mel_thick_mm", "tbp_lv_dnn_lesion_confidence"]
CAT = ["sex", "anatom_site_general", "tbp_lv_location", "tbp_lv_location_simple"]


def load_data():
    df = pd.read_csv("data/train-metadata.csv", low_memory=False)
    dev_ids = set(pd.read_csv("splits/dev_ids.csv")["isic_id"])
    test_ids = set(pd.read_csv("splits/test_ids.csv")["isic_id"])
    dev = df[df["isic_id"].isin(dev_ids)].reset_index(drop=True)
    test = df[df["isic_id"].isin(test_ids)].reset_index(drop=True)
    features = [c for c in df.columns if c not in DROP]
    return dev, test, features


def pauc_above_tpr(y_true, y_score, min_tpr=0.80):
    """Partial AUC above min_tpr (ISIC 2024 metric). Max = 1 - min_tpr = 0.20."""
    v_gt = np.abs(np.asarray(y_true) - 1)      # flip labels
    v_pred = -np.asarray(y_score)              # flip scores
    max_fpr = abs(1 - min_tpr)
    fpr, tpr, _ = roc_curve(v_gt, v_pred)
    stop = np.searchsorted(fpr, max_fpr, "right")
    tpr = np.append(tpr[:stop], np.interp(max_fpr, [fpr[stop - 1], fpr[stop]],
                                          [tpr[stop - 1], tpr[stop]]))
    fpr = np.append(fpr[:stop], max_fpr)
    return auc(fpr, tpr)


def cv_evaluate(make_model, dev, features, n_splits=5, pass_groups=False):
    X, y, groups = dev[features], dev["target"], dev["patient_id"]
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    rows = []
    for fold, (tr, va) in enumerate(cv.split(X, y, groups), start=1):
        model = make_model()
        if pass_groups:
            model.fit(X.iloc[tr], y.iloc[tr], groups=groups.iloc[tr])
        else:
            model.fit(X.iloc[tr], y.iloc[tr])
        score = model.predict_proba(X.iloc[va])[:, 1]
        pred = model.predict(X.iloc[va])
        row = {"fold": fold,
               "pAUC": pauc_above_tpr(y.iloc[va], score),
               "ROC_AUC": roc_auc_score(y.iloc[va], score),
               "PR_AUC": average_precision_score(y.iloc[va], score),
               "F1": f1_score(y.iloc[va], pred, zero_division=0)}
        if hasattr(model, "best_params_"):
            row["best_params"] = str(model.best_params_)
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(results):
    cols = ["pAUC", "ROC_AUC", "PR_AUC", "F1"]
    return {c: f"{results[c].mean():.4f} ± {results[c].std():.4f}" for c in cols}