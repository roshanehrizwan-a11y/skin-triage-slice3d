import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from common import load_data, pauc_above_tpr, SEED

_, test, _ = load_data()
y = test["target"].values
z = np.load("results/test_scores_all.npz")
sc = dict(zip(list(z["names"]), z["scores"]))
assert z["scores"].shape[1] == len(test), "score file does not match the test set"

REF = "LightGBM (metadata)"
pairs = [(a, REF) for a in ["Random forest", "Logistic regression", "MLP (neural network)",
                            "LightGBM (metadata + embeddings)"] if a in sc]
metrics = {"pAUC": pauc_above_tpr, "ROC_AUC": roc_auc_score, "PR_AUC": average_precision_score}
used = sorted({n for p in pairs for n in p})

patient_idx = [np.asarray(ix) for ix in test.groupby("patient_id").indices.values()]
rng = np.random.RandomState(SEED)
B = 500
diffs = {(a, b, m): [] for a, b in pairs for m in metrics}

for _ in range(B):
    pick = rng.randint(0, len(patient_idx), len(patient_idx))
    idx = np.concatenate([patient_idx[i] for i in pick])      # the SAME patients for all models
    yy = y[idx]
    if yy.sum() == 0:
        continue
    cache = {(n, m): f(yy, sc[n][idx]) for n in used for m, f in metrics.items()}
    for a, b in pairs:
        for m in metrics:
            diffs[(a, b, m)].append(cache[(a, m)] - cache[(b, m)])

rows = []
for (a, b, m), d in diffs.items():
    obs = metrics[m](y, sc[a]) - metrics[m](y, sc[b])
    lo, hi = np.percentile(d, [2.5, 97.5])
    rows.append({"Model A": a, "Reference": b, "Metric": m, "A minus ref": round(obs, 4),
                 "95% CI": f"[{lo:.3f}, {hi:.3f}]", "Clearly different": "yes" if (lo > 0 or hi < 0) else "no"})
out = pd.DataFrame(rows)
out.to_csv("results/paired_bootstrap.csv", index=False)
print(out.to_string(index=False))