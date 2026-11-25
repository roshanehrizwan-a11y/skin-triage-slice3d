import os
import json
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.decomposition import PCA
from lightgbm import LGBMClassifier
from common import load_data, cv_evaluate, summarize, CAT, SEED

dev, test, features = load_data()
num = [f for f in features if f not in CAT]

# ---------- 1. load embeddings and attach them to the dev rows ----------
emb_cols = [f"emb_{i}" for i in range(1280)]

if os.path.exists("data/emb_dev.npy"):
    E = np.load("data/emb_dev.npy").astype("float32")
    ids = pd.read_csv("splits/dev_ids.csv")["isic_id"]
elif os.path.exists("data/embeddings.npy"):
    E = np.load("data/embeddings.npy").astype("float32")
    ids = pd.read_csv("data/embedding_ids.csv")["isic_id"]
else:
    raise FileNotFoundError("Put emb_dev.npy (or embeddings.npy + embedding_ids.csv) in data/")

assert len(E) == len(ids), f"embeddings {len(E)} vs ids {len(ids)} do not match"
emb = pd.DataFrame(E, columns=emb_cols)
emb.insert(0, "isic_id", ids.values)

dev = dev.merge(emb, on="isic_id", how="left")        # keeps dev's row order
assert dev[emb_cols].isna().sum().sum() == 0, "some dev images have no embedding"
print("Dev with embeddings:", dev.shape)               # expect (31310, 1335)

# ---------- 2. tuned LightGBM settings from Step 7 ----------
raw = json.load(open("results/best_params_LightGBM.json"))
best = {k.replace("clf__", ""): v for k, v in raw.items()}
for k in ["n_estimators", "num_leaves", "min_child_samples"]:
    best[k] = int(best[k])
print("LightGBM settings:", best)


# ---------- 3. model factory: choose which inputs to use ----------
def make_model(use_meta, use_emb):
    parts = []
    if use_meta:
        parts.append(("num", SimpleImputer(strategy="median"), num))
        parts.append(("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                                       ("oh", OneHotEncoder(handle_unknown="ignore"))]), CAT))
    if use_emb:
        parts.append(("emb", Pipeline([("sc", StandardScaler()),
                                       ("pca", PCA(n_components=32, random_state=SEED))]),
                      emb_cols))
    clf = LGBMClassifier(**best, random_state=SEED, verbose=-1, n_jobs=-1)
    return Pipeline([("prep", ColumnTransformer(parts)), ("clf", clf)])


configs = {"Metadata only": (True, False),
           "Embeddings only": (False, True),
           "Metadata + embeddings": (True, True)}

# ---------- 4. same 5 patient-level folds for every model ----------
all_cols = features + emb_cols      # ColumnTransformer drops the columns a model doesn't use
folds, summary = [], {}
for name, (m, e) in configs.items():
    print("Running", name, "...")
    res = cv_evaluate(lambda m=m, e=e: make_model(m, e), dev, all_cols)
    res["model"] = name
    folds.append(res)
    summary[name] = summarize(res)

pd.concat(folds).to_csv("results/rq2_folds.csv", index=False)
table = pd.DataFrame(summary).T
table.to_csv("results/rq2_summary.csv")
print(table.to_string())