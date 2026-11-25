import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SEED = 42
df = pd.read_csv("data/train-metadata.csv", low_memory=False)

# 1. Hold out ~20% of patients as the test set (5 folds, take one)
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
dev_idx, test_idx = next(sgkf.split(df, df["target"], groups=df["patient_id"]))
dev, test = df.iloc[dev_idx], df.iloc[test_idx]

# 2. Keep all malignant, sample benign at ~100:1 in the dev set
rng = np.random.RandomState(SEED)
pos = dev[dev.target == 1]
neg = dev[dev.target == 0].sample(n=len(pos) * 100, random_state=SEED)
dev_sampled = pd.concat([pos, neg]).sample(frac=1, random_state=SEED)

# 3. Sanity checks
overlap = set(dev["patient_id"]) & set(test["patient_id"])
print("Patients in both dev and test:", len(overlap))
print("Test rows:", len(test), "| malignant:", test.target.sum(),
      "| rate: %.4f%%" % (test.target.mean() * 100))
print("Dev full rows:", len(dev), "| malignant:", dev.target.sum())
print("Dev sampled rows:", len(dev_sampled), "| malignant:", dev_sampled.target.sum())

# 4. Save which lesions belong where (small files, safe to commit)
test[["isic_id"]].to_csv("splits/test_ids.csv", index=False)
dev_sampled[["isic_id"]].to_csv("splits/dev_ids.csv", index=False)