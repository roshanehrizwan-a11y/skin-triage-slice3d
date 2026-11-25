import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from lightgbm import LGBMClassifier
from common import load_data, cv_evaluate, summarize, CAT, SEED

dev, test, features = load_data()
num = [f for f in features if f not in CAT]


def prep(scale):
    num_steps = [("imp", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("sc", StandardScaler()))
    cat_steps = [("imp", SimpleImputer(strategy="most_frequent")),
                 ("oh", OneHotEncoder(handle_unknown="ignore"))]
    return ColumnTransformer([("num", Pipeline(num_steps), num),
                              ("cat", Pipeline(cat_steps), CAT)])


models = {
    "Logistic Regression": lambda: Pipeline([
        ("prep", prep(True)),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))]),
    "Random Forest": lambda: Pipeline([
        ("prep", prep(False)),
        ("clf", RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                       class_weight="balanced_subsample",
                                       n_jobs=-1, random_state=SEED))]),
    "LightGBM": lambda: Pipeline([
        ("prep", prep(False)),
        ("clf", LGBMClassifier(n_estimators=300, learning_rate=0.05,
                               random_state=SEED, verbose=-1, n_jobs=-1))]),
}

all_folds, summary = [], {}
for name, make_model in models.items():
    print("Running", name, "...")
    res = cv_evaluate(make_model, dev, features)
    res["model"] = name
    all_folds.append(res)
    summary[name] = summarize(res)

pd.concat(all_folds).to_csv("results/metadata_models_folds.csv", index=False)
table = pd.DataFrame(summary).T
print(table.to_string())
table.to_csv("results/metadata_models_summary.csv")