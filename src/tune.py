import sys, json
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold
from lightgbm import LGBMClassifier
from common import load_data, cv_evaluate, summarize, pauc_above_tpr, CAT, SEED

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


# def pauc_scorer(est, X, y):
def pauc_scorer(est, X, y):
    return pauc_above_tpr(y, est.predict_proba(X)[:, 1])

# (pipeline factory, search ranges, number of random trials)
spaces = {
    "Logistic Regression": (
        lambda: Pipeline([("prep", prep(True)),
                          ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))]),
        {"clf__C": loguniform(1e-3, 10)}, 15),
    "Random Forest": (
        lambda: Pipeline([("prep", prep(False)),
                          ("clf", RandomForestClassifier(class_weight="balanced_subsample",
                                                         n_jobs=-1, random_state=SEED))]),
        {"clf__n_estimators": randint(200, 500),
         "clf__max_depth": [None, 8, 12, 20],
         "clf__min_samples_leaf": randint(1, 21),
         "clf__max_features": ["sqrt", 0.3, 0.5]}, 8),
    "LightGBM": (
        lambda: Pipeline([("prep", prep(False)),
                          ("clf", LGBMClassifier(random_state=SEED, verbose=-1, n_jobs=-1))]),
        {"clf__learning_rate": loguniform(0.01, 0.2),
         "clf__num_leaves": randint(8, 64),
         "clf__n_estimators": randint(100, 500),
         "clf__min_child_samples": randint(10, 100),
         "clf__colsample_bytree": uniform(0.5, 0.5),
         "clf__reg_lambda": loguniform(1e-3, 10)}, 15),
}

name = sys.argv[1]                       # e.g.  python src/tune.py LightGBM
factory, space, n_iter = spaces[name]

def make_search():
    inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    return RandomizedSearchCV(factory(), space, n_iter=n_iter, scoring=pauc_scorer,
                              cv=inner, random_state=SEED, refit=True)

# Outer nested CV -> the score you report
res = cv_evaluate(make_search, dev, features, pass_groups=True)
res.to_csv(f"results/tuned_{name.replace(' ', '_')}_folds.csv", index=False)
print(name, summarize(res))

# One final search on all dev data -> the config used for later steps
final = make_search()
final.fit(dev[features], dev["target"], groups=dev["patient_id"])
print("Chosen params:", final.best_params_)
json.dump({k: float(v) if hasattr(v, "item") else v for k, v in final.best_params_.items()},
          open(f"results/best_params_{name.replace(' ', '_')}.json", "w"), indent=2, default=str)