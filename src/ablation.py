import json
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from lightgbm import LGBMClassifier
from common import load_data, cv_evaluate, CAT, SEED

dev, test, features = load_data()

raw = json.load(open("results/best_params_LightGBM.json"))
best = {k.replace("clf__", ""): v for k, v in raw.items()}
for k in ["n_estimators", "num_leaves", "min_child_samples"]:
    best[k] = int(best[k])

GROUPS = {
    "Patient (age, sex)": ["age_approx", "sex"],
    "Location": ["anatom_site_general", "tbp_lv_location", "tbp_lv_location_simple",
                 "tbp_lv_x", "tbp_lv_y", "tbp_lv_z"],
    "Size": ["clin_size_long_diam_mm", "tbp_lv_areaMM2", "tbp_lv_minorAxisMM",
             "tbp_lv_perimeterMM"],
    "Colour": ["tbp_lv_A", "tbp_lv_Aext", "tbp_lv_B", "tbp_lv_Bext", "tbp_lv_C",
               "tbp_lv_Cext", "tbp_lv_H", "tbp_lv_Hext", "tbp_lv_L", "tbp_lv_Lext",
               "tbp_lv_deltaA", "tbp_lv_deltaB", "tbp_lv_deltaL", "tbp_lv_deltaLB",
               "tbp_lv_deltaLBnorm", "tbp_lv_color_std_mean", "tbp_lv_norm_color",
               "tbp_lv_radial_color_std_max", "tbp_lv_stdL", "tbp_lv_stdLExt"],
    "Shape and border": ["tbp_lv_area_perim_ratio", "tbp_lv_eccentricity",
                         "tbp_lv_norm_border", "tbp_lv_symm_2axis",
                         "tbp_lv_symm_2axis_angle"],
    "Nevus-confidence score": ["tbp_lv_nevi_confidence"],
}
assert sorted(sum(GROUPS.values(), [])) == sorted(features), \
    "groups must cover every feature exactly once"


def factory(cols):
    num = [c for c in cols if c not in CAT]
    cat = [c for c in cols if c in CAT]
    def make():
        prep = ColumnTransformer([
            ("num", SimpleImputer(strategy="median"), num),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                              ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat)])
        return Pipeline([("prep", prep),
                         ("clf", LGBMClassifier(**best, random_state=SEED,
                                                verbose=-1, n_jobs=-1))])
    return make


print("Running full model ...")
full = cv_evaluate(factory(features), dev, features)

rows = []
for name, group in GROUPS.items():
    cols = [f for f in features if f not in group]
    print("Removing:", name, f"({len(group)} features)")
    res = cv_evaluate(factory(cols), dev, cols)
    row = {"Removed group": name, "n_features": len(group)}
    for m in ["pAUC", "ROC_AUC", "PR_AUC"]:
        drop = full[m] - res[m]                      # paired per fold; positive = group helps
        row[f"{m} drop"] = f"{drop.mean():.4f} ± {drop.std():.4f}"
    rows.append(row)

table = pd.DataFrame(rows)
table.to_csv("results/ablation.csv", index=False)
print("\nFull model pAUC: %.4f ± %.4f" % (full.pAUC.mean(), full.pAUC.std()))
print(table.to_string(index=False))