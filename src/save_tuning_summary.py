import json
import pandas as pd

ranges = {
    "Logistic Regression": {"clf__C": "log-uniform, 1e-3 to 10"},
    "Random Forest": {"clf__n_estimators": "integer, 200 to 499",
                      "clf__max_depth": "None, 8, 12, 20",
                      "clf__min_samples_leaf": "integer, 1 to 20",
                      "clf__max_features": "sqrt, 0.3, 0.5"},
    "LightGBM": {"clf__learning_rate": "log-uniform, 0.01 to 0.2",
                 "clf__num_leaves": "integer, 8 to 63",
                 "clf__n_estimators": "integer, 100 to 499",
                 "clf__min_child_samples": "integer, 10 to 99",
                 "clf__colsample_bytree": "uniform, 0.5 to 1.0",
                 "clf__reg_lambda": "log-uniform, 1e-3 to 10"},
}
rows = []
for model, rng in ranges.items():
    chosen = json.load(open(f"results/best_params_{model.replace(' ', '_')}.json"))
    for k, r in rng.items():
        rows.append({"Model": model, "Parameter": k.replace("clf__", ""),
                     "Search range": r, "Chosen value": chosen.get(k)})
table = pd.DataFrame(rows)
table.to_csv("results/tuning_summary.csv", index=False)
print(table.to_string(index=False))