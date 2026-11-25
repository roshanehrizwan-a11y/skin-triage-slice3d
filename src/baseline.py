from sklearn.dummy import DummyClassifier
from common import load_data, cv_evaluate, summarize

dev, test, features = load_data()
print("Dev:", dev.shape, "| features used:", len(features))

res = cv_evaluate(lambda: DummyClassifier(strategy="most_frequent"), dev, features)
print(res)
print(summarize(res))
res.to_csv("results/baseline_folds.csv", index=False)