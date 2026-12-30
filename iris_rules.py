"""Run with PSyKE 1.1.0, Python 3.11 or 3.12 and JDK 17. No dataset download required."""

import pandas as pd
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from psyke import Extractor
from psyke.utils.logic import pretty_theory

iris = load_iris(as_frame=True)
data = iris.frame.copy()
data.columns = ["sepal_length", "sepal_width", "petal_length", "petal_width", "species"]
data["species"] = iris.target_names[iris.target]
train, test = train_test_split(data, random_state=42, stratify=data.species)
forest = RandomForestClassifier(random_state=42).fit(train.iloc[:, :-1], train.species)

rules = Extractor.born_again(forest, max_depth=4, n_samples=256, smearing=0.05, seed=41)
theory = rules.extract(train)
print(pretty_theory(theory))
print(f"Accuracy {rules.accuracy(test):.1%}")
print(f"Fidelity {rules.accuracy(test, predictor=forest):.1%}")

x = test.iloc[:, :-1]
result = pd.DataFrame({
    "observed": test.species,
    "forest": forest.predict(x),
    "rules": rules.predict(x),
})
covered = result.rules.notna()
different = result.rules != result.forest
print(result[covered & different])

# Each training example activates the corresponding rule in the printed theory.
for number, index in enumerate([6, 81, 123, 70, 83, 129, 130], start=1):
    measurements = train.loc[index].drop("species").to_dict()
    prediction, conditions = rules.predict_why(measurements, verbose=False)
    print(f"Rule {number} · Iris row {index} · {prediction}")
    print(measurements, conditions)
