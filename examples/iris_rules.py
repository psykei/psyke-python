"""Extract and evaluate Prolog rules from a random forest using the bundled Iris data."""

from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from psyke import Extractor
from psyke.utils.logic import pretty_theory


def main():
    iris = load_iris(as_frame=True)
    data = iris.frame.copy()
    data.columns = ["sepal_length", "sepal_width", "petal_length", "petal_width", "species"]
    data["species"] = iris.target_names[iris.target]
    train, test = train_test_split(data, random_state=42, stratify=data.species)
    forest = RandomForestClassifier(random_state=42).fit(train.iloc[:, :-1], train.species)

    # The final column names the predicate. The forest labels the generated examples.
    rules = Extractor.born_again(forest, max_depth=3, n_samples=256, seed=42)
    theory = rules.extract(train)
    print(pretty_theory(theory))

    # Scores are computed on covered test rows. Check coverage when comparing methods.
    scores, coverage = rules.score(test, predictor=forest, fidelity=True)
    accuracy, fidelity = scores[Extractor.ClassificationScore.ACCURACY]
    print(f"\nRules: {rules.n_rules}   Test examples: {len(test)}   Coverage: {coverage:.1%}")
    print(f"Forest accuracy: {forest.score(test.iloc[:, :-1], test.species):.1%}")
    print(f"Rule accuracy:   {accuracy:.1%}")
    print(f"Rule fidelity:   {fidelity:.1%}")

    flower = test.iloc[0, :-1].to_dict()
    prediction, conditions = rules.predict_why(flower, verbose=False)
    print(f"\nFirst flower: {flower}")
    print(f"Prediction: {prediction}   Observed species: {test.species.iloc[0]}")
    for feature, tests in conditions.items():
        for condition in tests:
            print(f"  {feature} in {condition}")


if __name__ == "__main__":
    main()
