<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/psykei/psyke-python/master/.img/logo-wide-dark.svg">
    <img src="https://raw.githubusercontent.com/psykei/psyke-python/master/.img/logo-wide.svg" alt="PSyKE" width="322">
  </picture>
</h1>

<h2 align="center">Platform for Symbolic Knowledge Extraction</h2>

[![PyPI](https://img.shields.io/pypi/v/psyke?label=PyPI)](https://pypi.org/project/psyke/)
[![Tests](https://github.com/psykei/psyke-python/actions/workflows/check.yml/badge.svg?branch=master)](https://github.com/psykei/psyke-python/actions/workflows/check.yml)
[![Release](https://github.com/psykei/psyke-python/actions/workflows/deploy.yml/badge.svg?event=push)](https://github.com/psykei/psyke-python/actions/workflows/deploy.yml)
[![License](https://img.shields.io/badge/license-Apache%202.0-355779)](https://github.com/psykei/psyke-python/blob/master/LICENSE)
[![Stand With Ukraine](https://raw.githubusercontent.com/vshymanskyy/StandWithUkraine/main/badges/StandWithUkraine.svg)](https://stand-with-ukraine.pp.ua)

**Turn a trained predictor into rules you can inspect and run.** PSyKE (Platform for Symbolic Knowledge Extraction) learns a simpler model from the predictions of a classifier or regressor. It exports Prolog clauses and lets you measure how closely the rules follow the original predictor.

[Documentation](https://psykei.github.io/psyke-python/) · [Iris example](https://github.com/psykei/psyke-python/blob/master/examples/iris_rules.py) · [Publications](https://psykei.github.io/psyke-python/#publications) · [Research guide](https://github.com/psykei/psyke-python/blob/master/RESEARCH.md) · [Cite PSyKE](https://github.com/psykei/psyke-python/blob/master/CITATION.md) · [Issues](https://github.com/psykei/psyke-python/issues)

## Install

Use **Python 3.11 or 3.12** in a virtual environment and **JDK 17** for the [tuProlog bridge](https://github.com/tuProlog/2ppy). Set `JAVA_HOME` to the JDK directory before starting Python.

```bash
python -m pip install "psyke==1.1.0"
```

See [pyproject.toml](https://github.com/psykei/psyke-python/blob/master/pyproject.toml) for dependency ranges.

## Explain a random forest

Train a classifier on the Iris dataset bundled with scikit-learn. Then use **Born Again Trees** to ask the forest for predictions on fresh samples at each split. The last column of the data frame names the Prolog predicate. The forest supplies the labels used for extraction.

```python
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

rules = Extractor.born_again(forest, max_depth=3, n_samples=256, seed=42)
theory = rules.extract(train)
print(pretty_theory(theory))
print(f"Accuracy {rules.accuracy(test):.1%}")
print(f"Fidelity {rules.accuracy(test, predictor=forest):.1%}")
```

The example produced three rules. One of them predicts `virginica` from petal length alone.

```prolog
species(Sepal_length, Sepal_width, Petal_length, Petal_width, virginica) :-
    Petal_length > 4.85.
```

Use `rules.predict(test.iloc[:, :-1])` for predictions without querying the forest again. Keep `theory` for execution in tuProlog. The display helper shortens numbers for readability.

## Read the results

The [offline Iris example](https://github.com/psykei/psyke-python/blob/master/examples/iris_rules.py) also checks coverage and explains one prediction with `predict_why`. Run it from a checkout.

```bash
python examples/iris_rules.py
```

| Metric | Observed on 38 test flowers | Meaning |
| --- | ---: | --- |
| Accuracy | 92.1% | Rules agreed with the observed species on 35 flowers. |
| Fidelity | 94.7% | Rules agreed with the forest on 36 flowers. |
| Coverage | 100% | All 38 flowers matched a rule. |

A faithful explanation can reproduce a predictor's errors. PSyKE computes accuracy and fidelity on covered rows, so report coverage with both scores. For regression, use `rules.mae(test)` and `rules.mae(test, predictor=oracle)`.

## Choose a method

| What you want to do | Start with | What to check |
| --- | --- | --- |
| Extract a small decision tree | `Extractor.cart` | Set both `max_depth` and `max_leaves`. |
| Ask the predictor about new combinations of features | [Born Again Trees](https://github.com/psykei/psyke-python/blob/master/docs/born-again.md) | Lower `smearing` if synthetic examples can break feature relationships. |
| Explain a classifier with discretized features | `Extractor.real`, `Extractor.trepan` | Fit the discretization on training data only. |
| Describe regions with class labels or constants | `Extractor.gridex`, `Extractor.iter` | Check uncovered inputs and the number of rules. |
| Fit a linear equation in each region | `Extractor.gridrex` | Compare the error and size of the resulting rule set. |
| Find interpretable clusters without a predictor | `Clustering.exact`, `Clustering.cream` | Use `fit` to build clusters and `explain` to inspect them. |

The [research guide](https://github.com/psykei/psyke-python/blob/master/RESEARCH.md) covers more methods, fairness analysis and published applications. To inject rules into a neural network, see [PSyKI](https://psykei.github.io/psyki-python/).

## Reproduce and contribute

Seed the predictor and extractor separately. Keep the same data order and dependency versions. For concurrent genetic searches, use separate processes because DEAP uses Python's global random state during training.

From a checkout, initialize the submodule containing the ONNX test predictors and run the suite.

```bash
git submodule update --init --recursive
python -m pip install -e ".[test]"
python -m unittest discover -s test -t .
```

Use a `feature/` branch and [Conventional Commits](https://www.conventionalcommits.org/). Include a reproducible example and tests with your pull request.
