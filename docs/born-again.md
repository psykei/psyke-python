# Born Again Trees in PSyKE

A Born Again Tree asks a trained predictor to label fresh examples at **each node**.
This helps when a single sample would give deep branches very few examples. As
with other [pedagogical extractors in PSyKE](https://ceur-ws.org/Vol-2963/paper14.pdf),
the result is a Prolog theory. Predictions and local explanations use the
extracted rules without consulting the predictor again.

## Example

```python
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from psyke import Extractor
from psyke.utils.logic import pretty_theory

iris = load_iris(as_frame=True).frame
iris.columns = ["sepal_length", "sepal_width", "petal_length", "petal_width", "iris"]
train, test = train_test_split(iris, random_state=42, stratify=iris.iris)
forest = RandomForestClassifier(random_state=42).fit(train.iloc[:, :-1], train.iris)

student = Extractor.born_again(forest, max_depth=3, n_samples=256, smearing=0.5, seed=42)
theory = student.extract(train)
print(pretty_theory(theory))
print("Rules", student.n_rules)
print("Test accuracy", student.accuracy(test))
print("Test fidelity", student.accuracy(test, predictor=forest))
prediction, conditions = student.predict_why(test.iloc[0, :-1].to_dict(), verbose=False)
```

As elsewhere in PSyKE, the last column names the output predicate. The original
labels are ignored during extraction. Use finite numeric inputs with distinct
column names and an oracle returning one prediction per row. String predictions
and predictors exposing `classes_` select classification. For integer class
labels without `classes_`, pass `task=Extractor.Task.CLASSIFICATION`. For
regression, use `task=Extractor.Task.REGRESSION` and evaluate fidelity with
`student.mae(test, predictor=oracle)`.

## Sampling and stopping

The method follows Sections 2.1 and 2.2 of Breiman and Shang,
[Born Again Trees](https://www.stat.berkeley.edu/~breiman/BAtrees.pdf).
Each synthetic example starts from an original row. Each coordinate is
independently replaced with probability `smearing` by a value sampled from the
same column across all original rows. At zero this is bootstrapping. At one
the features are sampled independently.

To avoid rejection sampling in rare branches, the implementation draws
directly from the distribution conditional on the path. For anchor row
`i` and feature `j`, let `a[i,j]` indicate that its value satisfies all path
tests on that feature. Let `m[j]` be the column mean of these indicators.
For smearing probability `p`, the probability of passing those tests is

```
q[i,j] = (1 - p) * a[i,j] + p * m[j]
```

The anchor weight is the product over features of `q[i,j]`. Given the anchor,
replace coordinate `j` with probability `p * m[j] / q[i,j]`, choosing a donor
uniformly among admissible values with their original multiplicities.

Each node receives `n_samples` examples (defaulting to the number of input rows).
A CART stump finds the split. Both children must have original observations.
Leaves predict the majority class or the mean. This variant bounds complexity
by `max_depth` (default 3) in place of the paper's cost-complexity pruning.
The maximum number of oracle predictions is
`n_samples * (2 ** (max_depth + 1) - 1)`. The seed controls sampling and split
tie-breaking. Reproducibility also depends on the oracle, data order and library versions.

## Limits

Smearing can produce impossible combinations, especially with dependent or
one-hot encoded inputs. Lower `smearing` when preserving observed combinations
matters. Thresholds and regression outputs are rounded at PSyKE's Prolog
precision. Use the returned theory for execution, since `pretty_theory`
shortens numbers for display. Evaluate on held-out data before relying on
predictions. Agreement with the oracle on a sample does not establish
equivalence or fairness, as discussed for counterfactual explanations in
[Individual and group fairness assessments via counterfactual explanations](https://doi.org/10.1007/s43681-026-01411-w).
