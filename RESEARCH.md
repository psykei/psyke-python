# PSyKE research guide

[Browse the searchable publication index](https://psykei.github.io/psyke-python/#publications) for PSyKE papers, extensions, documented uses and incoming citations. Each entry links to its source. Citation indexing alone cannot establish that the authors used the software. [Download the current snapshot](https://psykei.github.io/psyke-python/publications.json).

These selected papers trace the design, extensions and explicit uses of PSyKE. Relevant sections of full texts or author manuscripts were consulted unless marked otherwise. See [CITATION.md](CITATION.md) for citation formats.

## What is being explained?

[Sabbatini et al., WOA 2021, §3](https://ceur-ws.org/Vol-2963/paper14.pdf) present the original extractor interface. The [2022 journal article](https://doi.org/10.3233/IA-210120) describes its logic-based output ([abstract only](https://cris.unibo.it/handle/11585/890822)). [Calegari and Sabbatini, AIxIA 2022](https://cris.unibo.it/retrieve/handle/11585/926696/961b7cdb-6314-4561-89a3-d4dd3a5a12d8/AIIA-2022-PSYKE.pdf) discuss the Python implementation and compare extraction methods for classification and regression.

In [PedagogicalExtractor.extract](psyke/extraction/__init__.py), the last column of the data frame is replaced with the trained predictor's responses before fitting the surrogate. Evaluate on held-out data with [`score(..., predictor=oracle, fidelity=True, completeness=True)`](psyke/__init__.py). Report the score against labels, agreement with the oracle and the fraction of cases covered. The first two scores use covered cases only. Include rule count to make the cost of higher fidelity visible.

For [CART](psyke/extraction/cart/__init__.py), oracles with a fitted `classes_` attribute support numeric class IDs. For other oracles, use string labels for classification because numeric responses select regression.

## Extensions

| Source | Connection to the Python package |
| --- | --- |
| [Sabbatini et al., EXTRAAMAS 2022, §§3–4](https://cris.unibo.it/retrieve/handle/11585/899474/c904fa52-c11c-4d93-99d9-cb6a3fd70c68/extraamas-2022-swpsyke.pdf) | The paper describes an OWL and SWRL extension and demonstrates it with Iris. The `extract` API here returns a tuProlog `Theory`. This package has no built-in SWRL exporter. |
| [Sabbatini et al. 2023, §§3–4](https://cris.unibo.it/bitstream/11585/941033/4/ia-2023-psyke.pdf) | A unified interpretation of [hypercubes](psyke/extraction/hypercubic/) extends ITER and GridEx to classification and compares them with CART. Check the output type when comparing constant, class and linear conclusions. |
| [Sabbatini and Calegari, WOA 2023, §3](https://ceur-ws.org/Vol-3579/paper18.pdf) | [ExACT and CREAM](psyke/clustering/) expose explainable clustering via `Clustering.exact` and `Clustering.cream`. They share the `EvaluableModel` interface with extractors and can be fitted without an oracle. |
| [Sabbatini and Calegari, BEWARE 2023, §§3–4](https://ceur-ws.org/Vol-3615/paper1.pdf) | [CReEPy](psyke/extraction/hypercubic/creepy/) uses ExACT or CREAM to turn regions labelled by an oracle into rules. The feature relevance ranking and cutoff can change which conditions appear in each rule. |
| [Sabbatini and Calegari 2024, Fig. 7](https://cris.unibo.it/retrieve/598422da-bffa-4b4a-ab87-2ae5fe51cbcc/ximl-2023-vicinity.pdf) | [`brute_predict`](psyke/hypercubepredictor.py) can assign an outcome outside the covered regions. Report the fallback strategy and original rule coverage separately. |
| [Sabbatini, AEQUITAS 2025, §3.2](https://ceur-ws.org/Vol-4147/paper5.pdf) | `Extractor.plot_fairness` shows the proportion of each user-defined group reached by each rule in order. Check that group masks are nonempty and consider uncovered cases when interpreting column totals. |
| [Sabbatini 2026, §§3–4 and data availability](https://doi.org/10.1016/j.knosys.2026.117024) | [GInGER](psyke/extraction/hypercubic/ginger/) searches for partitions using genetic optimisation. The paper distinguishes inducing rules from labels and extracting them from a predictor. `Extractor.ginger` is the extraction entry point. |

## Applications using PSyKE

- [Sabbatini and Grimani 2022](https://doi.org/10.15406/aaoaj.2022.06.00145) use PSyKE CART and GridEx to explain an ensemble regressor for LISA Pathfinder cosmic-ray data and compare readability with fidelity.
- [Sirocchi and Montagna 2024, §3.3](https://ceur-ws.org/Vol-3816/paper45.pdf) use [PSyKI](https://github.com/psykei/psyki-python) KINS and PSyKE CART in a healthcare study. They select a leaf budget on validation data from 5 to 20 leaves. When reproducing this search, set both `max_leaves` and `max_depth` in `Extractor.cart` so depth does not silently cap the search.
- [Sabbatini and Calegari, WOA 2025, §4](https://ceur-ws.org/Vol-4028/paper9.pdf#page=9) apply the WInd metric to CART and GridEx explanations of two classifiers. They show how changing the relative importance of readability, predictive performance and coverage can affect the preferred rule set.
