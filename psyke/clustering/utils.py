import numpy as np
import pandas as pd
from kneed import KneeLocator
from sklearn.cluster import DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors

from psyke.utils import get_default_random_seed


def select_gaussian_mixture(data: pd.DataFrame, max_components: int, random_state=None) -> tuple[float, int, GaussianMixture]:
    if min(len(data), max_components) < 2:
        raise ValueError('Gaussian mixture selection requires at least two samples and two components')
    if random_state is None:
        random_state = np.random.RandomState(get_default_random_seed())
    models = (GaussianMixture(n_components=n, random_state=random_state).fit(data)
              for n in range(2, min(max_components, len(data)) + 1))
    return min((model.bic(data) / model.n_components, model.n_components, model) for model in models)


def select_dbscan_epsilon(data: pd.DataFrame, clusters: int) -> float:
    neighbors = NearestNeighbors(n_neighbors=min(len(data.columns) * 2, len(data))).fit(data)
    distances = sorted(np.mean(neighbors.kneighbors(data)[1], axis=1), reverse=True)
    try:
        kn = KneeLocator([d for d in range(len(distances))], distances,
                         curve='convex', direction='decreasing', online=True)
        if kn.knee is None or kn.knee_y is None:
            epsilon = max(distances[-1], 1e-3)
        else:
            epsilon = kn.knee_y
    except (RuntimeWarning, UserWarning, ValueError):
        epsilon = max(distances[-1], 1e-3)
    k = 1.
    dbscan_pred = DBSCAN(eps=epsilon * k).fit_predict(data.iloc[:, :-1])
    # while Counter(dbscan_pred).most_common(1)[0][0] == -1:
    for i in range(1000):
        if len(np.unique(dbscan_pred)) < clusters + 1:
            break
        k += .1
        dbscan_pred = DBSCAN(eps=epsilon * k).fit_predict(data.iloc[:, :-1])
    return epsilon * k
