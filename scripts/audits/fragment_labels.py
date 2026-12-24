"""Compare physical fragment membership after reversing five atom labels.

The sklearn case uses the clustering call from LSR-MP and E2Former-LSR.
The number of restarts in sklearn's default depends on its version.
"""

import json

import numpy as np
import sklearn
import torch
from sklearn.cluster import KMeans

from enerzyme.models.layers.fragments import build_kmeans_fragments, single_linkage_ids


def probe(mode, seed=92):
    x = torch.tensor(np.random.default_rng(seed).normal(size=(5, 3)), dtype=torch.double)
    batch = torch.zeros(len(x), dtype=torch.long)

    def labels(positions):
        if mode == "sklearn":
            ids = KMeans(n_clusters=2, random_state=0).fit_predict(positions.numpy())
            return torch.as_tensor(ids)
        if mode == "kmeans":
            return build_kmeans_fragments(positions, batch, random_state=0)[0]
        if mode == "single_linkage":
            return single_linkage_ids(positions, batch)
        raise ValueError(mode)

    a, b = labels(x), labels(x.flip(0)).flip(0)
    same_a, same_b = a[:, None] == a, b[:, None] == b
    return dict(mode=mode, sklearn=sklearn.__version__, seed=seed, first=a.tolist(), reversed_back=b.tolist(),
                changed_pairs=int((same_a != same_b).sum()) // 2)


if __name__ == "__main__":
    for method in ("sklearn", "kmeans", "single_linkage"):
        print(json.dumps(probe(method)))
