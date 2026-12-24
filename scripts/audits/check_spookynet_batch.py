"""Three-row CPU witness for molecule isolation in SpookyNet attention.

From an Enerzyme checkout run python -m scripts.audits.check_spookynet_batch.
Use --upstream /path/to/SpookyNet to test a trusted official checkout.
The latter only needs torch and numpy and never imports Enerzyme.
"""

import argparse
import json
from pathlib import Path
import runpy

import numpy as np
import torch


def probe(approximate, upstream=None):
    dtype = torch.float64
    if approximate:
        queries = [[1., 0.], [.25, .5], [2.5, -1.]]
        keys = [[-3., -3.3], [-2.9, -3.16], [4., 5.]]
        features = 2
    else:
        queries = [[1.], [.5], [4.5]]
        keys = [[1.], [2.], [4.5]]
        features = None
    dim = len(keys[0])
    if upstream is not None:
        source = Path(upstream) / "spookynet/modules/attention.py"
        cls = runpy.run_path(str(source))["Attention"]
        args = (dim, 1, features)
    else:
        from enerzyme.models.mp.nonlocal_ import Performer

        cls, args = Performer, (dim, features)
    state = np.random.get_state()
    try:
        layer = cls(*args).double().eval()
    finally:
        np.random.set_state(state)
    if approximate:
        # Fix an orthogonal feature bank with all-negative projections in A.
        layer.omega.copy_(torch.eye(dim, dtype=dtype))
    q, k, v = [torch.tensor(x, dtype=dtype, requires_grad=True) for x in (queries, keys, [[1.], [3.], [7.]])]

    def evaluate(rows, graphs):
        labels = torch.tensor([0, 0, 1])[:rows]
        y = layer(q[:rows], k[:rows], v[:rows], graphs, labels)[:2]
        grads = torch.autograd.grad(y.sum(), (q, k, v))
        return y.detach(), torch.cat(grads, dim=1)

    alone, da = evaluate(2, 1)
    joint, dj = evaluate(3, 2)
    return dict(mode="random_features" if approximate else "exact", alone=alone[:, 0].tolist(),
                batched=joint[:, 0].tolist(), value_error=(alone - joint).abs().max().item(),
                vjp_error=(da[:2] - dj[:2]).abs().max().item(), cross_vjp=dj[2].abs().max().item())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path)
    options = parser.parse_args()
    for mode in (False, True):
        print(json.dumps(probe(mode, options.upstream), allow_nan=False))
