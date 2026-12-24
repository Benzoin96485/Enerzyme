"""A one-channel, degree-two S2 witness for DPA4. No trained model required.

Run --implementation deepmd with the SeZM namespace in a separate DeePMD
environment. This probes the grid operation alone, before scalar mixing.
"""

import argparse
import json

import torch


def probe(implementation, *, dtype=torch.float32):
    if implementation == "deepmd":
        from deepmd.pt.model.descriptor.sezm_nn.grid_net import GridProduct
        from deepmd.pt.model.descriptor.sezm_nn.projection import S2GridProjector

        grid = S2GridProjector(lmax=2, mmax=2, grid_method="lebedev", grid_resolution_list=[7, 26],
                               coefficient_layout="packed", dtype=dtype)
        op = GridProduct()

        def apply(x):
            return op(x, x, x[:, :1], to_grid=grid.to_grid, from_grid=grid.from_grid)
    else:
        from enerzyme.models.mp.equivariant.s2.lebedev import S2LebedevProjector

        normalization, activation = implementation.split("_")
        if dtype != torch.float32 or activation not in ("product", "swiglu"):
            raise ValueError("Use the stored FP32 tables for the Enerzyme controls.")
        grid = S2LebedevProjector(2, normalization=normalization)

        def apply(x):
            z = grid.to_grid(x)
            return grid.from_grid(z * (torch.nn.functional.silu(z) if activation == "swiglu" else z))

    # Lift stored entries to FP64 to isolate the choice of table.
    grid = grid.cpu().double()
    x = torch.tensor([1, 2, 0, 1, 2, -1, 1, -2, 2], dtype=torch.double).view(1, 9, 1)/8
    action = torch.eye(9, dtype=x.dtype)
    for i, j, c, s in ((1, 3, 15, 20), (5, 7, 15, 20), (4, 8, -7, 24)):
        action[i, i] = action[j, j] = c/25
        action[i, j], action[j, i] = s/25, -s/25
    torch.testing.assert_close(action.T @ action, torch.eye(9, dtype=x.dtype))
    actual = apply(x)
    diff = apply(action @ x) - action @ actual
    gram = grid.from_grid_mat @ grid.to_grid_mat
    return dict(implementation=implementation, table=str(dtype), force_field=False,
                rotation_difference=float(diff.norm()), result=actual.flatten().tolist(),
                degree_gains=gram.diagonal()[[0, 1, 4]].tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--implementation", choices=("enerzyme", "deepmd"), default="enerzyme")
    args = parser.parse_args()
    if args.implementation == "deepmd":
        for table in (torch.float32, torch.float64):
            print(json.dumps(probe("deepmd", dtype=table), allow_nan=False))
    else:
        for basis in ("component", "norm"):
            for operation in ("swiglu", "product"):
                print(json.dumps(probe(basis+"_"+operation), allow_nan=False))
