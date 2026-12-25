"""Static-size control for optional upstream CUDA timings."""

from contextlib import contextmanager
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import torch

from enerzyme.models.mp.replay import EnergyForceReplay
from .references import prepare


@contextmanager
def fixed_counts(name, model, nodes):
    """Provide known sizes instead of inspecting a CUDA index on the host.

    Both edits apply only to the capture control. The unchanged eager
    implementation is the reference for every prediction and timing.
    """
    if name == "equiformer":
        import torch_geometric.utils as ops

        readout = model.scale_scatter
        with patch.object(ops, "softmax", partial(ops.softmax, num_nodes=nodes)), \
                patch.object(readout, "forward", partial(readout.forward, dim_size=1)):
            yield
    else:
        import schnetpack.nn as snn
        import schnetpack.properties as sp

        readout = model[-1]
        assert readout.aggregation_mode == "sum" and readout.per_atom_output_key is None

        def atomwise(inputs):
            values = readout.outnet(inputs["scalar_representation"])
            y = snn.scatter_add(values, inputs[sp.idx_m], dim_size=1)
            return {"y": y.squeeze(-1)}

        # BesselRBF allocates a scalar one on the host in every forward.
        # Keep its original implementation and materialize only that scalar
        # with a device fill. Do not change the process-wide torch module.
        import schnetpack.nn.radial as radial

        def one(value, *, device):
            assert value == 1.
            return torch.ones((), device=device)

        proxy = SimpleNamespace(**dict(vars(torch), tensor=one))
        with patch.object(readout, "forward", atomwise), patch.object(radial, "torch", proxy):
            yield


class ReferenceReplay(EnergyForceReplay):
    """Run the same upstream energy and force kernels on a supplied graph."""

    def __init__(self, name, model, batch):
        super().__init__(batch["Ra"])
        self._data = {k: batch[k].clone() for k in ("idx_i", "idx_j", "offsets") if k in batch}
        self._call = prepare(name, model, {**batch, **self._data}, training=model.training)
        self._params = tuple(p for p in model.parameters() if p.requires_grad) if model.training else ()

        def step():
            e, f = self._call(self.positions)
            if self._params:
                self.loss = e.square().mean() + f.square().mean()
                self.grads = torch.autograd.grad(self.loss, self._params, allow_unused=True)
            return {"E": e, "Fa": f}

        with fixed_counts(name, model, len(self.positions)):
            self._record(step)

    def step(self, batch):
        for k, v in self._data.items():
            v.copy_(batch[k])
        result = self(batch["Ra"])
        if self._params:
            for p, g in zip(self._params, self.grads, strict=True):
                p.grad = g.detach().clone() if g is not None else None
        return result
