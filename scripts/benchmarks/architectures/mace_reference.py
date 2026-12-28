"""Match a direct-readout ACEsuit/mace instance and its optional OEQ convolutions."""

from contextlib import redirect_stdout
from copy import deepcopy
import sys
from functools import partial
from inspect import signature
from math import sqrt

import numpy as np
import torch
from e3nn import o3

from enerzyme.models.pipeline import build_model
from enerzyme.models.presets import default_params

# Both models index using Z itself (including unoccupied element slots).
TYPES = 17
EMBED = "node_embedding.linear.weight"
OUTPUTS = {"readouts.0.linear.weight", "readouts.1.linear_2.weight"}


def official(oeq=False):
    # Some upstream versions announce optional dependencies on stdout.
    with redirect_stdout(sys.stderr):
        from mace.modules import MACE, RealAgnosticResidualInteractionBlock
        from mace.modules.wrapper_ops import OEQConfig

    config = OEQConfig(enabled=True, optimize_channelwise=True, conv_fusion="atomic") if oeq else None
    if oeq and not config.enabled:
        raise RuntimeError("MACE OEQ backend unavailable")
    return MACE(
        r_max=5.0,
        num_bessel=8,
        num_polynomial_cutoff=5,
        max_ell=2,
        interaction_cls=RealAgnosticResidualInteractionBlock,
        interaction_cls_first=RealAgnosticResidualInteractionBlock,
        num_interactions=2,
        num_elements=TYPES,
        hidden_irreps=o3.Irreps("32x0e+32x1o"),
        MLP_irreps=o3.Irreps("16x0e"),
        atomic_energies=np.zeros(TYPES),
        avg_num_neighbors=20.0,
        atomic_numbers=list(range(TYPES)),
        correlation=2,
        gate=torch.nn.functional.silu,
        use_reduced_cg=False,
        oeq_config=config,
    )


def _split_edges(forward, x, y, w, edge_index):
    # MACE passes [sender, receiver]. OEQ 0.8.3 expects rows and columns.
    return forward(x, y, w, edge_index[1], edge_index[0])


def optimized(ref):
    model = official(oeq=True)
    src = dict(ref.named_parameters())
    dst = dict(model.named_parameters())
    if src.keys() != dst.keys():
        raise ValueError("MACE OEQ parameter names differ")
    with torch.no_grad():
        for key, p in dst.items():
            p.copy_(src[key])
    if not all(type(block.conv_tp).__name__ == "TensorProductConv" for block in model.interactions):
        raise RuntimeError("MACE did not enable OEQ convolutions")
    for block in model.interactions:
        tp = block.conv_tp
        if "cols" in signature(tp.forward).parameters:
            tp.forward = partial(_split_edges, tp.forward)
    return model


def recipe():
    params, layers = deepcopy(default_params("mace"))
    params.update(block_backend="recipe", avg_num_neighbors=20.0, max_Za=TYPES - 1)
    layers = [layer for layer in layers if layer["name"] not in ("MACEEnergyReadout", "AtomicAffine")]
    next(layer for layer in layers if layer["name"] == "Core")["params"].update(
        output_mode="direct", keep_last_layer_irreps=False
    )
    return build_model("mace", layers, params, verbose=0)


def upstream_name(key):
    if key == "pre_sequence.3.embedding.weight":
        return EMBED
    if key.startswith("head.readouts."):
        return key.removeprefix("head.")
    block, index, module, rest = key.split(".", 3)
    if block != "blocks" or module not in ("interaction", "product"):
        raise ValueError(key)
    return f"{module}s.{index}.{rest}"


def models():
    ref, ours = official(), recipe()
    src = dict(ref.named_parameters())
    names = [upstream_name(k) for k, _ in ours.named_parameters()]
    if len(names) != len(src) or set(names) != src.keys():
        raise ValueError("Incomplete MACE parameter map")
    with torch.no_grad():
        for key, p in ours.named_parameters():
            name = upstream_name(key)
            w = src[name]
            # e3nn normalizes the one-hot linear map by sqrt(fan-in).
            if name == EMBED:
                w = w.view_as(p) / sqrt(TYPES)
            elif name in OUTPUTS:
                # Enerzyme's second scalar output is unused by the energy.
                w = torch.stack((w, torch.zeros_like(w)), 1).flatten()
            if p.shape != w.shape:
                raise ValueError(name)
            p.copy_(w)
    return ref, ours, pullback


def pullback(grads):
    result = {}
    for key, g in grads.items():
        name = upstream_name(key)
        if g is not None:
            if name == EMBED:
                g = g.flatten() / sqrt(TYPES)
            elif name in OUTPUTS:
                if torch.count_nonzero(g[1::2]):
                    raise ValueError("Unused output has a nonzero gradient")
                g = g[::2]
        result[name] = g
    return result


def prepare(model, batch, training, *, copies=None):
    x = batch["Ra"]
    n = len(x)
    edge = torch.stack((batch["idx_i"], batch["idx_j"]))
    data = dict(
        edge_index=edge,
        node_attrs=torch.nn.functional.one_hot(batch["Za"], TYPES).to(x.dtype),
        batch=batch["batch_seg"],
        ptr=batch["Za"].new_tensor([0, n]),
        cell=batch["cell"][None] if "cell" in batch else x.new_zeros(1, 3, 3),
        shifts=batch["offsets"] if "offsets" in batch else x.new_zeros(edge.shape[1], 3),
    )

    if copies is not None:
        from .capture import stage_pairs

        stage_pairs(data, copies)

    def evaluate(positions):
        out = model(dict(data, positions=positions), training=training)
        return out["energy"], out["forces"]

    return evaluate
