"""TUM-DAML/gemnet_pytorch a0164f7, conservative GemNet-T on a fixed molecular graph.

Only the discrete input indices are supplied in place of the dataset loader.
Both the geometry and the force derivative run inside the author's forward.
"""

import math
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import yaml

from enerzyme.models.layers.geometry import radial_distance
from enerzyme.models.mp.graph import GraphContext
from .references import _force_forward, build as _build


def reference(root):
    """Use a local upstream checkout, its initialization and fitted scales."""
    root = Path(root).resolve()
    config = yaml.safe_load((root / "config.yaml").read_text())
    config.update(triplets_only=True, scale_file=str(root / "scaling_factors.json"))
    if config["direct_forces"] or not config["extensive"] or config["cutoff"] != 5.0:
        raise ValueError("Expected the original extensive 5 Å energy configuration.")
    with patch.object(sys, "path", [str(root), *sys.path]):
        from gemnet.model import gemnet
        from gemnet.model.layers import basis_utils

    if Path(gemnet.__file__).resolve() != root / "gemnet/model/gemnet.py":
        raise ImportError("Another gemnet package was imported. Use a fresh process.")
    # NumPy 2 removed the np.math alias. Limit its restoration to basis setup.
    with patch.object(basis_utils, "np", SimpleNamespace(**dict(vars(np), math=math))):
        model = gemnet.GemNet(**config)
    if any(not m.autofit._fitted for m in model.modules() if hasattr(m, "autofit")):
        raise ValueError("Incomplete GemNet-T scaling_factors.json.")
    return model


def build(backend="recipe"):
    return _build("gemnet", backend)


@torch.no_grad()
def match_basis_constants(ref, model):
    """Opt in to a common set of fixed constants on an FP64 comparison copy.

    The publisher embeds float32 roots in symbolic expressions, even after
    double(). Keep both implementations' own differentiable basis evaluation.
    """
    radial, spherical = model.pre_sequence[2], model.pre_sequence[4].basis
    if any(x.dtype != torch.float64 for x in (ref.rbf_basis.frequencies, radial.bessel_weights,
                                              radial.prefactor, spherical.zeros, spherical.normalizer)):
        raise ValueError("Matching GemNet-T basis constants requires float64 on both models.")
    from gemnet.model.layers import basis_utils

    cbf = ref.cbf_basis3
    roots = basis_utils.Jn_zeros(cbf.num_spherical, cbf.num_radial)
    # Recompute on the rounded roots before promoting the table to float64.
    normalizer = np.stack([1 / np.sqrt(0.5 * basis_utils.Jn(row, ell + 1) ** 2)
                           for ell, row in enumerate(roots)])
    spherical.zeros.copy_(torch.from_numpy(roots))
    spherical.normalizer.copy_(torch.from_numpy(normalizer))
    radial.prefactor.fill_(ref.rbf_basis.norm_const)


def _atom(key):
    if key == "layers.0.weight":
        return "dense.weight"
    if key.startswith("layers."):
        _, layer, _, index, weight = key.split(".")
        return f"residuals.{int(layer) - 1}.layers.{index}.{weight}"
    return key.replace("scale_sum", "scale")


def _key(name):
    if name == "rbf_basis.frequencies":
        return "pre_sequence.2.bessel_weights"
    if name == "atom_emb.embeddings.weight":
        return "pre_sequence.3.embedding.weight"
    if name.startswith("out_blocks."):
        _, i, rest = name.split(".", 2)
        if rest == "out_energy.weight":
            return f"post_sequence.0.heads.{i}.weight"
        key = f"head.readouts.{i}." + _atom(rest)
    elif name.startswith("int_blocks."):
        _, i, rest = name.split(".", 2)
        key = f"blocks.{i}.interaction."
        if rest.startswith("trip_interaction."):
            _, layer, suffix = rest.split(".", 2)
            aliases = dict(down_projection="down", up_projection_ca="up_ca", up_projection_ac="up_ac",
                           mlp_cbf="bilinear", scale_cbf_sum="scale_cbf")
            key += f"trip.{aliases.get(layer, layer)}.{suffix}"
        elif rest.startswith("atom_update."):
            key += "edges.atom_update." + _atom(rest.split(".", 1)[1])
        else:
            key += "edges." + rest.replace("dense_mlp", "layers").replace("concat_layer", "concat")
    else:
        key = "embed." + name
    if name.endswith(".scale_factor"):
        return key.replace(".scale_factor", ".scale")
    if name == "mlp_cbf3.weight" or name.endswith(".mlp_cbf.weight"):
        return key
    return key.removesuffix("weight") + "linear.weight"


@torch.no_grad()
def transfer(ref, model):
    """Map unique upstream weights and scales and return the adjoint on gradients."""
    state = model.state_dict(keep_vars=True)
    rows, width = ref.atom_emb.embeddings.weight.shape
    pairs = {}

    def reorder(name, x):
        # The publisher concatenates sender then receiver. The column
        # permutation is self-adjoint and leaves the edge features alone.
        if name == "edge_emb.dense.weight" or name.endswith(".concat_layer.dense.weight"):
            return torch.cat((x[:, width:2 * width], x[:, :width], x[:, 2 * width:]), dim=1)
        return x

    for name, source in ref.named_parameters():
        key = _key(name)
        dest = state[key]
        if name == "atom_emb.embeddings.weight":
            dest.zero_()
            dest = dest[1:rows + 1]  # TUM-DAML uses Z-1, Enerzyme uses Z.
        if dest.shape != source.shape or dest.requires_grad != source.requires_grad or key in pairs:
            raise ValueError(f"Incompatible GemNet-T weight mapping {name} -> {key}")
        dest.copy_(reorder(name, source))
        if source.requires_grad:
            pairs[key] = name
    if pairs.keys() != {k for k, v in model.named_parameters() if v.requires_grad}:
        raise ValueError("Incomplete GemNet-T parameter mapping.")

    def pullback(grads):
        if grads.keys() != pairs.keys() or any(g is None for g in grads.values()):
            raise ValueError("Incomplete GemNet-T gradients.")
        result = {name: reorder(name, grads[key]) for key, name in pairs.items()}
        key = "atom_emb.embeddings.weight"
        result[key] = result[key][1:rows + 1]
        return result

    return pullback


@torch.no_grad()
def _indices(batch):
    x, z, seg = batch["Ra"], batch["Za"], batch["batch_seg"]
    if "offsets" in batch or "cell" in batch:
        raise ValueError("GemNet-T reference supports nonperiodic molecules only.")
    if ((z < 1) | (z > 93)).any():
        raise ValueError("GemNet-T reference requires 1 <= Z <= 93.")
    i, j = batch["idx_i"], batch["idx_j"]
    vec = x[j] - x[i]
    # RangeSeparation applies a strict cutoff even for candidates on the boundary.
    keep = radial_distance(vec) < 5.
    i, j = i[keep], j[keep]
    if (i == j).any() or (seg[i] != seg[j]).any() or (i * len(z) + j).unique().numel() != len(i):
        raise ValueError("Expected distinct directed molecular edges without self loops.")
    graph = GraphContext(i, j, len(z), vec=vec[keep])
    swap = graph.reverse_edge()
    _, undir = torch.minimum(torch.arange(len(i), device=i.device), swap).unique(return_inverse=True)
    edge, other = graph.triplets("receiver", exclude_same_sender=True)
    counts = torch.bincount(edge, minlength=len(i))
    slot = torch.arange(len(edge), device=i.device) - (counts.cumsum(0) - counts)[edge]
    return dict(Z=z, batch_seg=seg, id_a=i, id_c=j, id_undir=undir, id_swap=swap,
                id3_reduce_ca=edge, id3_expand_ba=other, Kidx3=slot)


def prepare(ref, batch, training=False, *, api=False):
    indices = _indices(batch)
    forward = _force_forward(ref, training or api)

    def evaluate(x):
        # The author's forward toggles requires_grad in place on a leaf.
        energy, forces = forward(ref, dict(indices, R=x.detach()))
        return energy.squeeze(-1), forces

    return evaluate
