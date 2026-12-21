"""Live checks for channel-wise, sparse and grouped equivariant products."""

from collections import Counter
import math

import torch
from e3nn import o3
from torch import nn

from ... import layers as L
from ..equivariant.cg import coupling_paths, exchange_groups, pair_groups, tower_paths, wigner_3j
from ..equivariant.degree_blocks import cg_scale
from ..equivariant.e3nn.channel_product import ChannelTensorProduct, WeightedSphericalChannels, channel_paths
from ..equivariant.product_ladder import DegreeMix, SparseCGProduct
from ..nn.mlp import VariancePreservingMLP
from ..nn.species_linear import SpeciesChannelLinear
from .cartesian_symmetry import _table
from .irreps import _layout
from .ladder import _dimensions


def _check(valid, label):
    if not valid:
        raise ValueError(f"Unverified coupling or map at {label}.")


def _linear(layer, width, out, *, bias=True):
    return (type(layer) is nn.Linear and layer.weight.shape == (out, width)
            and (layer.bias is not None) == bias)


def layer_contract(layer):
    if type(layer) is L.PairChemicalRadialLayer:
        width = layer.dim_edge
        return (layer._input_fields == {"Za", "rbf", "idx_i_sr", "idx_j_sr"}
                and all(type(emb) is nn.Embedding and emb.max_norm is None
                        and emb.weight.shape == (layer.max_Za + 1, width // 2)
                        for emb in (layer.center, layer.neighbor))
                and type(layer.basis) is VariancePreservingMLP and type(layer.basis.net) is nn.Sequential
                and len(layer.basis.net) == 1 and _linear(layer.basis.net[0], layer.num_rbf, width, bias=False))
    if type(layer) is L.EdgeEnergyReduceLayer:
        return (layer._input_fields == {"Eij", "idx_i_sr", "Za"} and type(layer.pair_symmetry) is bool
                and 0 < layer.avg_num_neighbors < math.inf and layer.accumulation_precision in ("native", "float64"))
    if type(layer) is L.EdgeReadout:
        return layer._input_fields == {"edge_feature"} and "_scalar_atom_feature" not in vars(layer)
    if type(layer) is L.GRACERadialLayer:
        if not (layer._input_fields == {"Dij_sr"} and layer.basis in ("chebyshev", "sbessel")
                and 0 < layer.cutoff_sr < math.inf and layer.n_basis >= 1 and layer.cutoff_order >= 1
                and sum(layer.widths) == layer.num_rbf and len(layer.networks) == len(layer.widths) > 0):
            return False
        hidden = layer.hidden
        for net, width in zip(layer.networks, layer.widths):
            if hidden == 0:
                if not _linear(net, layer.n_basis, width):
                    return False
            elif not (type(net) is nn.Sequential and len(net) == 5
                      and type(net[1]) is type(net[3]) is {"silu": nn.SiLU, "tanh": nn.Tanh}.get(layer.activation)
                      and _linear(net[0], layer.n_basis, hidden) and _linear(net[2], hidden, hidden)
                      and _linear(net[4], hidden, width)):
                return False
        return True
    if type(layer) is L.GRACEEnergyReadout:
        n = layer.n_densities
        if not (layer._input_fields == {"atom_feature", "Za"} and n > 0 and layer.shift.shape == (layer.max_Za + 1,)):
            return False
        if layer.head == "linear_mlp":
            return (layer.mlp is None if n == 1 else
                    type(layer.mlp) is nn.Sequential and len(layer.mlp) == 3
                    and type(layer.mlp[1]) in (nn.SiLU, nn.Tanh) and type(layer.mlp[0]) is nn.Linear
                    and _linear(layer.mlp[0], n - 1, layer.mlp[0].out_features)
                    and _linear(layer.mlp[2], layer.mlp[0].out_features, 1))
        # The cached exponents, rather than a host copy of a CUDA tensor,
        # select the executable formulas in get_Ea.
        return (layer.head == "finnis_sinclair" and layer.coeff is not None
                and layer.coeff.shape == (n,) and 0 < layer.epsilon < math.inf
                and len(layer._exponents) == n and all(math.isfinite(x) for x in layer._exponents))
    return True


def _cg_table(value, path, key):
    if (not isinstance(value, torch.Tensor) or not value.is_floating_point() or value.is_meta
            or value.layout != torch.strided or value.requires_grad):
        raise ValueError(f"Invalid coupling tensor {key}.")
    # e3nn models constructed in single precision can subsequently be
    # widened. Require exact equality to a known construction in either case.
    actual = value.detach().cpu()
    expected = wigner_3j(*path, dtype=torch.float64, device="cpu")
    _check(any(torch.equal(actual, table.to(actual.dtype)) for table in (expected, expected.float())), key)


def _sparse(layer, op, inputs):
    width, left = _dimensions(inputs[0])
    right, out = _dimensions(inputs[1])[1], op.literal
    paths = tower_paths(left, right, out)
    _check(type(layer) is SparseCGProduct and "_coefficients" not in vars(layer)
           and (layer.channels, layer.lmax_left, layer.lmax_right, layer.Lmax) == (width, left, right, out)
           and tuple(layer.paths) == paths and layer.path_weight.shape == (len(paths),), op.name)
    counts = Counter(k for _, _, k in paths)
    norm = [cg_scale(k) / math.sqrt(counts[k]) for _, _, k in paths]
    _table(layer.path_norm, torch.tensor(norm, dtype=torch.float32), "path_norm")
    direct = tuple((i, None) for i in range(len(paths)))
    exchange = exchange_groups(paths) if left == right else direct
    for layout, entries in (("direct", direct), ("exchange", exchange)):
        groups = layer._shared if layout == "direct" else layer._shared_exchange
        _check(getattr(layer, "_" + layout) == tuple((entry,) for entry in entries)
               and groups == pair_groups(paths, entries), op.name + " " + layout)
    for index, path in enumerate(paths):
        _cg_table(getattr(layer, f"cg_{index}"), path, f"{op.name}.cg_{index}")


def _tensor_product(tp, layouts, paths, label):
    _check((tp.irreps_in1, tp.irreps_in2, tp.irreps_out) == layouts and tp.shared_weights and "forward" not in vars(tp)
           and [(p.i_in1, p.i_in2, p.i_out, p.connection_mode, p.has_weight) for p in tp.instructions] == paths,
           label + " paths")
    # e3nn specializes some scalar and vector products with no Wigner
    # buffer. Check the tables present in the actual generated contraction.
    for key, data in tp.named_buffers():
        name = key.rsplit(".", 1)[-1]
        if name.startswith("_w3j_"):
            _cg_table(data, tuple(map(int, name[5:].split("_"))), key)


def _grouped(layer, op, program, inline):
    from ...freecg.cg import GroupSparseCG, _GroupedTensorProduct

    channels, groups = op.literal
    width = channels // groups
    layouts = o3.Irreps(f"{width}x1o + {width}x2e")
    types = tuple(ir for _, ir in layouts)
    paths = [(i, j, k, "uvw", True) for i, j, k in coupling_paths(types, types, types)]
    _check(type(layer) is GroupSparseCG and "contract" not in vars(layer) and type(layer.tp) is _GroupedTensorProduct
           and (layer.channels, layer.num_groups, layer.width) == (channels, groups, width) and not layer.tp.internal_weights
           and layer.tp_weight.shape == (groups, len(paths) * width**3), op.name)
    _tensor_product(layer.tp, (layouts,) * 3, paths, op.name)
    # The named module rolls once in forward. Its bound block calls
    # contract and emits the roll separately, as does the inline recipe.
    shift = 0 if inline else next((p.literal for p in program.ops
                                  if p.kind == "roll_channels" and p.inputs == (op.name,)), 0)
    _check((layer.offset - shift) % channels == 0, op.name + " roll")


def _verify(program, op, layer, inline):
    kind, opt = op.kind, op.literal
    inputs = [program.ports[key] for key in op.inputs]
    a = inputs[0]
    _check("forward" not in vars(layer), op.name)
    if kind == "sparse_cg":
        _sparse(layer, op, inputs)
    elif kind == "group_sparse_cg":
        _grouped(layer, op, program, inline)
    elif kind == "degree_mix":
        width = _dimensions(a)[0]
        _check(type(layer) is DegreeMix and layer.lmax == opt["lmax"] and len(layer.linears) == layer.lmax + 1
               and layer.normalize == opt.get("normalize", True) and 0 < layer.epsilon == opt.get("epsilon", 1.e-6) < math.inf
               and all(_linear(m, width, opt["width"], bias=False) for m in layer.linears), op.name)
    elif kind == "species_linear":
        _check(type(layer) is SpeciesChannelLinear and layer.weight.shape == (opt["elements"], opt["width"], a.width)
               and (layer.bias is not None) == opt.get("bias", False)
               and (layer.bias is None or layer.bias.shape == (opt["elements"], opt["width"])), op.name)
    elif kind == "weighted_channels":
        source = _layout(a)
        _check(type(layer) is WeightedSphericalChannels and layer.irreps_in == source and layer.mul == opt
               and layer.component_slices == tuple(source.slices()) and layer.weight_numel == inputs[1].width
               and (len(source) == 1 or layer.weight_individual_irreps == (inputs[1].width != opt)), op.name)
    elif kind == "channel_product":
        layouts = tuple(_layout(p) for p in (*inputs, program.ports[op.name]))
        paths = channel_paths(*layouts)
        individual = not isinstance(opt, dict) or opt.get("path_channel_coupling", True)
        _check(type(layer) is ChannelTensorProduct and type(layer.tp) is o3.TensorProduct
               and layer.path_channel_coupling == layer.tp.internal_weights == individual
               and layer.mul == layouts[0][0].mul and layer.num_paths == len(paths)
               and "_shared_channel_weight" not in vars(layer)
               and (layer.tp.weight.numel() == len(paths) * layer.mul if individual
                    else layer.path_weight.shape == (len(paths),)), op.name)
        _tensor_product(layer.tp, layouts, paths, op.name)


_BOUND = {"weighted_channels", "channel_product", "sparse_cg", "degree_mix", "species_linear", "group_sparse_cg"}


def check(program, pipeline, name, index):
    ops = [op for op in program.ops if op.kind in _BOUND]
    if not ops:
        return
    if pipeline.named is None:
        fn = pipeline.core.blocks[index].fn
        for op in ops:
            _verify(program, op, fn.get_submodule("op_" + op.name.lstrip("_")), True)
        return

    core, binding = pipeline.core, pipeline.binding
    # One logical program can span several native interaction blocks.
    if binding.get("interaction_program") == name:
        owners = [(core.blocks[i], binding["bindings"][key])
                  for i, key in zip(binding["bound_blocks"], binding["interaction_ports"], strict=True)]
        owners.extend([(core.embed, binding.get("embedding_bindings", {})),
                       (core.head, binding.get("head_bindings", {}))])
    else:
        owners = [(core.get_submodule(path), binding["bindings"][name]) for path in pipeline.owners[index]]
    for op in ops:
        matches = [owner.get_submodule(paths[op.name]) for owner, paths in owners if op.name in paths]
        _check(len(matches) == 1, op.name + " binding")
        _verify(program, op, matches[0], False)
