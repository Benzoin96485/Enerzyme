"""Live scalar providers, Cartesian moment tables and normalized descriptor maps."""

import math

import torch
from torch import nn

from ... import layers as L
from ...dpa4c.defaults import DISTANCE_EPS, ENVELOPE_EXPONENT
from ..basis.envelope import C3CutoffEnvelope
from ..basis.radial import BesselC3RadialBasis
from ..nn.activation import SCALAR_ACTIVATION_REGISTER
from ..nn.descriptor import DescriptorCalibration
from ..nn.element_experts import ElementMLP
from ..nn.radial_mlp import RadialMLP
from .cartesian_symmetry import _require, _table, _tables
from .descriptor import _Gaunt, _Gram, _VectorTensor
from .stf import _SpeciesBank, _STFProduct


def _window(window, cutoff, order):
    if type(window) is not C3CutoffEnvelope or window.rcut != cutoff or window.p != order:
        return False
    coeff = window.series_coefficients
    if coeff.is_meta or coeff.requires_grad or coeff.shape != (order,):
        return False
    return coeff.detach().cpu().tolist() == [float(math.comb(i + 3, 3)) for i in range(order)]


def radial_contract(layer):
    if type(layer) is L.DPA3RadialLayer:
        return (layer._input_fields == {"atom_embedding", "Dij_sr"} and "_switch" not in vars(layer)
                and type(layer.edge_embed) is nn.Linear and layer.edge_embed.in_features == 1
                and layer.num_rbf == 4 + layer.edge_embed.out_features
                and layer.act in SCALAR_ACTIVATION_REGISTER.values()
                and 0 <= layer.a_rcut_smth < layer.a_rcut <= layer.e_rcut + 1.e-8
                and 0 <= layer.e_rcut_smth < layer.e_rcut < math.inf
                and layer.switch in ("polynomial", "exponential")
                and (layer.switch != "exponential" or min(layer.e_rcut_smth, layer.a_rcut_smth) > 0)
                and 0 < layer.switch_decay < math.inf and 0 <= layer.env_protection < math.inf
                and 0 < layer.stat_std < math.inf)
    if type(layer) is L.HyFFRadialLayer:
        from ...hyff.common import RadialBasis

        basis = layer.basis
        return (layer._input_fields == {"Dij_sr"} and type(basis) is RadialBasis
                and basis.offset.shape == (layer.num_rbf,) and not basis.preserve_shape
                and 0 < basis.cutoff == layer.basis_cutoff <= layer.cutoff_sr
                and basis.clamped == (layer.family in ("pro", "flash")) and basis.cosine == (layer.family != "pro"))
    if type(layer) is L.DPA4ProjectionLayer:
        mlp = layer.radial_feat_mlp
        return (layer._input_fields == {"rbf"} and type(mlp) is RadialMLP and mlp.offset is None
                and type(mlp.net) is nn.Sequential and tuple(map(type, mlp.net)) == (nn.Linear, nn.SiLU, nn.Linear)
                and mlp.net[0].in_features == layer.num_rbf
                and mlp.net[-1].out_features == (layer.lmax + 1) * layer.channels)
    basis = layer.radial_basis
    if not (layer._input_fields == {"vij_sr", "atom_embedding"} and type(basis) is BesselC3RadialBasis
            and basis.basis_type in ("bessel", "gaussian") and basis.freqs.shape == (1, basis.n_radial)
            and 0 < basis.rcut == layer.cutoff_sr < math.inf):
        return False
    if type(layer) is L.DPA4RadialLayer:
        width, family, order = layer._bound
        return (basis.apply_envelope and basis.n_radial == layer.num_rbf == width and basis.basis_type == family.lower()
                and _window(basis.envelope, basis.rcut, order + 2) and _window(layer.envelope, basis.rcut, order))
    from ...dpa4c.radial import RadialAmplitude

    radial = layer.radial
    return (not basis.apply_envelope and _window(basis.envelope, basis.rcut, ENVELOPE_EXPONENT)
            and type(radial) is RadialAmplitude and type(radial.in_proj) is type(radial.out_proj) is nn.Linear
            and radial.in_proj.in_features == layer.n_radial == basis.n_radial
            and radial.out_proj.out_features == layer.channels and layer.num_rbf == layer.channels + layer.radial_modes
            and ((not layer.radial_modes and radial.mode_head is None)
                 or (type(radial.mode_head) is nn.Linear and radial.mode_head.out_features == layer.radial_modes)))


def radial_options(layer):
    if type(layer) is L.DPA3RadialLayer:
        return dict(edge=[layer.e_rcut_smth, layer.e_rcut], angle=[layer.a_rcut_smth, layer.a_rcut],
                    switch=layer.switch, decay=layer.switch_decay, protection=layer.env_protection,
                    scale=layer.stat_std, distance_seed=layer.edge_init_use_dist)
    if type(layer) is L.HyFFRadialLayer:
        return dict(cutoff=layer.basis_cutoff, bridge=layer.basis.clamped, cosine=layer.basis.cosine)
    basis = layer.radial_basis
    return dict(basis=basis.basis_type, cutoff=basis.rcut, window_in_basis=basis.apply_envelope,
                epsilon=DISTANCE_EPS if type(layer) is L.DPA4CRadialLayer else 1.e-7,
                window_order=basis.envelope.p, attention_order=layer.envelope.p if basis.apply_envelope else None)


def _calibration(module, width, channels, cls=DescriptorCalibration):
    _require(type(module) is cls and module.channels == channels and module.dim_feature_out == width,
             "descriptor calibration dimensions")
    for name in ("calib_mean", "calib_scale"):
        data = getattr(module, name)
        _require(data.shape == (width,) and data.is_floating_point() and not data.requires_grad and not data.is_meta
                 and torch.isfinite(data).all() and (name != "calib_scale" or (data != 0).all()), name)


def _probe(layer, width, rank):
    # Orthonormality is only an initialization choice. Arbitrary trained
    # channel matrices commute with the action, a component bias does not.
    _require(type(layer) is nn.Identity if width == rank else
             type(layer) is nn.Linear and layer.bias is None and layer.weight.shape == (rank, width), "channel probe")


def _descriptor(block, degree):
    from ...dpa4c.blocks import DPA4CBlock
    from ...dpa4c.geometry import degree_offsets, derive_bispectrum_ranks, derive_degree_channels
    from ...dpa4c.readout import InvariantReadout
    from ..equivariant.gaunt import enumerate_degree_triples

    _require(type(block) is DPA4CBlock and block.lmax == degree and not {"_moments", "raw_descriptor"} & vars(block).keys(),
             "moment provider")
    readout = block.readout
    widths = derive_degree_channels(block.channels, degree)
    ranks = derive_bispectrum_ranks(widths)
    triples = enumerate_degree_triples(degree)
    _require(type(readout) is InvariantReadout and block.degree_channels == readout.degree_channels == widths
             and readout.offsets == degree_offsets(widths) and readout.triples == triples and readout.ranks == ranks
             and not {"_grams", "_split", "_bispectrum"} & vars(readout).keys(), "descriptor layout")
    _require(len(readout.alignment) == min(2, degree) and len(readout.probes) == degree, "descriptor projections")
    for layer in readout.alignment:
        _require(type(layer) is nn.Linear and layer.bias is None, "moment alignment")
    for layer, width, rank in zip(readout.probes, widths[1:], ranks):
        _probe(layer, width, rank)
    # Reconstruct only constant tables, without initializing a model or
    # drawing a random orthonormal probe. Check the live slice boundaries.
    grams = [_Gram(width) for width in widths[1:]]
    cubics = [_Gaunt(triple, ranks) for triple in triples]
    for name, parts, offsets in (
        ("gram_index", [g.index for g in grams], readout.gram_offsets),
        ("gram_offdiag", [g.offdiag for g in grams], readout.gram_offsets),
        ("probe_index", [c.index for c in cubics], readout.probe_offsets),
        ("probe_scale", [c.scale for c in cubics], readout.probe_offsets),
        ("coupling", [c.coupling.flatten() for c in cubics], readout.coupling_offsets),
    ):
        positions = [0]
        for part in parts:
            positions.append(positions[-1] + part.numel())
        _require(tuple(positions) == offsets, name + " offsets")
        _table(getattr(readout, name), torch.cat(parts), name)


def _bank(layer, opt, *, inline):
    cls = _SpeciesBank if inline and "atomic_numbers" in opt else ElementMLP
    count = opt["count"] if "count" in opt else len(opt["atomic_numbers"])
    hidden = opt["hidden"]
    _require(type(layer) is cls, "species bank")
    if "condition" in opt:
        _require(type(layer.condition) is nn.Linear and layer.condition.in_features == opt["condition"],
                 "species conditioning")
        rank = layer.condition.out_features
        _require(layer.down.shape == (count, rank, opt["inputs"]) and layer.up.shape == (count, opt["outputs"], rank)
                 and layer.first.shape == (count, 2 * hidden, rank)
                 and layer.second.shape == (count, rank, hidden), "conditioned species bank")
    else:
        _require(layer.condition is None and layer.first.shape == (count, hidden, opt["inputs"])
                 and layer.second.shape == (count, opt["outputs"], hidden), "species bank dimensions")


_STF = ("stf_outer", "stf_apply", "stf_trace_cube")


def check_named(program, pipeline, name):
    from ...dpa4c.blocks import DPA4CHead
    from ...hyff.cartesian import CartesianInput
    from ..equivariant.cartesian import packed_l2_to_stf

    core = pipeline.core
    checked_stf = False
    for op in program.ops:
        if op.kind in _STF and not checked_stf:
            _require(type(core.embed) is CartesianInput, "STF provider")
            _table(core.embed.stf, packed_l2_to_stf(torch.eye(5, dtype=torch.float64)), "STF basis")
            checked_stf = True
        if op.kind == "descriptor_calibration":
            _calibration(core.head, program.ports[op.name].width, op.literal, DPA4CHead)
        if op.kind == "cartesian_harmonics":
            _descriptor(core.blocks[0], op.literal["lmax"])
        if op.kind == "species_mlp" and "ops" not in op.literal:
            # A combined source program can use a different bank on
            # every shell. Resolve each instruction on its actual owner.
            layer = pipeline.bound_operand(name, pipeline.spec["schedule"].index(name), op)
            _bank(layer, op.literal, inline=False)


def check_inline(program, fn):
    for op in program.ops:
        kind, opt = op.kind, op.literal
        if kind in ("irreps_norm", "irreps_shifted_layer_norm"):
            from .packed_symmetry import inline

            inline(op, program, fn.get_submodule("op_" + op.name.lstrip("_")))
            continue
        if kind not in (*_STF, "channel_gram", "gaunt_bispectrum", "vector_tensor_invariants",
                        "orthonormal_probe", "descriptor_calibration", "species_mlp"):
            continue
        layer = fn.get_submodule("op_" + op.name.lstrip("_"))
        width = program.ports[op.inputs[0]].width
        if kind in _STF:
            _require(type(layer) is _STFProduct and layer.kind == kind and layer.shared == (width == 1), op.name)
            _tables(layer, _STFProduct(kind, width == 1))
        elif kind == "species_mlp":
            if "ops" not in opt:
                _bank(layer, opt, inline=True)
        elif kind == "descriptor_calibration":
            _calibration(layer, width, opt)
        elif kind == "orthonormal_probe":
            _probe(layer, width, opt)
        elif kind == "channel_gram":
            _tables(layer, _Gram(width))
        elif kind == "gaunt_bispectrum":
            _tables(layer, _Gaunt(*opt))
        elif kind == "vector_tensor_invariants":
            _tables(layer, _VectorTensor((1, 1, 2), opt))
