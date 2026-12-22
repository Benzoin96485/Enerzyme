"""Check the live fixed tensors behind Cartesian contractions and their pullbacks."""

import torch
from torch import nn

from ..basis.cartesian import CartesianAngularBasis
from ..equivariant.body_order import InvariantSymmetrizer, PathMix
from ..nn.shell import RadialChannelMix, ShellDecay, ShellFilter, ShellScale


def _require(valid, label):
    if not valid:
        raise ValueError(f"Unverified map or table {label}.")


def _table(actual, reference, name):
    valid = (isinstance(actual, torch.Tensor) and not actual.requires_grad and not actual.is_meta
             and actual.layout == torch.strided and actual.shape == reference.shape)
    if valid and reference.is_floating_point():
        valid = actual.is_floating_point()
        reference = reference.to(actual.dtype)
    _require(valid and actual.dtype == reference.dtype and torch.equal(actual.detach().cpu(), reference), name)


def _tables(module, reference):
    _require(type(module) is type(reference), type(reference).__name__)
    for key, table in reference.named_buffers():
        _table(getattr(module, key), table, key)


def _invariants(module, degree, order):
    expected = InvariantSymmetrizer(degree, order)
    _tables(module, expected)
    _require(module._orders == expected._orders and module.n_invariants == expected.n_invariants
             and all(getattr(module, f"n_slots_{n}") == getattr(expected, f"n_slots_{n}")
                     for n in expected._orders), "invariant slots")


def _shell_filter(layer, basis, raw, radial, channels, cls):
    _require(type(layer) is cls and layer.weight.shape == (basis.lmax + 1, raw, radial, channels)
             and (layer.n_raw, layer.n_radial, layer.n_channels) == (raw, radial, channels), "shell filter")
    _table(layer.shells, basis.shells, "shells")


def camp_radial(layer):
    """The first pair bank owns a single shared expansion before the biased path MLPs."""
    from ...layers.camp_radial import _PairProjection
    from ..basis.radial import SpeciesPairChebyshev

    if (not layer.banks or len(layer.banks) != len(layer.path_counts) or "_species" in vars(layer)
            or type(layer.switch_width) not in (float, int) or not 0 <= layer.switch_width <= layer.cutoff_sr
            or layer._input_fields != {"Za", "Dij_sr", "idx_i_sr", "idx_j_sr"}
            or layer.num_rbf != layer.dim_embedding * sum(layer.path_counts)):
        return False
    shape = (layer.n_species, layer.n_species, layer.dim_embedding, layer.max_chebyshev_degree + 1)
    for bank, count in zip(layer.banks, layer.path_counts):
        if type(bank) is not _PairProjection or len(bank.paths) != count:
            return False
        radial = bank.radial
        if (type(radial) is not SpeciesPairChebyshev or radial.coeff.shape != shape
                or radial.degree != layer.max_chebyshev_degree or radial.cutoff != layer.cutoff_sr
                or radial.envelope_p != layer.envelope_p or {"expand_distances", "project"} & vars(radial).keys()):
            return False
        if any(type(path) is not nn.Sequential or any(type(m) not in (nn.Linear, nn.SiLU) for m in path)
               for path in bank.paths):
            return False
    return True


def _orbitals(embed, shape):
    from ...reann.blocks import OrbitalEmbed
    from ...reann.density import angular_momentum_index, packed_power_tables

    count, degrees, raw, width = shape
    _require(type(embed) is OrbitalEmbed and embed.lmax == degrees - 1, "orbital degree")
    _table(embed.l_of_channel, angular_momentum_index(embed.lmax), "l_of_channel")
    if embed.hyper.ndim == 3:
        _require(count == 1 and embed.hyper.shape == (degrees, raw, width), "shared orbital bank")
    else:
        _require(embed.hyper.shape == tuple(shape), "orbital banks")
        names = ("representatives", "multiplicities", "packed_shells")
        for name, table in zip(names, packed_power_tables(embed.lmax)):
            _table(getattr(embed, name), table, name)


def _density(core, opt):
    from ...cace.blocks import CACEBlock, CACEEmbed
    from ...cace.interaction import _BchiGate

    degree, radial, order = opt
    embed = core.embed
    _require(type(embed) is CACEEmbed and not {"_edge_basis", "_window"} & vars(embed).keys(), "density basis")
    basis = CartesianAngularBasis(degree)
    _tables(embed.angular, basis)
    _require(embed.angular.lmax == degree and radial == embed.n_radial, "density dimensions")
    _shell_filter(embed.mix, basis, embed.num_rbf, radial, embed.n_channels, RadialChannelMix)
    _invariants(embed.symmetrizer, degree, order)
    for block in core.blocks:
        _require(type(block) is CACEBlock and block.mix is embed.mix and block.symmetrizer is embed.symmetrizer
                 and "_scale_shells" not in vars(block), "shared density maps")
        _table(block.shells, basis.shells, "shells")
        if "b" in block.kinds:
            _require(type(block.gate) is _BchiGate and "angular_weight" not in vars(block.gate), "shell gate")
            _table(block.gate.l_index, basis.l_index, "gate.l_index")
        for kind, names in (("a", ("inv_r0", "prefactor")), ("memory", ("memory_coef",))):
            if kind in block.kinds:
                for key in names:
                    _require(getattr(block, key).shape == (degree + 1, radial, embed.n_channels), key)


def check_named(program, pipeline, name):
    seen = set()
    for op in program.ops:
        if op.kind == "equilibrate_charge":
            from ...tensornet.charge import TensorChargeHead

            mode = (op.literal or {}).get("mode", "legacy")
            stages = (pipeline.core.embed, *pipeline.core.blocks)
            _require(all(type(stage.charge_head) is TensorChargeHead and stage.charge_head.charge_balance == mode
                         for stage in stages), "TensorNet2 charge_balance")
        elif op.kind == "power_filter":
            _orbitals(pipeline.core.embed, op.literal)
        elif op.kind == "density_invariants" and tuple(op.literal) not in seen:
            _density(pipeline.core, op.literal)
            seen.add(tuple(op.literal))
        elif op.kind == "cartesian_path_mix":
            from ...camp.moment import CAMPEmbed, CAMPLayer

            index = pipeline.spec["schedule"].index(name)
            path = pipeline.binding["bindings"][name][op.name]
            for owner in pipeline.owners[index]:
                block = pipeline.core.get_submodule(owner)
                embed = pipeline.core.embed
                _require(type(embed) is CAMPEmbed and type(block) is CAMPLayer
                         and embed.max_rank == block.atomic.max_v, "Cartesian dyads")
                layer = block.get_submodule(path)
                _require(type(layer) is PathMix and layer.weight.shape ==
                         (op.literal, program.ports[op.name].width), op.name)


def check_inline(program, fn):
    from ..nn.activation import ReluLike, ShiftedSoftplus, Swish, TanhLike
    from ..nn.norm import DensityNormalize
    from .cartesian_moments import _PackedPathMix
    from .density import _ShellGate
    from .powers import _PowerFilter, _Powers

    for op in program.ops:
        kind, opt = op.kind, op.literal
        if kind not in ("cartesian_powers", "symmetric_powers", "power_filter", "cartesian_path_mix",
                        "tempered", "cartesian_basis", "density_invariants", "density_normalize", "shell_filter", "shell_gate",
                        "gated_density_product", "shell_scale", "shell_decay"):
            continue
        label = opt.get("share", op.name) if kind == "tempered" else op.name
        layer = fn.get_submodule("op_" + label.lstrip("_"))
        width = program.ports[op.name].width
        if kind in ("cartesian_powers", "symmetric_powers"):
            _require(type(layer) is _Powers and layer.degree == opt, op.name)
            if kind == "symmetric_powers":
                _tables(layer, _Powers(opt))
        elif kind == "power_filter":
            _require(type(layer) is _PowerFilter and layer.weight.shape == tuple(opt), op.name)
        elif kind == "tempered":
            types = dict(relu_like=ReluLike, tanh_like=TanhLike, swish=Swish, shifted_softplus=ShiftedSoftplus)
            _require(type(layer) in types.values() and ("kind" not in opt or type(layer) is types[opt["kind"]]),
                     op.name)
        elif kind == "density_normalize":
            _require(type(layer) is DensityNormalize and layer.alpha.ndim == layer.beta.ndim == 0, op.name)
        elif kind == "cartesian_path_mix":
            _require(type(layer) is _PackedPathMix and layer.weight.shape == (opt, width), op.name)
        elif kind == "cartesian_basis":
            _tables(layer, CartesianAngularBasis(opt))
            _require(layer.lmax == opt, op.name)
        elif kind == "density_invariants":
            _invariants(layer, opt[0], opt[2])
        elif kind == "shell_filter":
            degree, raw, radial = opt
            _shell_filter(layer, CartesianAngularBasis(degree), raw, radial,
                          program.ports[op.inputs[0]].width, ShellFilter)
        else:
            degree, radial = opt[:2]
            if kind in ("shell_gate", "gated_density_product"):
                _require(type(layer) is _ShellGate and layer.radial == radial and "before_product" not in vars(layer),
                         op.name)
            else:
                cls = ShellDecay if kind == "shell_decay" else ShellScale
                keys = ("inv_r0", "prefactor") if kind == "shell_decay" else ("weight",)
                _require(type(layer) is cls and all(getattr(layer, k).shape == (degree + 1, radial, width)
                                                    for k in keys), op.name)
            _table(layer.shell, CartesianAngularBasis(degree).l_index, "shell")
