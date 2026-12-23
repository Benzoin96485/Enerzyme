"""Check live local order layouts and the dependencies of focus operations."""

import math

import torch

from ..aggregate import EnvelopeGated
from ..equivariant.indexing import (
    build_full_inv_rescale, build_m_major_index, build_m_major_l_index, map_degree_idx,
)
from ..equivariant.rotation.wigner_quaternion import WignerDCalculator
from ..equivariant.so2.dynamic import DynamicRadialDegreeMixer
from ..equivariant.so2.focus import FocusSO2Linear
from ..equivariant.sph.gated import FocusLinear, SO3GatedActivation
from ..equivariant.sph.layer_norm import EquivariantDegreeRMSNorm
from ..equivariant.sph.linear import SO3FocusLinear
from .cartesian_symmetry import _table, _tables
from .focus import LITERAL


def _check(valid, name):
    if not valid:
        raise ValueError(f"Unverified focus operation {name}.")


def _order_tables(module, sphere, mode, actual):
    degree, order = sphere.lmax, sphere.mmax
    _table(module.coeff_index_m, torch.as_tensor(build_m_major_index(degree, order)), "coeff_index_m")
    # Constructed in the default dtype, which can differ from the current
    # default after a checkpoint or a model.double() conversion.
    gain = torch.as_tensor(build_full_inv_rescale(degree, order, mode))
    if not actual.is_meta and torch.equal(actual.detach().cpu(), gain.float().to(actual.dtype)):
        gain = gain.float()
    _table(actual, gain, "inv_rescale_full")


def check_frame(pipeline, programs):
    from ..equivariant.rotation.wigner_cg import WignerD

    embed = pipeline.core.embed
    if pipeline.named is None and isinstance(getattr(embed, "rotation", None), WignerD):
        _check(pipeline.spec.get("sphere_backend") == embed.rotation.wigner_type,
               "declared Wigner backend")
    if pipeline.spec.get("sphere_backend") == "recursive":
        from ..equivariant.cg import wigner_3j
        from ..graph import RotationRequest
        from .frame_bounds import _recursive_tables

        sphere = next((p.sphere for p in programs.values() if p.sphere is not None), None)
        if sphere is None or not any(op.kind in ("rotate", "rotate_inv", "rotate_transpose")
                                     for p in programs.values() for op in p.ops):
            return
        layer = embed.rotation if pipeline.named is None else embed.wigner
        _check(type(layer) is WignerD and layer.wigner_type == "recursive"
               and layer.rotation_type == pipeline.spec.get("rotation_type", "quaternion"),
               "recursive frame convention")
        if layer.rotation_type != "polar":
            return
        _check(not {"edge_frame", "project", "_rotation_to_wigner_matrix",
                    "_rotation_to_wigner_matrix_recursive"} & vars(layer).keys(), "polar frame methods")
        if pipeline.named is None:
            expected = RotationRequest(sphere.lmax, layer, sphere.mmax, sphere.edge_sign, "edge_rot_mat")
            for p, block in zip(programs.values(), pipeline.core.blocks, strict=True):
                if any(op.kind in ("rotate", "rotate_inv", "rotate_transpose") for op in p.ops):
                    _check(type(block.frame) is RotationRequest and block.frame == expected, "recursive polar frame")
        tables, _ = _recursive_tables(layer, sphere.lmax, sphere.mmax)
        for degree, table in tables.items():
            expected = wigner_3j(1, degree-1, degree, dtype=torch.float64, device="cpu")
            if not table.is_meta and torch.equal(table.detach().cpu(), expected.float().to(table.dtype)):
                expected = expected.float()
            _table(table, expected, f"recursive polar CG_{degree}")
        return
    if pipeline.spec.get("sphere_backend") == "polar":
        from .polar import PolarRequest

        if pipeline.named is not None:
            from .polar_symmetry import check_named

            return check_named(pipeline, programs)
        frames = [getattr(block, "frame", None)
                  for program, block in zip(programs.values(), pipeline.core.blocks, strict=True)
                  if any(op.kind in ("rotate", "rotate_inv", "rotate_transpose") for op in program.ops)]
        if not frames:
            return
        sphere = next(p.sphere for p in programs.values() if p.sphere is not None)
        frame = PolarRequest(sphere.lmax, embed.rotation, sphere.mmax, sphere.edge_sign)
        if any(type(r) is not PolarRequest or r != frame for r in frames):
            raise ValueError("Inconsistent polar frame or signed bond convention.")
        rows = [degree * (degree + 1) + k for m in range(sphere.mmax + 1)
                for k in ((m, -m) if m else (0,)) for degree in range(m, sphere.lmax + 1)]
        _table(frame.backend.rows, torch.tensor(rows), "polar signed orders")
        return
    if pipeline.spec.get("sphere_backend") != "quaternion":
        _check(not isinstance(getattr(embed, "rotation", None), WignerDCalculator), "quaternion backend")
        return
    sphere = next((p.sphere for p in programs.values() if p.sphere is not None), None)
    if sphere is None:
        return
    frame = embed.rotation if pipeline.named is None else embed.wigner_calc
    _check(type(frame) is WignerDCalculator and frame.lmax == sphere.lmax and frame.eps == 1e-7
           and not {"forward", "cartesian_frame", "forward_zonal"} & vars(frame).keys(), "quaternion frame")
    expected = WignerDCalculator(sphere.lmax)
    if sphere.lmax == 2:
        # A round trip through model.float().double() also touches
        # nonpersistent buffers. Admit precisely this rounding pattern.
        cg, low = frame._quadrupole_cg, expected._quadrupole_cg.float()
        if not cg.is_meta and torch.equal(cg.detach().cpu(), low.to(cg.dtype)):
            expected._quadrupole_cg = low
    _tables(frame, expected)
    mode = pipeline.spec.get("inverse_rescale", "retained")
    if pipeline.named is None:
        _order_tables(frame, sphere, mode, frame.inv_rescale_full)
        return
    from ...dpa4.so2 import SO2Convolution

    for block in pipeline.core.blocks:
        conv = block.module.so2_conv
        _check(type(conv) is SO2Convolution and conv.inverse_rescale == mode
               and (conv.lmax, conv.mmax) == (sphere.lmax, sphere.mmax), "inverse_rescale")
        _order_tables(conv, sphere, mode, conv.inverse_gain)
        degrees = torch.as_tensor(build_m_major_l_index(sphere.lmax, sphere.mmax))
        _table(conv.degree_index_m, degrees, "degree_index_m")


def _attention(program, op, owner, path, inline):
    from .lower_v2 import _FocusWeights

    if inline:
        layer = aggregate = owner.get_submodule(path)
        _check(type(layer) is _FocusWeights, op.name)
    else:
        from ...dpa4.so2 import SO2Convolution

        layer = owner.get_submodule(path.rpartition(".")[0])
        aggregate = layer.aggregate
        _check(type(layer) is SO2Convolution and type(aggregate) is EnvelopeGated, op.name)
    streams = op.literal["focus"]
    width = program.ports[op.inputs[0]].width
    _check(layer.z_bias.shape == (streams, width // streams) and 0 < layer.eps == op.literal["eps"] < math.inf
           and not {"forward", "weights", "_weights", "_native_weights"} & vars(aggregate).keys(), op.name)


def _mixer(program, op, layer):
    sphere = program.sphere
    size = sum((sphere.lmax + 1 - m)**2 for m in range(sphere.mmax + 1))
    _check(type(layer) is DynamicRadialDegreeMixer and layer.mode == op.literal["mode"]
           and layer.rank == op.literal["rank"] and layer.channels == program.ports[op.inputs[0]].width
           and (layer.lmax, layer.mmax, layer.reduced_dim) == (sphere.lmax, sphere.mmax, sphere.local_size)
           and layer.input_dim == (sphere.lmax + 1) * layer.channels
           and layer.degree_kernel_size == size
           and not {"_mix_m0", "_mix_rank_compact", "_scatter_degree_kernel", "_scatter_rank_kernel",
                    "_scatter_channel_kernel"} & vars(layer).keys(), op.name)
    channels = 1 if layer.mode == "degree" else layer.rank or layer.channels
    _check(layer.weight.shape == (layer.input_dim, size * channels), op.name)
    if layer.mode == "degree_channel" and layer.rank:
        _check(layer.channel_basis.shape == (layer.rank, layer.channels), op.name)
    compact, dense = DynamicRadialDegreeMixer._build_dense_scatter_indices(layer)
    _table(layer.kernel_compact_index, torch.as_tensor(compact), "kernel_compact_index")
    _table(layer.kernel_dense_index, torch.as_tensor(dense), "kernel_dense_index")


def _focus(sphere, op, layer, inline):
    opt = op.literal
    degree, order = sphere.lmax, sphere.mmax if opt["local"] else None
    streams, width = opt["focus"], opt["channels"]
    _check((layer.lmax, layer.n_focus) == (degree, streams), op.name)
    if op.kind == "degree_rms":
        _check((layer.mmax, layer.channels) == (order, width) and 0 < layer.eps == opt["eps"] < math.inf
               and not {"_normalize", "_native_normalize"} & vars(layer).keys(), op.name)
        _tables(layer, EquivariantDegreeRMSNorm(degree, width, streams, eps=opt["eps"], mmax=order))
    elif op.kind == "focus_gate":
        layout = "fndc" if not inline and opt["local"] else "ndfc"
        _check(type(layer) is SO3GatedActivation and (layer.mmax, layer.channels) == (order, width)
               and layer.layout == layout and (not degree or type(layer.gate_linear) is FocusLinear), op.name)
        rows = map_degree_idx(degree) if order is None else build_m_major_l_index(degree, order)
        _table(layer.expand_index, torch.as_tensor(rows[1:] - 1, dtype=torch.long), "expand_index")
    else:
        out = opt["out_channels"]
        _check((layer.in_channels, layer.out_channels) == (width, out), op.name)
        if op.kind == "focus_so2_linear":
            _check(type(layer) is FocusSO2Linear and layer.mmax == order and len(layer.weight_m) == order
                   and layer.weight_m0.shape == (streams, (degree + 1) * width, (degree + 1) * out), op.name)
            for m, weight in enumerate(layer.weight_m, 1):
                rows = degree + 1 - m
                _check(weight.shape == (streams, rows * width, 2 * rows * out), op.name)
        elif op.kind == "focus_so3_linear":
            _check(type(layer) is SO3FocusLinear and layer.weight.shape == (degree + 1, width, streams * out), op.name)
            _table(layer.expand_index, torch.as_tensor(map_degree_idx(degree), dtype=torch.long), "expand_index")
        else:
            raise ValueError(f"No focus contract for {op.kind}.")


def _ops(program):
    return [op for op in program.ops if (op.kind in LITERAL and op.kind != "scalar_vector_gram")
            or (op.kind == "attention" and (op.literal or {}).get("normalization") == "dpa4")]


def check(program, owner, paths=None):
    for op in _ops(program):
        inline = paths is None
        path = "op_" + op.name.lstrip("_") if inline else paths[op.name]
        if op.kind == "attention":
            _attention(program, op, owner, path, inline)
            continue
        layer = owner.get_submodule(path)
        _check("forward" not in vars(layer), op.name)
        if op.kind == "dynamic_degree_mix":
            _mixer(program, op, layer)
        else:
            _focus(program.sphere, op, layer, inline)


def check_named(program, pipeline, name):
    if not _ops(program):
        return
    owners = pipeline.owners[pipeline.spec["schedule"].index(name)]
    _check(owners, name)
    for path in owners:
        paths = (pipeline.binding["head_bindings"] if path == "head" else pipeline.binding["bindings"][name])
        check(program, pipeline.core.get_submodule(path), paths)
