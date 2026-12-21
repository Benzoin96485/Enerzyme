"""Typed focus streams on packed spheres, local order blocks and radial kernels."""

from dataclasses import dataclass, replace

import torch

from ..graph import RotationRequest
from .ir import Port, _positive, _require, _width

LITERAL = {
    "scalar_vector_gram": 2,
    "dynamic_degree_mix": 2,
    "focus_so2_linear": 1,
    "focus_so3_linear": 1,
    "focus_gate": 2,
    "degree_rms": 1,
}


def infer(kind, args, opt, channels, sphere):
    a = args[0]
    if kind == "scalar_vector_gram":
        _require(
            a.irrep == "0e" and args[1] == Port(a.domain, "1o", a.width)
            and type(opt) is int and 0 < opt <= a.width,
            "scalar_vector_gram needs matching scalar and vector channels and a valid axis width",
        )
        return [replace(a, width=a.width * opt)], opt
    _require(sphere is not None, f"{kind} requires sphere")
    local = a == Port("edge", "local", a.width, sphere.local_size)
    global_ = a == Port(a.domain, "sphere", a.width, sphere.global_size)
    if kind == "dynamic_degree_mix":
        _require(
            local and args[1] == a and isinstance(opt, dict)
            and set(opt) == {"mode", "rank"} and opt["mode"] in ("degree", "degree_channel")
            and type(opt["rank"]) is int and opt["rank"] >= 0,
            "dynamic_degree_mix needs matching local coefficients, mode and a nonnegative rank",
        )
        return [a], dict(opt)
    _require(local or global_, f"{kind} needs spherical coefficients")
    _require(isinstance(opt, dict), f"{kind} needs focus options")
    streams = opt.get("focus", 1)
    _require(type(streams) is int and streams > 0 and a.width % streams == 0, f"{kind} focus must divide width")
    options = dict(focus=streams, channels=a.width // streams, local=local)
    if kind == "degree_rms":
        _require(set(opt) <= {"focus", "eps"} and _positive(opt.get("eps", 1e-5)), "degree_rms needs positive eps")
        return [a], dict(options, eps=opt.get("eps", 1e-5))
    if kind == "focus_gate":
        _require(set(opt) <= {"focus"} and args[1] == a, "focus_gate needs matching value and gate features")
        return [a], options
    _require(
        (local if kind == "focus_so2_linear" else global_) and "width" in opt
        and set(opt) <= {"focus", "width", "zero"} and type(opt.get("zero", False)) is bool,
        f"{kind} needs {'local' if kind == 'focus_so2_linear' else 'global'} coefficients and output width",
    )
    width = _width(opt["width"], channels)
    _require(width % streams == 0, f"{kind} focus must divide output width")
    return [replace(a, width=width)], dict(options, out_channels=width // streams, zero=opt.get("zero", False))


def _scalar_vector_gram(scalar, vector, axis):
    # Retain only the first axis columns of the channel Gram matrix.
    features = torch.cat((scalar.unsqueeze(1), vector), dim=1)
    return torch.bmm(features.transpose(1, 2), features[:, :, :axis]).flatten(1)


def emit(graph, module, op, inputs, args, sphere, fuse_edges):
    kind, opt = op.kind, op.literal
    if kind == "scalar_vector_gram":
        return graph.call_function(_scalar_vector_gram, (*inputs, opt))
    if kind == "dynamic_degree_mix":
        from ..equivariant.so2.dynamic import DynamicRadialDegreeMixer

        # The shared mixer reads only m=0 rows of its second operand.
        return module(lambda: DynamicRadialDegreeMixer(sphere.lmax, sphere.mmax, args[0].width, **opt), *inputs)

    count, width = opt["focus"], opt["channels"]
    mmax = sphere.mmax if opt["local"] else None

    def factory():
        if kind == "degree_rms":
            from ..equivariant.sph.layer_norm import EquivariantDegreeRMSNorm

            return EquivariantDegreeRMSNorm(sphere.lmax, width, count, eps=opt["eps"], mmax=mmax)
        if kind == "focus_gate":
            from ..equivariant.sph.gated import SO3GatedActivation

            return SO3GatedActivation(sphere.lmax, width, count, mmax=mmax)
        if kind == "focus_so2_linear":
            from ..equivariant.so2.focus import FocusSO2Linear

            layer = FocusSO2Linear(sphere.lmax, mmax, width, opt["out_channels"], count, pack=fuse_edges)
            if opt["zero"]:
                for weight in layer.parameters():
                    torch.nn.init.zeros_(weight)
            return layer
        from ..equivariant.sph.linear import SO3FocusLinear

        return SO3FocusLinear(sphere.lmax, width, opt["out_channels"], count, init_std=0.0 if opt["zero"] else None)

    # Recipe channels group contiguous streams, while the shared SO(2)
    # primitive contracts independent linear maps on its leading axis.
    features = [graph.call_method("unflatten", (x, -1, (count, width))) for x in inputs]
    if kind == "focus_so2_linear":
        x = graph.call_method("permute", (features[0], 2, 0, 1, 3))
        out = module(factory, x)
        out = graph.call_method("permute", (out, 1, 2, 0, 3))
    else:
        out = module(factory, *features)
    return graph.call_method("flatten", (out, -2))


@dataclass(frozen=True)
class QuaternionRequest(RotationRequest):
    """One random axial roll per edge and forward, shared by all scheduled blocks."""

    swap: bool = False

    def prepare(self, ctx):
        def build():
            from ..equivariant.rotation.wigner_quaternion import quaternion_edge_frame

            vector, length = frame_inputs(ctx, self.swap)
            vector = -vector if self.edge_sign == -1 else vector
            rotation, _, _ = quaternion_edge_frame(vector, length, self.backend, random_gamma=True)
            # Focus maps consume (-m,+m) pairs. The selected gain acts
            # in global coordinates. The unscaled transpose seeds GIE.
            local = rotation.index_select(1, self.backend.coeff_index_m)
            return local, local.transpose(1, 2) * self.backend.inv_rescale_full[None, :, None]

        return ctx.cached(("recipe_quaternion", self.backend), build)


def frame_inputs(ctx, swap):
    if ctx.key == ():
        vector = ctx.inputs.get("edge_frame_vector")
        if vector is not None:
            return (-vector if swap else vector), ctx.inputs.get("smooth_edge_length")
    return ctx.vec, None


def quaternion_request(sphere, swap, inverse_rescale="retained"):
    from ..equivariant.indexing import build_full_inv_rescale, build_m_major_index
    from ..equivariant.rotation.wigner_quaternion import WignerDCalculator

    lmax, mmax = sphere.lmax, sphere.mmax
    calc = WignerDCalculator(lmax)
    calc.register_buffer("coeff_index_m", torch.from_numpy(build_m_major_index(lmax, mmax)), persistent=False)
    gain = torch.tensor(build_full_inv_rescale(lmax, mmax, inverse_rescale), dtype=torch.get_default_dtype())
    calc.register_buffer("inv_rescale_full", gain, persistent=False)
    return QuaternionRequest(lmax, calc, mmax, sphere.edge_sign, swap=swap)
