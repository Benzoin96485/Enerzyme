"""Typed order blocks in the bond frame and pointwise maps on an S² grid."""

from dataclasses import replace
import operator

import torch
from torch import nn

from ..equivariant.so2.utils import combine_complex_pair, order_block_sizes
from .ir import Port, _require


def _orders(sphere, width):
    # For m>0, keep the two signs on a separate axis. Channel maps then
    # have exactly the same weights on both components of a complex pair.
    return [
        Port("edge", f"order:{m}" if m else "0e", (sphere.lmax + 1 - m) * width, 2 if m else None)
        for m in range(sphere.mmax + 1)
    ]


def infer(kind, args, opt, sphere):
    a = args[0]
    if kind == "sphere_seed":
        _require(a.irrep == "0e", "sphere_seed requires scalar features")
        return [replace(a, irrep="sphere", coefficients=sphere.global_size)], None
    if kind == "so2_split":
        _require(a.irrep == "local", "so2_split requires edge-local orders")
        return _orders(sphere, a.width), None
    if kind == "so2_merge":
        width = a.width // (sphere.lmax + 1)
        _require(args == _orders(sphere, width), "so2_merge needs orders 0..mmax with a common channel width")
        return [Port("edge", "local", width, sphere.local_size)], width
    if kind == "so2_complex":
        _require(a.irrep.startswith("order:") and a == args[1], "so2_complex needs matching nonzero orders")
        return [a], None
    if kind == "s2_grid":
        _require(a.irrep in ("sphere", "local"), "s2_grid needs global or local coefficients")
        if isinstance(opt, dict) and opt.get("quadrature") == "lebedev":
            from ..equivariant.s2.lebedev import LEBEDEV_PRECISION_TO_NPOINTS, resolve_lebedev_precision

            _require(a.irrep == "sphere", "Lebedev quadrature needs a global sphere")
            norm = opt.get("normalization", "component")
            _require(set(opt) <= {"quadrature", "normalization"} and norm in ("component", "norm"),
                     "Lebedev quadrature takes only component or norm normalization")
            size = LEBEDEV_PRECISION_TO_NPOINTS[resolve_lebedev_precision(sphere.lmax)]
            layout = "grid:sphere:lebedev" + (":norm" if norm == "norm" else "")
            options = dict(opt) if norm == "norm" else dict(quadrature="lebedev")
            return [replace(a, irrep=layout, coefficients=size)], options
        _require(
            isinstance(opt, dict)
            and set(opt) <= {"normalization", "resolution", "rescale_by_mmax", "table_dtype"}
            and opt.get("normalization") in ("component", "integral"),
            "s2_grid needs normalization component or integral and optional resolution",
        )
        rescale = opt.get("rescale_by_mmax", False)
        _require("table_dtype" not in opt or opt["table_dtype"] == "float64",
                 "s2_grid table_dtype must be float64 when specified")
        _require(
            type(rescale) is bool and (not rescale or a.irrep == "local"),
            "rescale_by_mmax requires a boolean and local coefficients",
        )
        lmax = sphere.lmax
        mmax = sphere.mmax if a.irrep == "local" else lmax
        shape = opt.get("resolution", [2 * (lmax + 1), 2 * mmax + (3 if mmax == lmax else 1)])
        _require(
            isinstance(shape, list)
            and len(shape) == 2
            and all(type(n) is int for n in shape)
            and shape[0] >= 2 * (lmax + 1)
            and shape[0] % 2 == 0
            and shape[1] > 2 * mmax,
            "s2_grid needs [even latitude >= 2(lmax+1), longitude > 2*mmax]",
        )
        # Equal sample counts do not imply the same axes or basis. Keep the
        # whole layout in the port so concat/add cannot mix incompatible grids.
        norm = opt["normalization"]
        layout = f"grid:{a.irrep}:{norm}:{shape[0]}:{shape[1]}" + (":rescaled" if rescale else "")
        precise = "table_dtype" in opt
        if precise:
            layout += ":float64"
        return [replace(a, irrep=layout, coefficients=shape[0] * shape[1])], dict(
            local=a.irrep == "local", normalization=norm, resolution=shape, rescale_by_mmax=rescale,
            **({"table_dtype": "float64"} if precise else {}),
        )
    if kind == "s2_project":
        _require(a.irrep.startswith("grid:"), "s2_project requires grid samples")
        if a.irrep in ("grid:sphere:lebedev", "grid:sphere:lebedev:norm"):
            options = dict(quadrature="lebedev")
            if a.irrep.endswith(":norm"):
                options["normalization"] = "norm"
            return [replace(a, irrep="sphere", coefficients=sphere.global_size)], options
        _, source, norm, lat, lon, *flags = a.irrep.split(":")
        local = source == "local"
        size = sphere.local_size if local else sphere.global_size
        return [replace(a, irrep=source, coefficients=size)], dict(
            local=local, normalization=norm, resolution=[int(lat), int(lon)], rescale_by_mmax="rescaled" in flags,
            **({"table_dtype": "float64"} if "float64" in flags else {}),
        )
    raise AssertionError(kind)


class _GridMap(nn.Module):
    """Use a shared S² projector and retain only the required matrix."""

    def __init__(self, sphere, to_grid, *, quadrature=None, **options):
        super().__init__()
        self.lebedev = quadrature == "lebedev"
        if self.lebedev:
            from ..equivariant.s2.lebedev import S2LebedevProjector

            grid = S2LebedevProjector(sphere.lmax, normalization=options.get("normalization", "component"))
        else:
            from ..equivariant.s2.grid import SO3Grid

            self.grid_spec = (sphere.lmax, sphere.mmax if options["local"] else sphere.lmax,
                              options["normalization"], tuple(options["resolution"]),
                              options["rescale_by_mmax"], options["local"])
            self.to_grid = to_grid
            grid = SO3Grid(
                sphere.lmax,
                sphere.mmax if options["local"] else sphere.lmax,
                normalization=options["normalization"],
                resolution_list=options["resolution"],
                rescale_by_mmax=options["rescale_by_mmax"],
                use_m_primary=options["local"],
                table_dtype=torch.float64 if options.get("table_dtype") == "float64" else None,
            )
        self.register_buffer("matrix", grid.to_grid_mat if to_grid else grid.from_grid_mat, persistent=False)

    def forward(self, x):
        if self.lebedev:
            return torch.matmul(self.matrix.to(dtype=x.dtype), x)
        return torch.einsum("ij,njc->nic", self.matrix.to(dtype=x.dtype), x)


def emit(graph, module, op, inputs, sphere):
    call = graph.call_function
    kind = op.kind
    if kind == "sphere_seed":
        seed = graph.call_method("unsqueeze", (*inputs, 1))
        return call(torch.nn.functional.pad, (seed, (0, 0, 0, sphere.global_size - 1)))
    if kind == "so2_split":
        sizes = order_block_sizes(range(sphere.lmax + 1, sphere.lmax - sphere.mmax, -1))
        chunks = call(torch.split, (*inputs, sizes, 1))
        parts = []
        for m, size in enumerate(sizes):
            part = call(operator.getitem, (chunks, m))
            if m:
                part = graph.call_method("unflatten", (part, 1, (2, size // 2)))
            parts.append(graph.call_method("flatten", (part, -2)))
        return tuple(parts) if len(parts) > 1 else parts[0]
    if kind == "so2_merge":
        rows = [graph.call_method("flatten", (v, 1)) for v in inputs]
        return graph.call_method("unflatten", (call(torch.cat, (rows, -1)), 1, (sphere.local_size, op.literal)))
    if kind == "so2_complex":
        return call(combine_complex_pair, inputs)
    if kind in ("s2_grid", "s2_project"):
        options = dict(op.literal)
        name = options.pop("projector", None)
        return module(lambda: _GridMap(sphere, kind == "s2_grid", **options), *inputs, name=name)
    raise AssertionError(kind)
