"""Factored angular filters from ordered tuples onto directed edges."""

from dataclasses import replace

from .ir import Port, _require, _width


PLAIN = {
    "edge_reverse": 1,
    "variance_scale": 1,
    "row_gather": 2,
    "row_sum": 3,
    "node_sum": 2,
    "order_contract": 2,
}
LITERAL = {"basis_projection": 1, "angular_bilinear": 4, "fourier_basis": 1}


def infer(kind, args, opt, channels):
    a = args[0]
    if kind in ("row_gather", "row_sum", "node_sum"):
        rows = args[1]
        _require(
            not a.edge_local and a.irrep not in ("mask", "index", "frame") and not a.irrep.startswith("rows:"),
            f"{kind} needs global features",
        )
        if kind == "row_gather":
            _require(rows.irrep == "rows:" + a.domain, "row_gather indices must address the feature domain")
            return [replace(a, domain=rows.domain)], None
        if kind == "row_sum":
            target = args[2]
            _require(
                rows == Port(a.domain, "rows:" + target.domain, 1) and not target.irrep.startswith("rows:"),
                "row_sum needs an index per input row addressing the output domain",
            )
            return [replace(a, domain=target.domain)], None
        _require(rows == Port(a.domain, "rows:node", 1), "node_sum needs node indices on the feature domain")
        return [replace(a, domain="node")], None
    if kind == "fourier_basis":
        _require(
            a == Port(a.domain, "0e", 1) and isinstance(opt, dict) and set(opt) == {"order", "learnable"}
            and type(opt["order"]) is int and opt["order"] >= 0 and type(opt["learnable"]) is bool,
            "fourier_basis needs a scalar angle, nonnegative order and boolean learnable",
        )
        return [replace(a, width=1 + 2 * opt["order"])], opt
    if kind == "order_contract":
        b = args[1]
        _require(a.domain == b.domain and a.irrep == b.irrep == "0e", f"{kind} needs scalar rows on one domain")
        _require(a.width % b.width == 0, "order_contract needs one angular weight per order")
        return [replace(a, width=a.width // b.width)], b.width
    if kind == "edge_reverse":
        _require(
            a.domain == "edge" and not a.edge_local and a.irrep not in ("index", "mask", "frame"),
            "edge_reverse requires global edge features",
        )
        return [a], None
    if kind == "variance_scale":
        _require(a.irrep == "0e", "variance_scale needs scalar channels")
        return [a], None
    if kind == "basis_projection":
        _require(
            a.irrep == "0e" and isinstance(opt, dict) and set(opt) - {"shared"} == {"orders", "width"}
            and type(opt["orders"]) is int and opt["orders"] > 0 and type(opt.get("shared", False)) is bool
            and (opt.get("shared") or a.width % opt["orders"] == 0),
            "basis_projection needs orders dividing the radial width and an output width",
        )
        orders, width = opt["orders"], _width(opt["width"], channels)
        shared = opt.get("shared", False)
        return [replace(a, width=orders * width)], (orders, a.width if shared else a.width // orders, width, shared)
    angular, radial, target = args[1:]
    _require(
        a.domain == angular.domain
        and target == Port(a.domain, "rows:" + radial.domain, 1)
        and a.irrep == angular.irrep == radial.irrep == "0e" and radial.width % angular.width == 0,
        "angular_bilinear needs messages, angular rows and target indices on one domain and matching radial orders",
    )
    width = _width(opt, channels)
    return [replace(radial, width=width)], (a.width, radial.width // angular.width, width, angular.width)


def _contract(layer, messages, angular, radial, target, orders):
    # A caller can gate, project or modify each gathered row before reduction.
    return layer(messages, None, target, angular, radial.unflatten(1, (-1, orders)), radial.shape[0])


def _order_contract(weights, angles, orders):
    return (weights.unflatten(1, (-1, orders)) * angles.unsqueeze(1)).sum(dim=-1)


def emit(graph, module, op, inputs, n):
    from ..ops import scatter_sum

    if op.kind == "row_gather":
        return graph.call_method("index_select", (inputs[0], 0, inputs[1]))
    if op.kind == "row_sum":
        count = graph.call_method("size", (inputs[2], 0))
        return graph.call_function(scatter_sum, (*inputs[:2], count))
    if op.kind == "fourier_basis":
        from ...chgnet.basis import FourierExpansion

        radians = graph.call_method("squeeze", (inputs[0], -1))
        return module(lambda: FourierExpansion(**op.literal), radians)
    if op.kind == "node_sum":
        return graph.call_function(scatter_sum, (*inputs, n))
    if op.kind == "order_contract":
        return graph.call_function(_order_contract, (*inputs, op.literal))

    from ...gemnet.layers import BasisDownProjection, BilinearAggregate, VarianceScale, project_shared_basis

    if op.kind == "variance_scale":
        return module(VarianceScale, *inputs)
    if op.kind == "basis_projection":
        orders, radial, width, shared = op.literal
        if shared:
            layer = module(lambda: BasisDownProjection(orders, radial, width), attribute=True)
            return graph.call_function(project_shared_basis, (layer, *inputs))
        basis = graph.call_method("unflatten", (inputs[0], 1, (orders, radial)))
        projected = module(lambda: BasisDownProjection(orders, radial, width), basis)
        return graph.call_method("flatten", (projected, 1))
    channels, hidden, width, orders = op.literal
    weight = module(lambda: BilinearAggregate(channels, hidden, width), attribute=True)
    result = graph.call_function(_contract, (weight, *inputs, orders))
    result.meta["message_channels"] = channels
    return result
