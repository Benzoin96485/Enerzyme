"""Offline rounding analysis of a fixed CPU energy and force evaluation.

The optional Arb interpreter uses the actual forward and coordinate VJP
dataflow. Its reference treats stored parameters and tables as exact.
"""

from collections import Counter
from math import inf, isfinite, nextafter

import torch


def _upper(x):
    from flint import arb

    hi = x.upper()
    value = float(hi)
    if arb(value) < hi:
        value = nextafter(value, inf)
    if not isfinite(value) or value < 0:
        raise ValueError("Expected a finite error enclosure.")
    return value


def _lower(x):
    from flint import arb

    lo = x.lower()
    value = float(lo)
    return max(0., nextafter(value, 0.) if arb(value) > lo else value)


def _compare(reference, candidate, *, observed=False):
    from flint import arb

    if reference.shape != candidate.shape:
        raise ValueError("Different reference and execution shapes.")
    delta = [x - y for x, y in zip(reference.flat, candidate.flat, strict=True)]

    def norm(values):
        return sum((x*x for x in values), arb(0)).sqrt()

    upper = [d.abs_upper() for d in delta]
    result = dict(max_abs=max(map(_upper, upper), default=0.), frobenius=_upper(norm(upper)))
    if observed:
        # A wide reference ball is uncertainty in the analysis itself.
        # Report both ends so that an upper bound is never read as a measured gap.
        lower = [d.abs_lower() for d in delta]
        result.update(max_abs_lower=max(map(_lower, lower), default=0.),
                      frobenius_lower=_lower(norm(lower)),
                      reference_radius=_upper(norm(x.rad() for x in reference.flat)))
    return result


def _check_observation(interval, result):
    from .roundoff_fx import balls

    if any(not x.contains(y) for x, y in zip(interval.flat, balls(result).flat, strict=True)):
        raise ValueError("The observed output contradicts the assumed rounding model.")


def _capture(model, data):
    from torch.fx.experimental.proxy_tensor import make_fx

    def evaluate(x):
        out = model(dict(data, Ra=x))
        return out["E"], out["Fa"]

    x = data["Ra"].detach().clone().requires_grad_()
    actual = tuple(t.detach().clone() for t in evaluate(x))
    graph = make_fx(evaluate, _error_on_data_dependent_ops=False)(x)
    # Retain writes even when their *return* is unused. In particular,
    # an in-place update to a slice can feed an entire residual block.
    graph.graph.eliminate_dead_code()
    graph.recompile()
    replay = graph(x)
    if any(not torch.equal(v, w) for v, w in zip(actual, replay, strict=True)):
        raise ValueError("The captured graph changed the energy or force.")
    return graph, actual


def _saved_forward(graph, inputs, actual):
    """Freeze only the live operands of the coordinate VJP at its unit seed."""
    from torch.fx.node import map_aggregate
    from .roundoff_fx import balls

    nodes = list(graph.graph.nodes)
    energy, _ = nodes[-1].args[0]
    candidates = [n for n in nodes if n.target == torch.ops.aten.ones_like.default
                  and n.args[0].target == torch.ops.aten.sum.default and n.args[0].args[0] is energy]
    if len(candidates) != 1:
        raise ValueError("Expected a unique unit seed on the summed energy.")
    seed, = candidates
    saved = dict.fromkeys(nodes[:nodes.index(seed)])

    def store(t):
        if not torch.is_tensor(t):
            return t
        value = balls(t)
        # A write through a saved alias would invalidate this cut.
        value.flags.writeable = False
        return value

    class Capture(torch.fx.Interpreter):
        def run_node(self, node):
            if node is seed:
                saved.update({k: map_aggregate(v, store) for k, v in self.env.items()})
            return super().run_node(node)

    y = Capture(graph).run(inputs.detach().clone().requires_grad_())
    if any(not torch.equal(a, b) for a, b in zip(y, actual, strict=True)):
        raise ValueError("Saving forward operands changed the executed VJP.")
    return saved


def analyze_roundoff(model, data, *, bits=320, elementary_units=None, split_vjp=False):
    """Enclose discrepancies from the real ATen program at a single input.

    By default compare only the observed outputs with the real reference.
    Supply a positive integer elementary-function error budget in units of
    roundoff for a second, conditional propagation. Unresolved guards or
    unsupported instructions stop that analysis. See the numerical guide.
    """
    from flint import arb, ctx
    from .roundoff_fx import Interpreter, balls

    if type(bits) is not int or bits < 80:
        raise ValueError("Use at least 80 bits of working precision.")
    if elementary_units is not None and (type(elementary_units) is not int or elementary_units <= 0):
        raise ValueError("Expected a positive integer elementary error budget.")
    x = data["Ra"]
    if (x.dtype not in (torch.float32, torch.float64) or x.device.type != "cpu"
            or any(m.training for m in model.modules()) or torch.is_autocast_enabled("cpu")
            or torch.compiler.is_compiling() or not torch.is_grad_enabled()):
        raise ValueError("Expected eager CPU FP32 or FP64 evaluation with gradients and no autocast.")
    if any(t.is_floating_point() and (t.dtype != x.dtype or t.device.type != "cpu")
           for t in (*model.parameters(), *model.buffers(), *data.values()) if torch.is_tensor(t)):
        raise ValueError("Mixed input, table or parameter precision.")
    with torch.random.fork_rng(devices=[]):
        state = torch.get_rng_state()
        graph, actual = _capture(model, data)
        if not torch.equal(state, torch.get_rng_state()):
            raise ValueError("Stochastic execution is outside the fixed-graph contract.")
    operations = Counter(str(n.target) for n in graph.graph.nodes if n.op == "call_function")
    report = dict(scope="fixed_coordinate_ad", dtype=str(x.dtype), bits=bits,
                  torch=str(torch.__version__), device=str(x.device), operations=dict(operations),
                  stored_inputs="exact_dyadic", graph="ATen forward and executed coordinate VJP",
                  control="Fixed trace, input indices, charts and Python branches.",
                  arithmetic=dict(accumulation=str(x.dtype), reduction="any binary tree",
                                  fma="optional inside dot products", reassociation="reductions only",
                                  subnormals="gradual", elementary_units=elementary_units))
    with ctx.workprec(bits):
        inputs = balls(x)
        exact = Interpreter(graph, x.dtype, None)
        reference = exact.run(inputs.copy())
        report["real_reference"] = dict(
            periodic_angles=sorted(n.name for n in exact.periodic),
            stored_casts=sorted(n.name for n in exact.tables),
        )
        report["observed"] = {k: _compare(y, balls(z), observed=True)
                              for k, y, z in zip(("E", "Fa"), reference, actual, strict=True)}
        if elementary_units is not None:
            rounded = Interpreter(graph, x.dtype, elementary_units)
            try:
                simulated = rounded.run(inputs.copy())
                for interval, result in zip(simulated, actual, strict=True):
                    _check_observation(interval, result)
                bounds = {k: _compare(y, z) for k, y, z in zip(("E", "Fa"), reference, simulated, strict=True)}
                report["propagated"] = dict(status="conditional", **bounds)
            except ValueError as error:
                report["propagated"] = dict(status="unknown", reason=str(error).splitlines()[0])
            report["propagated"]["softplus_hulls"] = rounded.softplus_hulls
            report["propagated"]["winner_floors"] = sorted(n.name for n in rounded.winner_floors)
            report["propagated"]["weighted_norms"] = rounded.norm_caps
            report["propagated"]["row_scale_refinements"] = rounded.scales.tightened
            report["propagated"]["correlated_products"] = rounded.scales.products
            report["propagated"]["recomputed_norms"] = rounded.recomputed_norms
        if split_vjp:
            saved = _saved_forward(graph, x, actual)
            _, frozen = Interpreter(graph, x.dtype, None).run(initial_env=saved.copy())
            split = dict(forward=_compare(reference[1], frozen), reverse=_compare(frozen, balls(actual[1])))
            if elementary_units is not None:
                try:
                    _, propagated = Interpreter(graph, x.dtype, elementary_units).run(initial_env=saved.copy())
                    _check_observation(propagated, actual[1])
                    envelope = _compare(frozen, propagated)
                    combined = {k: _upper(arb(value) + split["forward"][k]) for k, value in envelope.items()}
                    split["propagated"] = dict(status="conditional_on_saved_forward", reverse=envelope, Fa=combined)
                except ValueError as error:
                    split["propagated"] = dict(status="unknown", reason=str(error).splitlines()[0])
            report["saved_forward"] = split
    return report
