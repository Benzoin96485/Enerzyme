"""Output sensitivities of closed spherical paths, on the evaluated AD branch."""

from dataclasses import dataclass

import torch

from .rotation_bounds import compile_rotation_bounds


@dataclass
class _Site:
    name: str
    sample: str
    project: str
    reference: tuple
    live: tuple


def _sites(model, resolution):
    from ..equivariant.s2.grid import SO3Grid

    plan = compile_rotation_bounds(model)
    buffers = dict(model.named_buffers())
    seen = set()
    for i, block in enumerate(plan.blocks):
        if i not in plan.schedule:
            continue
        for step in block.steps:
            if step.rule not in ("gated_grid", "s2_silu", "s2_swiglu"):
                continue

            def owner(op):
                return f"blocks.{i}.fn.op_" + op.name.lstrip("_")

            if step.rule == "s2_swiglu":
                base = owner(step.root) + ".so3_grid"
                grid = model.get_submodule(base)
                sample, project = base+".to_grid_mat", base+".from_grid_mat"
                shape = [grid.lat_resolution, grid.long_resolution]
                local, normalization = grid.use_m_primary, grid.normalization
            else:
                src = step.operands["sample"]
                dst = step.operands.get("project", step.root)
                sample, project = owner(src)+".matrix", owner(dst)+".matrix"
                shape = src.literal["resolution"]
                local, normalization = src.literal["local"], src.literal["normalization"]
            if sample not in buffers or project not in buffers or seen.intersection((sample, project)):
                raise ValueError("Expected distinct live sampling and projection buffers.")
            seen.update((sample, project))
            live = buffers[sample], buffers[project]
            precise = SO3Grid(2, 2, normalization=normalization, use_m_primary=local,
                              resolution_list=shape if resolution is None else list(resolution),
                              table_dtype=torch.double)
            yield _Site(f"{block.name}.{step.root.name}", sample, project,
                        (precise.to_grid_mat, precise.from_grid_mat), live)


def _changes(sites, weights):
    # Joining sample rows and projection columns gives
    # (1-t) P_ref f(S_ref x) + t P_live f(S_live x), even for different grids.
    # The compiler has verified that nothing else uses the intermediate samples.
    changes = {}
    for site, t in zip(sites, weights, strict=True):
        s, p = site.reference
        a, b = site.live
        changes[site.sample] = torch.cat((s, a))
        changes[site.project] = torch.cat(((1-t)*p, t*b), 1)
    return changes


def _call(model, inputs, buffers):
    x = inputs["Ra"].detach().clone().requires_grad_()
    output = torch.func.functional_call(model, buffers, (dict(inputs, Ra=x),))
    energy, force = output["E"], output["Fa"]
    if energy.numel() != 1 or force.shape != x.shape:
        raise ValueError("Expected one energy and one coordinate force vector.")
    derivative, = torch.autograd.grad(energy.sum(), x, retain_graph=True)
    if not torch.allclose(force, -derivative, rtol=1.e-12, atol=1.e-13):
        raise ValueError("The force does not match the executed energy derivative.")
    return x, energy.reshape(()), force.detach()


def _linearize(model, data, sites):
    """Return reference, signed first variations and measured live outputs."""
    t = torch.zeros(len(sites), dtype=torch.double, requires_grad=True)
    x, e, f = _call(model, data, _changes(sites, t))
    a, = torch.autograd.grad(e, t, create_graph=True)
    rows = []
    for value in a:
        grad, = torch.autograd.grad(value, x, retain_graph=True)
        rows.append(-grad)
    _, live_e, live_f = _call(model, data, {})
    return (e.detach(), f), (a.detach(), torch.stack(rows)), (live_e.detach(), live_f)


def _pose(model, data, sites, q):
    ra = data["Ra"]
    inputs = dict(data, Ra=ra @ q)
    if "offsets" in data:
        inputs["offsets"] = data["offsets"] @ q
    return [(e, f @ q.T) for e, f in _linearize(model, inputs, sites)]


def _metrics(energy, force):
    return dict(E=float(energy.abs()), Fa=float(force.norm()))


def measure_grid_response(model, data, rotation, *, resolution=None):
    """Measure how grid choices contribute to a rotation discrepancy in E and Fa.

    Use an unmodified CPU FP64 eval recipe with one fixed molecular graph.
    Rebuild the reference tables at the same or a supplied (lat, lon)
    resolution. Differentiate one mixing coefficient per closed grid path.
    All invocations of a reused block share its coefficient. Report measured
    residuals, without a worst-case claim. Detached quantities stay frozen
    in the mixed derivatives. Supply a proper, right-acting rotation or
    a stack of rotations to reuse the expansion at the original pose.
    """
    if (torch.is_inference_mode_enabled() or not torch.is_grad_enabled() or torch.is_autocast_enabled("cpu")
            or any(m.training for m in model.modules()) or not set(data) <= {
                "Ra", "Za", "offsets", "idx_i", "idx_j", "batch_seg", "N", "Q", "S"
            } or any(not torch.is_tensor(data[k]) or data[k].shape != (1,) or not torch.isfinite(data[k]).all()
                     for k in {"Q", "S"} & data.keys())
            or not torch.is_tensor(data.get("Ra")) or data["Ra"].dtype != torch.double
            or data["Ra"].ndim != 2 or data["Ra"].shape[1] != 3
            or data.get("N") != [len(data["Ra"])] or any(
                t.device.type != "cpu" or (t.is_floating_point() and t.dtype != torch.double)
                for t in (*model.parameters(), *model.buffers(), *data.values()) if torch.is_tensor(t))):
        raise ValueError("Expected one CPU FP64 evaluation graph with gradients and no autocast.")
    eye = torch.eye(3, dtype=torch.double)
    q = torch.as_tensor(rotation, dtype=torch.double, device="cpu").detach()
    if (q.ndim not in (2, 3) or q.shape[-2:] != (3, 3) or not q.numel()
            or not torch.allclose(q @ q.mT, eye, atol=1.e-12, rtol=0) or not (q.det() > 0).all()):
        raise ValueError("Expected a proper rotation with FP64 entries.")
    if resolution is not None and (len(resolution) != 2 or any(type(i) is not int for i in resolution)):
        raise ValueError("Expected integer latitude and longitude counts.")
    sites = list(_sites(model, resolution))
    if not sites:
        raise ValueError("No closed spherical grid paths.")
    base = _pose(model, data, sites, eye)
    results = [_contrast(sites, base, _pose(model, data, sites, pose)) for pose in q.reshape(-1, 3, 3)]
    return results if q.ndim == 3 else results[0]


def _contrast(sites, base, other):
    (e, f), (a, b), (actual_e, actual_f) = [
        (u-x, v-y) for (x, y), (u, v) in zip(base, other, strict=True)
    ]
    predicted_e, predicted_f = e+a.sum(), f+b.sum(0)
    result = dict(
        status="linearization", reference=_metrics(e, f), predicted=_metrics(predicted_e, predicted_f),
        observed=_metrics(actual_e, actual_f), residual=_metrics(actual_e-predicted_e, actual_f-predicted_f),
        separate_sum=dict(E=float(e.abs()+a.abs().sum()), Fa=float(f.norm()+b.flatten(1).norm(dim=1).sum())),
        sites={s.name: dict(**_metrics(u, v), signed_E=float(u), signed_Fa=v.tolist(),
                            reference_points=len(s.reference[0]), live_points=len(s.live[0]))
               for s, u, v in zip(sites, a, b, strict=True)},
    )
    if not all(torch.isfinite(x).all() for x in (e, f, a, b, actual_e, actual_f, predicted_e, predicted_f)):
        raise ValueError("Non-finite grid response.")
    return result
