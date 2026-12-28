"""Evaluate omitted first-coordinate chain terms in a built, eager potential."""

from dataclasses import dataclass
import math

import torch

from ..ops.response import response_recorder
from .derivatives import softmax_shift_bound
from .symmetry import analyze_symmetry


def _norm(x):
    return float(x.detach().norm())


def _jacobian_norm(value, coordinates):
    """Frobenius norm of D_R value with earlier cuts held fixed.

    A derivative with respect to the cotangent produces one column of
    the Jacobian. No finite differences and no second coordinate derivatives.
    """
    cotangent = torch.zeros_like(value, requires_grad=True)
    product, = torch.autograd.grad(value, coordinates, cotangent, retain_graph=True, create_graph=True)
    total = 0.
    for scalar in product.reshape(-1):
        column, = torch.autograd.grad(scalar, cotangent, retain_graph=True)
        total += float(column.square().sum())
    return math.sqrt(total)


@dataclass
class _Cut:
    proxy: torch.Tensor
    value: torch.Tensor
    metadata: dict
    shift: tuple | None = None

    def pullback(self, incoming):
        if self.shift is None:
            return incoming, _norm(incoming)
        # The proxy is added to the returned probabilities. Contract the
        # omitted shift analytically to avoid subtracting near-equal VJPs.
        index, derivative, coefficient = self.shift
        cotangent = torch.zeros_like(self.value).index_add_(0, index, derivative * incoming)
        peak = torch.zeros_like(self.value).scatter_reduce_(0, _expand(index, incoming), incoming.abs(), "amax")
        return cotangent, _norm(peak * coefficient)


def _expand(index, value):
    return index.long().reshape((-1,) + (1,) * (value.ndim - 1)).expand_as(value)


class _Recorder:
    """A cut separates an independent AD input from its defining expression."""

    def __init__(self, reference=None):
        self.cuts = []
        self.reference = reference
        self.polar = []
        self.maxima = []

    def maximum(self, probabilities, logits, index, dim, maxima, mass, denominator, eps,
                clamp, rescale, null, floor, dropout):
        if (dim != 0 or floor is not None or (dropout is not None and dropout.training)
                or (clamp is not None and eps)):
            raise ValueError("Expected an evaluation receiver shift without a logit floor.")
        if not logits.numel():
            return probabilities
        # Use the same shifted logits as the primal, including log windows.
        initial = torch.full_like(maxima, -torch.inf) if null is None else null
        live = initial.scatter_reduce(0, _expand(index, logits), logits, "amax", include_self=True)
        live = live.masked_fill(live == -torch.inf, 0.)
        with torch.no_grad():
            if not torch.equal(live, maxima):
                raise ValueError("Replayed receiver maximum differs from the forward.")
            win = logits == maxima.index_select(0, index)
            branch = [index, win, torch.isfinite(logits)]
            counts = torch.zeros_like(mass).index_add_(0, index, win.to(mass))
            if null is not None:
                counts += (null == maxima).to(mass)
                branch.append(null == maxima)
            if rescale is None:
                lower = torch.ones_like(mass)
            else:
                if not torch.isfinite(rescale).all() or (rescale < 0).any():
                    raise ValueError("Response analysis requires nonnegative finite windows.")
                # Each winning edge contributes exactly its window in real
                # arithmetic. Max rather than a floating sum gives a safe floor.
                lower = torch.zeros_like(mass).scatter_reduce_(0, _expand(index, logits), win * rescale, "amax")
            if clamp is not None:
                factor = -(mass < clamp).to(mass)
                coefficient = (mass <= clamp).to(mass)
                branch.extend((mass < clamp, mass == clamp))
            else:
                factor = -eps / denominator
                coefficient = torch.tensor([softmax_shift_bound(eps, mass_lower=x) for x in lower.flatten().tolist()],
                                           dtype=mass.dtype, device=mass.device).view_as(mass)
            derivative = probabilities * factor.index_select(0, index)
            if self.reference is not None:
                previous = self.reference.maxima
                if len(previous) <= len(self.maxima) or any(
                    not torch.equal(a, b) for a, b in zip(previous[len(self.maxima)], branch, strict=True)
                ):
                    raise ValueError("Receiver maximum, support or clamp changed during the slope control.")
            self.maxima.append(branch)
            meta = dict(kind="detached_max", rows=int((counts > 0).sum()),
                        ties=int((counts > 1).sum()), clamp_contacts=int((mass == clamp).sum()) if clamp else 0,
                        min_winner_mass=float(lower[counts > 0].min()) if (counts > 0).any() else None,
                        max_shift_coefficient=float(coefficient.max()), epsilon=eps)
        proxy = torch.zeros_like(probabilities, requires_grad=True)
        self.cuts.append(_Cut(proxy, live, meta, (index, derivative, coefficient)))
        return probabilities + proxy

    def solved(self, delta, tracked, history, tolerance):
        if not torch.equal(delta, tracked) or not history or history[-1] > tolerance**2:
            raise ValueError("SCF replay differs from the converged finite solve.")
        proxy = delta.detach().requires_grad_()
        meta = dict(kind="fixed_state", steps=len(history), tolerance=tolerance,
                    stopping_residual=math.sqrt(history[-1]),
                    previous_residual=math.sqrt(history[-2]) if len(history) > 1 else None)
        self.cuts.append(_Cut(proxy, tracked, meta))
        return proxy

    def interpolation(self, index, weight, local, source, query, n_lat, n_long, bilinear):
        pole = (local.detach()[:, 1:].norm(dim=-1) <= 1.e-10) | (local.detach()[:, 0].abs() >= 1)
        if self.reference is not None:
            if len(self.reference.polar) <= len(self.polar):
                raise ValueError("Additional interpolation during the slope control.")
            old_i, old_w, old_pole, old_s, old_q = self.reference.polar[len(self.polar)]
            if (not torch.equal(old_pole, pole) or not torch.equal(old_q, query)
                    or not torch.equal(old_s, source)
                    or not torch.equal(index[:, ~pole], old_i[:, ~pole])):
                raise ValueError("The interpolation stencil changed during the finite-difference control.")
            index = torch.where(pole, old_i, index)
            weight = torch.where(pole, old_w, weight)
        self.polar.append((index, weight, pole, source, query))
        # Exclude singular arguments *before* asin and atan2. Zero times an
        # infinite derivative would still poison the gradient of regular rows.
        regular = torch.where(pole[:, None], local.new_tensor([0., 0., 1.]), local)
        _, tracked = bilinear(regular, query, n_lat, n_long)
        if not torch.equal(weight[:, ~pole], tracked[:, ~pole]):
            raise ValueError("Replayed regular interpolation differs from the forward.")
        proxy = weight.detach().requires_grad_()
        meta = dict(kind="detached_interpolation", rows=len(pole), held_poles=int(pole.sum()),
                    grid_contacts=int((weight[:, ~pole] == 0).any(dim=0).sum()))
        self.cuts.append(_Cut(proxy, torch.where(pole, weight, tracked), meta))
        return index, proxy

    def evaluate(self, model, data, x):
        token = response_recorder.set(self)
        try:
            out = model(dict(data, Ra=x))
        finally:
            response_recorder.reset(token)
        return out["E"], out["Fa"]

    def correction(self, energy, coordinates, force, *, jacobians=True):
        proxies = [cut.proxy for cut in self.cuts]
        partial, *incoming = torch.autograd.grad(energy.sum(), [coordinates, *proxies], retain_graph=True)
        if not torch.allclose(-partial, force, rtol=1.e-11, atol=1.e-13):
            raise ValueError("Measured partial gradient differs from the returned force.")
        total = torch.zeros_like(coordinates)
        for i in reversed(range(len(proxies))):
            cut = self.cuts[i]
            cotangent, gain = cut.pullback(incoming[i])
            gap, *earlier = torch.autograd.grad(cut.value, [coordinates, *proxies[:i]], cotangent,
                                                retain_graph=True, allow_unused=True)
            if gap is None:
                raise ValueError("Missing coordinate link at a response site.")
            for j, term in enumerate(earlier):
                if term is not None:
                    incoming[j] = incoming[j] + term
            total -= gap
            cut.metadata.update(cotangent_norm=_norm(cotangent), cotangent_envelope=gain, force_term=_norm(gap))
            if jacobians:
                jacobian = _jacobian_norm(cut.value, coordinates)
                cut.metadata.update(coordinate_jacobian=jacobian, product_envelope=jacobian * gain)
        return total


def measure_force_response(model, data, *, direction=None, step=1.e-5, jacobians=True):
    """Replay first-order stop gradients for one fixed CPU FP64 evaluation.

    The correction needs only vector-Jacobian products. Set ``jacobians=False``
    to skip the extra sweep over every Cartesian coordinate for the product
    envelope. This numerical diagnostic never changes a source verdict. For
    SpinConv hold polar rows fixed even in the optional slope control.
    """
    if (not torch.is_grad_enabled() or torch.compiler.is_compiling() or response_recorder.get() is not None
            or any(m.training for m in model.modules())):
        raise ValueError("Expected an eager evaluation with gradients enabled.")
    x = data["Ra"].detach().clone().requires_grad_()
    if (x.device.type != "cpu" or x.dtype != torch.double or data.get("cell") is not None
            or any(p.device.type != "cpu" or p.dtype != torch.double for p in model.parameters())
            or torch.is_autocast_enabled("cpu")):
        raise ValueError("Expected isolated CPU FP64 coordinates.")
    source = analyze_symmetry(model)
    report = source["derivatives"]
    if report["gradient_consistency"] != "conditional":
        raise ValueError(source.get("unsupported", "Expected a conditional source derivative contract."))
    expected = {item["kind"] for item in report["diagnostics"]}
    rec = _Recorder()
    energy, force = rec.evaluate(model, data, x)
    if not rec.cuts or expected != {cut.metadata["kind"] for cut in rec.cuts}:
        raise ValueError("Recorded response sites disagree with the source contracts.")
    if energy.numel() != 1 or force.numel() != x.numel():
        raise ValueError("Expected one scalar energy and its coordinate force.")
    force = force.detach().reshape_as(x)
    gap = rec.correction(energy, x, force, jacobians=jacobians)
    sites = [cut.metadata for cut in rec.cuts]
    base = model(dict(data, Ra=x.detach().clone().requires_grad_()))
    for value, control in ((energy, base["E"]), (force, base["Fa"].reshape_as(x))):
        if not torch.equal(value, control):
            raise ValueError("Response instrumentation changed a model output.")
    if not torch.isfinite(gap).all() or not torch.isfinite(force).all() or not torch.isfinite(energy).all():
        raise ValueError("Nonfinite force response.")
    result = dict(scope="observed_fixed_branch", sites=sites, energy=float(energy.detach()), force_gap=_norm(gap),
                  source_gradient=report["gradient_consistency"], ad_rotation=report["force_equivariance"]["rotation"],
                  executed=force.tolist(), correction=gap.tolist())
    if jacobians:
        result["product_envelope"] = sum(site["product_envelope"] for site in sites)
        if not math.isfinite(result["product_envelope"]):
            raise ValueError("Nonfinite product envelope.")
    if direction is not None:
        if not (direction.shape == x.shape and math.isfinite(step) and step > 0 and 0 < _norm(direction) < math.inf):
            raise ValueError("Expected a finite nonzero direction and a positive step.")
        h = direction.detach().to(x) / _norm(direction)
        samples = []
        for sign in (-1, 1):
            probe = _Recorder(rec)
            displaced = x.detach() + sign*step*h
            if torch.equal(displaced, x) or not torch.isfinite(displaced).all():
                raise ValueError("Slope step does not give a distinct, finite pose.")
            value, _ = probe.evaluate(model, data, displaced.requires_grad_())
            if ([c.metadata.get("steps") for c in probe.cuts] != [c.metadata.get("steps") for c in rec.cuts]
                    or len(probe.polar) != len(rec.polar) or len(probe.maxima) != len(rec.maxima)):
                raise ValueError("Solver or interpolation schedule changed during the slope control.")
            samples.append(value.detach().item())
        fd = (samples[1] - samples[0]) / (2*step)
        # A common energy offset on both sides cancels in the centered quotient.
        center = energy.detach().item()
        slopes = dict(finite_difference=fd, left=(center - samples[0]) / step, right=(samples[1] - center) / step,
                      executed=float(-(force*h).sum()), restored=float(-((force+gap)*h).sum()))
        if not all(map(math.isfinite, slopes.values())):
            raise ValueError("Nonfinite directional slope.")
        result["slope"] = dict(step=step, **slopes)
    return result
