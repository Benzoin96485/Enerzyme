"""Compile independent pair-energy terms and both pullbacks as pure tensor programs.

A force loss differentiates a coordinate VJP. Compiling the forward alone
would ask AOTAutograd to differentiate its generated backward. Instead each
order below is an ordinary first-order trace of the *same* energy laws.
"""

from __future__ import annotations

from copy import copy
from functools import lru_cache
import warnings

import torch


def _energy(laws, i, j, r, q, alpha, c6):
    electrostatic, dispersion = laws
    return (
        electrostatic._get_E_ele_a_so3lr(r, q, i, j),
        dispersion._pair_energy(r, i, j, alpha, c6),
    )


def _pullback(laws, i, j, r, q, alpha, c6, ge, gd):
    _, back = torch.func.vjp(lambda *x: _energy(laws, i, j, *x), r, q, alpha, c6)
    return back((ge, gd))


def _second(laws, i, j, r, q, alpha, c6, ge, gd, dr, dq, da, dc):
    _, back = torch.func.vjp(lambda *x: _pullback(laws, i, j, *x), r, q, alpha, c6, ge, gd)
    return back((dr, dq, da, dc))


@lru_cache(maxsize=3)
def _compiled(function):
    # No module, tensor, positions or output is held by this cache.
    return torch.compile(function, fullgraph=True, dynamic=True)


def _run(function, laws, *args):
    if not args[0].is_cuda:
        return function(laws, *args)
    from torch._dynamo import exc
    from .ops.triton_support import toolchain_unavailable

    # Reaching Dynamo's specialization budget is possible when one process
    # serves several different cutoffs. Respect the user's global limit.
    unsupported = (exc.Unsupported, ImportError, getattr(exc, "FailOnRecompileLimitHit", exc.Unsupported))
    try:
        # The surrounding custom Function owns differentiation. Do not
        # specialize the same trace on frozen vs trainable upstream tensors.
        return _compiled(function)(laws, *(x.detach().contiguous() for x in args))
    except (*unsupported, exc.BackendCompilerFailed, RuntimeError) as error:
        if isinstance(error, torch.OutOfMemoryError) or not (
            isinstance(error, unsupported) or toolchain_unavailable(error)
        ):
            raise
        warnings.warn(f"Pair compilation unavailable for {function.__name__}, using PyTorch. {error}", stacklevel=2)
        from .fusion_cost import declined
        declined("pair_energies")
        return function(laws, *args)


class _Pullback(torch.autograd.Function):
    @staticmethod
    def forward(ctx, laws, *args):
        ctx.laws = laws
        ctx.save_for_backward(*args)
        return _run(_pullback, laws, *args)

    @staticmethod
    def backward(ctx, *probes):
        # Leave higher orders differentiable, including derivatives of the
        # two upstream atomic weights for energy-dependent objectives.
        inputs = (*ctx.saved_tensors, *probes)
        grads = _second(ctx.laws, *inputs) if torch.is_grad_enabled() else _run(_second, ctx.laws, *inputs)
        return None, None, None, *grads


class _PairEnergy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, laws, i, j, r, q, alpha, c6):
        ctx.laws = laws
        ctx.save_for_backward(i, j, r, q, alpha, c6)
        ctx.set_materialize_grads(False)
        ele, disp = _run(_energy, laws, i, j, r, q, alpha, c6)
        unused = []
        if not (r.requires_grad or q.requires_grad):
            unused.append(ele)
        if not (r.requires_grad or alpha.requires_grad or c6.requires_grad):
            unused.append(disp)
        ctx.mark_non_differentiable(*unused)
        return ele, disp

    @staticmethod
    def backward(ctx, ge, gd):
        i, j, r, q, alpha, c6 = ctx.saved_tensors
        # A single requested energy must not give the other head zero
        # gradients. Optimizers distinguish a zero tensor from grad=None.
        if gd is None:
            _, back = torch.func.vjp(lambda r, q: ctx.laws[0]._get_E_ele_a_so3lr(r, q, i, j), r, q)
            dr, dq = back(ge)
            return None, None, None, dr, dq, None, None
        if ge is None:
            _, back = torch.func.vjp(lambda r, a, c: ctx.laws[1]._pair_energy(r, i, j, a, c), r, alpha, c6)
            dr, da, dc = back(gd)
            return None, None, None, dr, None, da, dc
        grads = _Pullback.apply(ctx.laws, i, j, r, q, alpha, c6, ge.contiguous(), gd.contiguous())
        return None, None, None, *grads


def pair_energies(electrostatic, dispersion, i, j, distance, q, z, h):
    """Take a per-call snapshot of the scalar settings used by both VJPs."""
    alpha, c6 = dispersion._atomic_parameters(z, h.reshape(-1))
    laws = copy(electrostatic), copy(dispersion)
    return _PairEnergy.apply(laws, i, j, distance.reshape(-1), q.reshape(-1), alpha, c6)
