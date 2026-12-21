"""Fixed points and the local inverse response of a saturating vector spring."""

from contextvars import ContextVar
import math

import torch


# An eager, task-local diagnostic can connect independent variables at the
# three stop-gradient sites. Compiled paths never consult the recorder.
response_recorder = ContextVar("response_recorder", default=None)


class SCFConvergenceError(RuntimeError):
    """The fixed iteration budget was exhausted."""


def validate_scf(depth, tol, steps):
    if not all(type(n) is int and n > 0 for n in (depth, steps)):
        raise ValueError("scf_depth and scf_steps must be positive integers")
    if type(tol) not in (int, float) or not 0 < tol < math.inf:
        raise ValueError("scf_tol must be finite and positive")


def solve_scf(update, initial, *, depth, tol, steps, replay=None, name="SCF", residual_history=None):
    """Anderson mixing with a maximum vector-residual norm stopping rule.

    The last axis holds vector components. Depth one gives simple fixed
    point iteration. In replay mode the caller must check the boolean flag
    before using the result. Gradients of a converged energy are handled
    separately from the iterations.
    """
    validate_scf(depth, tol, steps)
    delta = initial
    predictions, residuals = [], []
    if replay is not None:
        replay.zero_()
        solution = delta
    for step in range(steps):
        prediction = update(delta)
        residual = prediction - delta
        if residual_history is not None:
            residual_history.append(float(residual.detach().square().sum(-1).amax()))
        converged = residual.square().sum(-1).amax() <= tol**2
        if replay is None:
            if converged:
                return prediction
        else:
            # Recorded graphs cannot branch on device data. Preserve the first
            # converged result and let the caller retry an unfinished solve.
            solution = torch.where(replay, solution, prediction)
            replay.logical_or_(converged)
            if step + 1 == steps:
                return solution
        predictions.append(prediction.flatten())
        residuals.append(residual.flatten())
        if len(predictions) > depth:
            predictions.pop(0)
            residuals.pop(0)
        if len(predictions) == 1:
            delta = prediction
            continue
        errors = torch.stack(residuals)
        gram = errors @ errors.T
        # Minimize ||sum c_i residual_i|| subject to sum c_i = 1.
        diagonal = gram.diagonal()
        # The diagnostic differentiates the finite Anderson sequence.
        # Keep the pre-regularization maximum available for its pullback.
        before = diagonal.clone() if gram.requires_grad else diagonal
        diagonal.add_(before.max().clamp_min(1.e-24) * 1.e-6)
        weights = torch.linalg.solve_ex(gram, gram.new_ones(len(errors))).result
        delta = ((weights / weights.sum()) @ torch.stack(predictions)).view_as(initial)
    raise SCFConvergenceError(f"{name} did not converge within {steps} iterations (tol={tol})")


def local_spring_correction(gradient, displacement, spring, root):
    """Zero in value and first derivative, -E_xd H_spring^-1 E_dy at second order.

    For each site the inverse Hessian of k (1 - sqrt(1 - d.d)) is
    sqrt(1 - d.d) / k times (I - d d^T). Return a correction per atom.
    Couplings between sites are omitted in the inverse only.
    """
    g = gradient - gradient.detach()
    inverse = root.detach() / spring.detach().clamp_min(1.e-20)[:, None]
    parallel = (g * displacement.detach()).sum(-1)
    return -0.5 * (inverse * (g.square().sum(-1) - parallel.square())).sum(1)
