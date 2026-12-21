"""Paired arithmetic checks, including an exact mixed-derivative control."""

import argparse
from collections import Counter
from contextlib import contextmanager
from fractions import Fraction
import importlib.metadata
import json
import math
import statistics
import subprocess
import sys
import time

import torch

from enerzyme.models.mp.fusion_cost import target, trace_fusions
from enerzyme.models.mp.ops.rotated_sum import rotated_sum


def environment(device):
    info = target(device)
    if device.type == "cuda":
        try:
            drivers = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                              text=True, timeout=10).splitlines()
        except (OSError, subprocess.SubprocessError):
            drivers = []
        try:
            triton = importlib.metadata.version("triton")
        except importlib.metadata.PackageNotFoundError:
            triton = None
        info.update(drivers=sorted(set(drivers)), triton=triton,
                    tf32=torch.backends.cuda.matmul.allow_tf32, autocast=torch.is_autocast_enabled())
    return info


@contextmanager
def dispatch():
    """Observe a separate, untimed execution without replacing kernel guards."""
    events = Counter()
    routes = {"gather_degree_rotate", "grid_product", "gate_merge", "rotated_sum", "weighted_sum",
              "apply_orders", "_packed", "_separate", "_gauss"}

    def record(frame, event, value):
        if event != "return":
            return
        module = frame.f_globals.get("__name__", "")
        if not module.startswith("enerzyme.models.mp."):
            return
        key = frame.f_code.co_name
        if key in routes:
            events["op." + key] += 1
        if module.endswith("_cuda") and (key.startswith("fused") or key in {"forward", "backward"}):
            label = module.rsplit(".", 1)[-1] + "." + frame.f_code.co_qualname
            if key.startswith("fused"):
                label += ".accepted" if value is not None else ".declined"
            events[label] += 1

    if sys.getprofile() is not None:
        raise ValueError("Run dispatch tracing outside another Python profiler.")
    report = {}
    # The profile callback is thread-local. Keep Python autograd callbacks
    # on this thread for the diagnostic pass only.
    with trace_fusions() as choices, torch.autograd.grad_mode.set_multithreading_enabled(False):
        sys.setprofile(record)
        try:
            yield report
        finally:
            sys.setprofile(None)
    report.update(events=dict(events), layer_choices=[
        dict(rule=r["workload"]["rule"], selected=r["selected"], reason=r.get("reason")) for r in choices
    ])


def compare(reference, measured):
    if reference.keys() != measured.keys():
        raise ValueError("Different output or gradient sets.")
    errors = {}
    for name, ref in reference.items():
        value = measured[name]
        if value.shape != ref.shape:
            raise ValueError(f"Incorrect {name} shape.")
        x = value.detach().cpu().double()
        y = ref.detach().cpu().double()
        if not (x.isfinite().all() and y.isfinite().all()):
            raise ValueError(f"Nonfinite {name}.")
        delta = (x-y).abs()
        scaled = delta/(1+y.abs())
        errors[name] = dict(max_abs=float(delta.max()), scaled_max=float(scaled.max()),
                            norm=float(delta.norm()), reference_norm=float(y.norm()))
    return errors


def measure(run, device, repeats):
    """Check dispatch, measure warmed calls, and retain all-run maximum deviations."""
    if repeats < 2:
        raise ValueError("At least two repeated executions are required.")

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    sync()
    start = time.perf_counter()
    first = run()
    sync()
    startup = time.perf_counter() - start
    with dispatch() as trace:
        instrumented = run()
        sync()
    trace["shift"] = {k: v["max_abs"] for k, v in compare(first, instrumented).items()}
    del instrumented
    memory = None
    spread = dict.fromkeys(first, 0.)
    samples = []
    for _ in range(repeats):
        if device.type == "cuda":
            base = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
        sync()
        start = time.perf_counter()
        values = run()
        sync()
        samples.append(1000*(time.perf_counter()-start))
        if device.type == "cuda":
            memory = max(memory or 0, torch.cuda.max_memory_allocated(device) - base)
        for k, v in compare(first, values).items():
            spread[k] = max(spread[k], v["max_abs"])
        del values
    return first, dict(dispatch=trace, repeats=repeats, first_ms=1000*startup, median_ms=statistics.median(samples),
                       samples_ms=samples, peak_increment_bytes=memory, repeat_delta=spread)


def _fixture(edges):
    # A signed dyadic coordinate per edge, all 3 inputs depend on it.
    x = [Fraction((73*i) % 257 - 128, 256) for i in range(edges)]
    theta = [Fraction(k, 8) for k in (2, -3, 4, 1)]
    v = [Fraction(9*k, 16) for k in (1, -2, 3, -4)]
    phi = sum(a*b for a, b in zip(theta, v, strict=True))
    cubic = sum(t*t*(1+t/2) for t in x)
    slope = [2*t + 3*t*t/2 for t in x]
    square = sum(t*t for t in slope)

    def tensor(values):
        return torch.tensor([float(t) for t in values], dtype=torch.double)

    expected = dict(E=tensor([phi*cubic]), F=tensor([-phi*s for s in slope]),
                    grad_E=tensor([a*cubic for a in v]), grad_force_loss=tensor([a*phi*square for a in v]))
    return tensor(x), tensor(theta), expected


def analytic(device, dtype, optimize, *, edges=864, repeats=5):
    coords, params, expected = _fixture(edges)
    x = coords.to(device, dtype).requires_grad_()
    theta = params.to(device, dtype).requires_grad_()
    receiver = torch.arange(edges, device=device) // 8
    coefficients = torch.tensor([1, -2, 3, -4], device=device, dtype=dtype).repeat_interleave(16)
    local = (torch.arange(9, device=device, dtype=dtype)[:, None] - 3) * coefficients / 16
    perm = torch.eye(9, device=device, dtype=dtype)[[0, 2, 6, 3, 7, 1, 5, 8, 4]]

    def run():
        weights = x[:, None]*theta
        values = x[:, None, None]*local
        matrices = (1 + .5*x[:, None, None])*perm
        y = rotated_sum(weights, values, matrices, receiver, math.ceil(edges/8), optimize=optimize)
        e = y.sum().reshape(1)/16
        dx, grad_e = torch.autograd.grad(e, (x, theta), create_graph=True)
        mixed, = torch.autograd.grad(dx.square().sum()/2, theta)
        return dict(E=e.detach(), F=-dx.detach(), grad_E=grad_e.detach(), grad_force_loss=mixed.detach())

    values, result = measure(run, device, repeats)
    return dict(case="analytic_rotated_sum", edges=edges, dtype=str(dtype), optimize=optimize,
                errors=compare(expected, values), **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = torch.device(args.device)
    info = environment(device)
    for dtype in (torch.float64, torch.float32):
        for optimize in (False, True):
            row = analytic(device, dtype, optimize, repeats=args.repeats)
            print(json.dumps(dict(environment=info, **row), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
