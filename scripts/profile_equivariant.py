"""Measure native equivariant stacks on a fixed molecular graph.

    CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=1 python -m scripts.profile_equivariant --out profile.json
    python -m scripts.profile_equivariant --only e2former_v3 dpa4 --device cpu

CUDA stage percentages describe active device work. A separate warmed run
measures synchronized latency and peak live tensor memory without profiling.
The CPU option only measures latency. Use PyTorch with Kineto activity types
and linked correlation IDs to collect the CUDA breakdown.

The stage names describe measured scopes. SO(2) includes order-wise
convolution blocks, activation_grid includes grid projections and gates,
and aggregation includes scatter outside attention. attention_score includes
explicit query/key stages. Shared projections embedded in another operation
stay with that operation. attention_weights includes softmax reductions
and the Flash softplus gate. Other linear and indexing kernels have their
own groups. Unlinked launches stay in the unassigned remainder.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import gc
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
from typing import NamedTuple
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from enerzyme.diagnostics.harness import build, make_batch, measure_energy_forces


ROOT = Path(__file__).resolve().parents[1]
MODELS = (
    "escn", "esen", "equiformer_v2", "equiformer_v3", "e2former", "e2former_v2",
    "e2former_v3", "e2former_v3_flash", "e2former_lsr", "dpa4", "tece",
)
CUTOFF = 5.0
SEED = 41
ROTATION = [0.411, -0.237, 0.163]
STAGES = (
    "attention_score", "attention_weights", "so2_linear", "rotation_layout",
    "activation_grid", "aggregation", "radial", "normalization", "tensor_product",
    "other_linear", "other_index_copy", "unassigned",
)


def molecular_batch(device):
    source = json.loads((ROOT / "test/pretrained_doublet.json").read_text())
    # Keep the geometry and avoid exact polar-axis bonds in Euler rotations.
    positions = Rotation.from_rotvec(ROTATION).apply(source["positions"])
    numbers = np.array(source["numbers"])
    batch = make_batch([dict(Ra=positions, Za=numbers, N=len(numbers), Q=-1., S=1.)], torch.float32)
    batch["hoh_o_mask"] = batch["Za"] == 8  # Only oxygen in this fixture belongs to water.
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def _stage(name, parent, source):
    """Classify Python scopes and inline operations, giving each launch one owner."""
    fn = name.rsplit(": ", 1)[-1]
    cls = fn.rsplit("_", 1)[0] if name.startswith("nn.Module: ") else ""
    # Include reductions inside softmax in the normalization cost.
    if parent == "attention_weights" or "/mp/ops/softmax.py(" in name or fn in (
        "attention_weights", "aten::softmax", "aten::_softmax"
    ):
        return "attention_weights"
    if cls in ("SO3Linear2Scalar", "QKAlphaModule", "DotAlphaModule") or fn in (
        "_weights", "_complex_qk_attention", "sparse_qk", "sparse_head_dot", "head_dot", "radial_score"
    ):
        return "attention_score"
    if parent == "attention_score":
        return parent
    if fn in ("sparse_v_agg", "sparse_weighted_sum", "weighted_sum", "scatter_sum", "_reduce_edge") or (
        "/mp/aggregate.py(" in name
    ):
        return "aggregation"
    if any(part in name for part in (
        "/equivariant/rotation/", "/wigner_otf.py(", "/equivariant/layout.py(", "/so2/coefficient_mapping.py(",
    )) or fn in ("_rotate", "_rotate_inv", "_m_primary", "_l_primary", "project_D_to_m",
                 "project_Dt_from_m", "to_order", "to_degree", "edge_rotation"):
        return "rotation_layout"
    if "/e2former/so2_tensor_product.py(" in name and fn == "forward_linear":
        return "so2_linear"
    if cls == "SO2_TP_givenl2":
        return "tensor_product"
    if any(part in name for part in ("/so2/ops.py(", "/so2/conv.py(", "/so2/focus.py(")) or cls == "OrderLinear":
        return "so2_linear"
    if fn in ("_grid_act", "to_grid", "_from_grid", "from_grid") or any(part in name for part in (
        "/s2/activation", "/s2/grid.py(", "/s2grid.py(", "/so2/gate.py(", "/nn/activation",
    )) or cls in ("GatedSwiGLUGridMLP", "SO3GatedActivation", "SiLU", "GELU", "ReLU"):
        return "activation_grid"
    if "/nn/radial_mlp.py(" in name or "/basis/radial.py(" in name or cls == "DynamicRadialDegreeMixer":
        return "radial"
    if "/nn/norm.py(" in name or "LayerNorm" in cls or "RMSNorm" in cls:
        return "normalization"
    if "/so2/product.py(" in name or "/tensor_product.py(" in name or "/wigner6j.py(" in name:
        return "tensor_product"
    if not parent:
        # These rotations and score projections are inline. Require an
        # exact operator match in the closest enclosing model function.
        if name == "aten::einsum" and "/dpa4/so2.py(" in source:
            return "rotation_layout"
        if name == "aten::bmm" and "/e2former/so2_tensor_product.py(" in source:
            return "rotation_layout"
        if source.endswith(": _messages"):
            if name == "aten::bmm" and "/tece/interaction.py(" in source:
                return "rotation_layout"
            if name == "aten::einsum" and "/equiformer_v" in source:
                return "attention_score"
        if "/sph/linear.py(" in name or "/e3nn/linear.py(" in name or name == "aten::linear":
            return "other_linear"
        if name in ("aten::index", "aten::index_select", "aten::gather", "aten::cat",
                    "aten::copy_", "aten::contiguous", "aten::clone"):
            return "other_index_copy"
    return parent


class Activity(NamedTuple):
    activity_type: str
    name: str
    start: int
    end: int
    id: int = 0
    linked_correlation_id: int = 0
    thread: int = 0
    fwd_thread: int = 0
    sequence_nr: int = -1
    scope: int = 0


def activities(trace):
    # The generic FunctionEvent tree can overflow Python recursion on LSR
    # double backward. Read flat Kineto intervals in nanoseconds instead.
    raw = trace.profiler.kineto_results.events()
    if raw and not (hasattr(raw[0], "activity_type") and hasattr(raw[0], "linked_correlation_id")):
        raise RuntimeError("This PyTorch build lacks Kineto event types or correlation IDs.")
    rows = [Activity(
        e.activity_type(), e.name(), e.start_ns(), e.end_ns(), e.correlation_id(),
        e.linked_correlation_id(), e.start_thread_id(), e.fwd_thread_id(), e.sequence_nr(), e.scope(),
    ) for e in raw if e.activity_type() in {
        "cpu_op", "python_function", "user_annotation", "kernel", "gpu_memcpy", "gpu_memset"
    }]
    return sorted(rows, key=lambda e: (e.start, -e.end))


def launch_owners(events, *, layer_scopes=False):
    """Map CPU correlation IDs to stages, including coordinate and parameter VJPs.

    Kineto CPU events are sorted by start time with parents first. Autograd
    sequence numbers are thread-local and can repeat until a node is created.
    Remember the latest creator on its thread. A differentiable backward can
    itself create nodes for the later force-loss backward.
    """
    creators, launches = {}, {}
    scopes = defaultdict(list)
    for event in events:
        # CUDA runtime events can cross Python frame boundaries and break
        # Kineto's cpu_parent links. Use containment on the launching thread
        # and keep only model frames, modules and ATen/autograd operations.
        is_layer = layer_scopes and event.activity_type == "user_annotation" and event.name.startswith("enerzyme/")
        if event.activity_type == "python_function":
            if layer_scopes:
                continue
            if "/models/" not in event.name and not event.name.startswith("nn.Module: "):
                continue
        elif not is_layer and event.activity_type != "cpu_op" and event.name != "radial_score":
            continue
        stack = scopes[event.thread]
        while stack and stack[-1][0] <= event.start:
            stack.pop()
        parent, source = None, ""
        for end, stage, frame in reversed(stack):
            if end >= event.end:
                parent, source = stage, frame
                break
        if "/models/" in event.name:
            source = event.name
        backward = event.scope == 1 or event.name.startswith("autograd::engine::evaluate_function:")
        if backward:
            stage = creators.get((event.fwd_thread, event.sequence_nr))
        else:
            if layer_scopes:
                stage = event.name.removeprefix("enerzyme/") if is_layer else parent
            else:
                stage = _stage(event.name, parent, source)
            if event.sequence_nr >= 0 and event.activity_type == "cpu_op":
                creators[event.thread, event.sequence_nr] = stage
        stack.append((event.end, stage, source))
        if event.id and event.activity_type == "cpu_op":
            launches[event.id] = stage, event.name
    return launches


def breakdown(events, *, layers=None):
    owners = launch_owners(events, layer_scopes=layers is not None)
    stages = STAGES if layers is None else (*layers, "unassigned")
    times, residual = Counter(), Counter()
    activities = Counter()
    for event in events:
        # CUDA user annotations, CPU parents and their inclusive times are
        # deliberately excluded. Each device activity enters this sum once.
        if event.activity_type not in ("kernel", "gpu_memcpy", "gpu_memset"):
            continue
        stage, op = owners.get(event.linked_correlation_id, (None, "unlinked"))
        duration = (event.end - event.start) / 1000
        times[stage or "unassigned"] += duration
        activities[event.activity_type] += 1
        if not stage:
            residual[op] += duration
    total = sum(times.values())
    if not total or not activities["kernel"]:
        raise RuntimeError("No CUDA kernel events. Check PyTorch Kineto/CUPTI support and permissions.")
    return {
        "activity_us": round(total, 3),
        "activities": dict(activities),
        "percent": {stage: round(100 * times[stage] / total, 3) for stage in stages},
        "unassigned_top_us": {k: round(v, 3) for k, v in residual.most_common(5)},
    }


def _finite(model, outputs):
    checks = [torch.isfinite(t).all() for t in outputs]
    checks += [torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None]
    if not torch.stack(checks).all():
        raise ValueError("Non-finite energy, force or parameter gradient")


def measure(arch, batch, repeats):
    from enerzyme.models.presets import default_params

    params, layers = default_params(arch)
    params["cutoff_sr"] = CUTOFF
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    model = build(arch, layers, params).float()
    digest = hashlib.sha256()
    for name, value in sorted(model.named_parameters()):
        digest.update(name.encode())
        digest.update(value.detach().numpy().tobytes())
    result = {"parameters": sum(p.numel() for p in model.parameters()), "parameter_sha256": digest.hexdigest()}
    device = batch["Ra"].device
    model.to(device)
    for mode, training in (("energy_forces", False), ("force_training", True)):
        ms, peak, outputs = measure_energy_forces(model, batch, training, repeats)
        _finite(model, outputs)
        row = {"median_ms": round(ms, 3), "peak_allocated_mib": round(peak, 2) if peak is not None else None}
        result[mode] = row
        if device.type == "cuda":
            model.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            with ExitStack() as labels, torch.profiler.profile(activities=[
                torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA
            ], with_stack=True) as trace:
                # DPA4 exposes the logits as one ordinary Linear among several.
                # Mark that exact module only for the instrumented step.
                for name, module in model.named_modules():
                    if name.endswith(".attn_radial_bias"):
                        score = torch.profiler.record_function("radial_score")(module.forward)
                        labels.enter_context(patch.object(module, "forward", score))
                out = model({**batch, "Ra": batch["Ra"].detach().requires_grad_()})
                if training:
                    (out["E"].square().mean() + out["Fa"].square().mean()).backward()
                torch.cuda.synchronize()
            _finite(model, (out["E"], out["Fa"]))
            row["cuda"] = breakdown(activities(trace))
            del out, trace
            gc.collect()
        print(arch, mode, row["median_ms"], row["peak_allocated_mib"], file=sys.stderr, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--only", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(2)
    batch = molecular_batch(args.device)
    i, j = batch["idx_i"], batch["idx_j"]
    dist = (batch["Ra"][j] - batch["Ra"][i]).norm(dim=-1)
    report = {
        "base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "local_model_changes": bool(subprocess.check_output(
            ["git", "status", "--porcelain", "--", "enerzyme/models"], cwd=ROOT
        )),
        "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name() if args.device == "cuda" else "CPU",
        "cuda": torch.version.cuda if args.device == "cuda" else None,
        "precision": "FP32, highest matmul precision, eager",
        "source": "test/pretrained_doublet.json",
        "rotation_vector_rad": ROTATION,
        "charge": -1,
        "spin": 1,
        "atoms": len(batch["Ra"]),
        "candidate_edges": i.numel(),
        "cutoff_angstrom": CUTOFF,
        "inside_cutoff": int((dist < CUTOFF).sum()),
        "seed": SEED,
        "warmup": 3,
        "timing_repeats": args.repeats,
        "timing": "Synchronized median without profiler. Peak allocated tensor memory includes model and batch.",
        "force_training": "zero_grad(set_to_none=True), E and F, backward(mean(E²) + mean(F²)), no optimizer",
        "profile": ("Separate single step. Percent of summed CUDA kernels, copies and memsets by launch scope."
                    if args.device == "cuda" else None),
        "models": {},
    }
    for arch in args.only:
        report["models"][arch] = measure(arch, batch, args.repeats)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        gc.collect()


if __name__ == "__main__":
    main()
