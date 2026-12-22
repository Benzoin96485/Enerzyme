"""Partition CUDA kernel and memory activities by layer or approximate model stage.

These measurements count the summed device activity duration. Overlapping
work counts toward both activities. Unlinked launches remain unassigned.
"""

from collections import Counter, defaultdict
from contextlib import ExitStack
from typing import NamedTuple
from unittest.mock import patch

import torch

STAGES = (
    "attention_score", "attention_weights", "so2_linear", "rotation_layout",
    "activation_grid", "aggregation", "radial", "normalization", "tensor_product",
    "other_linear", "other_index_copy", "unassigned",
)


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


def targets(model):
    for prefix, seq in (("pre", model.pre_sequence), ("post", model.post_sequence)):
        for k, layer in enumerate(seq):
            yield f"{prefix}/{k}.{type(layer).__name__}", layer, "forward"
    yield "core", model, "_forward"


def summarize(rows):
    groups = defaultdict(float)
    for key, value in rows["percent"].items():
        groups[key.split("/")[0]] += value
    rows["phases"] = {key: round(value, 3) for key, value in groups.items()}
    return rows


def cuda_breakdown(model, run, device, group):
    """Profile one additional step without changing the uninstrumented model."""
    if device.type != "cuda" or group not in ("layers", "stages"):
        raise ValueError("Use layers or stages with a CUDA model.")
    scopes = [] if group == "layers" else None
    if scopes is not None and not all(hasattr(model, k) for k in ("_forward", "pre_sequence", "post_sequence")):
        raise ValueError("Layer grouping requires an Enerzyme layer stack.")
    with ExitStack() as labels, torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        with_stack=scopes is None,
    ) as trace:
        if scopes is not None:
            for key, module, method in targets(model):
                scopes.append(key)
                wrapper = torch.profiler.record_function("enerzyme/" + key)(getattr(module, method))
                labels.enter_context(patch.object(module, method, wrapper))
        else:
            for name, module in model.named_modules():
                # Scope the radial attention bias projection only on this step.
                if name.endswith(".attn_radial_bias"):
                    score = torch.profiler.record_function("radial_score")(module.forward)
                    labels.enter_context(patch.object(module, "forward", score))
        outputs = run()
        torch.cuda.synchronize(device)
    _finite(model, outputs)
    result = breakdown(activities(trace), layers=scopes)
    return summarize(result) if scopes is not None else result
