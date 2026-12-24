"""Profiler accounting checks using synthetic Kineto event trees on CPU."""
import pytest

from enerzyme.diagnostics.profiling import Activity, breakdown


def cpu(name, start, end, correlation=0, seq=-1, thread=1, origin=0):
    return Activity("cpu_op" if correlation else "python_function", name, start, end, id=correlation,
                    sequence_nr=seq, thread=thread, fwd_thread=origin, scope=int(origin > 0))


def gpu(correlation, duration, activity="kernel"):
    return Activity(activity, "kernel", 0, duration * 1000, linked_correlation_id=correlation)


def test_count_device_events_once_and_keep_softmax_scatter_local():
    score = cpu("enerzyme/models/e2former/v3.py(60): _weights", 1, 20)
    norm = cpu("enerzyme/models/mp/ops/attention.py(45): attention_weights", 2, 11)
    reduction = cpu("enerzyme/models/mp/ops/scatter.py(56): scatter_sum", 3, 10)
    add = cpu("aten::scatter_add_", 4, 9, 5)
    logits = cpu("aten::mul", 12, 19, 6)
    result = breakdown([score, norm, reduction, add, logits,
                        gpu(0, 99, "gpu_user_annotation"), gpu(5, 2), gpu(6, 1), gpu(50, 1, "gpu_memcpy")])
    assert result["activity_us"] == 4
    assert result["percent"]["attention_weights"] == 50
    assert result["percent"]["attention_score"] == 25
    assert result["percent"]["aggregation"] == 0
    assert result["percent"]["unassigned"] == 25


def test_autograd_ownership_survives_double_backward_and_thread_local_sequences():
    forward = cpu("enerzyme/models/mp/equivariant/rotation/so3_rotation.py(38): rotate", 1, 10)
    product = cpu("aten::bmm", 2, 9, 1, seq=12)
    first = cpu("BmmBackward0", 11, 20, correlation=2, seq=12, thread=2, origin=1)
    derived = cpu("aten::bmm", 12, 19, 3, seq=12, thread=2)
    # A later event on another thread must not steal the derived operation.
    unrelated = cpu("aten::linear", 21, 30, correlation=4, seq=12, thread=1)
    second = cpu("BmmBackward0", 31, 40, correlation=5, seq=12, thread=2, origin=2)
    result = breakdown([forward, product, first, derived, unrelated, second, gpu(1, 1), gpu(3, 2), gpu(5, 3)])
    assert result["percent"]["rotation_layout"] == 100
    with pytest.raises(RuntimeError, match="No CUDA kernel"):
        breakdown([forward, product])


def test_crossing_cuda_runtime_event_cannot_claim_model_scopes():
    rotation = cpu("enerzyme/models/dpa4/so2.py(390): forward", 1, 20)
    overlap = Activity("cuda_runtime", "cudaLaunchKernel", 2, 34)
    projection = cpu("aten::einsum", 3, 16, 1)
    bmm = cpu("aten::bmm", 4, 14, 2)
    outside = cpu("aten::bmm", 24, 30, 3)
    result = breakdown([rotation, overlap, projection, bmm, outside, gpu(2, 3), gpu(3, 1)])
    assert result["percent"]["rotation_layout"] == 75
    assert result["percent"]["unassigned"] == 25


def test_layer_ownership_across_force_layer_and_higher_derivatives():
    key = "pre/0.Distance"
    events = [
        Activity("user_annotation", "enerzyme/" + key, 1, 10, thread=1),
        cpu("enerzyme/models/layers/distance.py(42): forward", 2, 9),
        cpu("aten::norm", 3, 8, 1, seq=12),
        Activity("user_annotation", "enerzyme/post/0.Force", 11, 25, thread=1),
        cpu("NormBackward0", 12, 19, 2, seq=12, origin=1),
        cpu("aten::mul", 13, 18, 3, seq=13),
        cpu("aten::neg", 20, 24, 4),
        cpu("MulBackward0", 26, 30, 5, seq=13, origin=1),
        gpu(1, 1), gpu(3, 2), gpu(4, 2), gpu(5, 3),
    ]
    result = breakdown(events, layers=[key, "post/0.Force"])
    assert result["percent"] == {key: 75, "post/0.Force": 25, "unassigned": 0}
