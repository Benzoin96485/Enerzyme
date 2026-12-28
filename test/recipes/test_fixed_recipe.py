"""Local fixed-graph rewrites, independently of model names and YAML templates."""

from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch import nn

from enerzyme.models.ff import build_model
from enerzyme.models.mp.ops.csr import FrozenCSR
from enerzyme.models.mp.recipe import (
    build_recipe,
    freeze_block,
    freeze_recipe,
    load_recipe,
)


DEVICES = [
    "cpu",
    pytest.param(
        "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
    ),
]
EXAMPLES = Path(__file__).resolve().parents[2] / "enerzyme/config/recipes"


@pytest.mark.parametrize("device", DEVICES)
def test_sparse_recipe_keeps_edge_order_and_respects_changed_indices(device):
    if device == "cuda":
        pytest.importorskip("triton")
    torch.manual_seed(132)
    spec = load_recipe(EXAMPLES / "sparse_attention.yaml")
    spec.update(channels=12, num_rbf=6)
    spec["schedule"] = ["attention"]
    ops = spec["blocks"]["attention"]["ops"]
    # Move the value projection after the score. The shared input still
    # dominates all uses and the independent branch is not absorbed.
    value = ops.pop(2)
    ops.insert(-6, value)
    fn = build_recipe(spec).to(device).blocks[0].fn
    i, j = torch.tensor([[2, 0, 2, 0, 0], [0, 2, 2, 1, 1]], device=device)
    layout = FrozenCSR(i, j, 4, allow_unsorted=True, triton=device == "cuda")
    frozen = freeze_block(fn, layout)
    with pytest.raises(ValueError, match="original recipe"):
        freeze_block(frozen, layout)
    assert fn.training and not frozen.training
    assert {"parallel_linear", "head_dot", "weighted_sum"} <= dict(
        frozen.fixed_ops
    ).keys()
    x = torch.randn(4, 12, device=device, requires_grad=True)
    rbf = torch.randn(5, 6, device=device, requires_grad=True)
    window = torch.rand(5, 1, device=device, requires_grad=True)

    def apply(f, left, right):
        (result,) = f(
            rbf,
            window,
            x,
            None,
            (),
            None,
            left,
            right,
            4,
            None,
            None,
            5,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        return (result, *torch.autograd.grad(result.square().sum(), (x, rbf, window)))

    with patch.object(layout, "head_dot", wraps=layout.head_dot) as dot:
        with patch.object(
            layout, "weighted_sum", wraps=layout.weighted_sum
        ) as reduction:
            other = j.clone()
            for step in range(3):
                if step == 1:
                    other[0] = 3
                if step == 2:
                    other.copy_(j)
                torch.testing.assert_close(
                    apply(frozen, i, other), apply(fn, i, other), rtol=1e-4, atol=1e-5
                )
            assert dot.call_count == reduction.call_count == 2


@pytest.mark.parametrize("name", ["et", "visnet"])
@pytest.mark.parametrize("device", DEVICES)
def test_named_attention_and_changing_support(name, device):
    if device == "cuda":
        pytest.importorskip("triton")
    torch.manual_seed(71)
    model = (
        build_model(name, build_params={"block_backend": "recipe"}, verbose=0)
        .to(device)
        .eval()
    )
    i, j = torch.where(~torch.eye(7, device=device, dtype=torch.bool))
    data = dict(
        Ra=torch.rand(7, 3, device=device) * 2,
        Za=torch.tensor([1, 6, 7, 8, 6, 1, 8], device=device),
        idx_i=i,
        idx_j=j,
        N=[7],
        batch_seg=torch.zeros(7, dtype=torch.long, device=device),
    )
    original_keys = tuple(model.state_dict())
    with torch.inference_mode():
        snapshot = freeze_recipe(model, data, triton=device == "cuda")
    assert tuple(model.state_dict()) == original_keys == tuple(snapshot.state_dict())
    with pytest.raises(ValueError, match="original recipe"):
        freeze_recipe(snapshot)
    with pytest.raises(ValueError, match="rebuild the snapshot"):
        snapshot.load_state_dict(model.state_dict())
    assert any(p.requires_grad for p in model.parameters())
    assert not any(p.requires_grad for p in snapshot.parameters())
    fn = snapshot.blocks[0].fn
    assert {"filtered_head_dot", "parallel_linear"} <= dict(fn.fixed_ops).keys()
    layout = fn._fixed_csr.layout
    assert layout.perm is not None  # self pairs appended by RangeSeparation

    def evaluate(m, delta):
        r = data["Ra"].clone()
        r[0, 1] += delta
        result = m(dict(data, Ra=r.requires_grad_()))
        return result["E"].detach(), result["Fa"].detach()

    with patch.object(layout, "head_dot", wraps=layout.head_dot) as dot:
        for delta in (0.0, 0.01, 12.0, 0.02):
            dot.reset_mock()
            ref = evaluate(model, delta)
            actual = evaluate(snapshot, delta)
            assert ref[1].abs().amax() > 0
            torch.testing.assert_close(actual, ref, atol=2e-4, rtol=2e-4)
            assert dot.called == (delta < 10)

    # The same graph with explicit self pairs yields the same forces, even
    # when the distance layer adds its epsilon to the zero displacement.
    ref = evaluate(model, 0.0)
    ids = torch.arange(7, device=device)
    data.update(idx_i=torch.cat((i, ids)), idx_j=torch.cat((j, ids)))
    for m in (model, snapshot):
        torch.testing.assert_close(evaluate(m, 0.0), ref, atol=2e-4, rtol=2e-4)


def test_projection_fanout_uses_definitions_and_preserves_all_users():
    class Maps(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Linear(5, 2)
            self.b = nn.Linear(5, 7, bias=False)
            self.c = nn.Linear(5, 2)

        def forward(self, x, y):
            first = self.a(x)
            other = first + self.c(y)
            return self.b(x), first, other

    fn = torch.fx.symbolic_trace(Maps()).double()
    with torch.inference_mode():
        ids = torch.arange(3)
        layout = FrozenCSR(ids, ids, len(ids))
        snapshot = freeze_block(fn, layout)
    assert snapshot.fixed_ops == (("parallel_linear", ("a", "b")),)
    x, y = torch.randn(2, 3, 5, dtype=torch.double, requires_grad=True)
    reference = fn(x, y)
    with torch.no_grad():
        fn.a.weight.fill_(0)
    for assign in (False, True):
        with pytest.raises(ValueError, match="rebuild the snapshot"):
            snapshot.load_state_dict(fn.state_dict(), assign=assign)
    with pytest.raises(ValueError, match="rebuild the snapshot"):
        snapshot.a.load_state_dict(fn.a.state_dict())
    torch.testing.assert_close(snapshot(x, y), reference)
    torch.testing.assert_close(
        torch.autograd.grad(snapshot(x, y)[0].sum(), x)[0],
        torch.autograd.grad(reference[0].sum(), x)[0],
    )
    handle = fn.b.register_forward_hook(lambda *a: None)
    with pytest.raises(ValueError, match="uninstrumented"):
        freeze_block(fn, layout)
    handle.remove()


def test_dynamic_projection_groups_preserve_unused_gradients_and_hooks():
    from enerzyme.models.mp.nn.radial_projection import parallel_linear

    layers = [nn.Linear(5, w).double() for w in (3, 2, 7, 4)]
    x = torch.randn(9, 5, requires_grad=True, dtype=torch.double)

    def loss(outputs):
        (f,) = torch.autograd.grad(
            outputs[0].square().sum() + outputs[2].sin().sum(), x, create_graph=True
        )
        return torch.autograd.grad(
            f.square().sum(), [x, *(m.weight for m in layers)], allow_unused=True
        )

    actual = loss(parallel_linear(x, *layers))
    assert actual[2] is None and actual[4] is None
    torch.testing.assert_close(actual, loss([m(x) for m in layers]))
    calls = []
    handle = layers[1].register_forward_hook(lambda *args: calls.append(True))
    parallel_linear(x, *layers)
    handle.remove()
    assert calls == [True]


def test_dependent_projection_groups_and_mutation_barrier():
    class Maps(nn.Module):
        def __init__(self, inplace):
            super().__init__()
            self.inplace = inplace
            self.a, self.b, self.c, self.d = [nn.Linear(4, 4) for _ in range(4)]

        def forward(self, x):
            y = self.a(x)
            if self.inplace:
                x.add_(1)
            return self.b(x), self.c(y), self.d(y)

    ids = torch.arange(3)
    layout = FrozenCSR(ids, ids, len(ids))
    fn = torch.fx.symbolic_trace(Maps(False))
    snapshot = freeze_block(fn, layout)
    assert len(snapshot.fixed_ops) == 2
    x = torch.randn(3, 4)
    torch.testing.assert_close(snapshot(x), fn(x))
    with pytest.raises(ValueError, match="functional"):
        freeze_block(torch.fx.symbolic_trace(Maps(True)), layout)
