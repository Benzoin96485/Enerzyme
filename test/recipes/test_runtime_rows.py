"""Frozen projections and per-evaluation rows on a standalone atomic recipe."""

from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from enerzyme.models.mp.ops.csr import FrozenCSR
from enerzyme.models.mp.recipe import build_recipe, freeze_recipe, load_recipe
from enerzyme.models.mp.recipe.fixed import _Sparse


def attention():
    path = Path(__file__).resolve().parents[2] / "enerzyme/config/recipes/sparse_attention.yaml"
    spec = load_recipe(path)
    spec.update(channels=12, num_rbf=6)
    return spec


def fields(n, i, j):
    return dict(
        atom_embedding=torch.randn(n, 12, dtype=torch.double, requires_grad=True),
        idx_i_sr=i,
        idx_j_sr=j,
        Dij_sr=torch.rand(len(i), dtype=torch.double, requires_grad=True),
        rbf=torch.randn(len(i), 6, dtype=torch.double, requires_grad=True),
    )


def test_frozen_attention_owns_rows_for_each_pending_vjp(monkeypatch):
    torch.manual_seed(17)
    net = build_recipe(attention()).double().eval()
    with torch.inference_mode():
        live = freeze_recipe(net)
    fn = live.blocks[0].fn
    assert {"parallel_linear", "head_dot", "weighted_sum"} <= dict(fn.fixed_ops).keys()
    assert tuple(net.state_dict()) == tuple(live.state_dict())
    assert not hasattr(fn, "_fixed_csr") and not any(p.requires_grad for p in live.parameters())
    code, weights = fn.code, fn._parallel_linear_0.weight
    seen, pending = [], []

    def trace(name):
        original = getattr(FrozenCSR, name)

        def run(layout, *args, **kw):
            seen.append((name, layout))
            return original(layout, *args, **kw)

        monkeypatch.setattr(FrozenCSR, name, run)

    trace("head_dot")
    trace("weighted_sum")

    i, j = torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long)
    previous = None
    for n, left, right in (
        (4, [2, 0, 2, 0, 0], [0, 2, 1, 1, 1]),
        (4, [2, 0, 2, 0, 0], [3, 1, 3, 2, 1]),
        (3, [0, 0, 2], [1, 2, 0]),
        (2, [], []),
        (5, [0, 3, 0, 2], [2, 0, 2, 4]),
    ):
        i.resize_(len(left)).copy_(torch.tensor(left))
        j.resize_(len(right)).copy_(torch.tensor(right))
        data = fields(n, i, j)
        expected = net.get_output(**dict(data, idx_i_sr=i.clone(), idx_j_sr=j.clone()))["atom_feature"]
        seen.clear()
        actual = live.get_output(**data)["atom_feature"]
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
        assert [name for name, _ in seen] == ["head_dot", "weighted_sum"] * 2
        layout = seen[0][1]
        assert layout is not previous and all(g is layout for _, g in seen)
        assert (layout.perm is not None) == (left != sorted(left))
        if left:
            assert layout.i.data_ptr() != i.data_ptr() and layout.j.data_ptr() != j.data_ptr()
        assert fn.code == code and fn._parallel_linear_0.weight is weights
        previous = layout
        pending.append((actual, expected, tuple(v for v in data.values() if v.requires_grad)))
    i.fill_(0)
    j.fill_(0)
    for actual, expected, inputs in reversed(pending):
        g = torch.randn_like(actual)
        empty = not len(inputs[1])
        a = torch.autograd.grad(actual, inputs, g, allow_unused=empty)
        b = torch.autograd.grad(expected, inputs, g, allow_unused=empty)
        if empty:
            assert a[1:] == b[1:] == (None, None)
        torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-12)


def test_frozen_rows_honor_cutoffs_and_reject_bypassed_hooks():
    torch.manual_seed(29)
    spec = attention()
    spec["blocks"]["near"] = dict(deepcopy(spec["blocks"]["attention"]), cutoff=0.5)
    spec["schedule"] = ["attention", "near", "attention", "near"]
    net = build_recipe(spec).double().eval()
    with net.blocks[0].fn.op_query.register_forward_hook(lambda *_: None), pytest.raises(
        ValueError, match="uninstrumented"
    ):
        freeze_recipe(net)
    live = freeze_recipe(net)
    i, j = torch.tensor([[0, 2, 0, 2, 1], [1, 1, 2, 1, 0]])
    data = fields(3, i, j)
    data["Dij_sr"] = torch.tensor([0.2, 0.5, 0.3, 0.6, 0.1], dtype=torch.double, requires_grad=True)
    with live.blocks[0].fn.op_query.register_forward_pre_hook(lambda *_: None), pytest.raises(
        ValueError, match="uninstrumented"
    ):
        live.get_output(**data)
    with patch.object(_Sparse, "from_indices", wraps=_Sparse.from_indices) as build:
        actual = live.get_output(**data)
        assert [len(c.args[0]) for c in build.call_args_list] == [5, 3]
    torch.testing.assert_close(actual, net.get_output(**data), rtol=1e-12, atol=1e-12)

    live.blocks[0].fn.op_query.weight.add_(0.25)
    with pytest.raises(ValueError, match="rebuild the snapshot"):
        live.get_output(**data)


def test_frozen_rows_reject_rebinding_between_shared_weights():
    net = build_recipe(attention()).double().eval()
    fn = net.blocks[0].fn
    fn.op_value.weight = fn.op_query.weight
    live = freeze_recipe(net)
    data = fields(3, *torch.tensor([[0, 2, 0], [1, 1, 2]]))
    torch.testing.assert_close(live.get_output(**data), net.get_output(**data), rtol=1e-12, atol=1e-12)
    fn = live.blocks[0].fn
    fn.op_value.weight = fn.op_key.weight
    with pytest.raises(ValueError, match="rebuild the snapshot"):
        live.get_output(**data)
