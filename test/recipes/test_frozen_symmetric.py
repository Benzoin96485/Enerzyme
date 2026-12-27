"""One-column U contractions with frozen or live weights."""

from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch import nn

from enerzyme.diagnostics.harness import make_batch, random_molecules
from enerzyme.models.mp.equivariant.e3nn.symmetric_contraction import SymmetricContraction
from enerzyme.models.mp.recipe import cubic, freeze_recipe, load_recipe, prepare_frozen_products


DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")),
]


def _product(degree=3, columns=1):
    ir = "3x0e + 3x1o"
    return SymmetricContraction(ir, ir, degree, num_elements=columns).eval().double().requires_grad_(False)


@pytest.mark.parametrize("device", DEVICES)
def test_mixed_degrees_with_live_attribute(device):
    torch.manual_seed(705)
    m = _product().to(device)
    # Exercise an inactive output and a nonsymmetric tensor in the same pack.
    for nu in (1, 2, 3):
        u = m.contractions[-1].U_tensors(nu)
        u.normal_()
        u[1].zero_()
    x = torch.randn(4, 3, 8, dtype=torch.double, device=device)[..., ::2].requires_grad_()
    y = x.new_tensor([0., -.75, 1., 2.])[:, None].requires_grad_()
    probe = torch.randn(4, 12, dtype=x.dtype, device=device)

    def evaluate():
        out = m(x, y)
        grads = torch.autograd.grad((probe * out.sin()).sum(), (x, y), create_graph=True)
        second = torch.autograd.grad(sum(g.square().sum() for g in grads), (x, y))
        return out, *grads, *second

    keys = tuple(m.state_dict())
    expected = evaluate()
    with torch.inference_mode():
        packed = prepare_frozen_products(m)
    assert packed == {"": sum(t.numel() * t.element_size() for t in m._frozen_cubic.buffers())}
    assert keys == tuple(m.state_dict())
    with patch.object(cubic, "_jacobian", wraps=cubic._jacobian) as compute:
        actual = evaluate()
        assert compute.call_count == 2
    torch.testing.assert_close(actual, expected, rtol=2e-11, atol=2e-11)
    assert actual[2][0].abs() > 0
    assert torch.autograd.gradcheck(m, (x, y), fast_mode=True)
    assert torch.autograd.gradgradcheck(m, (x, y), fast_mode=True)
    seeds = torch.stack([probe, -probe])
    batched = torch.autograd.grad(m(x, y), (x, y), seeds, is_grads_batched=True)
    prepare_frozen_products(m, max_bytes=0)
    assert not hasattr(m, "_frozen_cubic")
    refs = [torch.autograd.grad(m(x, y), (x, y), v) for v in seeds]
    torch.testing.assert_close(batched, tuple(torch.stack(z) for z in zip(*refs)))


def test_frozen_products_budget_and_eligibility():
    m = _product()
    with pytest.raises(ValueError, match="frozen"):
        prepare_frozen_products(m.requires_grad_(True))
    with pytest.raises(ValueError, match="eval"):
        prepare_frozen_products(m.requires_grad_(False).train())
    with pytest.raises(ValueError, match="max_bytes"):
        prepare_frozen_products(m.eval(), max_bytes=-1)
    assert not prepare_frozen_products(m.float())
    assert not prepare_frozen_products(_product(columns=2))
    assert not prepare_frozen_products(_product(degree=2))
    m.double()
    size = prepare_frozen_products(m)[""]
    pair = nn.ModuleList([m, _product()]).eval()
    assert prepare_frozen_products(pair, max_bytes=size) == {"0": size}
    assert not prepare_frozen_products(pair, max_bytes=size - 1)
    assert all(not hasattr(layer, "_frozen_cubic") for layer in pair)


def test_prepare_skips_dynamic_and_nonfinite_weights():
    class Counter(nn.Module):
        def forward(self, value):
            calls.append(1)
            return value

    calls = []
    m = _product()
    nn.utils.parametrize.register_parametrization(m.contractions[0], "weights_max", Counter())
    calls.clear()
    assert prepare_frozen_products(m) == {}
    assert not calls
    m = _product()
    m.contractions[-1].weights[0].fill_(float("inf"))
    assert prepare_frozen_products(m) == {}


@pytest.mark.parametrize("which", ["weight", "basis", "underflow", "input"])
def test_extreme_finite_cubic_factors(which):
    m = SymmetricContraction("1x0e+1x1o", "1x0e", 3, num_elements=1).double().eval().requires_grad_(False)
    c = m.contractions[0]
    for p in c.parameters():
        p.zero_()
    x0, y0 = 1., 1.
    if which == "underflow":
        # (3*U)*b and 3*(U*b) round differently near the subnormal limit.
        c.U_tensors(3)[0, 0, 0, 0] = 1e-300
        c.weights_max[0, 0, 0] = 1e-24
        x0, y0 = 1e100, 1e30
    elif which == "input":
        # x**3 fits, but 3*x**3 overflows before multiplication by y.
        c.weights_max[0, 0, 0] = 1.
        x0, y0 = 4.5e102, 1e-300
    else:
        c.weights[1][0, 0, 0] = 8e307 if which == "weight" else 1.
        if which == "basis":
            c.U_tensors(1)[0, 0] = 8e307
    x = torch.tensor([[[x0, 0., 0., 0.]]], dtype=torch.double, requires_grad=True)
    y = torch.tensor([[y0]], dtype=torch.double, requires_grad=True)

    def values():
        out = m(x, y)
        dx, dy = torch.autograd.grad(out.sum(), (x, y), create_graph=True)
        mixed, = torch.autograd.grad(dx[..., 0].sum(), y)
        return out, dx, dy, mixed

    expected = values()
    assert all(torch.isfinite(t).all() for t in expected)
    assert bool(prepare_frozen_products(m)) == (which == "input")
    torch.testing.assert_close(values(), expected, atol=0, rtol=2e-15)


def test_private_copy_preserves_only_current_frozen_tables():
    import copy
    from enerzyme.models.mp.calibration import _copy_model
    from enerzyme.models.mp.replay import _shared_snapshot

    model = _product()
    assert prepare_frozen_products(model)
    x = torch.randn(3, 3, 4, dtype=torch.double)
    y = torch.randn(3, 1, dtype=torch.double)
    expected = model(x, y)
    for replica in (_copy_model(model), _shared_snapshot(model)[0]):
        with patch.object(cubic, "_jacobian", wraps=cubic._jacobian) as compute:
            torch.testing.assert_close(replica(x, y), expected)
            compute.assert_called_once()
    # General-purpose copies do not get private snapshot privileges.
    with patch.object(cubic, "_jacobian", side_effect=AssertionError):
        torch.testing.assert_close(copy.deepcopy(model)(x, y), expected)
        model.contractions[0].weights_max.zero_()
        torch.testing.assert_close(_copy_model(model)(x, y), model(x, y))


def test_retying_an_alias_invalidates_the_pack():
    m = SymmetricContraction("2x0e+2x1o", "2x0e+2x0e+2x0e", 3, num_elements=1)
    m.double().eval().requires_grad_(False)
    a, b, c = m.contractions
    c.weights_max = a.weights_max
    assert prepare_frozen_products(m)
    # The list of unique parameters is unchanged.
    c.weights_max = b.weights_max
    x = torch.randn(3, 2, 4, dtype=torch.float64)
    y = torch.randn(3, 1, dtype=torch.float64)
    with patch.object(cubic, "_jacobian", side_effect=AssertionError):
        torch.testing.assert_close(m(x, y), torch.cat([op(x, y) for op in (a, b, c)], -1))


def test_symmetric_plan_respects_hooks_species_and_changed_parameters():
    torch.manual_seed(507)
    m = _product()
    x = torch.randn(2, 3, 4, dtype=torch.double)
    y = torch.randn(2, 1, dtype=torch.double)
    labels = torch.zeros(len(x), dtype=torch.long)

    def literal(a, b, species=None):
        return torch.cat([c(a, b, species) for c in m.contractions], -1)

    assert prepare_frozen_products(m)
    with patch.object(cubic, "_jacobian", side_effect=AssertionError):
        with m.contractions[0].register_forward_hook(lambda layer, args, out: out + 1):
            torch.testing.assert_close(m(x, y), literal(x, y))
        torch.testing.assert_close(m(x, y, labels), literal(x, y, labels))
        torch.testing.assert_close(m.train()(x, y), literal(x, y))
        m.eval()
        with torch.autocast("cpu"):
            torch.testing.assert_close(m(x, y), literal(x, y))
        torch.testing.assert_close(
            torch.func.jvp(m, (x, y), (x, y)), torch.func.jvp(literal, (x, y), (x, y))
        )
        m.contractions[-1].weights_max.zero_()
        torch.testing.assert_close(m(x, y), literal(x, y))
        assert prepare_frozen_products(m)
        m._frozen_cubic.weight_0.fill_(1)
        torch.testing.assert_close(m(x, y), literal(x, y))
        assert prepare_frozen_products(m)
        m.load_state_dict(_product().state_dict())
        torch.testing.assert_close(m(x, y), literal(x, y))
        assert prepare_frozen_products(m)
        t = m.contractions[0].weights[0].requires_grad_()
        assert torch.autograd.grad(m(x, y).sum(), t)[0].abs().max() > 0


@pytest.mark.parametrize("device", DEVICES)
def test_conditioned_recipe_forces(device):
    from enerzyme.certification import load_model

    spec = load_recipe(Path(__file__).parents[2] / "enerzyme/config/recipes/cluster_correlation.yaml")
    ops = spec["blocks"]["correlation"]["ops"]
    ops[next(i for i, op in enumerate(ops) if op[0] == "square")] = [
        "square", "irreps_symmetric", "features", "density",
        {"out": "Cx0e + Cx1o + Cx2e", "correlation": 3},
    ]
    model = load_model(spec, init_seed=715, device=device, dtype=torch.double).eval()
    frozen = freeze_recipe(model)
    assert "symmetric_cubic" in dict(frozen.blocks[0].fn.fixed_ops)
    for sizes in ([4, 6], [5]):
        values = make_batch(random_molecules(724, sizes), torch.double)
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in values.items()}

        def run(net):
            out = net(dict(batch, Ra=batch["Ra"].detach().requires_grad_()))
            return out["E"], out["Fa"]

        with patch.object(cubic, "_jacobian", wraps=cubic._jacobian) as compute:
            actual = run(frozen)
            assert compute.call_count > 0
        torch.testing.assert_close(actual, run(model), atol=2e-11, rtol=2e-11)
        assert actual[1].abs().max() > 0

    if device == "cpu":
        from enerzyme.diagnostics.benchmark import benchmark

        with patch.object(cubic, "_jacobian", wraps=cubic._jacobian) as compute:
            benchmark(frozen, random_molecules(725, [4])[0], mode="frozen", repeats=1, warmup=1)
            assert compute.called
        from enerzyme import assess

        model.requires_grad_(False)
        before = assess(model)
        assert prepare_frozen_products(model)
        with patch.object(cubic, "_jacobian", wraps=cubic._jacobian) as compute:
            after = assess(model, dataset=[random_molecules(725, [4])[0]], mode="frozen")
            assert compute.called
        assert after["contracts"] == before["contracts"]
        assert after["model"]["weights"] == before["model"]["weights"]
        assert after["model"]["buffers_sha256"] != before["model"]["buffers_sha256"]
        next(model.parameters()).zero_()
        assert assess(model)["model"]["weights_changed"]
        next(frozen.blocks[0].parameters()).zero_()
        with pytest.raises(ValueError, match="rebuild"):
            benchmark(frozen, random_molecules(725, [4])[0], mode="frozen", repeats=1, warmup=1)
