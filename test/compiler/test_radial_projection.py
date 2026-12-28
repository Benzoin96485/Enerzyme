"""Radial grouping, learned Gaussian windows and PhysNet force derivatives."""

import pytest
import torch
from torch.nn import functional as F

from enerzyme.models.layers.rbf import ExponentialGaussianRBFLayer
from enerzyme.models.mp.basis.radial import RadialBasis
from enerzyme.models.mp.nn.radial_projection import parallel_linear, project_radial_group
from enerzyme.models.physnet.interaction import InteractionBlock
from enerzyme.models.mp.fusion import compile_layers
from scripts.benchmarks.operators.bench_radial_projection import check_group, physnet_model


devices = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))]


def _derivatives(value, args, probe, directions, third=False):
    first = torch.autograd.grad(value, args, probe, create_graph=True)
    second = torch.autograd.grad(first, (*args, probe), directions, create_graph=third)
    higher = torch.autograd.grad(sum(v.square().mean() for v in second), args) if third else ()
    return value, first, second, higher


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("flavor,weighted,external", [
    ("PhysNet", False, False), ("PhysNet", True, True), ("SpookyNet", False, True),
])
def test_exponential_gaussian_mixed_derivatives(device, dtype, flavor, weighted, external):
    torch.manual_seed(55)
    x = torch.linspace(0., 5.2, 2071, dtype=dtype, device=device)
    x[:5] = x.new_tensor([0., 1e-10, 5. - 1e-6, 5., 5.1])
    x.requires_grad_()
    window = torch.rand_like(x, requires_grad=True) if external else None
    options = dict(init_width_flavor=flavor, exp_weighting=weighted)
    layer = ExponentialGaussianRBFLayer(33, cutoff_sr=5., use_fused_rbf=True, **options).to(x)
    plain = RadialBasis("exp_gaussian", 33, 5., **options).to(x)
    plain.load_state_dict(layer.state_dict(), strict=True)
    result = layer.get_rbf(x, window)
    if device == "cuda" and not weighted:
        pytest.importorskip("triton")
        assert type(result.grad_fn).__name__ == "_ExpansionBackward"
    if not external:
        assert torch.count_nonzero(result[x >= 5.]) == 0
    probe = (torch.randn_like(result) * .1).requires_grad_()
    coordinates = (x, window) if external else (x,)
    args = (*coordinates, *layer.parameters())
    directions = tuple(torch.randn_like(p) * .01 for p in args)
    third = weighted and dtype == torch.float64
    actual = _derivatives(result, args, probe, directions, third)
    expected = _derivatives(plain(x, window), (*coordinates, *plain.parameters()), probe, directions, third)
    tol = 1e-4 if dtype == torch.float32 else 1e-10
    torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)


@pytest.mark.parametrize("device", devices)
def test_projection_group_gradients_and_limits(device):
    xs = torch.randn(13, 17, device=device, dtype=torch.double, requires_grad=True)
    rbf = xs.T
    weights = tuple(torch.randn(size, 13, device=device, dtype=rbf.dtype, requires_grad=True) for size in (7, 4, 9))
    packed = project_radial_group(rbf, weights)
    ref = tuple(F.linear(rbf, w) for w in weights)
    torch.testing.assert_close(packed, ref)

    def loss(outputs):
        grad, = torch.autograd.grad(sum(x.sin().square().mean() for x in outputs), xs, create_graph=True)
        return torch.autograd.grad(grad.square().sum(), (xs, *weights))

    torch.testing.assert_close(loss(packed), loss(ref))
    assert project_radial_group(rbf, weights[:1]) is None
    assert project_radial_group(rbf[:, :-1], weights) is None
    assert project_radial_group(rbf[:0], weights) is None
    assert project_radial_group(rbf[:1].expand(1_000_000, -1), weights) is None
    with torch.autocast(device, dtype=torch.float16 if device == "cuda" else torch.bfloat16):
        assert project_radial_group(rbf, weights) is None


@pytest.mark.parametrize("hook", ["register_hook", "register_post_accumulate_grad_hook"])
def test_projection_preserves_hooks_on_untouched_branches(hook):
    x = torch.randn(3, 4, requires_grad=True)
    a, b = torch.nn.Linear(4, 2), torch.nn.Linear(4, 2)
    calls = []
    with getattr(b.bias, hook)(lambda g: calls.append(g)):
        parallel_linear(x, a, b)[0].sum().backward()
    assert not calls and b.weight.grad is None and b.bias.grad is None
    assert a.weight.grad is not None and a.bias.grad is not None


@pytest.mark.parametrize("device", devices)
def test_projection_separate_penalties_do_not_enable_other_weight_decay(device):
    x = torch.randn(3, 4, device=device, requires_grad=True)
    a, b = (torch.nn.Linear(4, 2, device=device) for _ in range(2))
    p, q = project_radial_group(x, (a.weight, b.weight), biases=(a.bias, b.bias))
    first = torch.autograd.grad(p.square().sum() + q.square().sum(), (*a.parameters(), *b.parameters()),
                                create_graph=True)
    penalty = sum(g.square().sum() for g in first[:2])
    penalty.backward()
    assert x.grad is not None and a.weight.grad is not None and a.bias.grad is not None
    assert b.weight.grad is None and b.bias.grad is None


def test_projection_eligibility_observes_instrumentation():
    block = InteractionBlock(8, 12, 1, 1)
    linear = block.interaction.k2f
    assert block.radial_projection() is linear
    for module in (block, block.interaction, linear):
        with module.register_forward_hook(lambda *_: None):
            assert block.radial_projection() is None
    linear.activation_fn = torch.nn.SiLU()
    assert block.radial_projection() is None


@pytest.mark.parametrize("device", devices)
def test_physnet_grouped_nonzero_weights(device):
    model, batch = physnet_model(36, device, torch.float64)
    model.train()
    keys = set(model.state_dict())

    def evaluate():
        positions = batch["Ra"].detach().requires_grad_()
        result = model({**batch, "Ra": positions})
        loss = result["Fa"].square().mean()
        grads = torch.autograd.grad(loss, (positions, *model.parameters()), allow_unused=True)
        return result["E"], result["Fa"], result["nh_loss"], grads

    reference = evaluate()
    compile_layers(model)
    assert check_group(model, batch) == 5
    basis = next(m for m in model.pre_sequence if isinstance(m, ExponentialGaussianRBFLayer))
    basis.use_fused_rbf = True
    actual = evaluate()
    linear = model.blocks[0].interaction.k2f
    with linear.register_forward_hook(lambda *_: None):
        ctx = model.context(model.pre_sequence(batch))
        model.layer_plan.prepare(model, ctx)
        assert ("radial_projection", linear) not in ctx.cache
    assert set(model.state_dict()) == keys
    torch.testing.assert_close(actual, reference, atol=1e-9, rtol=1e-9)


def test_physnet_explicit_basis_opt_in_and_strict_loading():
    from enerzyme.models.presets import default_params
    from enerzyme.diagnostics.harness import build

    params, layers = default_params("physnet")
    params.update(dim_embedding=8, num_rbf=16)
    plain = build("physnet", layers, params)
    candidate = build("physnet", layers, dict(params, use_fused_rbf=True))
    candidate.load_state_dict(plain.state_dict(), strict=True)
    basis = next(m for m in candidate.pre_sequence if isinstance(m, ExponentialGaussianRBFLayer))
    old = next(m for m in plain.pre_sequence if isinstance(m, ExponentialGaussianRBFLayer))
    assert basis.use_fused_rbf and not old.use_fused_rbf
    x = torch.linspace(0., 10.1, 111, dtype=torch.double)
    del basis.use_fused_rbf
    torch.testing.assert_close(basis.get_rbf(x), old.get_rbf(x))


@pytest.mark.parametrize("device", devices)
def test_exponential_gaussian_partial_freeze_and_opt_out(device):
    from enerzyme.models.mp.nn.md_kernels import md_inference_kernels

    x = torch.linspace(.01, 5.2, 2049, dtype=torch.double, device=device, requires_grad=True)
    basis = RadialBasis("exp_gaussian", 32, 5., use_fused_rbf=True).to(x)
    basis.widths.requires_grad_(False)
    with md_inference_kernels(False):
        reference = basis(x)
    assert type(reference.grad_fn).__name__ != "_ExpansionBackward"
    projected = basis(x)
    args = (x, basis.centers, basis.alpha)
    probe = torch.randn_like(reference, requires_grad=True)
    directions = tuple(.01 * torch.randn_like(p) for p in args)
    torch.testing.assert_close(_derivatives(projected, args, probe, directions),
                               _derivatives(reference, args, probe, directions), atol=1e-10, rtol=1e-10)
