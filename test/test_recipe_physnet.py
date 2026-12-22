"""Compare the full PhysNet recipe with the native interaction stack."""

from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pytest
import torch

from enerzyme.models.ff import get_ff_core
from enerzyme.models.loss import LOSS_REGISTER
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.utils.config_handler import YamlHandler
from enerzyme.diagnostics.harness import build, clone_batch, forward


CONFIG = Path(__file__).resolve().parents[1] / "enerzyme/config/recipe_physnet.yaml"


@torch.no_grad()
def _check_head(model, ensemble):
    head = model.head
    assert head.mode == "per_block" and len(head.readouts) == 5
    assert head.fields == ("Ea", "Qa") and head.ensemble_size == ensemble
    assert head.nh_loss and head.l2_penalty == (ensemble > 1)
    for readout in head.readouts:
        assert readout.output.bias is None and readout.stack.num_residual == 1
        weight = readout.output.weight
        if ensemble == 1:
            assert not torch.count_nonzero(weight)
        else:
            # DenseLayer uses orthogonal initialization for an ensemble output.
            eye = torch.eye(2 * ensemble, device=weight.device, dtype=weight.dtype)
            torch.testing.assert_close(weight @ weight.T, eye, atol=1e-6, rtol=1e-6)


@torch.no_grad()
def _activate_branches(native):
    generator = torch.Generator().manual_seed(52)
    for block, readout in zip(native.blocks, native.head.readouts, strict=True):
        interaction = block.interaction
        assert not torch.count_nonzero(interaction.k2f.weight)
        # Exercise the geometry path, non-unit residual weights and every
        # readout even when the initial energy is independent of the Core.
        interaction.k2f.weight.normal_(std=0.035, generator=generator)
        interaction.u.uniform_(0.7, 1.2, generator=generator)
        readout.output.weight.normal_(std=0.025, generator=generator)


@torch.no_grad()
def _match(native, recipe):
    pairs = []

    def copy_module(source, target):
        target.load_state_dict(source.state_dict(), strict=True)
        pairs.extend((p, target.get_parameter(key)) for key, p in source.named_parameters())

    for source, target in (
        (native.pre_sequence, recipe.pre_sequence),
        (native.post_sequence, recipe.post_sequence),
    ):
        assert list(map(type, source)) == list(map(type, target))
        copy_module(source, target)
    copy_module(native.head, recipe.head)
    for source, target in zip(native.blocks, recipe.blocks, strict=True):
        interaction, fn = source.interaction, target.fn
        assert fn.op_g.bias is None and not torch.count_nonzero(fn.op_g.weight)
        assert fn.op_m.num_residual == 3 and fn.op_x_out.num_residual == 2
        torch.testing.assert_close(fn.op_scaled.weight, torch.ones_like(interaction.u))
        copy_module(interaction.k2f, fn.op_g)
        copy_module(interaction.dense_i, fn.op_central)
        copy_module(interaction.dense_j, fn.op_neighbor)
        copy_module(interaction.residual_stack, fn.op_m)
        copy_module(interaction.dense, fn.op_delta)
        copy_module(source.residual_stack, fn.op_x_out)
        fn.op_scaled.weight.copy_(interaction.u)
        pairs.append((interaction.u, fn.op_scaled.weight))
    assert len(pairs) == len(set(native.parameters())) == len(set(recipe.parameters()))
    assert {p for p, _ in pairs} == set(native.parameters())
    assert {q for _, q in pairs} == set(recipe.parameters())
    return pairs


@pytest.fixture(scope="module", params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    return request.param


@pytest.fixture(scope="module", params=[1, 3])
def models(request, device):
    ensemble = request.param
    numpy_state = np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[]):
            np.random.seed(21)
            torch.random.default_generator.manual_seed(21)
            _, defaults, _ = get_ff_core("physnet")
            native = build("physnet", build_params=dict(defaults, shallow_ensemble_size=ensemble)).double()
            _check_head(native, ensemble)
            _activate_branches(native)
            native.to(device)
            variants = []
            for optimize in (False, True):
                ff = YamlHandler(CONFIG).read_yaml().Modelhub.internal_FFs.FF01
                params = dict(ff.build_params, shallow_ensemble_size=ensemble, optimize=optimize)
                recipe = build(ff.architecture, ff.layers, params).double().to(device)
                assert recipe.schedule == [0, 1, 2, 3, 4]
                assert recipe.dim_feature_out == native.dim_feature_out == 128
                assert recipe.num_output_blocks == native.num_output_blocks == 5
                _check_head(recipe, ensemble)
                variants.append((recipe, _match(native, recipe)))
            variants[1][0].load_state_dict(variants[0][0].state_dict(), strict=True)
            # Resolve the configured losses after selecting the recipe architecture.
            losses = {key: LOSS_REGISTER[key](**options) for key, options in ff.loss.items()}
            assert losses["nh_penalty"].weight == 0.01
            if ensemble > 1:
                losses["l2_penalty"] = LOSS_REGISTER["l2_penalty"](weight=0.03)
    finally:
        np.random.set_state(numpy_state)
    return native, variants, losses


def _batch(device, isolated):
    if isolated:
        positions, z, counts, charge = [[1.0, 0.0, 0.0]], [1], [1], [0.0]
    else:
        # The fourth atom only contributes long-range pairs. The last molecule is isolated.
        positions = [
            [0.0, 0.0, 0.0],
            [1.04, 0.12, -0.13],
            [-0.1, 1.32, 0.25],
            [12.1, 0.05, -0.12],
            [0.16, -0.08, 0.12],
            [0.07, 1.02, -0.28],
            [-0.66, 0.33, 0.92],
            [1.45, 0.08, -0.24],
        ]
        z, counts, charge = [6, 1, 8, 1, 7, 1, 1, 1], [4, 3, 1], [1.0, -1.0, 0.0]
    seg = torch.repeat_interleave(torch.arange(len(counts)), torch.tensor(counts))
    i, j = torch.where((seg[:, None] == seg) & ~torch.eye(len(seg), dtype=torch.bool))
    return dict(
        Ra=torch.tensor(positions, dtype=torch.double, device=device),
        Za=torch.tensor(z, device=device),
        batch_seg=seg.to(device),
        idx_i=i.to(device),
        idx_j=j.to(device),
        N=counts,
        Q=torch.tensor(charge, dtype=torch.double, device=device),
    )


def _evaluate(model, batch, losses, *, capture):
    model.zero_grad(set_to_none=True)
    values, contributions = {}, []

    def capture_states(_, args, output):
        values["states"] = torch.stack([tap.scalar.detach() for tap in args[2]])

    def capture_readout(_, args, output):
        contributions.append(output.detach())

    with ExitStack() as stack:
        if capture:
            stack.enter_context(model.head.register_forward_hook(capture_states))
            for readout in model.head.readouts:
                stack.enter_context(readout.register_forward_hook(capture_readout))
        out = forward(model, batch, torch.float64, train=True)
    targets = {"E": torch.zeros_like(batch["Q"]), "Fa": batch["Ra"].cos()}
    terms = {key: loss(out, targets) for key, loss in losses.items()}
    torch.testing.assert_close(terms["nh_penalty"], out["nh_loss"] * 0.01)
    sum(terms.values()).backward()
    if capture:
        assert len(contributions) == 5
        values["readouts"] = torch.stack(contributions)
        sq = values["readouts"].square()
        nh = sum((b / (a + b + 1e-7)).mean() for a, b in zip(sq, sq[1:]))
        torch.testing.assert_close(out["nh_loss"], nh)
    if model.head.ensemble_size > 1:
        expected = sum(r.output.weight.detach().square().sum() for r in model.head.readouts)
        torch.testing.assert_close(out["l2_penalty"], expected / (2 * model.head.ensemble_size))
        values["l2_penalty"] = out["l2_penalty"].detach()
    else:
        assert "l2_penalty" not in out
    for key in ("E", "Fa", "Ea", "Qa", "Q", "M2", "E_ele_a", "E_disp_a", "nh_loss"):
        values[key] = out[key].detach()
    return values


@pytest.mark.parametrize("isolated", [False, True])
def test_physnet_recipe(models, device, isolated):
    native, variants, losses = models
    batch = _batch(device, isolated)
    expected = _evaluate(native, batch, losses, capture=True)
    assert expected["nh_loss"] > 0
    for block in native.blocks:
        assert (block.interaction.k2f.weight.grad is None) == isolated
        assert (block.interaction.dense_j.weight.grad is None) == isolated
    if not isolated:
        assert all(p.grad is not None for p in native.parameters())
        assert all(block.interaction.k2f.weight.grad.norm() > 0 for block in native.blocks)
        for name in ("Fa", "M2", "E_ele_a", "E_disp_a"):
            assert expected[name].norm() > 0
        charges = expected["Qa"].reshape(len(batch["Za"]), -1)
        totals = charges.new_zeros(len(batch["N"]), charges.shape[1]).index_add_(0, batch["batch_seg"], charges)
        torch.testing.assert_close(totals, batch["Q"][:, None].expand_as(totals))
    names = {p: name for name, p in native.named_parameters()}
    for recipe, pairs in variants:
        for enabled in (False, True):
            compile_layers(recipe, enabled=enabled)
            if enabled and recipe.recipe_plan["optimize"]:
                assert recipe.layer_plan.projections == (tuple(f"blocks.{i}.fn.op_g" for i in range(5)),)
                with torch.no_grad():
                    ctx = recipe.context(recipe.pre_sequence(clone_batch(batch, torch.float64)))
                    recipe.layer_plan.prepare(recipe, ctx)
                    for block in recipe.blocks:
                        assert (("radial_projection", block.fn.op_g) in ctx.cache) == (not isolated)
            # Keep the fused execution free of instrumentation.
            actual = _evaluate(recipe, batch, losses, capture=not enabled)
            reference = {k: v for k, v in expected.items() if not enabled or k not in ("states", "readouts")}
            torch.testing.assert_close(actual, reference, atol=1e-10, rtol=1e-10)
            for p, q in pairs:
                assert (p.grad is None) == (q.grad is None), names[p]
                if p.grad is not None:
                    torch.testing.assert_close(q.grad, p.grad, atol=1e-10, rtol=1e-10, msg=names[p])
