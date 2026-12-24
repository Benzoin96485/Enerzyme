"""AlphaNet parity through the rotary update, temporal state and force loss."""

from operator import itemgetter
from pathlib import Path

import pytest
import torch

from enerzyme.models.mp.fusion import compile_layers, explain_layers
from enerzyme.models.mp.recipe import build_recipe, check_recipe
from enerzyme.utils.config_handler import YamlHandler
from ..helpers.recipe_frames import copy_frame_layers
from enerzyme.diagnostics.harness import build, forward


CONFIG = Path(__file__).resolve().parents[2] / "enerzyme/config/recipe_alphanet.yaml"


@torch.no_grad()
def _match(native, recipe):
    pairs = copy_frame_layers(native, recipe)

    def copy(source, target):
        for key, param in target.named_parameters():
            original = source.get_parameter(key)
            param.copy_(original)
            pairs.append((original, param))

    for source, target in zip(native.blocks, recipe.blocks[1:-1], strict=True):
        copy(source.message, target.fn.op_phase)
        copy(source.message.scale2, target.fn.op_next_rope)
        if source.message.norm_before is not None:
            copy(source.message.norm_before, target.fn.op_norm_before)
        if source.message.norm_after is not None:
            copy(source.message.norm_after, target.fn.op_norm_after)
    copy(native.head.quantum_mix, recipe.blocks[-1].fn.op_quantum_mix)

    # The native temporal kernels are stacked by step. Each step in the
    # recipe owns a slice, and its input projection is a standard Linear.
    kernels = list(_kernels(native, recipe))
    for param, target, transform in kernels:
        target.copy_(transform(param))
    assert {p for p, _ in pairs}.union(p for p, _, _ in kernels) == set(native.parameters())
    assert {q for _, q in pairs}.union(q for _, q, _ in kernels) == set(recipe.parameters())
    return pairs


def _kernels(native, recipe):
    yield native.embed.kernel1, recipe.blocks[0].fn.op_initial.weight, torch.t
    for i, block in enumerate(recipe.blocks[1:-1]):
        layer = block.fn.op_next_quantum
        yield native.embed.kernels_real, layer.real, itemgetter(i)
        yield native.embed.kernels_imag, layer.imag, itemgetter(i)


def _gradients(native, recipe, pairs):
    params = {q: p.grad for p, q in pairs}
    for p, q, transform in _kernels(native, recipe):
        params[q] = None if p.grad is None else transform(p.grad)
    expected = {key: params[p] for key, p in recipe.named_parameters()}
    actual = {key: p.grad for key, p in recipe.named_parameters()}
    return expected, actual


@pytest.fixture(scope="module", params=["cpu", "cuda"])
def models(request):
    device = request.param
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(133)
        native = build("alphanet").double().to(device)
        variants = []
        for optimize in (False, True):
            ff = YamlHandler(CONFIG).read_yaml().Modelhub.internal_FFs.FF01
            params = dict(ff.build_params, optimize=optimize)
            recipe = build(ff.architecture, ff.layers, params).double().to(device)
            assert recipe.schedule == [0, 1, 2, 3, 4] and recipe._match_training_dropout
            assert [len(g) for g in explain_layers(recipe)["projections"]] == ([4] if optimize else [])
            variants.append((recipe, _match(native, recipe)))
        variants[1][0].load_state_dict(variants[0][0].state_dict(), strict=True)
    return native, variants


def _batch(device, isolated):
    positions = [
        [0.0, 0.0, 0.0],
        [1.04, 0.12, -0.13],
        [-0.1, 1.32, 0.25],
        [0.11, 0.62, 1.39],
        [0.16, -0.08, 0.12],
        [0.07, 1.02, -0.28],
        [-0.66, 0.33, 0.92],
        [1.45, 0.08, -0.24],
    ]
    counts = [1] if isolated else [4, 3, 1]
    n = sum(counts)
    seg = torch.repeat_interleave(torch.arange(len(counts)), torch.tensor(counts))
    i, j = torch.where((seg[:, None] == seg) & ~torch.eye(n, dtype=torch.bool))
    return dict(
        Ra=torch.tensor(positions[:n], dtype=torch.double, device=device),
        Za=torch.tensor([6, 1, 8, 1, 7, 1, 1, 1][:n], device=device),
        N=counts,
        batch_seg=seg.to(device),
        idx_i=i.to(device),
        idx_j=j.to(device),
    )


def _evaluate(model, batch, train=True):
    model.zero_grad(set_to_none=True)
    # The two phase components consume independent dropout masks.
    cuda = batch["Ra"].is_cuda
    with torch.random.fork_rng(devices=[batch["Ra"].device] if cuda else []):
        torch.random.default_generator.manual_seed(195)
        if cuda:
            torch.cuda.manual_seed(195)
        out = forward(model, batch, torch.double, train=train)
        if train:
            (out["E"].square().mean() + (out["Fa"] - batch["Ra"].cos()).square().mean()).backward()
    keys = ("atom_feature", "atom_vector_feature", "quantum_feature", "Ea", "E", "Fa")
    return {k: out[k].detach() for k in keys}


@pytest.mark.parametrize("architecture", ["recipe", "alphanet"])
def test_temporal_cpu_fp32_forces_use_native_derivatives(architecture):
    from enerzyme.diagnostics.audit.forces import step
    from enerzyme.diagnostics.harness import make_batch, random_molecules

    ff = YamlHandler(CONFIG).read_yaml().Modelhub.internal_FFs.FF01
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(142)
        model = (
            build(ff.architecture, ff.layers, ff.build_params) if architecture == "recipe" else build(architecture)
        )
        model.float()
        assert model._native_cpu_inductor_forces == torch.float32
        assert explain_layers(model)["projection_requires_calibration"] == ("float32",)
        batch = make_batch(random_molecules(105, [5, 4], density=0.12), torch.float32)
        expected = step(model, model, batch, torch.float32)
        captured = []

        def record(graph, inputs):
            captured.append(graph)
            return graph.forward

        actual = step(model, torch.compile(model, backend=record), batch, torch.float32)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        assert not captured


@pytest.mark.parametrize("train, isolated", [(False, False), (True, False), (True, True)])
def test_alphanet_recipe(models, train, isolated):
    native, variants = models
    batch = _batch(next(native.parameters()).device, isolated)
    expected = _evaluate(native, batch, train)
    real, imag = (expected["quantum_feature"] * 24).chunk(2, -1)
    torch.testing.assert_close(real.square() + imag.square(), torch.ones_like(real))
    if isolated:
        assert not torch.count_nonzero(expected["Fa"])
        assert native.blocks[0].message.kernel_real.grad is None
    elif train:
        assert expected["Fa"].norm() > 0
        assert native.blocks[0].message.scale2.weight.grad.norm() > 0
        assert native.embed.kernels_imag.grad.norm() > 0
        # The final angle has no following interaction.
        assert native.blocks[-1].message.scale2.weight.grad is None
    for recipe, pairs in variants:
        for enabled in (False, True):
            compile_layers(recipe, enabled=enabled)
            actual = _evaluate(recipe, batch, train)
            torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9)
            if train:
                ref, grad = _gradients(native, recipe, pairs)
                torch.testing.assert_close(grad, ref, atol=1e-9, rtol=1e-9)


_MPS = dict(heads=2, hidden=6, channels=4, rank=2, dropout=False)


def test_node_phases_with_shared_parameters_and_distinct_gate_width():
    # No frame, edges, or vector features are required for these three operators.
    spec = dict(
        schema=2,
        channels=4,
        num_rbf=3,
        cutoff=5.0,
        vectors=False,
        edge_convention="receiver_i",
        state=dict(z=dict(domain="node", irrep="0e", width=6)),
        output_features=dict(phase_feature="z"),
        blocks=dict(
            init=dict(
                ops=[["start", "linear_no_bias", "x", 6]],
                returns=dict(x="x", z="start"),
            ),
            step=dict(
                ops=[
                    ["angles", "mps_phase", "x", "z", dict(_MPS, channels=2)],
                    ["rotated", "rotary", "x", "angles"],
                    ["next_z", "complex_contract", "rotated", "z", 1e-10],
                ],
                returns=dict(x="rotated", z="next_z"),
            ),
        ),
        schedule=["init", "step", "step"],
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(134)
        core = build_recipe(spec).double()
        x = torch.randn(3, 4, dtype=torch.double)
    assert core.schedule == [0, 1, 1] and not core._match_training_dropout
    empty = torch.empty(0, dtype=torch.long)
    out = core.get_output(
        atom_embedding=x,
        idx_i_sr=empty,
        idx_j_sr=empty,
        Dij_sr=x.new_empty(0),
        rbf=x.new_empty(0, 3),
    )
    torch.testing.assert_close(out["atom_feature"].norm(dim=-1), x.norm(dim=-1))
    real, imag = out["phase_feature"].chunk(2, -1)
    torch.testing.assert_close(real.square() + imag.square(), torch.ones_like(real))
    out["phase_feature"].sum().backward()
    assert all(p.grad is not None and p.grad.norm() > 0 for p in core.parameters())


@pytest.mark.parametrize(
    "op, reason",
    [
        (["rotary", "x", "x"], "one angle"),
        (["rotary", "x", "rbf"], "same domain"),
        (["complex_contract", "x", "x", 0], "positive eps"),
        (["complex_contract", "rbf", "rbf", 1e-8], "paired channels"),
        (["mps_phase", "x", "x", dict(_MPS, dropout=1)], "boolean dropout"),
        (["mps_phase", "x", "x", dict(_MPS, heads=5)], "heads"),
        (["mps_phase", "x", "x", dict(_MPS, hidden=5)], "divisible"),
        (["mps_phase", "x", "x", dict(_MPS, rank=0)], "channel width"),
    ],
)
def test_phase_validation(op, reason):
    spec = dict(
        schema=2,
        channels=4,
        num_rbf=3,
        cutoff=5.0,
        vectors=False,
        edge_convention="receiver_i",
        blocks=dict(step=dict(ops=[["result", *op]], returns=["result"])),
        schedule=["step"],
    )
    with pytest.raises(ValueError, match=reason):
        check_recipe(spec)
