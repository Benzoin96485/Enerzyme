"""Compare the full SpookyNet stack, including electronic embeddings and pair priors."""

from pathlib import Path

import numpy as np
import pytest
import torch

from enerzyme.models.mp.fusion import compile_layers
from enerzyme.utils.config_handler import YamlHandler
from enerzyme.diagnostics.harness import build, forward


CONFIG = Path(__file__).resolve().parents[1] / "enerzyme" / "config" / "recipe_spookynet.yaml"
BLOCK_PATHS = {
    "pre": "residual_pre",
    "radial_s": "local_interaction.radial_s",
    "radial_p": "local_interaction.radial_p",
    "radial_d": "local_interaction.radial_d",
    "xx": "local_interaction.resblock_x",
    "xs": "local_interaction.resblock_s",
    "xp": "local_interaction.resblock_p",
    "xd": "local_interaction.resblock_d",
    "projection_p": "local_interaction.projection_p",
    "projection_d": "local_interaction.projection_d",
    "local": "local_interaction.resblock",
    "q": "nonlocal_interaction.resblock_q",
    "k": "nonlocal_interaction.resblock_k",
    "val": "nonlocal_interaction.resblock_v",
    "nl": "nonlocal_interaction.attention",
    "post": "residual_post",
    "tap": "resblock",
}


def _match(native, recipe):
    pairs = []

    def copy(source, target):
        target.load_state_dict(source.state_dict(), strict=True)
        pairs.extend((p, target.get_parameter(key)) for key, p in source.named_parameters())

    for source, target in zip(
        [*native.pre_sequence, *native.post_sequence],
        [*recipe.pre_sequence, *recipe.post_sequence],
        strict=True,
    ):
        assert type(source) is type(target)
        copy(source, target)
    for source, block in zip(native.blocks, recipe.blocks, strict=True):
        for op, path in BLOCK_PATHS.items():
            layer = block.fn.get_submodule("op_" + op)
            if op in ("q", "k", "val", "tap"):
                assert not torch.count_nonzero(layer.output.weight)
            copy(source.get_submodule(path), layer)
        # Each attention has its own fixed NumPy-generated random features.
        omega = block.fn.op_nl.omega
        assert omega.shape == (64, 64) and not omega.requires_grad
        torch.testing.assert_close(omega, source.nonlocal_interaction.attention.omega, atol=0, rtol=0)
    copy(native.head, recipe.head)
    assert len(pairs) == len(list(native.parameters())) == len(list(recipe.parameters()))
    assert {p for p, _ in pairs} == set(native.parameters())
    assert {q for _, q in pairs} == set(recipe.parameters())
    return pairs


@torch.no_grad()
def _activate_branches(native):
    # The fresh nuclear and electronic embeddings, residual second layers,
    # nonlocal Q/K/V projections and output taps all start at zero.
    generator = torch.Generator().manual_seed(100)
    for name, p in native.named_parameters():
        if name.startswith(("blocks.", "pre_sequence.")) and p.ndim == 2 and not torch.count_nonzero(p):
            p.normal_(std=0.08, generator=generator)


@pytest.fixture(scope="module", params=["cpu", "cuda"])
def models(request):
    device = request.param
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    rng = np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(17)
            np.random.seed(88)
            native = build("spookynet").double()
            _activate_branches(native)
            native.to(device)
            variants = []
            for optimize in (False, True):
                ff = YamlHandler(CONFIG).read_yaml().Modelhub.internal_FFs.FF01
                params = dict(ff.build_params, optimize=optimize)
                recipe = build(ff.architecture, ff.layers, params).double().to(device)
                assert recipe.schedule == [0, 1, 2]
                variants.append((recipe, _match(native, recipe)))
            variants[1][0].load_state_dict(variants[0][0].state_dict(), strict=True)
    finally:
        np.random.set_state(rng)
    return native, variants


def _batch(case, device):
    # One atom has only long-range neighbors. The third graph is a singleton.
    positions = [
        [0.0, 0.0, 0.0],
        [1.04, 0.12, -0.13],
        [-0.1, 1.32, 0.25],
        [7.1, 0.05, -0.12],
        [0.16, -0.08, 0.12],
        [0.07, 1.02, -0.28],
        [-0.66, 0.33, 0.92],
        [1.45, 0.08, -0.24],
    ]
    z = [6, 1, 8, 1, 7, 1, 1, 1]
    counts, charge, spin = [4, 3, 1], [1.0, -1.0, 0.0], [1.0, -2.0, 1.0]
    if case == "single":
        counts, charge, spin = [4], [1.0], [1.0]
    elif case == "isolated":
        counts, charge, spin = [1], [0.0], [1.0]
        positions, z = positions[-1:], z[-1:]
    n = sum(counts)
    seg = torch.repeat_interleave(torch.arange(len(counts)), torch.tensor(counts))
    i, j = torch.where((seg[:, None] == seg) & ~torch.eye(n, dtype=torch.bool))
    return dict(
        Ra=torch.tensor(positions[:n], dtype=torch.double, device=device),
        Za=torch.tensor(z[:n], device=device),
        N=counts,
        batch_seg=seg.to(device),
        idx_i=i.to(device),
        idx_j=j.to(device),
        Q=torch.tensor(charge, dtype=torch.double, device=device),
        S=torch.tensor(spin, dtype=torch.double, device=device),
    )


def _evaluate(model, batch):
    model.zero_grad(set_to_none=True)
    values = {}

    def capture(_, args, out):
        taps = args[2]
        values["x"] = torch.stack([t.scalar.detach() for t in taps])
        values["y"] = torch.stack([t.aux["y"].detach() for t in taps[1:]])
        for key in ("Ea", "Qa"):
            values["raw_" + key] = out[key].detach().clone()

    with model.head.register_forward_hook(capture):
        out = forward(model, batch, torch.double, train=True)
    (out["E"].square().mean() + (out["Fa"] - batch["Ra"].cos()).square().mean()).backward()
    for key in (
        "rbf",
        "atom_embedding",
        "charge_embedding",
        "spin_embedding",
        "Ea",
        "Qa",
        "Q",
        "M2",
        "E_zbl_a",
        "E_ele_a",
        "E_disp_a",
        "E",
        "Fa",
    ):
        values[key] = out[key].detach()
    return values


@pytest.mark.parametrize("case", ["batch", "single", "isolated"])
def test_spookynet_recipe(models, case):
    native, variants = models
    batch = _batch(case, next(native.parameters()).device)
    expected = _evaluate(native, batch)
    assert expected["x"].shape == (4, len(batch["Ra"]), 64)
    assert expected["y"].shape == (3, len(batch["Ra"]), 64)
    totals = torch.zeros_like(batch["Q"]).index_add_(0, batch["batch_seg"], expected["Qa"])
    torch.testing.assert_close(totals, batch["Q"])
    if case == "batch":
        for key in (
            "raw_Ea",
            "raw_Qa",
            "charge_embedding",
            "spin_embedding",
            "E_zbl_a",
            "E_ele_a",
            "E_disp_a",
            "Fa",
        ):
            assert expected[key].norm() > 0
        trainable = [p for p in native.parameters() if p.requires_grad]
        assert all(p.grad is not None for p in trainable)
        assert torch.stack([p.grad.norm() for p in trainable]).min() > 0
    if case == "isolated":
        assert not expected["rbf"].numel() and not torch.count_nonzero(expected["Fa"])
        assert native.blocks[0].local_interaction.radial_d.weight.grad is None
    for recipe, pairs in variants:
        for enabled in (False, True):
            compile_layers(recipe, enabled=enabled)
            actual = _evaluate(recipe, batch)
            torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
            for p, q in pairs:
                assert (p.grad is None) == (q.grad is None)
                if p.grad is not None:
                    torch.testing.assert_close(q.grad, p.grad, atol=1e-10, rtol=1e-10)
