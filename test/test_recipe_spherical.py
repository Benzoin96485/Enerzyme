"""Full-stack recipe parity for local spherical updates and Euclidean attention."""

from contextlib import ExitStack
from pathlib import Path

import pytest
import torch

from enerzyme.models.mp.fusion import FusionPolicy, compile_layers
from enerzyme.models.mp.fusion_cost import FORMAT, trace_fusions
from enerzyme.utils.config_handler import YamlHandler
from enerzyme.diagnostics.harness import build, forward


CONFIG = Path(__file__).resolve().parents[1] / "enerzyme" / "config"
PRESETS = ("so3krates", "efa", "so3lr", "so3lr_efa")


def _local_paths():
    paths = {
        "transformed": "interaction_block.linear_layer",
        "norm1": "layer_norm_inv_1",
        "norm2": "layer_norm_inv_2",
        "mlp1": "mlp_1.1",
        "mlp2": "mlp_1.3",
    }
    for stream in ("inv", "ev"):
        for label, bank in (("radial", "mlp_rbf"), ("diff", "mlp_ev")):
            name = f"{stream}_{label}"
            path = f"filter_net_{stream}.{bank}"
            paths[name + "_in"] = path + ".0"
            paths[name] = f"{path}.{bank}_layer_1.0"
    return paths


_LOCAL = _local_paths()
_HEADS = {"q_inv", "k_inv", "v_inv", "q_ev", "k_ev"}
_NONLOCAL = {
    "proj_q": "efa.proj_q",
    "proj_k": "efa.proj_k",
    "proj_v": "efa.proj_v",
    "project_in": "project_in",
    "mlp_in": "mlp_1",
    "delta": "mlp_2",
}


@torch.no_grad()
def _match(native, recipe):
    pairs = []
    for source, target in (
        (native.pre_sequence, recipe.pre_sequence),
        (native.post_sequence, recipe.post_sequence),
    ):
        assert list(map(type, source)) == list(map(type, target))
        target.load_state_dict(source.state_dict(), strict=True)
        pairs.extend((p, target.get_parameter(key)) for key, p in source.named_parameters())
    for name, block in recipe.recipe_plan["blocks"].items():
        source = native.blocks[int(name[-1])]
        paths = _LOCAL
        if name.startswith("nonlocal"):
            source = source.nonlocal_update
            paths = _NONLOCAL
        for key, dest in block["parameters"].items():
            op, suffix = key.split(".", 1)
            if op in _HEADS:
                assert suffix == "weight"
                path = "euclidean_attention_block.W_" + op
            else:
                path = paths[op] + "." + suffix
            p, q = source.get_parameter(path), recipe.get_parameter(dest)
            if op == "delta":
                assert not torch.count_nonzero(q)
            q.copy_(p)
            pairs.append((p, q))
    assert len(pairs) == len(list(native.parameters())) == len(list(recipe.parameters()))
    assert {p for p, _ in pairs} == set(native.parameters())
    assert {q for _, q in pairs} == set(recipe.parameters())
    return pairs


@pytest.fixture(scope="module", params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    return request.param


@pytest.fixture(scope="module", params=PRESETS)
def models(request, device):
    return _matched_models(request.param, device)


def _matched_models(name, device):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(21)
        native = build(name).double()
        # The zero-initialized delta otherwise disconnects the nonlocal features.
        generator = torch.Generator().manual_seed(52)
        with torch.no_grad():
            for block in native.blocks:
                if block.nonlocal_update is not None:
                    layer = block.nonlocal_update.mlp_2
                    assert not torch.count_nonzero(layer.weight) and not torch.count_nonzero(layer.bias)
                    layer.weight.normal_(std=0.04, generator=generator)
                    layer.bias.normal_(std=0.01, generator=generator)
        native.to(device)
        variants = []
        for optimize in (False, True):
            ff = YamlHandler(CONFIG / f"recipe_{name}.yaml").read_yaml().Modelhub.internal_FFs.FF01
            recipe = build(ff.architecture, ff.layers, dict(ff.build_params, optimize=optimize)).double().to(device)
            assert native._joint_cpu_force_inference and recipe._joint_cpu_force_inference
            assert recipe.schedule == list(range(5 if name.endswith("efa") else 3))
            variants.append((recipe, _match(native, recipe)))
        variants[1][0].load_state_dict(variants[0][0].state_dict(), strict=True)
    return name, native, variants


def _batch(isolated):
    if isolated:
        positions = [[1.45, 0.08, -0.24]]
        z, counts, q, s = [1], [1], [0.0], [1.0]
    else:
        # The fourth atom has only long-range neighbors. The last graph is a singleton.
        positions = [
            [0.0, 0.0, 0.0],
            [1.04, 0.12, -0.13],
            [-0.1, 1.32, 0.25],
            [6.1, 0.05, -0.12],
            [0.16, -0.08, 0.12],
            [0.07, 1.02, -0.28],
            [-0.66, 0.33, 0.92],
            [1.45, 0.08, -0.24],
        ]
        z, counts = [6, 1, 8, 1, 7, 1, 1, 1], [4, 3, 1]
        q, s = [1.0, -1.0, 0.0], [1.0, 2.0, 1.0]
    seg = torch.repeat_interleave(torch.arange(len(counts)), torch.tensor(counts))
    i, j = torch.where((seg[:, None] == seg) & ~torch.eye(len(seg), dtype=torch.bool))
    return dict(
        Ra=torch.tensor(positions, dtype=torch.double),
        Za=torch.tensor(z),
        batch_seg=seg,
        idx_i=i,
        idx_j=j,
        N=counts,
        Q=torch.tensor(q, dtype=torch.double),
        S=torch.tensor(s, dtype=torch.double),
    )


def _evaluate(model, batch, *, capture_states):
    model.zero_grad(set_to_none=True)
    values = {}

    def record_layer(_, args, state):
        chi = state.equi if state.equi is not None else state.aux["chi"]
        states.append((state.scalar.detach(), chi.detach()))

    def record_head(_, args, out):
        for key in ("atom_feature", "atom_sphere_feature"):
            values[key] = out[key].detach()

    with ExitStack() as stack:
        stack.enter_context(model.head.register_forward_hook(record_head))
        if capture_states:
            states = []
            blocks = model.blocks
            if hasattr(model, "recipe_plan"):
                plan = model.recipe_plan["blocks"]
                # Native layers include their optional nonlocal update.
                blocks = [model.blocks[plan.get(f"nonlocal{i}", plan[f"local{i}"])["index"]] for i in range(3)]
            for block in [model.embed, *blocks]:
                stack.enter_context(block.register_forward_hook(record_layer))
        out = forward(model, batch, torch.float64, train=True)
    target = batch["Ra"].cos()
    (out["E"].square().mean() + (out["Fa"] - target).square().mean()).backward()
    if capture_states:
        assert len(states) == 4
        assert not torch.count_nonzero(states[0][1])
        values["states"] = states
    for key in ("E", "Fa", "Ea", "Qa", "M2", "ha", "E_zbl_a", "E_ele_a", "E_disp_a"):
        if key in out:
            values[key] = out[key].detach()
    return values


@pytest.mark.parametrize("isolated", [False, True])
def test_spherical_recipe(models, isolated, device):
    name, native, variants = models
    batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in _batch(isolated).items()}
    expected = _evaluate(native, batch, capture_states=True)
    assert expected["atom_sphere_feature"].shape == (len(batch["Ra"]), native.m_tot)
    if isolated:
        assert native.blocks[0].filter_net_ev.mlp_rbf[0].weight.grad is None
    else:
        assert expected["Fa"].norm() > 0 and expected["atom_sphere_feature"].norm() > 0
        for key, p in native.named_parameters():
            if ".efa.proj_" in key:
                assert p.grad is not None and p.grad.norm() > 0
        if name.startswith("so3lr"):
            for key in ("E_zbl_a", "E_disp_a", "E_ele_a", "ha", "M2"):
                assert expected[key].norm() > 0
            totals = torch.zeros_like(batch["Q"]).index_add_(0, batch["batch_seg"], expected["Qa"])
            torch.testing.assert_close(totals, batch["Q"])
    for recipe, pairs in variants:
        for enabled in (False, True):
            compile_layers(recipe, enabled=enabled)
            # Instrumented blocks can prevent layer fusion. Exercise that path hook-free.
            actual = _evaluate(recipe, batch, capture_states=not enabled)
            reference = {k: v for k, v in expected.items() if not enabled or k != "states"}
            torch.testing.assert_close(actual, reference, rtol=1e-10, atol=1e-10)
            for p, q in pairs:
                assert (p.grad is None) == (q.grad is None)
                if p.grad is not None:
                    torch.testing.assert_close(q.grad, p.grad, rtol=1e-10, atol=1e-10)


def test_measured_spherical_plan_replays_with_active_nonlocal_updates():
    # Force a specific plan using synthetic timings. The replayed FX code
    # must still read live parameters, atom positions and molecule boundaries.
    _, native, variants = _matched_models("so3lr_efa", "cpu")
    batch = _batch(False)
    # CPU pair pruning needs some distances beyond both physical cutoffs.
    batch["Ra"][3, 0] = 16
    expected = _evaluate(native, batch, capture_states=False)
    recipe, pairs = variants[-1]
    compile_layers(recipe, policy=FusionPolicy())
    with trace_fusions() as events:
        _evaluate(recipe, batch, capture_states=False)
    grouped = next(
        e
        for e in events
        if {"radial_projection", "sparse_weighted_sum"} <= set(e["workload"].get("operations", []))
    )
    joint = next(e for e in events if e["workload"]["rule"] == "pair_energies")
    records = [dict(e, verified=True, plain_ms=[2] * 3, candidate_ms=[1] * 3, first_ms=1) for e in (grouped, joint)]
    compile_layers(recipe, policy=FusionPolicy(dict(format=FORMAT, records=records)))
    with trace_fusions() as events:
        actual = _evaluate(recipe, batch, capture_states=False)
    assert [e["workload"] for e in events if e["selected"]] == [grouped["workload"], joint["workload"]]
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
    for p, q in pairs:
        torch.testing.assert_close(p.grad, q.grad, rtol=1e-10, atol=1e-10)
