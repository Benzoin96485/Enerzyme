"""Execution contracts for reusing tensors across layers and independent blocks."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from enerzyme.models.ff import build_model, get_ff_core
from enerzyme.models.layers.dispersion.ts_qdo import TSQDODispersionEnergyLayer
from enerzyme.models.layers.electrostatics import AtomicCharge2DipoleLayer, ElectrostaticEnergyLayer
from enerzyme.models.layers.reduce import EnergyReduceLayer
from enerzyme.models.mp import fusion
from enerzyme.models.mp.basis.envelope import CUTOFF_REGISTER
from enerzyme.models.mp.fusion import compile_layers, plan_layers
from enerzyme.models.mp.fusion_cost import FORMAT, FusionPolicy, trace_fusions
from enerzyme.models.mp.graph import GraphContext
from enerzyme.models.mp.nn.md_kernels import md_inference_kernels
from enerzyme.models.mp.pair_program import pair_energies
from enerzyme.models.mp.recipe import load_recipe


@pytest.fixture(autouse=True)
def seed():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(749)
        yield


def _model(name):
    _, params, layers = get_ff_core(name)
    return build_model(name, deepcopy(layers), dict(deepcopy(params), fuse_layers=True), verbose=0).double()


def _data(n=8):
    i, j = torch.where(~torch.eye(n, dtype=torch.bool))
    z = torch.arange(n) % 8 + 1
    return dict(
        Ra=3 * torch.rand(n, 3, dtype=torch.double),
        Za=z,
        idx_i=i,
        idx_j=j,
        N=[n],
        batch_seg=torch.zeros_like(z),
        Q=torch.zeros(1, dtype=torch.double),
        S=torch.ones(1, dtype=torch.double),
    )


def _train(model, data):
    model.zero_grad(set_to_none=True)
    out = model({**data, "Ra": data["Ra"].clone().requires_grad_()})
    (out["E"].square().mean() + out["Fa"].square().mean()).backward()
    assert "_shared_window" not in out
    return out["E"], out["Fa"], {k: p.grad for k, p in model.named_parameters()}


def _recipe(cutoff=None):
    spec = load_recipe(Path(__file__).parents[2] / "enerzyme/config/recipes/scalar.yaml")
    spec["blocks"]["other"] = deepcopy(spec["blocks"]["filter"])
    if cutoff is not None:
        spec["blocks"]["other"]["cutoff"] = cutoff
    spec["schedule"] = ["filter", "filter", "other"]
    return build_model(
        "recipe",
        build_params=dict(
            recipe=spec,
            dim_embedding=spec["channels"],
            num_rbf=spec["num_rbf"],
            max_Za=94,
            cutoff_sr=spec["cutoff"],
            fuse_layers=True,
        ),
        verbose=0,
    ).double()


@pytest.mark.parametrize("name", ["recipe", "schnet", "physnet"])
def test_joint_projection(name):
    model = _recipe() if name == "recipe" else _model(name)
    (paths,) = model.layer_plan.projections
    assert len(paths) == {"recipe": 2, "schnet": 4, "physnet": 5}[name]
    if name == "recipe":
        assert paths == ("blocks.0.radial.op_w0", "blocks.1.fn.op_w0")
    keys = list(model.state_dict())
    batch = _data()
    if name == "physnet":
        # The preset zero-initializes these matrices.
        with torch.no_grad():
            for key in paths:
                model.get_submodule(key).weight.normal_(0, 0.02)
    expected = _train(compile_layers(model, enabled=False), batch)
    compile_layers(model)
    assert list(model.state_dict()) == keys
    assert fusion.explain_layers(model)["layers"][paths[0]]["basis"] == "rbf"
    assert plan_layers(deepcopy(model)) == model.layer_plan
    with patch.object(fusion, "project_radial_group", wraps=fusion.project_radial_group) as op:
        actual = _train(model, batch)
        op.assert_called_once()
    torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9)
    calls = []
    with model.get_submodule(paths[0]).register_forward_hook(lambda mod, args, out: calls.append(out.shape)):
        torch.testing.assert_close(_train(model, batch), expected, atol=1e-9, rtol=1e-9)
    assert len(calls) == 1
    with torch.no_grad():
        model.get_submodule(paths[-1]).weight.add_(0.1)
    actual = _train(model, batch)
    torch.testing.assert_close(actual, _train(compile_layers(model, enabled=False), batch), atol=1e-9, rtol=1e-9)


def test_no_crossing_a_subgraph():
    model = _recipe(cutoff=2.5)
    assert not model.layer_plan.projections
    with pytest.raises(ValueError, match="boolean"):
        compile_layers(model, enabled="auto")


def test_calibration_distinguishes_recipe_schedule():
    model = _recipe()
    original = plan_layers(model, policy=FusionPolicy()).signature
    assert original == plan_layers(deepcopy(model), policy=FusionPolicy()).signature
    model.schedule.reverse()
    assert original != plan_layers(model, policy=FusionPolicy()).signature


def test_reloaded_radial_graph_and_outer_compilation(tmp_path):
    model = _recipe()
    batch = _data()
    expected = _train(model, batch)
    owner = model.blocks[0]
    path = tmp_path / "radial.pt"
    torch.save(owner.radial, path)
    owner.radial = torch.load(path, weights_only=False)
    torch.testing.assert_close(_train(model, batch), expected)
    with torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True):
        compiled = torch.compile(model, backend="eager", fullgraph=True)
        e, f, grads = _train(compiled, batch)
    grads = {k.removeprefix("_orig_mod."): g for k, g in grads.items()}
    torch.testing.assert_close((e, f, grads), expected)


def test_partial_objective_does_not_decay_unused_weights():
    rbf = torch.randn(13, 4, dtype=torch.double, requires_grad=True)
    layers = [torch.nn.Linear(4, n).double() for n in (6, 7, 8)]
    layers[0].requires_grad_(False)
    weights, biases = zip(*[(m.weight, m.bias) for m in layers])
    args = (rbf, *weights[1:], *biases[1:])

    def derivatives(ys):
        loss = ys[0].square().sum() + ys[2].sin().sum()
        first = torch.autograd.grad(loss, args, allow_unused=True, create_graph=True)
        assert first[1] is first[3] is None
        mixed = torch.autograd.grad(first[0].square().sum(), args, allow_unused=True)
        assert mixed[1] is mixed[3] is None
        return first, mixed

    packed = fusion.project_radial_group(rbf, weights, biases=biases)
    torch.testing.assert_close(derivatives(packed), derivatives([m(rbf) for m in layers]))
    frozen = fusion.project_radial_group(rbf.detach(), weights, biases=biases)
    assert not frozen[0].requires_grad and frozen[1].requires_grad


def test_oversized_radial_group_rejects_before_the_module_walk():
    model = _model("schnet")
    group = [model.get_submodule(p) for p in model.layer_plan.projections[0]]
    rows = 1 + (8 << 20) // (8 * sum(m.weight.shape[0] for m in group))
    x = torch.empty(1, group[0].weight.shape[1], dtype=torch.double).expand(rows, -1)
    with patch.object(fusion, "_projection_barrier", side_effect=AssertionError):
        assert model.layer_plan._project(model, "rbf", x, 1, group) is None


def test_reuse_short_range_window():
    model = _model("so3lr")
    assert model.layer_plan.window_consumers == ("embed",)
    assert fusion.explain_layers(model)["layers"]["pre_sequence.1"]["window"] == "cutoff_values_sr"
    source = model.pre_sequence[model.layer_plan.window_source]
    batch = _data()
    original = GraphContext.shared_window
    hits = []

    def observe(ctx, key):
        values = original(ctx, key)
        if values is not None:
            hits.append(values)
        return values

    with patch.object(GraphContext, "shared_window", observe):
        actual = _train(model, batch)
        assert len(hits) == 1
        with source.register_forward_hook(lambda *args: None):
            reference = _train(model, batch)
            assert len(hits) == 1
        torch.testing.assert_close(actual, reference, atol=1e-9, rtol=1e-9)
        source.cuton = 0.1
        _train(model, batch)
        assert len(hits) == 1
        assert plan_layers(model).window_source is None


def test_window_requires_same_tensor_transition_and_instrumentation():
    model = _model("schnet")
    source = model.pre_sequence[1]
    source.cutoff_fn = CUTOFF_REGISTER["cosine"]
    assert plan_layers(model).window_source == 1
    envelope = model.embed.envelope
    d = torch.tensor([0.1, 1.0])
    values = envelope(d)
    entry = (envelope.signature(), d, values)
    ctx = GraphContext(None, None, 0, dist=d, inputs={"_shared_window": entry})
    assert envelope.on_graph(ctx) is values
    with envelope.register_forward_hook(lambda *args: None):
        assert envelope.on_graph(ctx) is not values
    ctx = replace(ctx, dist=d.clone())
    assert envelope.on_graph(ctx) is not values
    source.reset_field_name(Dij_sr="other")
    assert plan_layers(model).window_source is None


def _physics(device="cpu", repeats=1):
    e = ElectrostaticEnergyLayer(flavor="SO3LR", cutoff_lr=7.0, Hartree_in_E=27.2).double().to(device)
    d = TSQDODispersionEnergyLayer(cutoff_lr=9.0, cutoff_lr_damping=2.0, Hartree_in_E=27.2).double().to(device)
    z = torch.tensor([1, 6, 8, 1, 7], device=device)
    r = torch.tensor(
        [1.0, 2.0, 3.15, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 15.0], dtype=torch.double, device=device
    )
    r = r.repeat(repeats).requires_grad_()
    i = torch.arange(len(r), device=device) % len(z)
    j = (i + 1) % len(z)
    q = torch.randn(len(z), device=device, dtype=r.dtype).requires_grad_()
    h = (torch.rand_like(q) + 0.5).requires_grad_()
    return e, d, i, j, r, q, z, h


def test_cpu_pair_pruning_uses_local_evidence_and_retained_count():
    model = _model("so3lr")
    (pos,) = model.layer_plan.pairs
    e, d, i, j, r, q, z, h = _physics()
    model.post_sequence[pos], model.post_sequence[pos + 1] = e, d
    state = dict(Za=z, Dij_lr=r, Qa=q, ha=h, idx_i=i, idx_j=j)
    with trace_fusions() as events:
        assert plan_layers(model, policy=FusionPolicy()).pairs_at(model, pos, state) is None
    (event,) = events
    assert event["workload"]["input_dtype"] is None
    row = dict(event, verified=True, plain_ms=[2] * 3, candidate_ms=[1] * 3, first_ms=1)
    policy = FusionPolicy(dict(format=FORMAT, records=[row]))
    plan = plan_layers(model, policy=policy)
    result = plan.pairs_at(model, pos, state)
    ref = d(e(state))
    for name in ("E_ele_a", "E_disp_a"):
        torch.testing.assert_close(result[name], ref[name])
    with trace_fusions() as events:
        assert plan.pairs_at(model, pos, dict(state, Dij_lr=r + 2)) is None
    assert events[0]["reason"] == "unmeasured workload"
    from enerzyme.models.mp.fusion_cost import workload_inputs

    with workload_inputs(model, {"Ra": torch.zeros(1, 3)}):
        assert plan.pairs_at(model, pos, state) is None


@pytest.mark.parametrize("reverse", [False, True])
def test_pair_span_preserves_insertion_order_and_respects_barriers(reverse):
    model = _model("so3lr")
    e, d, i, j, r, q, z, h = _physics(repeats=400)
    middle = AtomicCharge2DipoleLayer()
    left, right = (d, e) if reverse else (e, d)
    model.post_sequence = torch.nn.Sequential(left, middle, right)
    plan = plan_layers(model)
    assert plan.pair_spans == ((0, 2),)
    state = dict(Za=z, Ra=torch.randn(len(z), 3, dtype=r.dtype), Dij_lr=r, Qa=q, ha=h, idx_i=i, idx_j=j, N=[len(z)])
    ref = model.post_sequence(state)
    result = plan.pairs_at(model, 0, state)
    assert list(result) == list(ref) and "M2" not in state
    torch.testing.assert_close(result, ref)
    with middle.register_forward_hook(lambda *args: None):
        assert plan.pairs_at(model, 0, state) is None
        assert not plan_layers(model).pairs
    # A late alias writes an operand of the second energy law.
    conflict = "Qa" if reverse else "ha"
    middle.reset_field_name(M2=conflict)
    assert plan.pairs_at(model, 0, state) is None
    assert conflict in plan_layers(model).skipped[0]
    # A late read of the second output would be a different dependency.
    middle.reset_field_name(M2="M2", Qa="E_ele_a" if reverse else "E_disp_a")
    assert not plan_layers(model).pairs
    model.post_sequence[1] = EnergyReduceLayer()
    assert not plan_layers(model).pairs
    assert plan.pairs_at(model, 0, state) is None


def _derivatives(y, x, up, probe):
    vjp = torch.autograd.grad(y, x, up, create_graph=True)
    return (*y, *vjp, *torch.autograd.grad(vjp, (*x, *up), probe))


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"))]
)
def test_independent_pullbacks_and_force_derivatives(device):
    e, d, i, j, r, q, z, h = _physics(device)
    up = tuple(torch.randn_like(q).requires_grad_() for _ in range(2))
    probe = tuple(torch.randn_like(t) for t in (r, q, h))
    ref = e.get_E_ele_a(r, q, i, j), d.get_E_disp_a(z, h, r, i, j)
    out = pair_energies(e, d, i, j, r, q, z, h)
    # The pullback must use the original settings, even after a mode change.
    e.dielectric_constant = 3.0
    d.gamma_scale = 0.8
    expected = _derivatives(ref, (r, q, h), up, probe)
    actual = _derivatives(out, (r, q, h), up, probe)
    torch.testing.assert_close(actual, expected, atol=2e-10, rtol=2e-10)


def test_unused_energies_and_higher_orders():
    e, d, i, j, r, q, z, h = _physics()
    a, b = pair_energies(e, d, i, j, r, q, z, h)
    assert torch.autograd.grad(a.sum(), h, allow_unused=True, retain_graph=True) == (None,)
    assert torch.autograd.grad(b.sum(), q, allow_unused=True, retain_graph=True) == (None,)

    def third(y):
        for _ in range(3):
            (y,) = torch.autograd.grad(y.sum(), r, create_graph=True)
        return y

    ref = e.get_E_ele_a(r, q, i, j) + d.get_E_disp_a(z, h, r, i, j)
    torch.testing.assert_close(third(a + b), third(ref), atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("reverse", [False, True])
def test_compact_only_common_zero_tail_and_preserve_aliases(reverse):
    model = _model("so3lr")
    (pos,) = model.layer_plan.pairs
    e, d, i, j, r, q, z, h = _physics(repeats=400)
    model.post_sequence[pos], model.post_sequence[pos + 1] = (d, e) if reverse else (e, d)
    e.reset_field_name(E_ele_a="coulomb", Dij_lr="dist")
    d.reset_field_name(E_disp_a="dispersion", Dij_lr="dist")
    state = dict(Za=z, dist=r, Qa=q[:, None], ha=h[:, None], idx_i=i, idx_j=j)
    plan = plan_layers(model)
    assert plan.pairs == (pos,)
    details = fusion.explain_layers(model)["layers"][f"post_sequence.{pos + int(reverse)}"]
    assert details["inputs"]["Dij_lr"] == "dist" and details["outputs"]["E_ele_a"] == "coulomb"
    result = plan.pairs_at(model, pos, state)
    ref = d(e(state))
    assert "coulomb" not in state
    assert list(result)[-2:] == (["dispersion", "coulomb"] if reverse else ["coulomb", "dispersion"])

    def evaluate(out):
        y = out["coulomb"], out["dispersion"]
        grads = torch.autograd.grad(y[0].sum() + y[1].sum(), (r, q, h), create_graph=True)
        return (*y, *grads, *torch.autograd.grad(grads[0].sum(), (r, q, h)))

    torch.testing.assert_close(evaluate(result), evaluate(ref))
    with e.register_forward_hook(lambda *args: None):
        assert plan.pairs_at(model, pos, state) is None
    with md_inference_kernels(edge_limit=128):
        assert plan.pairs_at(model, pos, state) is None
    d.test_only = True
    assert plan.pairs_at(model, pos, state) is None
    d.test_only = False
    d.reset_field_name(Dij_lr="different")
    assert plan.pairs_at(model, pos, state) is None
    assert plan_layers(model).skipped
    d.reset_field_name(Dij_lr="dist", ha="coulomb")
    assert not plan_layers(model).pairs
