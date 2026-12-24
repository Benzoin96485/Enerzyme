"""REANN and EquiREANN updates bound to native parameters and exported as one program."""

import json

import pytest
import torch

from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.fusion_cost import FORMAT, FusionPolicy, trace_fusions
from enerzyme.models.mp.ops.powers import packed_power_density, power_density
from enerzyme.models.mp.recipe import check_recipe, explain_rewrites
from enerzyme.models.presets import default_params
from ..helpers.recipe_line import CONFIG, _match, binding_pair, check_values, evaluate, images, schema
from enerzyme.diagnostics.harness import build, recipe_pipeline
from ..recipe_models.test_recipe_reann import NAMES, _activate, _batch, _compare, _evaluate


def test_packed_degree_projections_and_derivatives():
    widths = (1, 3, 6, 10)
    shell = torch.arange(len(widths)).repeat_interleave(torch.tensor(widths))
    rng = torch.Generator().manual_seed(43)
    x = torch.randn(7, sum(widths), 4, generator=rng, dtype=torch.float64, requires_grad=True)
    weights = torch.randn(len(widths), 4, 8, generator=rng, dtype=x.dtype, requires_grad=True)

    def derivatives(density):
        dx, = torch.autograd.grad(density.sum(), x, create_graph=True)
        dw, = torch.autograd.grad(dx.square().sum(), weights)
        return density, dx, dw

    torch.testing.assert_close(derivatives(packed_power_density(x, weights, shell)),
                               derivatives(power_density(x, weights, widths)))


def _pair(name, **options):
    params = dict(dim_embedding=6, num_rbf=4, cutoff_sr=4.8)
    native, bound = binding_pair(name, build_params=params, **options)
    _activate(native)
    bound.load_state_dict(native.state_dict(), strict=True)
    return native, bound, params


def _export(name, native, bound, params):
    info = bound.block_recipe
    spec = json.loads(json.dumps(info["template"]))
    schema(name)[0].validate(spec)
    layers, defaults = recipe_pipeline(CONFIG / f"recipe_{name}.yaml")
    model = build("recipe", layers, dict(defaults, **params, recipe=spec)).double()

    def map_blocks(source, target, copy):
        fn = target.blocks[0].fn
        copy(source.embed.coeff, fn.op_coeff)
        copy(source.embed.hyper, fn.op_bank.weight)
        for paths, block, owner in zip(info["bindings"].values(), source.blocks, bound.blocks, strict=True):
            for key, path in paths.items():
                source_module = block.get_submodule(path)
                target_module = fn.get_submodule("op_" + key)
                if path != "by_species":
                    copy(source_module, target_module)
                    continue
                for species, expert in source_module.items():
                    for label, leaf in owner.expert_paths.items():
                        copy(expert.get_submodule(leaf), target_module[species].get_submodule("op_" + label))

    return model, _match(native, model, map_blocks)


@pytest.mark.parametrize("name", NAMES)
def test_orbital_default_template_matches_shipped_program(name):
    native, bound = binding_pair(name)
    assert bound.block_recipe["template"] == schema(name)[1]
    assert all(not list(block.fn.parameters()) for block in bound.blocks)
    _activate(native)
    bound.load_state_dict(native.state_dict(), strict=True, assign=True)
    pairs = list(zip(native.parameters(), bound.parameters(), strict=True))
    data = _batch("asymmetric", "cpu")
    _compare(_evaluate(native, data), _evaluate(bound, data), pairs)


@pytest.mark.parametrize("kind", ["cosine", "polynomial_p"])
def test_external_basis_and_envelope(kind):
    params, layers = default_params("equireann")
    basis = next(layer for layer in layers if layer["name"] == "SpeciesGaussianRBF")
    basis.update(name="BesselRBF", params=dict(flavor="default", trainable=True, apply_cutoff_fn=False))
    envelope = next(layer for layer in layers if layer["name"] == "EdgeEnvelope")
    envelope["params"] = dict(kind=kind, exponent=7)
    native = build("equireann", layers, params).double()
    bound = build("equireann", layers, dict(params, block_backend="recipe")).double()
    spec = bound.block_recipe["template"]
    assert spec["window_input"] == "edge_envelope_weight"
    if kind == "polynomial_p":
        assert spec["window_exponent"] == 7 and "window_kind" not in spec
    else:
        assert spec["window_kind"] == kind
    _activate(native)
    bound.load_state_dict(native.state_dict(), strict=True)
    pairs = list(zip(native.parameters(), bound.parameters(), strict=True))
    data = _batch("asymmetric", "cpu")
    _compare(_evaluate(native, data), _evaluate(bound, data), pairs)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize(
    "options",
    [
        dict(num_iterations=0, lmax=0),
        dict(num_iterations=3, nblock=0, lmax=1, n_orbit=7, hidden_dims=[5], activation="swish"),
        dict(num_iterations=2, nblock=2, lmax=3, hidden_dims=[8, 5, 4], activation="tanh-like", dropout=0.25,
             coeff_init=0.25, layer_norm=True, n_orbit=9),
    ],
)
def test_custom_orbital_recursion_and_export(name, options):
    native, bound, params = _pair(name, **options)
    exported = _export(name, native, bound, params)
    pairs = list(zip(native.parameters(), bound.parameters(), strict=True))
    with torch.random.fork_rng(devices=[]):
        for case in ("batch", "isolated"):
            batch = _batch(case, "cpu")
            start = torch.get_rng_state()
            expected = _evaluate(native, batch)
            end = torch.get_rng_state()
            for model, mapping in ((bound, pairs), exported):
                for enabled in (False, True):
                    compile_layers(model, enabled=enabled)
                    torch.set_rng_state(start)
                    _compare(expected, _evaluate(model, batch), mapping)
                    assert torch.equal(torch.get_rng_state(), end)


@pytest.mark.parametrize("name", NAMES)
def test_orbital_hooks_and_fullgraph(name):
    native, bound, _ = _pair(name, hidden_dims=[7, 5], num_iterations=2)
    variants = [(bound, list(zip(native.parameters(), bound.parameters(), strict=True)))]
    calls = []
    block = bound.blocks[0]
    with block.fn.register_forward_hook(lambda *_: calls.append("fx")):
        with block.shared.blocks[0].register_forward_hook(lambda *_: calls.append("native")):
            check_values(native, variants, images())
        check_values(native, variants, images())
    assert calls == ["native", "native", "fx", "fx"]
    try:
        torch.compiler.reset()
        check_values(native, variants, images(), compiled=True)
    finally:
        torch.compiler.reset()


@pytest.mark.parametrize("name", NAMES)
def test_orbital_search_replays_both_updates(name):
    native, bound, _ = _pair(name, hidden_dims=[7, 5], num_iterations=2)
    batch = _batch("batch", "cpu")
    expected = _evaluate(native, batch)
    pairs = list(zip(native.parameters(), bound.parameters(), strict=True))
    compile_layers(bound, policy=FusionPolicy(algebra=True))
    search = bound.layer_plan.recipe_search
    assert search.describe() == explain_rewrites(bound, algebra=True)
    packed = bound.embed.packed_shells.numel() if name == "equireann" else 0
    assert search.reference.fixed == 0
    assert search.candidates[0].fixed == 2 * packed * bound.nwave * bound.n_orbit
    with trace_fusions() as events:
        _compare(expected, _evaluate(bound, batch), pairs)
    row = next(r for r in events if r["workload"].get("operations") == ["power_density"] * 2)
    record = dict(row, verified=True, plain_ms=[2.0] * 3, candidate_ms=[1.0] * 3, first_ms=1.0)
    compile_layers(bound, policy=FusionPolicy(dict(format=FORMAT, records=[record], algebra=True)))
    with trace_fusions() as replay:
        _compare(expected, _evaluate(bound, batch), pairs)
    assert any(r["selected"] and r["workload"] == row["workload"] for r in replay)


@pytest.mark.parametrize("name", NAMES)
def test_per_species_networks_and_stable_order(name):
    native, bound, params = _pair(name, elemental=True, atomic_numbers=[8, 1, 6, 9], hidden_dims=[7, 5],
                                  num_iterations=2, layer_norm=True, dropout=0.2)
    standalone, mapped = _export(name, native, bound, params)
    assert all(not block.expert_fn.state_dict() for block in bound.blocks)
    batch = _batch("batch", "cpu")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(70)
        expected = _evaluate(native, batch)
        state = torch.get_rng_state()
        for model, pairs in [(bound, list(zip(native.parameters(), bound.parameters(), strict=True))),
                             (standalone, mapped)]:
            torch.manual_seed(70)
            _compare(expected, _evaluate(model, batch), pairs)
            assert torch.equal(state, torch.get_rng_state())
    assert all(p.grad is None for p in bound.blocks[0].by_species["9"].parameters())
    assert bound.blocks[0].by_species["8"].proj.weight.grad.count_nonzero()
    missing = dict(batch, Za=torch.full_like(batch["Za"], 7))
    for model in (bound, standalone):
        with pytest.raises(ValueError, match="atomic number 7"):
            _evaluate(model, missing)


def test_numbered_experts_fullgraph_and_hooks():
    native, bound, params = _pair("reann", elemental=True, atomic_numbers=[0, 1, 6, 8], hidden_dims=[7, 5])
    standalone = _export("reann", native, bound, params)
    batch = _batch("batch", "cpu")
    batch["Za"][0] = 0
    pairs = list(zip(native.parameters(), bound.parameters(), strict=True))
    try:
        torch.compiler.reset()
        expected = check_values(native, [(bound, pairs)], batch, compiled=True)
        # A standalone bank has an explicit singleton step axis for REANN.
        _compare(expected, evaluate(standalone[0], batch, compiled=True), standalone[1])
    finally:
        torch.compiler.reset()
    observed = []
    with bound.blocks[0].by_species["6"].register_forward_hook(lambda *_: observed.append(6)):
        check_values(native, [(bound, pairs)], batch)
    assert observed == [6, 6]


@pytest.mark.parametrize("options", [
    {"atomic_numbers": [1, 1], "ops": [["h", "silu", "x"]]},
    {"atomic_numbers": [1], "ops": [["h", "sender", "x"]]},
    {"atomic_numbers": [1], "ops": []},
    {"atomic_numbers": [1], "ops": [["h", "silu", "x"], ["out", "linear", "x", 20]]},
])
def test_expert_program_rejects_invalid_partitions_and_graph_ops(options):
    _, spec = schema("reann")
    ops = spec["blocks"]["orbital"]["ops"]
    ops.insert(0, ["experts", "species_mlp", "x", options])
    with pytest.raises(ValueError, match="species_mlp"):
        check_recipe(spec)
