"""Source and destination attention on the same precomputed BiKNN geometry."""

import json
from pathlib import Path

import pytest
import torch

from enerzyme.models.allscaip.defaults import DEFAULT_BUILD_PARAMS
from enerzyme.models.allscaip.geometry import BiKNNGeometryLayer
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.recipe import check_recipe
from ..helpers.recipe_forces import fullgraph_forces
from enerzyme.diagnostics.audit.forces import _activate_zero_matrices
from enerzyme.diagnostics.harness import build, clone_batch, make_batch, random_molecules, recipe_pipeline

CONFIG = Path(__file__).resolve().parents[2] / "enerzyme" / "config"


@pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
@pytest.mark.parametrize("basis", ["gaussian", "sigmoid", "linear_sigmoid"])
def test_functional_distance_maps_keep_native_grid_and_derivatives(dtype, basis):
    from enerzyme.models.allscaip.graph_preprocess import get_edge_distance_expansion
    from enerzyme.models.allscaip.smearing import GaussianSmearing, LinearSigmoidSmearing, SigmoidSmearing

    cls = {"gaussian": GaussianSmearing, "sigmoid": SigmoidSmearing, "linear_sigmoid": LinearSigmoidSmearing}[basis]
    layer = cls(0., 5.1, 17, basis_width_scalar=2.).to(dtype=dtype)

    def expansion(x):
        return get_edge_distance_expansion(basis, 5.1, 17, x, x.device, x.dtype)

    def derivatives(fn):
        x = torch.linspace(0.1, 5.1, 23, dtype=dtype, requires_grad=True)
        y = fn(x)
        g, = torch.autograd.grad(y.sum(), x, create_graph=True)
        h, = torch.autograd.grad(g.sum(), x)
        return y, g, h

    expected = derivatives(layer)
    torch.testing.assert_close(derivatives(expansion), expected, atol=0, rtol=0)
    torch.testing.assert_close(derivatives(torch.compile(expansion, fullgraph=True, backend="eager")), expected)


@torch.no_grad()
def _match(native, recipe):
    pairs = []

    def param(source, target):
        target.copy_(source)
        pairs.append((source, target))

    def copy(source, target):
        data = source.state_dict()
        target.load_state_dict({key: data[key] for key in target.state_dict()}, strict=True)
        pairs.extend((source.get_parameter(key), p) for key, p in target.named_parameters())

    copy(native.pre_sequence, recipe.pre_sequence)
    copy(native.post_sequence, recipe.post_sequence)
    m, seed = native.embed.input_block, recipe.blocks[0].fn
    copy(m.node_direction_embedding, seed.op_directional)
    copy(m.node_norm, seed.op_normal)
    copy(m.node_linear[0], seed.op_hidden)
    copy(m.edge_attr_linear[0], seed.op_projection)
    copy(m.edge_feature_linear[0], seed.op_mix)
    for block, target in zip(native.blocks, recipe.blocks[1:], strict=True):
        local, node, fn = block.neighborhood_attention, block.node_attention, target.fn
        copy(local.src_attn_norm, fn.op_src_norm)
        copy(local.src_attn, fn.op_src_attention)
        param(local.src_attn_res_scale, fn.op_src_scaled.weight)
        copy(local.dst_attn_norm, fn.op_dst_norm)
        copy(local.dst_attn, fn.op_dst_attention)
        param(local.dst_attn_res_scale, fn.op_dst_scaled.weight)
        copy(block.edge_ffn.ffn_norm, fn.op_edge_norm)
        copy(block.edge_ffn.ffn[0], fn.op_edge_up)
        copy(block.edge_ffn.ffn[2], fn.op_edge_down)
        param(block.edge_ffn.ffn_res_scale, fn.op_edge_scaled.weight)
        copy(node.node_norm, fn.op_node_norm)
        copy(node, fn.op_global_attention)
        param(node.node_attn_res_scale, fn.op_global_scaled.weight)
        copy(block.node_ffn.ffn_norm, fn.op_node_ffn_norm)
        copy(block.node_ffn.ffn[0], fn.op_node_up)
        copy(block.node_ffn.ffn[2], fn.op_node_down)
        param(block.node_ffn.ffn_res_scale, fn.op_node_scaled.weight)
    assert {p for p, _ in pairs} == set(native.parameters())
    assert {q for _, q in pairs} == set(recipe.parameters())
    assert len(pairs) == len(list(native.parameters())) == len(list(recipe.parameters()))
    return pairs


def _models(*, pbc=False):
    layers, params = recipe_pipeline(CONFIG / "recipe_allscaip.yaml")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(92)
        if pbc:
            params["recipe"]["biknn"]["pbc"] = True
        native = build("allscaip", build_params=dict(DEFAULT_BUILD_PARAMS, pbc=pbc)).double()
        activated = _activate_zero_matrices(native, 0.03)
        assert activated
        variants = []
        for optimize in (False, True):
            recipe = build("recipe", layers, dict(params, optimize=optimize)).double()
            assert native.feature_spec == recipe.feature_spec
            assert not recipe.is_parity
            variants.append((recipe, _match(native, recipe)))
        variants[1][0].load_state_dict(variants[0][0].state_dict(), strict=True)
    return native, variants


@pytest.fixture(scope="module")
def models():
    return _models()


def _batch(sizes):
    mols = random_molecules(418, sizes)
    if len(mols) > 1:
        mols[0]["Q"], mols[1]["S"] = 1.0, 2.0
    return make_batch(mols)


def _evaluate(model, batch, *, compiled=False):
    model.zero_grad(set_to_none=True)
    model.train()
    data = clone_batch(batch, torch.double)
    data["Ra"].requires_grad_(True)
    out = fullgraph_forces(model, data) if compiled else model(data)
    assert "biknn_graph" not in out
    (out["E"].square().mean() + out["Qa"].square().mean() +
     (out["Fa"] - batch["Ra"].cos()).square().mean()).backward()
    return {k: out[k].detach() for k in ("atom_embedding", "atom_feature", "Ea", "Qa", "E_ele_a", "M2", "E", "Fa")}


def _check(expected, actual, pairs):
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    for p, q in pairs:
        assert (p.grad is None) == (q.grad is None)
        if p.grad is not None:
            torch.testing.assert_close(q.grad, p.grad, atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("sizes", [[5, 4, 1], [1], [35]])
def test_allscaip_recipe(models, sizes):
    native, variants = models
    batch = _batch(sizes)
    expected = _evaluate(native, batch)
    if max(sizes) > 1:
        assert expected["Fa"].norm() > 0
        assert native.blocks[0].node_attention.radial_weight.grad.norm() > 0
    for model, pairs in variants:
        for enabled in (False, True):
            _check(expected, _evaluate(compile_layers(model, enabled=enabled), batch), pairs)


def test_allscaip_geometry_before_core(models):
    native, variants = models
    for model in (native, variants[-1][0]):
        provider = model.pre_sequence[model._direct_inputs["biknn_graph"]]
        assert isinstance(provider, BiKNNGeometryLayer)
        assert provider.params is model.embed.graph_params
        fields = model.pre_sequence(_batch([5, 3]))
        graph = fields.pop("biknn_graph")
        assert graph.edge_distance_expansion.shape == (*graph.neighbor_index.shape[1:], 8)
        supplied = model.get_output(**fields, biknn_graph=graph)
        direct = model.get_output(**fields)
        torch.testing.assert_close(direct, supplied)
        # The Core must consume the supplied tensor instead of rebuilding it.
        graph.edge_distance_expansion = torch.zeros_like(graph.edge_distance_expansion)
        changed = model.get_output(**fields, biknn_graph=graph)
        assert not torch.allclose(changed["atom_feature"], direct["atom_feature"])


def test_local_slot_recipe_omits_global_pair_features():
    layers, params = recipe_pipeline(CONFIG / "recipe_allscaip.yaml")
    spec = params["recipe"]
    spec["blocks"] = {name: spec["blocks"][name] for name in ("seed", "first")}
    spec["schedule"] = ["seed", "first"]
    ops = spec["blocks"]["first"]["ops"]
    start = next(i for i, op in enumerate(ops) if op[0] == "node_norm")
    del ops[start:-2]
    ops[-2][2] = "node"
    model = build("recipe", layers, params).double()
    state = model.pre_sequence(_batch([4, 3]))
    graph = state["biknn_graph"]
    assert graph.node_sincx_matrix is graph.node_pair_distances is graph.node_base_attn_mask is None
    assert graph.frequency_vectors is not None
    assert model.get_output(**state)["atom_feature"].shape == (7, 128)


def test_allscaip_periodic_biknn_cell_derivatives():
    # Only the BiKNN Core is periodic here. Keep the molecular Coulomb readout
    # out of this check.
    native, variants = _models(pbc=True)
    fields = _batch([3])
    fields["Ra"] = torch.tensor([[0.1, 0.2, 0.0], [6.7, 0.4, 0.0], [1.3, 0.6, 0.4]], dtype=torch.double)
    fields["cell"] = (7 * torch.eye(3, dtype=torch.double)).unsqueeze(0)

    def features_and_gradients(model):
        data = clone_batch(fields, torch.double)
        pos, cell = data["Ra"].requires_grad_(True), data["cell"].requires_grad_(True)
        state = model.pre_sequence(data)
        x = model.get_output(**state)["atom_feature"]
        return x, *torch.autograd.grad(x.square().mean(), (pos, cell))

    expected = features_and_gradients(native)
    assert expected[-1].norm() > 0
    for model, _ in variants:
        torch.testing.assert_close(features_and_gradients(model), expected, rtol=1e-10, atol=1e-10)


def test_allscaip_prepared_graph(models):
    native, variants = models
    batch = _batch([5, 4, 1])
    expected = _evaluate(native, batch)
    model, pairs = variants[-1]
    try:
        torch.compiler.reset()
        _check(expected, _evaluate(model, batch, compiled=True), pairs)
    finally:
        torch.compiler.reset()


def test_allscaip_schema():
    jsonschema = pytest.importorskip("jsonschema")
    _, params = recipe_pipeline(CONFIG / "recipe_allscaip.yaml")
    spec = dict(params["recipe"], channels=128, num_rbf=8, cutoff=5.)
    schema = json.loads((CONFIG / "recipes" / "recipe.schema.json").read_text())
    jsonschema.Draft202012Validator(schema).validate(spec)
    check_recipe(spec)
    with pytest.raises(ValueError, match="heads must divide"):
        check_recipe(dict(spec, channels=15))
    seed = spec["blocks"]["seed"]["ops"]
    seed[-1][-1] = "edge"
    with pytest.raises(ValueError, match="mask_neighbors requires"):
        check_recipe(spec)
    seed[-1][-1] = "slot_valid"
    flow = spec["blocks"]["first"]["ops"]
    next(op for op in flow if op[1] == "slot_split")[2] = "reverse"
    with pytest.raises(ValueError, match="slot_split needs"):
        check_recipe(spec)
