"""Layer states and joint force gradients of the ViSNet-LSRM recipe."""

from pathlib import Path

import pytest
import torch

from enerzyme.models.mp.fusion import compile_layers, explain_layers
from enerzyme.models.mp.recipe import check_recipe
from enerzyme.utils.config_handler import YamlHandler
from enerzyme.diagnostics.harness import build, clone_batch, forward, make_batch, random_molecules


CONFIG = Path(__file__).resolve().parents[2] / "enerzyme" / "config" / "recipe_visnet_lsrm.yaml"


def _copy(source, target):
    target.load_state_dict(source.state_dict(), strict=True)
    return [(p, target.get_parameter(k)) for k, p in source.named_parameters()]


def _match_short(native, recipe):
    pairs = _copy(native.pre_sequence, recipe.pre_sequence)
    embed = recipe.blocks[0].fn
    neighbors = native.embed.neighborhood
    pairs += _copy(neighbors.species.embedding, embed.op_species_j)
    pairs += _copy(neighbors.distance_proj, embed.op_distance_proj)
    pairs += _copy(neighbors.combine, embed.op_combine)
    pairs += _copy(native.embed.edge_embedding.edge_proj, embed.op_edge_proj)
    for block, target in zip(native.blocks[:6], recipe.blocks[1:7], strict=True):
        for name, layer in block.module.named_children():
            pairs += _copy(layer, getattr(target.fn, "op_" + name))
    return pairs


def _match(native, recipe):
    pairs = _match_short(native, recipe)
    pairs += _copy(native.post_sequence, recipe.post_sequence)
    graph = native.blocks[6]
    pairs += _copy(graph.long_rbf, recipe.blocks[6].fn.op_long_rbf)
    pairs += _copy(graph.long_rbf_proj, recipe.blocks[6].fn.op_long_rbf_proj)
    for block, target in zip(native.blocks[7:], recipe.blocks[7:], strict=True):
        layer, fn = block.module, target.fn
        for name in ("norm_node", "norm_group", "norm_node_vec", "norm_group_vec", "q_proj", "k_proj", "v_proj"):
            pairs += _copy(getattr(layer, name), getattr(fn, "op_" + name))
        for name in ("pos", "vec"):
            mlp = getattr(layer, "mlp_" + name)
            pairs += _copy(mlp[0], getattr(fn, "op_" + name + "1"))
            pairs += _copy(mlp[2], getattr(fn, "op_" + name + "2"))
        for i, linear in enumerate(layer.mix):
            pairs += _copy(linear, getattr(fn, f"op_mix{i}"))
    head = recipe.blocks[-1].fn
    pairs += _copy(native.head.short.out_norm, head.op_short_norm)
    pairs += _copy(native.head.short.vec_out_norm, head.op_short_vec_norm)
    pairs += _copy(native.head.out_norm_long, head.op_long_norm)
    pairs += _copy(native.head.vec_out_norm_long, head.op_long_vec_norm)
    assert {p for p, _ in pairs} == set(native.parameters())
    assert {q for _, q in pairs} == set(recipe.parameters())
    return pairs


@pytest.fixture(scope="module", params=["cpu", "cuda"])
def models(request):
    device = request.param
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(24)
        native = build("visnet_lsrm").double().to(device)
        variants = []
        for optimize in (False, True):
            ff = YamlHandler(CONFIG).read_yaml().Modelhub.internal_FFs.FF01
            params = dict(ff.build_params, optimize=optimize)
            recipe = build(ff.architecture, ff.layers, params).double().to(device)
            assert [len(g) for g in explain_layers(recipe)["projections"]] == ([2] if optimize else [])
            assert recipe.feature_spec == native.feature_spec
            variants.append((recipe, _match(native, recipe)))
        variants[1][0].load_state_dict(variants[0][0].state_dict(), strict=True)
    return native, variants


def _batch(case, device):
    mols = random_molecules(108, [1] if case == "isolated" else [5, 4, 1])
    if case == "sparse":
        for mol in mols:
            mol["Ra"] *= 2
    batch = make_batch(mols)
    if case == "precomputed":
        batch["cluster_ids"] = torch.tensor([0, 0, 1, 1, 2, 0, 0, 1, 1, 0])
    if case == "asymmetric":
        keep = batch["idx_i"] < batch["idx_j"]
        for key in ("idx_i", "idx_j"):
            batch[key] = batch[key][keep]
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def _short_states(model, batch):
    # Include the last vector projection and edge state in the loss. Neither
    # is guaranteed to affect a scalar readout on a small molecule.
    model.zero_grad(set_to_none=True)
    fields = clone_batch(batch, torch.double)
    coords = fields["Ra"].requires_grad_()
    inputs = model.pre_sequence(fields)
    ctx = model.context(inputs)
    if getattr(model, "layer_plan", None) is not None:
        model.layer_plan.prepare(model, ctx)
    state = model.embed(inputs, ctx)
    if model.architecture == "recipe":
        state = model.blocks[0](state, ctx)
        stack = model.blocks[1:7]
    else:
        stack = model.blocks[:6]
    states = []
    for block in (*stack, None):
        edge = state.edge["edge"] if isinstance(state.edge, dict) else state.edge
        states.append((state.scalar, state.equi, edge))
        if block is not None:
            state = block(state, ctx)
    loss = sum(t.square().sum() / max(t.numel(), 1) for t in states[-1])
    derivative = torch.autograd.grad(loss, coords, create_graph=True, allow_unused=True)[0]
    if derivative is not None:
        loss = loss + (derivative - coords.cos()).square().mean()
    loss.backward()
    return states, derivative


def _assert_match(expected, actual, pairs):
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    for p, q in pairs:
        assert (p.grad is None) == (q.grad is None)
        if p.grad is not None:
            torch.testing.assert_close(q.grad, p.grad, atol=1e-10, rtol=1e-10)


def _evaluate(model, batch, *, vectors=False):
    model.zero_grad(set_to_none=True)
    out = forward(model, batch, torch.double, train=True)
    loss = out["E"].square().mean() + (out["Fa"] - batch["Ra"].cos()).square().mean()
    if vectors:
        loss = loss + out["atom_vector_feature"].square().mean()
    loss.backward()
    return {
        k: out[k].detach()
        for k in ("atom_embedding", "rbf", "atom_feature", "atom_vector_feature", "Ea", "E", "Fa")
    }


@pytest.mark.parametrize("case", ["batch", "asymmetric", "sparse", "isolated", "precomputed", "no_contacts",
                                  "single_linkage"])
def test_fragment_recipe(models, case, monkeypatch):
    native, variants = models
    device = next(native.parameters()).device
    batch = _batch(case, device)
    if case in ("precomputed", "no_contacts", "single_linkage"):
        mode = "precomputed" if case == "no_contacts" else case
        monkeypatch.setattr(native.blocks[6], "mode", mode)
        for recipe, _ in variants:
            monkeypatch.setitem(recipe.embed.fragments, "mode", mode)
    if case == "no_contacts":
        # A fragment made of just one atom always has a contact at zero.
        batch = make_batch(random_molecules(108, [5]))
        batch["cluster_ids"] = torch.zeros(5, dtype=torch.long)
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        monkeypatch.setattr(native.blocks[6], "cutoff_lr", 1e-7)
        for recipe, _ in variants:
            monkeypatch.setitem(recipe.embed.fragments, "cutoff", 1e-7)
    expected = _evaluate(native, batch)
    if case == "no_contacts":
        assert native.blocks[7].module.q_proj.weight.grad is None
    elif case == "batch":
        assert native.blocks[6].long_rbf.means.grad.norm() > 0
        assert native.blocks[7].module.mlp_pos[0].weight.grad.norm() > 0
    for recipe, pairs in variants:
        for enabled in (False, True):
            compile_layers(recipe, enabled=enabled)
            _assert_match(expected, _evaluate(recipe, batch), pairs)


def test_independent_compiled_vector_output(models):
    native, variants = models
    recipe, pairs = variants[-1]
    split = recipe._terminal_vector
    assert not list(split.prefix.parameters()) and not list(split.suffix.parameters())
    batch = _batch("batch", next(recipe.parameters()).device)
    torch.compiler.reset()
    try:
        compiled = torch.compile(recipe, backend="aot_eager")
        for vectors in (False, True):
            expected = _evaluate(native, batch, vectors=vectors)
            actual = _evaluate(compiled, batch, vectors=vectors)
            _assert_match(expected, actual, pairs)
            grad = recipe.blocks[-1].fn.op_pos1.weight.grad
            if vectors:
                assert grad.norm() > 0
            else:
                assert grad is None
    finally:
        torch.compiler.reset()


def test_compiled_fragment_topology_and_empty_gradients(models, monkeypatch):
    from enerzyme.models.mp.nonlocal_ import fragment_graph

    native, variants = models
    recipe, pairs = variants[-1]
    device = next(recipe.parameters()).device
    monkeypatch.setattr(native.blocks[6], "mode", "precomputed")
    monkeypatch.setattr(native.blocks[6], "cutoff_lr", 1e-7)
    monkeypatch.setitem(recipe.embed.fragments, "mode", "precomputed")
    monkeypatch.setitem(recipe.embed.fragments, "cutoff", 1e-7)
    batch = make_batch(random_molecules(108, [5]))
    batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
    resolve = fragment_graph.resolve_long_range_fragments
    partitions, graphs = [], []

    def count(*args):
        partitions.append(1)
        return resolve(*args)

    def capture(graph, _):
        graphs.append(graph)
        return graph.forward

    monkeypatch.setattr(fragment_graph, "resolve_long_range_fragments", count)
    torch.compiler.reset()
    try:
        compiled = torch.compile(recipe, backend=capture)
        # Only the labels change. The second call has one contact per atom.
        merged = torch.zeros(5, dtype=torch.long, device=device)
        for labels in (merged, torch.arange(5, device=device), merged):
            batch["cluster_ids"] = labels
            expected = _evaluate(native, batch)
            partitions.clear()
            _assert_match(expected, _evaluate(compiled, batch), pairs)
            assert len(partitions) == 1
        assert graphs
    finally:
        torch.compiler.reset()


@pytest.mark.parametrize(
    "op,error",
    [
        (["bad", "fragment_mean", "rbf"], "node features"),
        (["bad", "fragment_sender", "x"], "fragment features"),
        (["bad", "sender", "groups"], "node features"),
        (["bad", "sum_receiver", "fragment_direction"], "edge features"),
        (["bad", "sum_fragment_edges", "rbf"], "fragment_edge features"),
        (["bad", "head_mul", "fragment_distance", "rbf"], "edge weights"),
        (["bad", "head_dot", "fragment_distance", "window", 1], "one edge domain"),
        (["bad", "exp_normal", "fragment_distance", {"width": 1, "cutoff": 5, "trainable": True}], "width"),
    ],
)
def test_disjoint_fragment_indices(op, error):
    spec = dict(
        schema=2,
        channels=4,
        num_rbf=4,
        cutoff=4.0,
        vectors=False,
        edge_convention="receiver_i",
        fragments=dict(mode="precomputed", center="geometric", min_nodes=3, seed=4, cutoff=9.0),
        blocks={"step": dict(ops=[["groups", "fragment_mean", "x"], op], returns=["bad"])},
        schedule=["step"],
    )
    with pytest.raises(ValueError, match=error):
        check_recipe(spec)
    del spec["fragments"]
    with pytest.raises(ValueError, match="requires fragments"):
        check_recipe(spec)


@pytest.mark.parametrize("case", ["batch", "asymmetric", "isolated"])
def test_short_states(models, case):
    native, variants = models
    batch = _batch(case, next(native.parameters()).device)
    expected = _short_states(native, batch)
    if case == "batch":
        assert expected[1].norm() > 0
        assert native.blocks[5].module.s_proj.weight.grad.norm() > 0
        assert native.blocks[4].module.f_proj.weight.grad.norm() > 0
    for recipe, pairs in variants:
        for enabled in (False, True):
            compile_layers(recipe, enabled=enabled)
            _assert_match(expected, _short_states(recipe, batch), pairs)


@pytest.mark.parametrize("prepared", [False, True])
def test_neighbor_reduction_excludes_only_self_pairs(prepared):
    from enerzyme.models.mp.recipe.vector import _sum_other_receiver

    i = torch.tensor([0, 0, 1])
    j = torch.tensor([0, 1, 1])
    msg = torch.tensor([[1.0], [2.0], [3.0]], requires_grad=True)
    rows = torch.where(i != j)[0] if prepared else None
    out = _sum_other_receiver(msg, i, j, 2, rows)
    torch.testing.assert_close(out, torch.tensor([[2.0], [0.0]]))
    torch.testing.assert_close(torch.autograd.grad(out.sum(), msg)[0], torch.tensor([[0.0], [1.0], [0.0]]))
    rows = torch.where(i != i)[0] if prepared else None
    assert not _sum_other_receiver(msg, i, i, 2, rows).requires_grad


@pytest.mark.parametrize(
    "op,error",
    [
        (["bad", "vector_norm", "x", {"mode": "rms", "trainable": False}], "three-component vectors"),
        (["bad", "vector_norm", "v", {"mode": "max_min", "trainable": 0}], "boolean trainable"),
        (["bad", "vector_norm", "v", {"mode": "bad", "trainable": False}], "mode none"),
        (["bad", "rejection_inner", "left", "right", "right"], "one direction"),
        (["bad", "rejection_inner", "left", "x", "direction"], "matching polar edge vectors"),
        (["bad", "sum_other_receiver", "x"], "global edge features"),
    ],
)
def test_vector_options(op, error):
    ops = [["left", "sender", "v"], ["right", "receiver", "v"], op]
    with pytest.raises(ValueError, match=error):
        check_recipe(
            dict(
                schema=2,
                channels=4,
                num_rbf=5,
                cutoff=4.0,
                edge_convention="receiver_i",
                vectors=True,
                blocks={"update": dict(ops=ops, returns=["x", "v"])},
                schedule=["update"],
            )
        )
