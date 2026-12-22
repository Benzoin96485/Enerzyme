"""Small custom graphs mixing top-k atom and fragment attention."""

from pathlib import Path

import pytest
import torch

from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.fusion_cost import FORMAT, FusionPolicy, trace_fusions
from enerzyme.models.mp.recipe import build_recipe, check_recipe, explain_rewrites, load_recipe
from enerzyme.models.mp.recipe import neighbors
from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules


def _spec():
    return dict(
        schema=2,
        edge_convention="receiver_i",
        channels=4,
        num_rbf=5,
        cutoff=5.0,
        vectors=False,
        neighbors=dict(max_neighbors=2),
        fragments=dict(
            mode="precomputed",
            center="geometric",
            min_nodes=2,
            seed=3,
            max_neighbors=3,
            cutoff=8.0,
            exclude_self=True,
        ),
        blocks={
            "update": dict(
                ops=[
                    ["table", "species", {"endpoint": "node", "elements": 95, "width": "C"}],
                    ["context", "add", "x", "table"],
                    ["bank", "fragment_mean", "context"],
                    ["q", "neighbor_receiver", "context", "fragment_neighbor_source"],
                    ["k", "neighbor_sender", "bank", "fragment_neighbor_source"],
                    ["score", "head_dot", "q", "k", 2],
                    ["basis", "gaussian_grid", "fragment_neighbor_distance", dict(cutoff=8.0, width=8)],
                    ["gate", "linear", "basis", 2],
                    ["gated", "mul", "score", "gate"],
                    ["weights", "neighbor_softmax", "gated", "fragment_neighbor_mask"],
                    ["values", "neighbor_sender", "bank", "fragment_neighbor_source"],
                    ["messages", "head_mul", "weights", "values"],
                    ["remote", "sum_neighbors", "messages", "fragment_neighbor_mask"],
                    ["short", "linear", "neighbor_rbf", "C"],
                    ["local", "sum_neighbors", "short", "neighbor_mask"],
                    ["result", "add", "local", "remote"],
                ],
                returns={"x": "result"},
            )
        },
        schedule=["update", "update"],
    )


def _step(model, batch, dtype, *, runner=None):
    model.zero_grad(set_to_none=True)
    with trace_fusions() as rows:
        out = forward(model if runner is None else runner, batch, dtype, train=True)
        (out["E"].square().mean() + out["Fa"].square().mean()).backward()
    return (out["E"], out["Fa"], {k: p.grad for k, p in model.named_parameters()}), rows


@pytest.mark.parametrize("device,dtype", [("cpu", torch.double), ("cuda", torch.float32)])
def test_shared_attention_replay(device, dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(452)
    args = dict(recipe=_spec(), dim_embedding=4, num_rbf=5, cutoff_sr=5.0, max_Za=94)
    model = build("recipe", build_params=args).to(device=device, dtype=dtype)
    data = make_batch(random_molecules(512, [5, 1]), dtype)
    data["cluster_ids"] = torch.tensor([0, 1, 0, 1, 2, 0])
    batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in data.items()}
    assert not explain_rewrites(model)["candidates"]
    compile_layers(model, policy=FusionPolicy(algebra=True))
    ref, events = _step(model, batch, dtype)
    row = next(r for r in events if "neighbor_qk" in r["workload"]["operations"])
    # Exercise the replay independently of timing noise.
    record = dict(row, verified=True, plain_ms=[2.0] * 3, candidate_ms=[1.0] * 3, first_ms=1.0)
    compile_layers(model, policy=FusionPolicy(dict(format=FORMAT, records=[record], algebra=True)))
    got, trace = _step(model, batch, dtype)
    assert any(r["selected"] and r["workload"] == row["workload"] for r in trace)
    tol = 1e-10 if dtype == torch.double else 5e-5
    torch.testing.assert_close(got, ref, atol=tol, rtol=tol)
    assert ref[-1]["blocks.0.fn.op_gate.weight"].norm() > 0
    # Exposing one of the gathered operands prevents fusing across it.
    spec = _spec()
    ops = spec["blocks"]["update"]["ops"]
    ops.remove(["values", "neighbor_sender", "bank", "fragment_neighbor_source"])
    next(op for op in ops if op[0] == "messages")[3] = "k"
    assert not explain_rewrites(build_recipe(spec), algebra=True)["candidates"]


@pytest.mark.parametrize(
    "line,error",
    [
        (["bad", "neighbor_sender", "x", "fragment_neighbor_source"], "fragment features"),
        (["bad", "neighbor_receiver", "x", "neighbor_mask"], "source indices"),
        (["bad", "neighbor_softmax", "neighbor_rbf", "fragment_neighbor_mask"], "same neighborhood"),
        (["bad", "sum_neighbors", "neighbor_source", "neighbor_mask"], "neighborhood features"),
        (["bad", "mask_neighbors", "neighbor_mask", "neighbor_mask"], "neighborhood features"),
        (["bad", "add", "neighbor_source", "neighbor_source"], "metadata"),
        (["bad", "linear", "neighbor_mask", "C"], "metadata"),
        (["bad", "distance_divide", "neighbor_rbf", "neighbor_distance", 0.0], "epsilon"),
        (["bad", "gaussian_grid", "neighbor_distance", dict(width=1, cutoff=5.0)], "width"),
        (["bad", "fragment_receiver", "x"], "requires fragments"),
    ],
)
def test_neighbor_types(line, error):
    spec = _spec()
    spec["blocks"]["update"]["ops"].insert(0, line)
    with pytest.raises(ValueError, match=error):
        check_recipe(spec)


def _axial_spec():
    return dict(
        schema=2,
        edge_convention="receiver_i",
        channels=4,
        num_rbf=5,
        cutoff=5.0,
        vectors=False,
        sphere=dict(lmax=2, mmax=1, edge_sign=1),
        neighbors=dict(max_neighbors=3),
        blocks={
            "step": dict(
                ops=[
                    ["logits", "linear", "neighbor_rbf", 2],
                    ["alpha", "neighbor_softmax", "logits", "neighbor_mask"],
                    ["product", "axial_product", "node_position", "s"],
                    ["source", "neighbor_value_sum", "product", "alpha", "neighbor_source"],
                    ["mean", "neighbor_value_sum", "s", "alpha", "neighbor_source"],
                    ["target", "axial_product", "node_position", "mean"],
                    ["delta", "sub", "target", "source"],
                    ["mix", "path_mix", "delta", "C"],
                    ["out", "degree", "mix", 0],
                ],
                returns=dict(x="out", s="mix"),
            )
        },
        schedule=["step", "step"],
    )


@pytest.mark.parametrize("device,dtype", [("cpu", torch.double), ("cuda", torch.float32)])
def test_joint_axial_value_replay(device, dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(66)
    args = dict(recipe=_axial_spec(), dim_embedding=4, num_rbf=5, cutoff_sr=5.0, max_Za=94)
    model = build("recipe", build_params=args).to(device=device, dtype=dtype)
    batch = make_batch(random_molecules(13, [5, 1]), dtype)
    batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
    assert not explain_rewrites(model)["candidates"]
    compile_layers(model, policy=FusionPolicy(algebra=True))
    torch.manual_seed(57)
    expected, events = _step(model, batch, dtype)
    row = next(r for r in events if "paired_neighbor_sum" in r["workload"]["operations"])
    ports = check_recipe(model.recipe_spec)[1]["step"].ports
    rows = ports["product"].coefficients + ports["s"].coefficients
    assert row["workspace_bytes"] >= 6 * rows * 4 * batch["Ra"].element_size()
    record = dict(row, verified=True, plain_ms=[2.0] * 3, candidate_ms=[1.0] * 3, first_ms=1.0)
    compile_layers(model, policy=FusionPolicy(dict(format=FORMAT, records=[record], algebra=True)))
    torch.manual_seed(57)
    actual, trace = _step(model, batch, dtype)
    assert any(r["selected"] and r["workload"] == row["workload"] for r in trace)
    tol = 1e-10 if dtype == torch.double else 5e-5
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
    assert expected[-1]["blocks.0.fn.op_logits.weight"].norm() > 0


@pytest.mark.parametrize("y,swapped", [(-.4, False), (4., True)])
def test_axial_frame_reuses_each_degree_and_its_derivatives(monkeypatch, y, swapped):
    from enerzyme.models.mp.equivariant.rotation import axial
    from enerzyme.models.mp.recipe.axial import AxialFrame

    original = axial.wigner_D
    calls = []

    def counted(degree, *angles, input_swapped):
        calls.append((degree, input_swapped.item()))
        return original(degree, *angles, input_swapped=input_swapped)

    monkeypatch.setattr(axial, "wigner_D", counted)
    frame = AxialFrame(2).double().eval()
    pos = torch.tensor([[[0.3], [y], [0.8]]], dtype=torch.double, requires_grad=True)
    rotation, inverse, *_ = frame(pos)
    assert calls == [(degree, swapped) for degree in range(3)]
    pieces = []
    for degree, count in frame.groups:
        rows = slice(degree**2, (degree + 1) ** 2)
        pieces.extend([rotation[0, rows, rows].T] * count)
    expected = torch.block_diag(*pieces).unsqueeze(0)
    torch.testing.assert_close(inverse, expected)
    probe = torch.arange(inverse.numel(), dtype=pos.dtype).reshape_as(inverse)
    gradients = [torch.autograd.grad((m * probe).sum(), pos, retain_graph=True)[0] for m in (inverse, expected)]
    torch.testing.assert_close(*gradients)
    assert gradients[0].norm() > 0


def test_joint_values_have_to_be_available_at_the_first_reduction():
    spec = _axial_spec()
    ops = spec["blocks"]["step"]["ops"]
    ops.insert(4, ["late", "so3_linear", "s", "C"])
    ops[5][2] = "late"
    assert not explain_rewrites(build_recipe(spec), algebra=True)["candidates"]


@pytest.mark.parametrize(
    "line,error",
    [
        (["bad", "axial_product", "v", "s"], "node_position"),
        (["bad", "axial_product", "node_position", "x"], "global node"),
        (["bad", "neighbor_value_sum", "s", "logits", "neighbor_mask"], "compatible"),
        (["bad", "neighbor_value_sum", "product", "neighbor_rbf", "neighbor_source"], "divisible"),
        (["bad", "path_mix", "s", "C"], "axial paths"),
        (["bad", "so3_linear", "product", "C"], "global spherical"),
    ],
)
def test_axial_types(line, error):
    spec = _axial_spec()
    spec["vectors"] = True
    spec["blocks"]["step"]["ops"].append(line)
    with pytest.raises(ValueError, match=error):
        check_recipe(spec)


def test_neighbor_geometry_and_states_are_checked():
    for item in (False, {}, dict(max_neighbors=True), dict(max_neighbors=0)):
        with pytest.raises(ValueError, match="max_neighbors"):
            check_recipe(dict(_spec(), neighbors=item))
    spec = _spec()
    spec["fragments"]["center"] = "nuclear"
    with pytest.raises(ValueError, match="geometric"):
        check_recipe(spec)
    spec = _spec()
    del spec["fragments"]
    with pytest.raises(ValueError, match="invalid state"):
        check_recipe(dict(spec, state={"aux": dict(domain="fragment_neighbor", irrep="0e", width=2)}))


def test_zonal_basis_in_a_padded_neighborhood():
    path = Path(__file__).resolve().parents[1] / "enerzyme/config/recipe_m3gnet.yaml"
    ff = load_recipe(path)["Modelhub"]["internal_FFs"]["FF01"]
    spec = ff["build_params"]["recipe"]
    spec["neighbors"] = {"max_neighbors": 2}
    ops = spec["blocks"]["init"]["ops"]
    ops.extend([["profile", "linear", "neighbor_rbf", "C"], ["seed", "sum_neighbors", "profile", "neighbor_mask"]])
    spec["blocks"]["init"]["returns"]["x"] = "seed"
    model = build("recipe", ff["layers"], ff["build_params"]).double()
    seed = model.blocks[0].fn.op_profile
    assert seed.in_features == ff["build_params"]["num_rbf"] * spec["triplets"]["basis"]["degrees"]
    _step(model, make_batch(random_molecules(57, [4, 1])), torch.double)
    assert torch.isfinite(seed.weight.grad).all() and seed.weight.grad.norm() > 0


def test_compiled_fragment_topology_is_refreshed_per_batch(monkeypatch):
    from enerzyme.models.mp.nonlocal_ import fragment_neighbors

    args = dict(recipe=_spec(), dim_embedding=4, num_rbf=5, cutoff_sr=5.0, max_Za=94)
    model = build("recipe", build_params=args).double()
    batch = make_batch(random_molecules(51, [5]))
    resolve = fragment_neighbors.resolve_fragments
    prepared, captured = [], []

    def count(*args, **kwargs):
        prepared.append(1)
        return resolve(*args, **kwargs)

    def capture(graph, inputs):
        captured.append(graph)
        return graph.forward

    monkeypatch.setattr(fragment_neighbors, "resolve_fragments", count)
    torch.compiler.reset()
    try:
        compiled = torch.compile(model, backend=capture)
        single = torch.zeros(5, dtype=torch.long)
        for ids in (single, torch.tensor([0, 0, 1, 2, 1]), single):
            batch["cluster_ids"] = ids
            expected, _ = _step(model, batch, torch.double)
            prepared.clear()
            actual, _ = _step(model, batch, torch.double, runner=compiled)
            assert len(prepared) == 1
            torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
        assert captured
    finally:
        torch.compiler.reset()


def test_masked_softmax_empty_rows_and_padding():
    present = torch.tensor([[False, False, False], [True, False, True]])
    for dtype in (torch.float16, torch.float32, torch.float64):
        logits = torch.tensor([1.0, 2.0, 3.0, 0.0, 9.0, 0.0], dtype=dtype, requires_grad=True)
        probs = neighbors._normalize(logits[:, None], present).flatten()
        torch.testing.assert_close(probs, logits.new_tensor([0.0, 0.0, 0.0, 0.5, 0.0, 0.5]))
        (grad,) = torch.autograd.grad(probs[3], logits)
        torch.testing.assert_close(grad, logits.new_tensor([0.0, 0.0, 0.0, 0.25, 0.0, -0.25]))


@pytest.mark.parametrize("lmax", [1, 2, 3, 4])
def test_degree_reduction_preserves_mixed_derivatives(lmax):
    occupied = torch.tensor([[True, False, True], [False, False, False], [True, True, True]])
    rng = torch.Generator().manual_seed(543)
    features = torch.randn(9, (lmax + 1) ** 2, 1, generator=rng, dtype=torch.double, requires_grad=True)
    gates = torch.randn(9, (lmax + 1) * 5, generator=rng, dtype=torch.double, requires_grad=True)

    def derivatives(y):
        first = torch.autograd.grad(y.square().sum(), (features, gates), create_graph=True)
        mixed = torch.autograd.grad(first[0].square().sum(), gates)
        return y, first, mixed

    explicit = neighbors._sum(neighbors.degree_gate(features, gates, lmax), occupied)
    contracted = neighbors._degree_sum(features, gates, occupied, lmax)
    torch.testing.assert_close(derivatives(contracted), derivatives(explicit), atol=1e-10, rtol=1e-10)
