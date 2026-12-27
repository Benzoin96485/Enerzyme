"""Positive controls and witnesses for source-level composition rules."""

from copy import deepcopy
import json

import pytest
import torch

from enerzyme.models import layers as L
from enerzyme.models.mp.graph import GraphContext
from enerzyme.models.mp.nonlocal_.attention import EuclideanAttentionAggregate
from enerzyme.models.mp.recipe import (
    analyze_symmetry, load_recipe, require_gradient_consistency, require_symmetry, symmetry_obligations,
)
from enerzyme.models.mp.recipe.views import Views
from .test_model_symmetry import CONFIG, _batch, _entry, _forward, _model


ROTATION = torch.tensor([[2, -1, 2], [2, 2, -1], [-1, 2, 2]], dtype=torch.double) / 3


def test_optional_vector_and_gated_readout():
    model = _model("visnet_pima")
    source = analyze_symmetry(model.recipe_spec)
    assert any("atom_vector_embedding" in d["reason"] for d in symmetry_obligations(source))
    built = analyze_symmetry(model)
    require_symmetry(built, "E(3)", "permutation")
    assert symmetry_obligations(built) == []
    head = next(m for m in model.post_sequence if type(m) is L.EquivariantScalarLayer)
    projection = head.outnet[0].mix_vectors
    projection.bias = torch.nn.Parameter(projection.weight.new_ones(projection.weight.shape[0]))
    with pytest.raises(ValueError, match="EquivariantScalarLayer"):
        require_symmetry(analyze_symmetry(model), "rotation")


@pytest.mark.parametrize("name,degree_two", [("et", False), ("visnet", True)])
def test_vector_scalar_head_on_rotated_model(name, degree_two):
    from enerzyme.models.pipeline import build_model
    from enerzyme.models.presets import default_params

    params, layers = default_params(name)
    params.update(dim_embedding=16, num_rbf=8, block_backend="recipe")
    next(x for x in layers if x["name"] == "Core")["params"].update(num_layers=2, num_heads=4)
    head, = (i for i, x in enumerate(layers) if x["name"] == "SimpleReadout")
    layers[head] = dict(name="EquivariantScalar", params=dict(include_l2=degree_two, keep_terminal_gate=True))
    net = build_model(name, layers, params, verbose=0).double()
    require_symmetry(analyze_symmetry(net), "E(3)", "permutation")
    data = _batch()
    a = _forward(net, data)
    b = _forward(net, dict(data, Ra=data["Ra"] @ ROTATION, offsets=data["offsets"] @ ROTATION))
    torch.testing.assert_close(a["E"], b["E"])
    torch.testing.assert_close(a["Fa"] @ ROTATION, b["Fa"])
    layer = net.post_sequence[0]
    (a["E"].square().sum() + a["Fa"].square().sum()).backward()
    w = layer.outnet[-1].mix_vectors.weight
    assert w.grad is not None and torch.isfinite(w.grad).all() and w.grad[:-1].abs().sum() > 0
    assert not w.grad[-1].count_nonzero()
    if degree_two:
        layer.reset_field_name(atom_l2_feature="atom_vector_feature")
        with pytest.raises(ValueError, match="atom_l2_feature"):
            require_symmetry(analyze_symmetry(net), "rotation")
        with pytest.raises(ValueError, match="atom_l2_feature"):
            _forward(net, data)


def test_scalar_head_checks_the_complete_direct_sum():
    x = torch.randn(4, 8)
    v = torch.randn(4, 3, 8)
    q = torch.randn(4, 5, 8)
    with pytest.raises(ValueError, match="boolean"):
        L.EquivariantScalarLayer(dim_embedding=8, keep_terminal_gate="false")
    layer = L.EquivariantScalarLayer(dim_embedding=8, include_l2=True, shallow_ensemble_size=2)
    for invalid in (None, q[:-1], q[:, :3], q[..., :-1]):
        with pytest.raises(ValueError, match="atom_l2_feature"):
            layer.get_Ea(x, v, invalid)
    result = layer.get_Ea(x, v, q)
    assert result.shape == (4, 2)
    # Invariance even under independent orthogonal changes of the two blocks.
    u, _ = torch.linalg.qr(torch.randn(5, 5))
    torch.testing.assert_close(result, layer.get_Ea(x, -v, u @ q))


def test_taps_and_output_bindings_are_checked():
    model = _model("physnet")
    del model.head.readouts[-1]
    with pytest.raises(ValueError, match="tap count"):
        require_symmetry(analyze_symmetry(model), "rotation")
    model = _model("visnet")
    assert analyze_symmetry(model)["core_outputs"]["atom_vector_feature"]["source_port"]["irrep"] == "1o"
    model.head.outputs = ()
    with pytest.raises(ValueError, match="feature bindings"):
        symmetry_obligations(analyze_symmetry(model))


def test_dropout_requires_a_training_mask_contract():
    model = _model("alphanet")
    training = analyze_symmetry(model)
    with pytest.raises(ValueError, match="conditional.*stochastic masks"):
        require_symmetry(training, "permutation")
    masks = [v["mask_contract"] for v in training["values"].values() if v["operation"] == "mps_phase"]
    assert masks and all(m["domain"] == "edge" and m["masks"] == ["real", "imaginary"] for m in masks)
    require_symmetry(analyze_symmetry(model.eval()), "E(3)", "permutation")
    spec = load_recipe(CONFIG / "recipes/windowed_attention.yaml")
    sample = analyze_symmetry(spec)["values"]["0.attention.sampled"]
    assert sample["issue"]["status"] == "conditional"
    assert sample["mask_contract"]["masks"] == ["features"]


@pytest.mark.parametrize("phase", [False, True])
def test_scalar_mask_coupling_needs_row_correspondence(phase):
    from enerzyme.models.mp.message.frame.message import MPSPhase
    from enerzyme.models.mp.nn.drop import NativeDropout

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(15)
        layer = (MPSPhase(8, 4, hidden=8, heads=2, channels=4, rank=3, dropout=True)
                 if phase else NativeDropout(.15)).double()
        dropout = layer.dropout if phase else layer
        x = torch.randn(11, 8, dtype=torch.double, requires_grad=True)
        gate = torch.randn(11, 4, dtype=torch.double)
        perm = torch.arange(10, -1, -1)

        def run(rows, seed, masks=None):
            torch.random.default_generator.manual_seed(seed)
            inputs = []

            def capture(module, args, out):
                index = len(inputs)
                inputs.append(args[0])
                if masks is not None:
                    return args[0] * masks[index][rows]

            handle = dropout.register_forward_hook(capture)
            try:
                y = layer(x[rows], gate[rows]) if phase else layer(x[rows])
            finally:
                handle.remove()
            grad, = torch.autograd.grad(y.square().sum(), x)
            return y.detach(), grad, inputs

        ref, jac, inputs = run(torch.arange(11), 8)
        assert len(inputs) == (2 if phase else 1)
        torch.random.default_generator.manual_seed(8)
        masks = [dropout(torch.ones_like(v)) for v in inputs]
        y, grad, _ = run(perm, 9, masks)
        torch.testing.assert_close(y, ref[perm])
        torch.testing.assert_close(grad, jac)
        for seed in (8, 9):
            assert not torch.allclose(run(perm, seed)[0], ref[perm])
        layer.eval()
        torch.testing.assert_close(run(perm, 9)[0], run(torch.arange(11), 8)[0][perm])


def test_orientation_independent_gather_and_asymmetric_cap():
    proof = analyze_symmetry(_model("chgnet"))
    assert any(v["issue"]["status"] == "conditional" for v in proof["values"].values()
               if v["rule"] == "bond" and "issue" in v)
    assert any(v["rule"] == "representative" for v in proof["values"].values())
    assert symmetry_obligations(proof) == []

    def count(order):
        # No distance ties. The edge from x=3 to x=1 has no reverse after the cap.
        pos = torch.tensor([[0., 0., 0.], [1., 0., 0.], [3., 0., 0.]])[order]
        i, j = torch.where(~torch.eye(3, dtype=torch.bool))
        vec = pos[j] - pos[i]
        ctx = GraphContext(i, j, 3, vec=vec, dist=vec.norm(dim=-1))
        views = Views.from_spec({"edge_views": {"main": {"cutoff": 4., "limit": 1, "mirror": True}}})
        return 2 * views.prepare(ctx)[0]["main"][0].numel()

    assert (count([0, 1, 2]), count([2, 1, 0])) == (4, 2)
    with pytest.raises(ValueError, match="reverse-complete"):
        require_symmetry(analyze_symmetry(_model("gemnet_oc")), "permutation")


def test_fragment_membership_and_precomputed_control():
    model = _model("visnet_lsrm")
    proof = analyze_symmetry(model)
    require_symmetry(proof, "E(3)")
    with pytest.raises(ValueError, match="cluster membership"):
        require_symmetry(proof, "permutation")
    spec = deepcopy(_entry("visnet_lsrm")["build_params"]["recipe"])
    spec["fragments"]["mode"] = "precomputed"
    proof = analyze_symmetry(_model("visnet_lsrm", recipe=spec))
    require_symmetry(proof, "E(3)", "permutation")
    assert "input.cluster_ids" in proof["values"]["topology.fragments"]["inputs"]
    assert any("cluster_ids" in entry for entry in proof["assumptions"])
    spec["fragments"]["mode"] = "single_linkage"
    proof = analyze_symmetry(_model("visnet_lsrm", recipe=spec))
    require_symmetry(proof, "E(3)", "permutation")
    assert any("Single linkage" in entry for entry in proof["assumptions"])


@pytest.mark.parametrize("backend", ["native", "recipe"])
def test_named_fragment_assignment_contract(backend):
    model = _model("visnet_lsrm", backend, fragment_mode="single_linkage").eval()
    require_symmetry(analyze_symmetry(model), "E(3)", "permutation")
    model.blocks[model._force_topology_block].mode = "kmeans"
    with pytest.raises(ValueError, match="cluster membership|fragment assignment"):
        require_symmetry(analyze_symmetry(model), "permutation")


def test_unmasked_neighbor_coefficients_block_the_sum():
    spec = _model("e2former").recipe_spec
    report = analyze_symmetry(spec, assume_spherical_activation=True)
    require_symmetry(report, "SE(3)")
    with pytest.raises(ValueError, match="distance tie"):
        require_symmetry(report, "permutation")
    lines = spec["blocks"]["short1"]["ops"]
    sequence = next(line["sequence"] for line in lines if isinstance(line, dict)
                    and line["sequence"][-1][1] == "wigner_sum")
    sequence.insert(-1, ["unmasked", "add", "coefficients", "profile"])
    sequence[-1][-3] = "unmasked"
    report = analyze_symmetry(spec, assume_spherical_activation=True)
    with pytest.raises(ValueError, match="padded slots"):
        require_symmetry(report, "rotation")


def test_axial_product_uses_the_direction_which_created_the_frame():
    model = _model("e2former_v2")
    require_gradient_consistency(analyze_symmetry(model))
    model.embed.axial.index[0] += 1
    with pytest.raises(ValueError, match="canonical axial"):
        require_gradient_consistency(analyze_symmetry(model))
    spec = deepcopy(model.recipe_spec)
    lines = spec["blocks"]["short1"]["ops"]
    seq = next(line["sequence"] for line in lines if isinstance(line, dict)
               and line["sequence"][-1][1] == "path_mix")
    row = next(i for i, op in enumerate(seq) if op[1] == "axial_product")
    seq[row][2] = "other"
    seq.insert(row, ["other", "sub", "node_position", "node_position"])
    with pytest.raises(ValueError, match="shared node_position frame"):
        analyze_symmetry(spec)


@pytest.mark.parametrize("name", ["e2former_v3", "e2former_v3_flash"])
def test_partition_routes_and_live_assumptions(name):
    model = _model(name)
    with pytest.raises(ValueError, match="Finite spherical"):
        require_symmetry(analyze_symmetry(model), "rotation")
    report = analyze_symmetry(model, assume_spherical_activation=True)
    require_symmetry(report, "E(3)", "permutation")
    assert set(report["core_outputs"]) == set(model.head.output_fields)
    assert ("input.hoh_o_mask" in report["values"]["topology.roles"]["inputs"]) == name.endswith("_flash")
    previous = {"high": "initial.high", "low": "initial.low"}
    for step in report["steps"]:
        route = model.recipe_spec["blocks"][step["block"]]["route"]
        result = step["returns"]
        for side in previous:
            write = route == "H2A" or route == {"high": "A2H", "low": "A2L"}[side]
            assert (previous[side] != result[side]) == write
        previous = {k: result[k] for k in previous}
    causes = symmetry_obligations(report, output="Fa")
    assert {i["status"] for i in causes} == {"assumed"}
    assert sum(i["occurrences"] for i in causes) == len(report["outputs"]["Fa"]["assumption_sites"])
    model.blocks[0].route = "H2A" if model.blocks[0].route != "H2A" else "A2H"
    with pytest.raises(ValueError, match="routing"):
        require_symmetry(analyze_symmetry(model), "rotation")


@pytest.mark.parametrize("name,reason", [
    ("allscaip", "Raw degree-one"), ("spinconv", "spin grid"),
    ("dpa4", "positive epsilon"), ("tece", "positive epsilon"),
])
def test_ideal_activation_cannot_discharge_other_obligations(name, reason):
    report = analyze_symmetry(_model(name), assume_spherical_activation=True)
    causes = symmetry_obligations(report, output="Fa")
    assert json.loads(json.dumps(causes, allow_nan=False)) == causes
    assert any(reason in issue["reason"] for issue in causes)
    with pytest.raises(ValueError):
        require_symmetry(report, "rotation")
    if name == "allscaip":
        assert report["outputs"]["Fa"]["checks"]["rotation"] == "violated"
        assert report["outputs"]["Fa"]["checks"]["translation"] == "certified"
        assert {"slot_dot", "radial_attention"} <= report["rules"].keys()
    if name == "tece":
        assert any("rotary phase" in d["reason"] for d in causes)


def test_spin_frame_fallback_changes_interpolation_within_one_bin():
    from enerzyme.models.spinconv.geometry import bilinear_sphere_index, edge_spin_frames, project_neighbors

    def weights(angle, regular):
        axis = torch.tensor([1., 0., 0.], dtype=torch.double)
        neighbor = torch.stack([angle.new_zeros(()), angle.cos(), angle.sin()])
        vectors = torch.stack([axis, neighbor, neighbor]) if regular else torch.stack([axis, neighbor])
        receiver = torch.tensor([0, 1, 0] if regular else [0, 1])
        frames = edge_spin_frames(vectors, receiver, vectors.norm(dim=-1), 6., 3)
        query = torch.tensor([0])
        local = project_neighbors(vectors, frames, torch.tensor([1]), query)
        _, w = bilinear_sphere_index(local, query, 16, 12)
        return w.flatten().sort().values

    a, b = torch.tensor([0., torch.pi / 12], dtype=torch.double)
    torch.testing.assert_close(weights(a, True), weights(b, True))
    assert (weights(a, False) - weights(b, False)).abs().max() > .1


def test_complete_slot_degrees_are_spatially_invariant():
    spec = load_recipe(CONFIG / "recipes" / "slot_invariants.yaml")
    for masked in (False, True):
        spec["biknn"]["use_freq_mask"] = masked
        report = analyze_symmetry(spec)
        require_symmetry(report, "E(3)")
        assert report["outputs"]["atom_feature"]["checks"]["permutation"] == "conditional"
        assert {"slot_dot", "slot_norms"} <= report["rules"].keys()
    spec["biknn"]["attention_dropout"] = 0.5
    with pytest.raises(ValueError, match="stochastic masks"):
        require_symmetry(analyze_symmetry(spec), "rotation")


def test_finite_lebedev_phase_and_zero_frequency_control():
    spec = _model("efa").recipe_spec
    report = analyze_symmetry(spec, assume_spherical_activation=True)
    with pytest.raises(ValueError, match="violated.*Lebedev"):
        require_symmetry(report, "rotation")
    for block in spec["blocks"].values():
        for op in block["ops"]:
            if isinstance(op, list) and op[1] == "euclidean_attention":
                op[-1]["max_frequency"] = 0.
    require_symmetry(analyze_symmetry(spec), "E(3)", "permutation")

    # Activate just the highest frequency of the shipped quadrature.
    layer = EuclideanAttentionAggregate(32, lebedev_num=146, max_length=10.).double()
    q = torch.zeros(2, 32, dtype=torch.double)
    q[:, -1] = 1
    v = q.new_tensor([[0.], [1.]])
    x = q.new_tensor([[0., 0., 0.], [10., 0., 0.]])
    batch = torch.zeros(2, dtype=torch.long)
    y = layer(q, q, v, x, batch)
    assert (layer(q, q, v, x @ ROTATION, batch) - y).abs().max() > 1e-7
    torch.testing.assert_close(layer(q, q, v, x + 3, batch), y, atol=1e-14, rtol=0.)


def _rotation_errors(model, data):
    ref = _forward(model, data)
    moved = _forward(model, dict(data, Ra=data["Ra"] @ ROTATION, offsets=data["offsets"] @ ROTATION))
    return ((ref["E"] - moved["E"]).abs().max().item(),
            (ref["Fa"] @ ROTATION - moved["Fa"]).abs().max().item())


def test_open_polar_backend_and_magnetic_gains():
    # Construct the constants in FP64. Compare both kernels with identical parameters.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(105)
        previous = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.double)
            model = _model("mace_polar").eval()
        finally:
            torch.set_default_dtype(previous)
    layer = next(m for m in model.post_sequence if type(m) is L.PolarFieldLayer)
    assert layer.electrostatics_backend == "analytic"
    layer.electrostatics_backend = "displaced"
    with pytest.raises(ValueError, match="displaced charges"):
        require_symmetry(analyze_symmetry(model), "rotation")
    assert min(_rotation_errors(model, _batch())) > 1e-9
    layer.electrostatics_backend = "analytic"
    require_symmetry(analyze_symmetry(model), "E(3)", "permutation")
    assert max(_rotation_errors(model, _batch())) < 1e-9
    with torch.no_grad():
        layer.field_feature_norms[-1] += 1
    with pytest.raises(ValueError, match="magnetic component"):
        require_symmetry(analyze_symmetry(model), "rotation")


def test_molecular_drude_and_periodic_boundary():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(105)
        model = _model("penne").eval()
    report = analyze_symmetry(model)
    require_symmetry(report, "E(3)", "permutation")
    assert any("detached displacements" in entry for entry in report["assumptions"])
    data = _batch()
    data["Q"].zero_()
    assert max(_rotation_errors(model, data)) < 1e-8
    with pytest.raises(ValueError, match="open boundaries"):
        require_symmetry(analyze_symmetry(model, stress=True), "rotation")
