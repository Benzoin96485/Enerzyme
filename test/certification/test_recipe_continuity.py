"""Topology diagnostics must be local, weight-independent and read-only."""

import json
import sys
from pathlib import Path

import pytest
import torch

from enerzyme.models.ff import build_model
from enerzyme.models.mp.recipe import build_recipe, explain_continuity, load_recipe
from enerzyme.models.mp.recipe.__main__ import main
from enerzyme.models.mp.recipe.ir import load_model_document

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "example" / "compiler"
CONFIG = ROOT / "enerzyme" / "config"


def scalar():
    return load_recipe(EXAMPLES / "first_network.yaml")


def pipeline(name):
    _, entry = load_model_document(CONFIG / f"recipe_{name}.yaml")
    return build_model(entry["architecture"], entry.get("layers"), entry["build_params"], verbose=0)


def test_power_and_rewrite_invariance():
    spec = scalar()
    assert explain_continuity(spec, order=0)["status"] == "guarded"
    ref = explain_continuity(spec)
    assert ref["status"] == "guarded"
    assert ref["checks"][0]["power"] == 2
    assert explain_continuity(spec, order=2)["checks"][0]["reason"] == "insufficient_order"
    for optimize in (False, True):
        assert explain_continuity(build_recipe(spec, optimize=optimize)) == ref
    ops = spec["blocks"]["exchange"]["ops"]
    ops.insert(2, ["squared", "mul", "weight", "window"])
    ops[4][2] = "squared"
    assert explain_continuity(spec, order=2)["checks"][0]["power"] == 4


def test_affine_bias_and_mean():
    spec = scalar()
    ops = spec["blocks"]["exchange"]["ops"]
    ops.insert(2, ["biased", "linear", "weight", "C"])
    ops[4][2] = "biased"
    row = explain_continuity(spec)["checks"][0]
    assert row["reason"] == "affine_bias" and row["path"] == ["biased", "message", "total"]
    ops[2][1] = "linear_no_bias"
    assert explain_continuity(spec)["status"] == "guarded"
    ops[5][1] = "mean_receiver"
    assert explain_continuity(spec)["checks"][0]["reason"] == "mean_degree"


def test_normalization_requires_both_checks():
    spec = load_recipe(EXAMPLES / "attention_so2.yaml")
    assert explain_continuity(spec)["status"] == "guarded"
    ops = spec["blocks"]["exchange"]["ops"]
    index = next(i for i, op in enumerate(ops) if op[0] == "prob")
    saved = ops[index]
    ops[index] = ["prob", "softmax_receiver", "logits"]
    report = explain_continuity(spec)
    assert [x["reason"] for x in report["checks"]] == ["softmax_denominator", "window"] * 2
    # Only the denominator includes the window. With one edge the normalized
    # weights remain near one even for nonzero epsilon after max subtraction.
    ops[index] = saved
    del ops[index + 1]
    next(op for op in ops if op[0] == "weighted")[2] = "prob"
    assert explain_continuity(spec)["checks"][1]["reason"] == "last_neighbor"
    saved[-1].update(null_mass=1.0, eps=0.0)
    assert explain_continuity(spec)["status"] == "guarded"
    saved[-1] = {"normalization": "softplus"}
    assert explain_continuity(spec)["status"] == "guarded"


def test_neighbor_swap_independent_of_radial_order():
    spec = dict(scalar(), schema=2, window_exponent=5)
    report = explain_continuity(spec, order=2, max_neighbors=1)
    cap, reduction = report["checks"]
    assert cap["reason"] == "neighbor_cap" and cap["max_neighbors"] == 1
    assert reduction["status"] == "guarded" and report["status"] == "risk"
    # A real top-1 switch strictly inside the cutoff. Even an arbitrarily
    # flat envelope at 5 A cannot hide the change of species at 2 A.
    from enerzyme.models.mp.basis.envelope import Envelope

    window = Envelope("polynomial_p", 5.0)
    distances = torch.tensor([[2 - 1e-9, 2.0], [2 + 1e-9, 2.0]], dtype=torch.float64)
    values = window(distances) * torch.tensor([1.0, 2.0])
    energies = values.gather(1, distances.argmin(1, keepdim=True))
    assert abs(energies.diff(dim=0).item()) > 0.5


def test_external_window_and_inner_cutoff():
    spec = dict(scalar(), schema=2, window_input="cutoff_values_sr")
    assert explain_continuity(spec)["status"] == "unknown"
    del spec["window_input"]
    spec["blocks"]["exchange"]["cutoff"] = 3.0
    assert explain_continuity(spec)["checks"][0]["cutoff"] == 3.0
    model = build_model(
        "recipe",
        build_params=dict(
            dim_embedding=8,
            num_rbf=4,
            max_Za=94,
            cutoff_sr=5.0,
            cutoff_fn="cosine",
            recipe=dict(spec, window_input="cutoff_values_sr"),
        ),
        verbose=0,
    )
    assert explain_continuity(model)["checks"][0]["reason"] == "window_too_wide"


def test_real_spherical_pipelines():
    report = explain_continuity(pipeline("esen"), order=2)
    assert report["status"] == "guarded"
    assert [row["power"] for row in report["checks"]] == [3, 3, 3]
    assert explain_continuity(pipeline("escn"), order=0)["status"] == "risk"
    assert explain_continuity(pipeline("e2former"))["checks"][0]["max_neighbors"] == 32


def test_native_template_is_read_only():
    model = build_model("schnet", verbose=0)
    state = {k: v.clone() for k, v in model.state_dict().items()}
    rng = torch.random.get_rng_state()
    report = explain_continuity(model)
    assert report["source"] == "native_template" and report["status"] == "guarded"
    assert len(report["checks"]) == len(model.schedule)
    assert not hasattr(model, "block_recipe")
    assert torch.equal(torch.random.get_rng_state(), rng)
    torch.testing.assert_close(model.state_dict(), state, rtol=0, atol=0)


@pytest.mark.parametrize("order,cap", [(-1, None), (3, None), (True, None), (0, 0), (1, 1.5)])
def test_invalid_options(order, cap):
    with pytest.raises(ValueError):
        explain_continuity(scalar(), order=order, max_neighbors=cap)


def test_cli(monkeypatch, capsys):
    def run(path, *options):
        monkeypatch.setattr(sys, "argv", ["recipe", str(path), *options])
        main()
        return json.loads(capsys.readouterr().out)

    path = EXAMPLES / "first_network.yaml"
    result = run(path, "--continuity", "--continuity-order", "2")
    assert result["status"] == "risk"
    result = run(CONFIG / "esen_layers_example.yaml", "--continuity", "--max-neighbors", "20")
    assert result["source"] == "native_template" and result["checks"][0]["reason"] == "neighbor_cap"
    with pytest.raises(SystemExit):
        run(path, "--continuity", "--variants")


def test_cutoff_orders_on_rigid_dimers():
    # Move two rigid pairs along a generic axis. The single inter-pair
    # contact is the only distance-dependent term on either graph.
    def derivatives(model, distance):
        axis = torch.tensor([2.0, 3.0, 6.0], dtype=torch.double) / 7
        dr = torch.stack([0 * axis, 0 * axis, axis, axis])
        offsets = dr.new_tensor([[0, 0, 0], [-1.35, -0.52, -0.34], [0, 0, 0], [1.1, 0.7, 0.43]])
        x = (offsets + distance * dr).requires_grad_()
        idx_i, idx_j = torch.where((torch.cdist(x, x) < 6.0) & ~torch.eye(4, dtype=torch.bool))
        assert idx_i.numel() == (6 if distance < 6.0 else 4)
        out = model(
            dict(
                Ra=x,
                Za=torch.tensor([6, 1, 8, 1]),
                N=[4],
                batch_seg=torch.zeros(4, dtype=torch.long),
                idx_i=idx_i,
                idx_j=idx_j,
            )
        )
        slope = -(out["Fa"] * dr).sum()
        curvature = (torch.autograd.grad(slope, x)[0] * dr).sum()
        return torch.stack([out["E"].sum(), slope, curvature]).detach()

    def differences(name):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(2026)
            model = pipeline(name).double().train()
            return [(derivatives(model, 6 - e) - derivatives(model, 6 + e)).abs() for e in (1e-2, 1e-3)]

    outer, inner = differences("escn")
    assert inner[0] > 1e-9
    torch.testing.assert_close(inner[0], outer[0], rtol=1e-3, atol=0)
    outer, inner = differences("esen")
    torch.testing.assert_close(outer / inner, inner.new_tensor([1000, 100, 10]), rtol=0.1, atol=0)


def test_basis_guard_and_fragment_carry():
    # Here the polynomial is part of the RBF layer. A standalone Core
    # with an unspecified RBF producer cannot assume the polynomial.
    core = pipeline("nequip")
    assert explain_continuity(core, order=2)["status"] == "guarded"
    assert explain_continuity(core.recipe_spec)["status"] == "unknown"

    model = pipeline("visnet_lsrm")
    report = explain_continuity(model)
    assert any(x["reason"] == "changing_fragments" for x in report["checks"])
    for radius, cause in [(4.0, "s_proj"), (9.0, "long_rbf_proj")]:
        assert any(
            x["cutoff"] == radius and x["path"][0] == cause and x["reason"] == "affine_bias"
            for x in report["checks"]
        )


def test_unavailable_pipeline_and_opaque_topology(monkeypatch, capsys, tmp_path):
    import enerzyme.models.pipeline as pipeline_module

    def missing(*args, **kwargs):
        raise ImportError("missing optional layer")

    monkeypatch.setattr(pipeline_module, "build_model", missing)
    monkeypatch.setattr(sys, "argv", ["recipe", str(CONFIG / "recipe_esen.yaml"), "--continuity"])
    main()
    result = json.loads(capsys.readouterr().out)
    assert result["unavailable_pipeline"] == "missing optional layer"
    assert result["source"] == "recipe_only" and result["status"] == "unknown"

    # Missing optional layers cannot make two Core definitions unambiguous.
    doc = load_recipe(CONFIG / "recipe_esen.yaml")
    doc["Modelhub"]["internal_FFs"]["FF01"]["layers"] = [{"name": "Core"}] * 2
    path = tmp_path / "ambiguous.json"
    path.write_text(json.dumps(doc))
    with pytest.raises(SystemExit) as exc:
        main([str(path), "--continuity"])
    assert exc.value.code == 2
    assert "exactly one Core" in capsys.readouterr().err
    assert explain_continuity(object())["status"] == "unknown"
    with pytest.raises(ValueError, match="missing recipe fields"):
        explain_continuity({})
    report = explain_continuity(load_recipe(CONFIG / "recipes/mobile_sites.yaml"))
    assert report["status"] == "guarded"
    reductions = [row for row in report["checks"] if row["graph"] == "short"]
    assert reductions and all("support" in row["path"] for row in reductions)
    clips = [row for row in report["checks"] if row["graph"] == "scalar"]
    assert clips and all(row["condition"]["parameters"]["cutoff"] == 4. for row in clips)


def one_leg(leg, *, radius=4.0, window=4.0):
    # The same row value, with the *same* gate, gathered onto opposite legs.
    ops = [
        ["source", "sender", "x"],
        ["gated", "mul", "source", "window"],
        ["path", leg, "gated"],
        ["neighbors", "sum_triplets", "path"],
        ["total", "sum_receiver", "neighbors"],
        ["next_x", "add", "x", "total"],
    ]
    return dict(
        scalar(),
        schema=2,
        triplets=dict(kind="receiver", cutoff=radius),
        window_cutoff=window,
        blocks=dict(exchange=dict(ops=ops, returns=["next_x"])),
    )


@pytest.mark.parametrize("leg", ["incoming", "outgoing"])
def test_protect_the_correct_triplet_leg(leg):
    report = explain_continuity(one_leg(leg))
    rows = {r["leg"]: r for r in report["checks"] if r["graph"] == "triplet"}
    assert rows[leg]["power"] == 2 and rows[leg]["cutoff"] == 4.0
    opposite = "outgoing" if leg == "incoming" else "incoming"
    assert rows[opposite]["status"] == "risk"
    assert report["checks"][-1]["status"] == "guarded"
    report = explain_continuity(one_leg(leg, window=5.0))
    assert all(r["power"] == 0 for r in report["checks"] if r["graph"] == "triplet")
    report = explain_continuity(one_leg(leg, window=5.0, radius=5.0))
    # The common cutoff lets a later atom reduction protect the outgoing leg.
    assert [r["graph"] for r in report["checks"]] == ["triplet", "short"]
    assert [r["power"] for r in report["checks"]] == ([2, 0] if leg == "incoming" else [0, 2])


def test_triplet_state_and_bias():
    spec = one_leg("incoming")
    spec["state"] = dict(memory=dict(domain="triplet", irrep="0e", width="C"))
    spec["triplets"]["window_exponent"] = 5
    spec["blocks"] = {
        "seed": dict(
            ops=[
                ["edge_x", "sender", "x"],
                ["sent", "incoming", "edge_x"],
                ["tapered", "mul", "sent", "triplet_window"],
            ],
            returns=dict(x="x", memory="tapered"),
        ),
        "next": dict(
            ops=[
                ["project", "linear_no_bias", "memory", "C"],
                ["paths", "sum_triplets", "project"],
                ["total", "sum_receiver", "paths"],
            ],
            returns=dict(x="total", memory="project"),
        ),
    }
    spec["schedule"] = ["seed", "next", "next"]
    report = explain_continuity(spec, order=2)
    legs = [r for r in report["checks"] if r["graph"] == "triplet"]
    # Only the last reduction reaches the output. The earlier x is
    # overwritten, but its sibling memory still supplies the final step.
    assert [x["step"] for x in legs] == [2, 2] and all(r["power"] == 3 for r in legs)
    assert all(r["trace"][-1] == "2.next.total" for r in legs)
    assert "tapered" in legs[-1]["path"]
    spec["blocks"]["next"]["ops"][0][1] = "linear"
    assert explain_continuity(spec)["checks"][0]["reason"] == "affine_bias"


def test_line_graph_and_path_templates():
    report = explain_continuity(load_recipe(CONFIG / "recipes/angular.yaml"))
    assert report["status"] == "guarded"
    assert [r["leg"] for r in report["checks"] if "leg" in r] == ["incoming"] * 2
    for name in ("dimenet", "dimenetpp", "gemnet"):
        report = explain_continuity(pipeline(name), order=2)
        assert report["status"] == "guarded", name
        legs = [r for r in report["checks"] if r.get("leg") == "incoming"]
        assert legs and min(r["power"] for r in legs) >= 3
        if name == "gemnet":
            assert legs[0]["operation"] == "angular_bilinear"


@pytest.mark.parametrize(
    "name, expected",
    [
        ("dimenetpp", "guarded"),
        ("allegro", "guarded"),
        ("m3gnet", "risk"),
        ("dpa4", "guarded"),
        ("dpa4c", "guarded"),
        # This native default builds additional graph views beyond recipe_gemnet.yaml.
        ("gemnet", "guarded"),
    ],
)
def test_named_topology_templates(name, expected):
    report = explain_continuity(build_model(name, verbose=0))
    assert report["source"] == "native_template"
    assert report["status"] == expected
    if name == "gemnet":
        assert {row["graph"] for row in report["checks"]} == {"edges:main", "angles:triplet"}


def test_inner_and_outer_contact_limits():
    from scripts.audits.contacts.audit_topology_limits import contact_scan, line_model

    bare = contact_scan(line_model(False), 4.0)
    tapered = contact_scan(line_model(True), 4.0)
    assert bare["audit"]["status"] == "risk" and tapered["audit"]["status"] == "guarded"
    assert bare["curves"][-1]["edges"] == [4, 4]
    assert bare["curves"][-1]["delta_E"] > 1e-4
    assert tapered["curves"][-1]["delta_E"] < 1e-11
    assert tapered["curves"][-1]["max_dF"] < 1e-7


def test_root_zero_is_not_a_force_gate():
    from scripts.audits.contacts.audit_topology_limits import contact_scan, pipeline as seeded

    model = seeded("m3gnet")
    assert explain_continuity(model, order=0)["status"] == "guarded"
    inner = contact_scan(model, 4.0)
    outer = contact_scan(model, 5.0)
    assert inner["boundary_status"] == "guarded" and outer["boundary_status"] == "risk"
    checks = inner["audit"]["checks"]
    assert {r["power"] for r in checks if r["cutoff"] == 4.0} == {3}
    assert {r["power"] for r in checks if r["cutoff"] == 5.0} == {1}
    assert all(r["reason"] == "insufficient_order" for r in checks if r["cutoff"] == 5.0)
    a, b = inner["curves"][-2:]
    assert b["max_dF"] < 0.12 * a["max_dF"]
    a, b = outer["curves"][-2:]
    assert b["edges"] == [4, 2] and b["delta_E"] < 0.12 * a["delta_E"]
    assert b["max_dF"] > 1e-8 and b["max_dF"] == pytest.approx(a["max_dF"], rel=0.01)


def test_pair_readout_bias_and_unknown_head():
    from scripts.audits.contacts.audit_topology_limits import contact_scan, pipeline as seeded

    model = seeded("allegro")
    assert explain_continuity(model.recipe_spec)["status"] == "unknown"
    check = explain_continuity(model, order=2)
    assert check["status"] == "guarded" and check["checks"][-1]["path"][-3:] == [
        "EdgeReadout",
        "Eij",
        "EdgeEnergyReduce",
    ]
    assert contact_scan(model, 5.0)["curves"][-1]["delta_E"] < 1e-10
    last = model.post_sequence[0].head.net[-1]
    last.bias = torch.nn.Parameter(torch.zeros(1, dtype=torch.double))
    assert explain_continuity(model)["checks"][-1]["reason"] == "affine_bias"
    with torch.no_grad():
        last.bias.fill_(0.25)
    # Two directed edge offsets and the pair symmetry normalization.
    jump = contact_scan(model, 5.0)["curves"][-1]
    assert jump["delta_E"] == pytest.approx(0.5 / 2**0.5, abs=1e-9)
    assert jump["work_residual"] == pytest.approx(jump["delta_E"], abs=1e-9)
    model.post_sequence[0].head = torch.nn.Sigmoid()
    assert explain_continuity(model)["status"] == "unknown"


def test_joint_exit_and_null_mass():
    from scripts.audits.contacts.audit_topology_limits import joint_exit

    r = explain_continuity(load_recipe(CONFIG / "recipes/focus_attention.yaml"), order=2)
    assert r["status"] == "guarded"
    assert r["checks"][0]["positive_null_mass"] and r["checks"][0]["power"] == 4
    for mode, kwargs, power in [
        ("softmax", {}, 0),
        ("softmax", dict(post_gate=True), 2),
        ("softmax", dict(null=True), 2),
        ("dpa4", {}, 4),
    ]:
        a, b = [joint_exit(mode, d, **kwargs) for d in (1e-3, 1e-4)]
        assert a["energy"] / b["energy"] == pytest.approx(10**power, rel=0.002)
        assert a["max_force"] / b["max_force"] == pytest.approx(10 ** (power - 1), rel=0.002)


def test_rescaling_the_exponentials_after_the_maximum():
    from scripts.audits.contacts.audit_topology_limits import survivor

    r = explain_continuity(load_recipe(CONFIG / "recipes/equivariant_attention.yaml"))
    problem = next(c for c in r["checks"] if c.get("role") == "segment_max")
    assert problem["reason"] == "max_rescale_epsilon" and problem["status"] == "risk"
    assert survivor(1e-10, 1.0, problem["eps"]) < 1e-14
    assert survivor(1e-10, 40.0, problem["eps"]) > 0.9
    assert survivor(1e-10, 40.0, 0.0) < 1e-10


@pytest.mark.parametrize("name", ["channel_mixing", "pair_response", "species_feedback", "weighted_paths"])
def test_default_unwindowed_gaussian_is_known_to_survive_edge_deletion(name):
    from enerzyme import assess

    report = assess(CONFIG / "recipes" / f"{name}.yaml")
    assert report["continuity"]["status"] == "risk"
    assert any(i["witness"]["reason"] == "nonzero_radial" for i in report["continuity"]["issues"])


@pytest.mark.parametrize("example", ["channel_mixing", "species_feedback", "weighted_paths"])
def test_tensor_products_keep_all_radial_factors(example):
    spec = load_recipe(CONFIG / "recipes" / f"{example}.yaml")
    # A raw external radial feature has no guaranteed zero.
    assert explain_continuity(spec)["checks"][0]["reason"] == "unspecified_radial_gate"
    ops = next(iter(spec["blocks"].values()))["ops"]
    seed = next(op for op in ops if op[1] == "degree_modulate")
    seed[2] = "tapered"
    ops.insert(0, ["tapered", "mul", "rbf", "window"])
    assert [c["power"] for c in explain_continuity(spec)["checks"]] == [2, 2]


def test_spherical_coordinate_initial_sum():
    spec = pipeline("so3krates").recipe_spec
    spec["sphc"]["init"] = "weighted_sum"
    rows = explain_continuity(spec)["checks"]
    assert rows[0]["path"] == ["window", "chi"] and rows[0]["operation"] == "weighted_sum"
    assert all(row["power"] == 2 for row in rows)
    spec["window_input"] = "edge_envelope_weight"
    assert explain_continuity(spec)["checks"][0]["reason"] == "external_window"


@pytest.mark.parametrize("name", ["grace", "so3krates"])
def test_double_zero_in_degree_messages(name):
    from scripts.audits.contacts.audit_topology_limits import contact_scan, pipeline as seeded

    model = seeded(name)
    result = contact_scan(model, model.recipe_spec["cutoff"])
    assert result["boundary_status"] == "guarded"
    assert explain_continuity(model, order=2)["status"] == "risk"
    a, b = result["curves"][-2:]
    assert a["max_dF"] / b["max_dF"] == pytest.approx(10, rel=0.05)


def test_projected_tensor_product_weights():
    from scripts.audits.contacts.audit_topology_limits import contact_scan, pipeline

    model = pipeline("equflashv2")
    result = contact_scan(model, model.recipe_spec["cutoff"])
    assert result["boundary_status"] == "guarded"
    assert result["curves"][-1]["work_residual"] < 1e-10
    assert result["curves"][-1]["max_dF"] < 1e-7


def test_spherical_gate_retains_the_two_biased_order_zero_paths(tmp_path):
    """A value jump can remain even when the two limiting forces agree."""
    import numpy as np
    import yaml
    from enerzyme import assess
    from enerzyme.certification import load_model

    source = yaml.safe_load((EXAMPLES / "rotation_bounds.yaml").read_text())
    options = dict(dtype=torch.double, init_seed=105)
    model = load_model(source, **options)
    report = explain_continuity(model, suggest=True)
    assert len(report["checks"]) == 2
    for row in report["checks"]:
        assert row["reason"] == "affine_bias" and row["power"] == 0
        assert row["path"] == ["channels", "nonlinear", "message", "accum"]

    trajectory = tmp_path / "mix.npz"
    np.savez(trajectory, z=[6, 8], R=[[[0., 0., 0.], [r, 0., 0.]] for r in (5.999, 6.001)])
    probe = dict(trajectory=trajectory, limits=dict(contact_work=1.e-7))
    before = assess(model, **probe)
    assert before["status"] == "fail" and before["metrics"]["contact_work"] > 1.e-4
    assert before["metrics"]["contact_dF"] < 1.e-7

    # The optional edit is checked on the whole repeated schedule. Keep
    # the same tensors here for attribution only.
    params = source["Modelhub"]["internal_FFs"]["FF01"]["build_params"]
    params["recipe"] = report["design"]["candidate"]["recipe"]
    tapered = load_model(source, **options)
    tapered.load_state_dict(model.state_dict())
    after = assess(tapered, **probe)
    assert after["metrics"]["contact_work"] < 1.e-9
    assert after["continuity"]["status"] == "guarded"
    assert after["status"] == "review" and {"E", "Fa"} <= set(after["review"])

    with torch.no_grad():
        model.blocks[0].fn.op_channels.fc_m0.bias.zero_()
    zero = assess(model, **probe)
    assert zero["metrics"]["contact_work"] < 1.e-9
    assert zero["continuity"]["status"] == "risk"  # still trainable
