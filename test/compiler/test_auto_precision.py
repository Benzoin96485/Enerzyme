"""Local precision inference on exact cancellation controls and real layer stacks."""

import json
import sys

import pytest
import torch
from torch import nn

from enerzyme.models.layers._base_layer import BaseFFLayer
from enerzyme.models.layers.denormalize import AtomicAffineLayer
from enerzyme.models.layers.electrostatics import ChargeConservationLayer
from enerzyme.models.layers.reduce import EdgeEnergyReduceLayer, EnergyReduceLayer
from enerzyme.models.mp.fusion import explain_layers
from enerzyme.models.mp.fusion_cost import program_signature
from enerzyme.models.mp.precision import compile_precision, precision_regions


BIG = 2**25


class _Stack(nn.Module):
    def __init__(self, *layers):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.post_sequence = nn.Sequential(*layers)

    def forward(self, batch):
        torch.rand(1)  # exercise RNG isolation
        x = batch["Ra"]
        energy = x[:, 0] + self.bias
        if batch.get("lost"):
            energy = (energy + BIG) - BIG
        out = self.post_sequence(dict(batch, Ea=energy, Qa=x[:, 1], Eij=energy))
        out["Fa"] = -torch.autograd.grad(
            out["E"].sum(), x, create_graph=self.training, retain_graph=self.training
        )[0]
        return out


def _batch(values=(1, 2, 3), **extras):
    return dict(
        Ra=torch.tensor([[v, i, 0] for i, v in enumerate(values)], dtype=torch.float32),
        Za=torch.ones(len(values), dtype=torch.long),
        N=[len(values)],
        **extras,
    )


def _affine(delta, field="Ea"):
    return AtomicAffineLayer(
        1,
        shifts={field: dict(values=delta, learnable=False)},
        scales={field: dict(values=1, learnable=False)},
    ).float()


@pytest.mark.parametrize("precision", ["native", "float64"])
def test_reduction_calibrates_each_head_and_preserves_physical_terms(precision):
    layer = EnergyReduceLayer(precision, atomic_scale=2.5, molecular_shift=-3.0)
    assert set(layer.state_dict()) == {"atomic_scale", "molecular_shift"}
    assert not list(layer.parameters())
    x = torch.arange(6, dtype=torch.float32).reshape(3, 2).requires_grad_()
    v = torch.tensor([1., 4., 2.], dtype=x.dtype, requires_grad=True)
    out = layer(dict(Ea=x, E_pair_a=v, N=[2, 1], batch_seg=torch.tensor([0, 0, 1])))
    atoms = 2.5 * x + v[:, None]
    torch.testing.assert_close(out["Ea"], atoms)
    torch.testing.assert_close(out["E"], torch.stack((atoms[:2].sum(0), atoms[2])) - 3)
    gx, gv = torch.autograd.grad(out["E"].sum(), (x, v))
    torch.testing.assert_close(gx, torch.full_like(x, 2.5))
    torch.testing.assert_close(gv, torch.full_like(v, 2.))
    plain = EnergyReduceLayer()
    plain.load_state_dict({}, strict=True)
    assert not plain.state_dict()


def test_energy_program_identity_tracks_operations_separately_from_constants():
    from enerzyme.models.mp.fusion_cost import program_signature

    def signature(**params):
        return program_signature(nn.Sequential(EnergyReduceLayer(**params)))

    assert len({signature(), signature(atomic_scale=2.), signature(molecular_shift=2.),
                signature(atomic_scale=2., molecular_shift=2.)}) == 4
    assert signature(atomic_scale=2.) == signature(atomic_scale=3.)


def test_reduction_rounds_after_the_shift():
    fields = dict(Ea=torch.tensor([2**24, 1.], dtype=torch.float32), N=[2], batch_seg=None)
    params = dict(molecular_shift=-(2**24))
    assert EnergyReduceLayer(**params).get_output(**fields)["E"].item() == 0.
    energy = EnergyReduceLayer("float64", **params).get_output(**fields)["E"]
    assert energy.dtype == torch.float32 and energy.item() == 1.
    precise = EnergyReduceLayer(atomic_scale=1.0000000001).double()
    assert precise.atomic_scale.item() == 1.0000000001
    for key in ("atomic_scale", "molecular_shift"):
        for invalid in (False, [1.], float("nan"), float("inf"), "1"):
            with pytest.raises(ValueError, match=key):
                EnergyReduceLayer(**{key: invalid})


def test_atomic_affine_computes_heads_in_stable_order():
    layer = AtomicAffineLayer(1)
    data = _batch()
    values = data["Ra"][:, 0]
    # A set has no defined order. Exercise both traversal orders explicitly.
    for fields in (("Qa", "Sa", "Ea"), ("Ea", "Sa", "Qa")):
        layer._output_fields = dict.fromkeys(fields).keys()
        result = layer.get_output(data["Za"], Ea=values, Qa=values, Sa=values)
        assert list(result) == ["Ea", "Qa", "Sa"]


def test_baseline_and_independent_veto():
    model = _Stack(EnergyReduceLayer())
    model.layer_plan = object()
    model.bias.grad = torch.ones_like(model.bias)
    rng = torch.random.get_rng_state()
    sample = _batch([BIG, 1, -BIG])
    # An integer total charge supplied as input stays integral in both graphs.
    original, report = compile_precision(model, _batch(Q=torch.tensor([0])))
    assert report["verified"] and report["status"] == "baseline"
    assert len(report["candidates"]) == 1 and report["selected"] == []
    assert original.layer_plan is None and model.layer_plan is not None
    fixed, report = compile_precision(
        model, sample, holdouts=[_batch()], loss_reduction="sum"
    )
    assert report["verified"] and report["status"] == "promoted"
    assert report["holdouts"][0]["verified"]
    assert (
        report["candidates"][0]["accuracy"]["errors"]["gradients_details"]["outside"]
        == 1
    )
    assert fixed.post_sequence[0].accumulation_precision == "float64"
    assert fixed.state_dict().keys() == model.state_dict().keys()
    assert fixed.bias is not model.bias and fixed.bias.grad is None
    assert program_signature(fixed) != program_signature(model)
    assert model.training and model.bias.grad.item() == 1 and model.bias.item() == 0
    assert model.post_sequence[0].accumulation_precision == "native"
    assert not sample["Ra"].requires_grad and torch.equal(
        rng, torch.random.get_rng_state()
    )
    vetoed, report = compile_precision(model, sample, holdouts=[_batch(lost=True)])
    assert report["selected"] is None and report["reason"] == "holdout failed"
    assert not report["verified"] and not report["holdouts"][0]["verified"]
    assert program_signature(vetoed) == program_signature(model)
    json.dumps(report, allow_nan=False)


def test_finds_two_private_affines_and_rebuilds_from_layer_args():
    model = _Stack(_affine(BIG), _affine(-BIG), EnergyReduceLayer())
    sample = _batch()
    assert [
        r["params"].get("include_affines", 0) for r in precision_regions(model)
    ] == [0, 1, 2]
    _, limited = compile_precision(model, sample, max_variants=2)
    assert limited["truncated"] and limited["reason"] == "budget exhausted"
    fixed, report = compile_precision(model, sample, max_variants=3)
    assert report["verified"] and not report["truncated"]
    (region,) = report["selected"]
    assert region["params"] == {
        "accumulation_precision": "float64",
        "include_affines": 2,
    }
    assert fixed.post_sequence[0]._wide_fields == ("Ea",)
    assert not model.post_sequence[0]._wide_fields
    layers = [_affine(BIG), _affine(-BIG)]
    rebuilt = _Stack(
        *layers, EnergyReduceLayer(**region["params"], built_layers=layers)
    )
    rebuilt.load_state_dict(model.state_dict(), strict=True)
    assert program_signature(rebuilt) == program_signature(fixed)
    assert not precision_regions(rebuilt)
    for net in (fixed, rebuilt):
        out = net(dict(sample, Ra=sample["Ra"].clone().requires_grad_()))
        torch.testing.assert_close(
            out["Ea"], torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
        )
        assert out["E"].dtype == torch.float32 and out["E"].item() == 6
        net.double()
        assert net.post_sequence[-1]._public_dtype.dtype == torch.float64


def test_combines_charge_and_energy_without_widening_every_output():
    model = _Stack(
        _affine(BIG, "Qa"), ChargeConservationLayer(), EnergyReduceLayer()
    ).eval()
    sample = _batch([BIG, 1, -BIG])
    fixed, report = compile_precision(model, sample, exhaustive=True)
    assert len(report["candidates"]) == 6
    assert (
        report["verified"] and sum(row["verified"] for row in report["candidates"]) == 1
    )
    assert [r["layer"] for r in report["selected"]] == [
        "ChargeConservation",
        "EnergyReduce",
    ]
    assert fixed.post_sequence[0]._wide_fields == ("Qa",)
    out = fixed(dict(sample, Ra=sample["Ra"].requires_grad_()))
    assert out["Qa"].tolist() == [-1, 0, 1] and out["E"].item() == 1
    assert all(out[k].dtype == torch.float32 for k in ("Q", "Qa", "E", "Ea", "Fa"))


def test_edge_reduction_and_explicit_lower_bound():
    model = _Stack(
        EdgeEnergyReduceLayer(pair_symmetry=False), EnergyReduceLayer("float64")
    )
    batch = _batch([BIG, 1, -BIG], idx_i_sr=torch.zeros(3, dtype=torch.long))
    fixed, report = compile_precision(model, batch)
    assert report["verified"] and len(report["selected"]) == 1
    assert report["selected"][0]["layer"] == "EdgeEnergyReduce"
    assert fixed.post_sequence[1].accumulation_precision == "float64"
    assert not precision_regions(fixed)
    with pytest.raises(ValueError, match="accumulation_precision"):
        EdgeEnergyReduceLayer(accumulation_precision="float16")


class _Read(BaseFFLayer):
    def __init__(self, key):
        super().__init__(input_fields={key}, output_fields={"aux"})

    def get_output(self, **fields):
        return {"aux": next(iter(fields.values()))}


def test_def_use_aliases_hooks_and_shared_producers_stop_propagation():
    affine = _affine(BIG)
    sink = EnergyReduceLayer()
    passthrough = _Read("Qa")
    net = _Stack(affine, passthrough, sink)
    assert len(precision_regions(net)) == 2
    hook = passthrough.register_forward_pre_hook(lambda *_: None)
    assert len(precision_regions(net)) == 1
    hook.remove()
    passthrough.reset_field_name(Qa="Ea")
    assert len(precision_regions(net)) == 1
    with pytest.raises(ValueError, match="private"):
        EnergyReduceLayer(
            "float64", include_affines=1, built_layers=[affine, passthrough]
        )
    assert not affine._wide_fields
    net = _Stack(affine, affine, sink)
    assert len(precision_regions(net)) == 1
    affine.train_only = True
    assert len(precision_regions(_Stack(affine, sink))) == 1
    with pytest.raises(ValueError, match="nonnegative integer"):
        EnergyReduceLayer("float64", include_affines=True)
    with pytest.raises(ValueError, match="requires accumulation_precision"):
        ChargeConservationLayer(include_affines=1)
    with pytest.raises(ValueError, match="already includes"):
        ChargeConservationLayer("float64", include_affines=1, include_readout=True)


@pytest.mark.parametrize("backend", ["native", "recipe"])
def test_named_readout_scope_rejects_observed_or_shared_bias(backend):
    from enerzyme.diagnostics.harness import build

    model = build("schnet", build_params={"block_backend": backend}).float()
    regions = explain_layers(model)["precision_regions"]
    assert len(regions) == 5
    (readout,) = [r for r in regions if r["params"].get("include_readout")]
    projection = model.head.readout[-1]
    assert not projection._wide_bias
    assert model.get_parameter(readout["operations"][0]) is projection.bias
    hook = projection.register_forward_hook(lambda *_: None)
    assert len(precision_regions(model)) == 4
    hook.remove()
    model.shared = projection
    assert len(precision_regions(model)) == 4


def test_reference_failures_and_invalid_inputs():
    model = _Stack(EnergyReduceLayer())
    sample = _batch()
    with pytest.raises(ValueError, match="FP32 coordinates"):
        compile_precision(model, dict(sample, Ra=sample["Ra"].double()))
    with pytest.raises(ValueError, match="autograd"):
        with torch.no_grad():
            compile_precision(model, sample)
    with pytest.raises(ValueError, match="tolerance"):
        compile_precision(model, sample, tolerance=float("nan"))
    with pytest.raises(ValueError, match="periodic"):
        compile_precision(model, sample, stress=True)
    with pytest.raises(ValueError, match="loss_reduction"):
        compile_precision(model, sample, loss_reduction="max")
    with pytest.raises(ValueError, match="max_variants"):
        compile_precision(model, sample, max_variants=0)
    _, report = compile_precision(model, _batch([float("nan")]))
    assert report["reason"] == "invalid FP64 reference"
    assert not report["verified"] and not report["candidates"]
    json.dumps(report, allow_nan=False)


def test_cli_runs_precision_before_fusion(monkeypatch, tmp_path):
    from enerzyme.diagnostics.calibration import main

    path = tmp_path / "profile.json"
    args = [
        "calibrate_layers",
        "--only",
        "schnet",
        "--auto-precision",
        "--atoms",
        "6",
        "--calibration-seeds",
        "2",
        "--holdout-seeds",
        "44",
        "--repeats",
        "3",
        "--out",
        str(path),
    ]
    monkeypatch.setattr(sys, "argv", args)
    main()
    report = json.loads(path.read_text())
    assert report["reference"] == "float64"
    result = report["precision"]["schnet"]
    assert result["verified"] and result["holdouts"][0]["verified"]
    assert (
        result["calibration_seeds"] == [2]
        and result["additional_references"][0]["verified"]
    )
    assert report["native_verified"]
    monkeypatch.setattr(sys, "argv", args + ["--calibration-seeds", "44"])
    with pytest.raises(SystemExit):
        main()
    monkeypatch.setattr(sys, "argv", args + ["--tolerance", "1e-15"])
    main()
    report = json.loads(path.read_text())
    assert not report["precision"]["schnet"]["verified"]
    assert not report["records"] and "native_verified" not in report
    monkeypatch.setattr(sys, "argv", args + ["--reference", "native"])
    with pytest.raises(SystemExit):
        main()


def test_checked_periodic_stress_and_gradient_shape():
    model = _Stack(EnergyReduceLayer())
    sample = _batch(
        cell=torch.eye(3, dtype=torch.float32),
        offsets=torch.zeros((0, 3), dtype=torch.float32),
    )
    _, report = compile_precision(model, sample, stress=True)
    assert report["status"] == "baseline"
    assert report["candidates"][0]["accuracy"]["errors"]["stress"] == 0
    assert report["candidates"][0]["accuracy"]["errors"]["gradients"] == 1


def test_auto_promoted_affine_fullgraph_and_second_derivative():
    model = _Stack(_affine(BIG), _affine(-BIG), EnergyReduceLayer())
    fixed, report = compile_precision(model, _batch())
    assert report["status"] == "promoted"
    assert report["selected_program"] == program_signature(fixed)
    post = torch.compile(fixed.post_sequence, backend="eager", fullgraph=True)
    v = torch.arange(1, 4, dtype=torch.float32, requires_grad=True)
    out = post(_batch(Ea=v.square()))
    assert out["E"].item() == 14 and out["Ea"].dtype == torch.float32
    (grad,) = torch.autograd.grad(out["E"].sum(), v, create_graph=True)
    (curvature,) = torch.autograd.grad(grad.sum(), v)
    torch.testing.assert_close(grad, 2 * v)
    torch.testing.assert_close(curvature, torch.full_like(v, 2.0))


def test_rejects_reference_drift_even_inside_fp32_tolerance():
    class Drifting(_Stack):
        def forward(self, batch):
            out = super().forward(batch)
            self.calls = getattr(self, "calls", 0) + 1
            out["E"] = out["E"] + 1e-6 * self.calls
            return out

    model = Drifting(EnergyReduceLayer())
    _, report = compile_precision(model, _batch())
    assert not report["verified"] and report["reason"] == "invalid FP64 reference"
    assert not hasattr(model, "calls")


def test_gradient_layout_change_cannot_be_fixed_by_accumulation():
    class Detached(_Stack):
        def forward(self, batch):
            out = super().forward(batch)
            if (
                batch["Ra"].dtype == torch.float32
                and self.post_sequence[0].accumulation_precision == "native"
            ):
                out["E"] = out["E"].detach() + batch["Ra"].sum() * 0
            return out

    model = Detached(EnergyReduceLayer())
    _, report = compile_precision(model, _batch())
    assert not report["verified"]
    assert (
        report["candidates"][0]["accuracy"]["errors"]["reason"] == "gradients changed"
    )
    assert "gradient layout" in report["candidates"][1]["reason"]


def test_trace_readout_past_a_private_affine_and_an_unrelated_layer():
    from enerzyme.diagnostics.harness import build, make_batch, random_molecules
    from enerzyme.models.presets import default_params

    params, specs = default_params("schnet")
    pos = next(i for i, s in enumerate(specs) if s["name"] == "ChargeConservation")
    specs.insert(
        pos,
        {
            "name": "AtomicAffine",
            "params": {
                "shifts": {"Qa": {"values": BIG, "learnable": False}},
                "scales": {"Qa": {"values": 1, "learnable": False}},
            },
        },
    )
    specs[pos + 1]["params"] = {
        "accumulation_precision": "float64",
        "include_affines": 1,
    }
    model = build("schnet", specs, params).float().eval()
    (path,) = [
        r for r in precision_regions(model) if r["params"].get("include_readout")
    ]
    assert path["operations"][1:] == [
        "post_sequence.0.Qa",
        "post_sequence.1.Qa",
        "post_sequence.2",
    ]
    assert path["params"]["include_affines"] == 0
    specs[pos + 1]["params"].update(path["params"])
    manual = build("schnet", specs, params).float().eval()
    manual.load_state_dict(model.state_dict(), strict=True)
    assert manual.post_sequence[0]._wide_charge
    assert not manual.post_sequence[1]._wide_charge
    assert manual.head.readout[-1]._wide_bias
    sample = make_batch(random_molecules(25, [5]), torch.float32)
    _, evidence = compile_precision(model, sample, exhaustive=True)
    assert any(row["regions"] == [path] for row in evidence["candidates"])
    sample["Ra"].requires_grad_()
    out = manual(sample)
    assert out["Qa"].dtype == out["Q"].dtype == out["Fa"].dtype == torch.float32
    assert out["Qa"].abs().max() < 10
    model.post_sequence.insert(1, _Read("Ea"))
    assert any(r["params"].get("include_readout") for r in precision_regions(model))
    model.post_sequence[1] = _Read("Qa")
    assert not any(r["params"].get("include_readout") for r in precision_regions(model))
    with pytest.raises(ValueError, match="private"):
        ChargeConservationLayer(
            "float64",
            include_readout=True,
            built_layers=[model, *list(model.post_sequence)[:3]],
        )


def test_drude_internal_pair_reduction_is_a_replayable_precision_region():
    from enerzyme.models.layers.drude import DrudeEnergyLayer
    from enerzyme.models.mp.precision import _choices, _install

    model = _Stack(DrudeEnergyLayer(), EnergyReduceLayer())
    rows = precision_regions(model)
    assert len(rows) == 2 and rows[0] == dict(path="post_sequence.0", layer="DrudeEnergy",
                                               params={"accumulation_precision": "float64"},
                                               operations=["post_sequence.0"])
    before = program_signature(model)
    _install(model, next(_choices(model)))
    assert program_signature(model) != before
    assert precision_regions(model) == rows[1:]
    assert model.post_sequence[0].accumulation_precision == "float64"
    assert model.post_sequence[1].accumulation_precision == "native"
    rebuilt = DrudeEnergyLayer(**rows[0]["params"])
    assert rebuilt.accumulation_precision == model.post_sequence[0].accumulation_precision


def test_physical_sum_is_independent_of_field_iteration_order():
    from itertools import permutations

    values = dict(Ea=torch.tensor([float(BIG)]), E_a_a=torch.tensor([-float(BIG)]), E_b_a=torch.ones(1))
    layer = EnergyReduceLayer()
    common = dict(Za=torch.ones(1, dtype=torch.long), batch_seg=None)
    # Each extra physical term is normally discovered through a set, whose
    # iteration order can change between Python processes.
    for keys in permutations(values):
        inputs = {k: values[k] for k in keys}
        result = layer.get_output(**common, **inputs)
        assert result["E"].item() == result["Ea"].item() == 1

    # Give this full graph its own entry point. Unrelated layers share
    # BaseFFLayer.forward and can exhaust its Dynamo cache in larger suites.
    @torch.compile(backend="eager", fullgraph=True)
    def compiled(fields):
        return layer(fields)

    for run in (compiled, layer):
        actual = run(dict(common, **values))
        assert actual["E"].item() == actual["Ea"].item() == 1
