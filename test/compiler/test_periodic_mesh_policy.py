"""Offline selection of the periodic Drude field and guarded replay."""

import json

import pytest
import torch

from enerzyme.models.layers import drude
from enerzyme.models.mp.calibration import _stress, calibrate_layers
from enerzyme.models.mp.fusion import compile_layers, explain_layers
from enerzyme.models.mp.fusion_cost import FORMAT, FusionPolicy, trace_fusions
from enerzyme.models.mp.nn.md_kernels import md_inference_kernels
from enerzyme.models.mp.stress import energy_forces_stress
from enerzyme.diagnostics.audit import mesh as calibrate_periodic_mesh
from enerzyme.diagnostics.harness import build

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"))]
RULE = "drude_mesh_field"


def _model(device="cpu"):
    torch.manual_seed(48)
    net = build("penne").double().to(device).eval()
    layer = next(m for m in net.post_sequence if isinstance(m, drude.DrudeEnergyLayer))
    c = torch.tensor([[20.0, 0.0, 0.0], [1.5, 21.0, 0.0], [2.0, 1.0, 19.0]], device=device, dtype=torch.double)
    i = torch.arange(2, device=device)
    fields = dict(
        Ra=c.new_tensor([[19.1, 0.0, 0.2], [1.0, 0.0, 0.0]]),
        Za=torch.tensor([1, 8], device=device),
        N=[2],
        batch_seg=torch.zeros_like(i),
        cell=c,
        pbc=torch.ones(3, device=device, dtype=torch.bool),
        idx_i=i,
        idx_j=1 - i,
        offsets=torch.stack((c[0], -c[0])),
        Q_init_a=c.new_tensor([0.55, -0.55]),
    )
    return net, layer, fields


def _step(model, data, stress=False):
    fields = {**data, "Ra": data["Ra"].detach().requires_grad_()}
    with trace_fusions() as events:
        out = energy_forces_stress(model, fields) if stress else model(fields)
    values = tuple(out[k] for k in ("E", "Fa", "drude_offset", "E_pol_a"))
    if stress:
        sigma = out["stress"]
        loss = out["E"].square().mean() + out["Fa"].square().mean() + sigma.square().sum()
        values += (sigma, *torch.autograd.grad(loss, tuple(model.parameters())))
    return values, events


def _record(row):
    # Deterministic policy fixture for the branch tests, independent of host load.
    return dict(
        target=row["target"],
        workload=row["workload"],
        verified=True,
        first_ms=2.0,
        plain_ms=[4.0] * 3,
        candidate_ms=[2.0] * 3,
    )


def _profitable(row, **settings):
    return FusionPolicy(json.loads(json.dumps(dict(format=FORMAT, records=[_record(row)]))), **settings)


@pytest.mark.parametrize("device", DEVICES)
def test_stress_calibration_and_new_geometry_replay(device):
    model, layer, data = _model(device)
    result = calibrate_layers(model.train(), data, repeats=3, stress=True)
    (row,) = result["records"]
    assert result["stress"] and row["verified"]
    assert row["errors"]["gradients"] == len(tuple(model.parameters()))
    assert row["errors"]["stress"] < 1e-9
    assert row["errors"]["gradients_elementwise"] < 1e-8
    assert row["workload"]["rule"] == RULE
    assert row["workload"]["requires_grad"] and row["workload"]["cell_grad"] and row["workload"]["offsets_grad"]
    assert row["workload"]["real_pairs"] == 1
    assert row["workspace_bytes"] > 0 and len(row["workload"]["mesh"]) == 3
    assert not layer.analytic_mesh_field and getattr(model, "layer_plan", None) is None
    assert not data["cell"].requires_grad and not data["offsets"].requires_grad
    data["Ra"][1, 0] += 0.01
    base, _ = _step(model, data, stress=True)
    compile_layers(model, policy=_profitable(row))
    fast, (chosen,) = _step(model, data, stress=True)
    assert chosen["selected"] and not layer.analytic_mesh_field
    # Asking for an independent lattice VJP is a different workload,
    # even when exactly the same leaves require gradients.
    fields = dict(data)
    for k in ("Ra", "cell", "offsets"):
        fields[k] = fields[k].detach().requires_grad_()
    with trace_fusions() as events:
        separate = model(fields)
    assert events[0]["reason"] == "unmeasured workload"
    torch.testing.assert_close(_stress(fields, separate, True), fast[4], atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(fast, base, atol=1e-8, rtol=1e-8)
    assert _step(model, data)[1][0]["reason"] == "unmeasured workload"


@pytest.mark.parametrize("device", DEVICES)
def test_mesh_lookup_guards_and_kernel_isolation(device, monkeypatch):
    model, layer, batch = _model(device)
    assert {"drude_pairs", RULE} <= set(explain_layers(model)["calibration_candidates"].values())
    compile_layers(model, policy=FusionPolicy())
    reference, (event,) = _step(model, batch)
    assert event["reason"] == "no measurements"
    compile_layers(model, policy=_profitable(event, workspace_bytes=1))
    assert _step(model, batch)[1][0]["reason"] == "workspace budget"
    compile_layers(model, policy=_profitable(event))
    assert _step(model, batch)[1][0]["selected"]

    # A changed mesh or gradient contract is a different workload, even at identical atom count.
    cell = batch["cell"].clone()
    cell[2, 2] += 4.0
    for change in (
        dict(cell=cell),
        dict(cell=batch["cell"].detach().requires_grad_()),
        dict(offsets=batch["offsets"].detach().requires_grad_()),
    ):
        (miss,) = _step(model, {**batch, **change})[1]
        assert miss["reason"] == "unmeasured workload"
    for name in ("scf_tol", "mesh_spacing"):
        with monkeypatch.context() as m:
            m.setattr(layer, name, getattr(layer, name) * 1.001)
            assert _step(model, batch)[1][0]["reason"] == "unmeasured workload"

    calls = []
    with layer.register_forward_hook(lambda *args: calls.append(True)):
        native, events = _step(model, batch)
    assert calls == [True] and not events
    torch.testing.assert_close(native, reference)
    with md_inference_kernels(False):
        assert not _step(model, batch)[1]
    for attr, value in (("polarization", False), ("analytic_mesh_field", True)):
        with monkeypatch.context() as m:
            m.setattr(layer, attr, value)
            assert RULE not in explain_layers(model)["calibration_candidates"].values()
            assert not _step(model, batch)[1]

    def unexpected():
        pytest.fail("a deferred periodic lookup activated the isolated backend")

    monkeypatch.setattr(drude, "_backend", unexpected)
    assert not _step(model, {**batch, "pbc": torch.zeros_like(batch["pbc"])})[1]
    assert _step(model, {**batch, "pbc": None})[1][0]["selected"]
    with pytest.raises(ValueError, match="3D periodicity"):
        _step(model, {**batch, "pbc": batch["pbc"].new_tensor([1, 1, 0])})
    assert _step(model, batch)[1][0]["selected"]


def test_single_system_measurement_does_not_transfer_to_mixed_batch():
    model, _, batch = _model()
    compile_layers(model, policy=FusionPolicy())
    _, (event,) = _step(model, batch)
    compile_layers(model, policy=_profitable(event))
    mixed = {k: torch.cat([batch[k]] * 2) for k in ("Ra", "Za", "Q_init_a")}
    for index in ("idx_i", "idx_j"):
        mixed[index] = torch.cat([batch[index], batch[index] + 2])
    mixed.update(
        N=[2, 2],
        batch_seg=torch.tensor([0, 0, 1, 1]),
        cell=torch.stack([batch["cell"]] * 2),
        pbc=torch.stack([batch["pbc"], torch.zeros_like(batch["pbc"])]),
        offsets=torch.cat([batch["offsets"], torch.zeros_like(batch["offsets"])]),
    )
    native, events = _step(model, mixed)
    assert not events
    torch.testing.assert_close(native, _step(compile_layers(model, enabled=False), mixed)[0])


def test_new_geometry_convergence_failure_restarts_reference(monkeypatch):
    model, layer, batch = _model()
    compile_layers(model, policy=FusionPolicy())
    base, (event,) = _step(model, batch)
    compile_layers(model, policy=_profitable(event))
    original = drude._solve
    fields = []

    def fail_once(field, *args):
        fields.append(field)
        if len(fields) == 1:
            raise drude._SCFConvergenceError()
        return original(field, *args)

    monkeypatch.setattr(drude, "_solve", fail_once)
    fallback, (row,) = _step(model, batch)
    assert not row["selected"] and row["reason"] == "backend declined"
    assert len(fields) == 2 and fields[0] is not fields[1]
    torch.testing.assert_close(fallback, base)
    fields.clear()
    layer.analytic_mesh_field = True
    with pytest.raises(drude._SCFConvergenceError):
        _step(model, batch)


def test_failed_holdout_revokes_only_measured_target(monkeypatch):
    model, _, batch = _model()
    compile_layers(model, policy=FusionPolicy())
    _, (event,) = _step(model, batch)
    here = _record(event)
    other = dict(here, target={**here["target"], "threads": here["target"]["threads"] + 1})
    profile = dict(format=FORMAT, records=[here, other], tolerance=1e-8)
    monkeypatch.setattr(calibrate_periodic_mesh, "_compare", lambda *a, **kw: (False, {}))
    result = calibrate_periodic_mesh.replay(model, batch, profile, calls=10, repeats=1)
    assert result["choices"][0]["selected"] and not result["verified"]
    policy = FusionPolicy(profile, expected_calls=10)
    assert policy.decide(here["target"], here["workload"], event["workspace_bytes"])[1] == "validation failed"
    assert policy.decide(other["target"], other["workload"], event["workspace_bytes"])[0]
