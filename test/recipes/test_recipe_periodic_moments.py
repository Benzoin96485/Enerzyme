"""Periodic image derivatives through the spherical and Cartesian moment rules."""

from pathlib import Path

import pytest
import torch

from enerzyme.models.mp.calibration import _stress, calibrate_layers
from enerzyme.diagnostics.audit.forces import _activate_zero_matrices
from enerzyme.diagnostics.harness import build, make_batch, random_molecules, recipe_pipeline


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize(
    "name,count",
    [
        ("mace", 16),
        ("allegro", 5),
        ("cace", 3),
        ("cace_ethanol", 3),
        ("reann", 3),
        ("equireann", 3),
        ("grace", 8),
        ("grace_fs", 8),
        ("camp", 1),
        ("dpa4c", 3),
        ("spinconv", 3),
        ("allscaip", 1),
    ],
)
def test_periodic_moment_rewrites(name, count, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    path = Path(__file__).resolve().parents[2] / "enerzyme" / "config" / f"recipe_{name}.yaml"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(719)
        model = build("recipe", *recipe_pipeline(path)).double()
        if name == "allscaip":
            # Its zero-initialized heads would make the stress identically zero.
            assert _activate_zero_matrices(model, 0.03)
        model.to(device).train()

    # A cluster straddling the first cell boundary. Each directed edge uses
    # one specified image and the reverse edge has the opposite translation.
    batch = make_batch(random_molecules(15, [4]))
    fields = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
    x = fields["Ra"].new_tensor([[0.4, 1, 1], [11.2, 1.4, 1.2], [0.6, 2, 1.2], [11.0, 2, 2.3]])
    cell = x.new_tensor([[12, 0, 0], [0.4, 12, 0], [0, 0.6, 12]])
    image = (x[:, 0] > 6).to(x.dtype)
    shifts = (image[fields["idx_i"]] - image[fields["idx_j"]])[:, None] * cell[:1]
    fields.update(Ra=x, cell=cell, offsets=shifts)

    strain = torch.eye(3, dtype=x.dtype, device=device, requires_grad=True)
    deformed = {**fields, **{k: fields[k] @ strain for k in ("Ra", "cell", "offsets")}}
    result = model(deformed)
    expected = torch.autograd.grad(result["E"].sum(), strain, retain_graph=True)[0] / cell.det()
    actual = _stress(deformed, result, True)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-10)
    assert (actual + x.T @ result["Fa"] / cell.det()).norm() > 1e-12

    # Full-length FFT filters have a fixed workspace even on a tiny graph.
    budget = 512 if name == "spinconv" else 32
    # Keep all original algebraic alternatives alongside the additional
    # FP64 receiver schedule. Each one must pass the image stress test.
    schedules = {
        "cpu": {"mace": "bmm_channel_products", "grace": "packed_cg", "grace_fs": "packed_cg"},
        "cuda": {"mace": "segmented_channel_products"},
    }
    schedule = schedules[device].get(name)
    count += int(schedule is not None)
    basis = ("cpu_basis_linear", "cpu_basis_layout") if name == "spinconv" and device == "cpu" else ()
    count += len(basis)
    report = calibrate_layers(model, fields, repeats=3, stress=True, algebra=True,
                              max_variants=max(16, count), workspace_bytes=budget << 20)
    assert report["reference_repeat_verified"] and not report["skipped"]
    assert len(report["records"]) == len(report["search"]["candidates"]) == count
    families = {
        "mace": {"indexed_contraction", "scalar_tp_sum", "project_uvw", "project_uvu", "factor_uvu", "reduce_product"},
        "allegro": {"weighted_channels_sum", "parallel_linear", "channel_products", "receiver_moments_bmm"},
        "grace": {"degree_modulate_sum", "exchange_cg", "shared_cg", "receiver_moments_bmm"},
    }
    family = "grace" if name == "grace_fs" else name
    if schedule:
        families[family].add(schedule)
        assert sum(r["workload"]["operations"] == [schedule] for r in report["records"]) == 1
    if family in families:
        assert {op for r in report["records"] for op in r["workload"]["operations"]} == families[family]
    if name in ("dpa4c", "spinconv"):
        pair = ({"gather_concat_projection", "packed_moment_sum"} if name == "dpa4c"
                else {"factor_species_gates", "spin_fft"})
        assert {frozenset(r["workload"]["operations"]) for r in report["records"]} == {
            frozenset(pair), *(frozenset([op]) for op in (*pair, *basis))
        }
    for row in report["records"]:
        assert row["verified"], row["errors"]
        assert row["candidate_controls"]["verified"] and row["warm_comparison"]["verified"]
        assert "stress" in row["errors"] and row["workload"]["offsets_grad"]
