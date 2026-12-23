"""Rebuilt Cores reproduce the float64 outputs frozen before the refactor.

Phase 0 snapshots come from ``scripts/snapshot_cores.py`` run on 1aa0f8b.
They are local artefacts, so their parity check skips when none exist.
"""

import glob
import os

import pytest
import torch

from enerzyme.diagnostics.harness import build, forward, targets
from enerzyme.models.ff import get_ff_core
from ..helpers.presnapshot_maps import BASELINE, remap_snapshot, snapshot_layers

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SNAP_DIR = os.path.join(HERE, "fixtures", "presnapshot")
SNAPSHOTS = sorted(glob.glob(os.path.join(SNAP_DIR, "*.pt")))
ATOL = 1e-10
ATOL_FP32 = 1e-5


def _arch_id(path):
    return os.path.basename(path)[:-3]


def test_snapshot_layout_only_applies_to_the_historical_weights():
    layers = get_ff_core("equflashv2")[2]
    legacy = snapshot_layers("equflashv2", BASELINE, layers)
    for stack, expected in ((legacy, False), (layers, True)):
        params = next(layer["params"] for layer in stack if layer["name"] == "Core")
        for key in ("nonlinear_kwargs", "ff_nonlinear_kwargs"):
            assert params[key]["copy_major"] is expected
    assert snapshot_layers("equflashv2", "newer", layers) is layers


def test_new_grace_snapshot_replays_at_its_recorded_precision(tmp_path, monkeypatch):
    from scripts.fixtures import snapshot_cores

    # Source archives need no .git directory to exercise the writer.
    monkeypatch.setattr(snapshot_cores, "_source_revision", lambda: "current")
    path = snapshot_cores.snapshot("grace", str(tmp_path))
    payload = torch.load(path, weights_only=True, map_location="cpu")
    assert payload["commit"] == "current"
    dtype = payload["dtype"]
    assert dtype == torch.float64
    model = build("grace").to(dtype)
    model.load_state_dict(payload["state_dict"])
    out = targets(forward(model, payload["batch"], dtype))
    torch.testing.assert_close(out, payload["outputs"], atol=ATOL, rtol=ATOL)


@pytest.mark.skipif(not SNAPSHOTS, reason="no pre-refactor snapshots; run scripts/snapshot_cores.py on 1aa0f8b")
@pytest.mark.parametrize("path", SNAPSHOTS, ids=[_arch_id(p) for p in SNAPSHOTS])
def test_presnapshot_parity(path, monkeypatch):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    assert payload["commit"] == BASELINE, f"{path} records {payload['commit']}, expected {BASELINE}"
    arch = payload["architecture"]
    assert arch.replace("+", "p") == _arch_id(path)
    torch.manual_seed(7)
    layers = snapshot_layers(arch, payload["commit"], get_ff_core(arch)[2])
    model = build(arch, layer_params=layers).float()
    state = remap_snapshot(arch, payload["state_dict"], payload["param_names"], model)
    # GRACE can regenerate canonical 3j coefficients when widened. Load the
    # archived values last, as in the checkpoint reader.
    dtype = payload.get("dtype", torch.float64)
    model = model.to(dtype)
    model.load_state_dict(state, strict=True)
    if arch == "spinconv":
        # Isolate Core parity at the historical inputs. A one-ulp change
        # to a distance can change longitude at a pole. Only this frozen
        # fixture uses the old direction-dependent distance convention.
        from enerzyme.models.layers import geometry

        monkeypatch.setattr(geometry, "radial_distance", lambda v: torch.linalg.vector_norm(v - 1e-15, dim=-1))
    out = targets(forward(model, payload["batch"], dtype))
    tol = ATOL if dtype == torch.float64 else ATOL_FP32
    assert set(out) == set(payload["outputs"]), (sorted(out), sorted(payload["outputs"]))
    for key, ref in payload["outputs"].items():
        assert out[key].shape == ref.shape, (arch, key, out[key].shape, ref.shape)
        assert out[key].dtype == ref.dtype, (arch, key, out[key].dtype, ref.dtype)
        assert torch.isfinite(out[key]).all() and torch.isfinite(ref).all(), (arch, key)
        scale = max(1.0, float(ref.abs().max())) if ref.numel() else 1.0
        diff = float((out[key] - ref).abs().max()) if ref.numel() else 0.0
        assert diff <= tol * scale, f"{arch} {key}: max |diff| {diff:.3e} (scale {scale:.3e})"
