"""The strict neighbor test can see a different dtype from the coordinates."""

from pathlib import Path

import numpy as np
import pytest
import torch

from enerzyme import assess
from enerzyme.certification import load_model
from enerzyme.diagnostics import compare_assessments
from enerzyme.models.mp.rotation_precision import _input_policies


EXAMPLE = Path(__file__).resolve().parents[2] / "example/compiler/exchange_windowed.yaml"


def model(policy):
    # Initialize in the requested dtype. A subsequent .double() invalidates
    # the recorded tensor digest and asks for a separate provenance review.
    if policy == "fp64":
        return load_model(EXAMPLE, init_seed=5, dtype=torch.float64)
    low = load_model(EXAMPLE, init_seed=5, dtype=torch.float32)
    if policy == "fp32":
        return low
    return next(net for name, net, _ in _input_policies(low) if name == policy)


@pytest.mark.parametrize("periodic", [False, True])
def test_contact_replays_cast_before_the_cutoff(tmp_path, periodic):
    path = tmp_path / "crossing.npz"
    if periodic:
        cells = [np.diag([d, 12., 12.]) for d in (5.01, 4.99)]
        np.savez(path, R=np.zeros((2, 1, 3)), z=[6], cell=cells)
    else:
        np.savez(path, R=[[[0, 0, 0], [d, 0, 0], [0, .8, 0]] for d in (4.99, 5.01)], z=[6, 1, 8])
    options = dict(trajectory=path, limits={"contact_unresolved": 0})
    wide = assess(model("fp32_fp64_inputs"), **options)
    narrow = assess(model("fp32_fp64_geometry"), **options)
    assert wide["status"] == "pass" and wide["metrics"]["contact_unresolved"] == 0
    assert narrow["status"] == "fail" and narrow["metrics"]["contact_unresolved"] == 1
    resolution = narrow["contacts"]["input_resolution"]
    assert resolution["dtype"] == "torch.float64" and resolution["distance_dtype"] == "torch.float32"
    coarse, fine = resolution["summary"]
    assert coarse["resolved"] == fine["rounded"] == fine["tested"] == 1 and fine["resolved"] == 0
    witness = fine["first_unresolved"]
    assert witness["distances"] == [[5., 5.], [5., 5.]] and witness["rounded"]
    assert witness["leaving"] is not periodic and abs(witness["shift"][0]) == periodic
    with pytest.raises(ValueError, match="distance arithmetic"):
        compare_assessments(wide, narrow)


@pytest.mark.parametrize(("policy", "inputs", "distances"), [
    ("fp32", torch.float32, torch.float32),
    ("fp64", torch.float64, torch.float64),
    ("fp32_fp64_inputs", torch.float64, torch.float64),
    ("fp32_fp64_geometry", torch.float64, torch.float32),
])
def test_periodic_training_monitor_matches_the_executed_range_split(policy, inputs, distances):
    net = model(policy)
    x = np.array([[0., 0., 0.], [-8. - 1.e-8, 0., 0.], [0., .8, 0.]])
    cell = np.diag([13., 14., 15.])
    z = [6, 1, 8]
    # Independently supply every directed row inside 5 Å in FP64. The
    # image of atom 1 is just inside. The other two rows stay well inside.
    out = net(dict(
        Ra=torch.tensor(x, dtype=inputs, requires_grad=True), Za=torch.tensor(z), N=[3],
        batch_seg=torch.zeros(3, dtype=torch.long), idx_i=torch.tensor([0, 1, 0, 2]),
        idx_j=torch.tensor([1, 0, 2, 0]), cell=torch.tensor(cell, dtype=inputs),
        offsets=torch.tensor([[13, 0, 0], [-13, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=inputs),
    ))
    flips = 4 - len(out["idx_i_sr"])
    assert out["Dij_lr"].dtype == distances and flips == (2 if distances == torch.float32 else 0)

    data = dict(Ra=x, Za=z, cell=cell, E=0., Fa=np.zeros_like(x), stress=np.zeros((3, 3)))
    report = assess(net, dataset=data, graph_radius=5., mode="train", stress=True,
                    loss_weights=dict(E=1., Fa=1., stress=.25), limits=dict(cutoff_flips=0))
    assert report["status"] == ("fail" if flips else "pass")
    assert "repeat_dL" in report["metrics"]
    neighborhood = report["sample"]["neighborhood"]
    assert neighborhood["directed_flips"]["input_precision"] == report["metrics"]["cutoff_flips"] == flips
    if inputs != distances:
        assert neighborhood["distance_dtype"] == str(distances)
        assert neighborhood["witness"]["before"] < 5. == neighborhood["witness"]["after"]


def test_late_cast_preserves_the_wide_coordinate_subtraction():
    data = dict(Ra=[[1024., 0., 0.], [1029. - 1.e-5, 0., 0.], [1024., .8, 0.]], Za=[6, 1, 8])
    early = assess(model("fp32"), dataset=data)
    late = assess(model("fp32_fp64_geometry"), dataset=data)
    assert early["sample"]["neighborhood"]["directed_flips"]["input_precision"] == 2
    assert late["metrics"]["cutoff_flips"] == 0
