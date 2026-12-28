"""Exercise the public checkpoint comparison without downloading a model."""

from hashlib import sha256
import sys

import numpy as np
import pytest
import torch

from scripts.benchmarks.architectures import bench_references as bench, spookynet_release as release
from ..fixtures import spookynet


def test_electronic_state_and_long_range_graph(monkeypatch):
    q, s = release.electronic_inputs(dict(Q=np.array([0]), S=np.array([0, 2])), 2)
    batch = release.molecular_graph(np.array([6, 1, 1]), np.diag([1., 1., 9.]), q[1], s[1],
                                   device="cpu", dtype=torch.double)
    assert batch["Q"].tolist() == [0.] and batch["S"].tolist() == [2.]
    assert list(zip(batch["idx_i"].tolist(), batch["idx_j"].tolist())) == [
        (0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1),
    ]
    assert release.short_pairs(batch, 5., True) == 2
    assert release.short_pairs(batch, 1., False) == 0
    with pytest.raises(ValueError, match="unused-gradient"):
        release.short_pairs(batch, 1., True)
    with monkeypatch.context() as context:
        context.setattr("enerzyme.models.layers.geometry.radial_distance", lambda d: d.new_zeros(len(d)))
        with pytest.raises(ValueError, match="rounding"):
            release.short_pairs(batch, 1., False)
    for invalid in ([0, 1], [1, 87], [1.5, 2]):
        with pytest.raises(ValueError, match="atomic numbers"):
            release.molecular_graph(invalid, np.eye(2, 3), 0, 0, device="cpu", dtype=torch.double)
    with pytest.raises(ValueError, match="position"):
        release.molecular_graph([6, 1], np.eye(3), 0, 0, device="cpu", dtype=torch.double)
    for bad in (None, np.array(["1"]), np.ones((2, 1)), np.ones(3)):
        with pytest.raises(ValueError, match="S"):
            release.electronic_inputs(dict(Q=q, S=bad), 2)


def test_spookynet_checkpoint_and_gradient_inventory(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "spookynet", spookynet)
    torch.manual_seed(7)
    source = spookynet.SpookyNet(module_keep_prob=.9)
    with torch.no_grad():
        # Exercise nonzero paths, a nontrivial two-column bias and a learned charge scale.
        for p in source.parameters():
            if p.ndim == 2 and not torch.count_nonzero(p):
                p.normal_(0., .05)
        source.d4_dispersion_energy._scaleq.add_(.15)
    path = tmp_path / "example.pth"
    source.save(path)
    with pytest.raises(ValueError, match="parameters.pth"):
        release.SpookyNetRelease(path)
    monkeypatch.setattr(release, "SHA256", sha256(path.read_bytes()).hexdigest())
    checkpoint = release.SpookyNetRelease(path)
    batch = release.molecular_graph(np.array([6, 1, 1]), [[0., 0., 0.], [.85, .55, .1], [-.87, .56, 0.]],
                                   1., 1., device="cpu", dtype=torch.float64)
    routes = ("upstream", "native", "recipe")
    for train in (False, True):
        pair = bench._models("spookynet", routes, "cpu", torch.float64, train, release=checkpoint)
        assert pair[0].module_keep_prob == 1.
        for route in routes:
            step, model, pullback = bench._runner("spookynet", route, *pair, batch, per_atom=True)
            result = bench._arrays(step(), model, pullback)
            if route == "upstream":
                reference = result
                if train:
                    assert len(result[1]) == 432
                    assert result[0]["dL"].numel() == 498365
                continue
            deltas = bench._deltas(result, reference, 1.e-8)
            assert all(v["outside"] == 0 for v in deltas.values()), deltas
