"""Tests for SphereSampleReadout."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest
import torch

CONFIG = Path(__file__).resolve().parents[2] / "enerzyme/config"


def test_so3_import_does_not_require_layers_cycle():
    """``so3`` package init must stay free of eager SphereSampleReadout import."""
    # A full module reset invalidates exact class identities in other tests.
    subprocess.run([sys.executable, "-c", """
import enerzyme.models.mp.equivariant as so3
assert "SphereSampleReadout" not in so3.__dict__
assert so3.SphereSampleReadout.__name__ == "SphereSampleReadout"
import enerzyme.models.layers as layers
assert layers.SphereSampleReadout is so3.SphereSampleReadout
"""], check=True, cwd=CONFIG.parents[1])


def test_sphere_sample_readout_scalar_shapes():
    from enerzyme.models.presets.so2 import escn
    from enerzyme.models.mp.equivariant import SphereSampleReadout

    torch.manual_seed(0)
    core = escn(
        dim_embedding=16,
        num_rbf=8,
        sphere_channels=16,
        hidden_channels=32,
        edge_channels=16,
        lmax=2,
        mmax=1,
        num_layers=1,
    )
    readout = SphereSampleReadout(
        output_fields={"Ea", "Qa"},
        built_layers=[core],
        head_type="escn_mlp",
        num_sphere_samples=16,
    )
    N = 5
    feat = torch.randn(N, (2 + 1) ** 2, 16)
    out = readout.get_output(atom_sphere_feature=feat)
    assert out["Ea"].shape == (N,)
    assert out["Qa"].shape == (N,)
    assert torch.isfinite(out["Ea"]).all()


def test_sphere_sample_readout_vector_field():
    from enerzyme.models.presets.so2 import escn
    from enerzyme.models.mp.equivariant import SphereSampleReadout

    torch.manual_seed(0)
    core = escn(
        dim_embedding=8,
        num_rbf=4,
        sphere_channels=8,
        hidden_channels=16,
        edge_channels=8,
        lmax=1,
        mmax=1,
        num_layers=1,
    )
    readout = SphereSampleReadout(
        output_fields=set(),
        vector_output_fields={"Fa"},
        built_layers=[core],
        head_type="escn_mlp",
        num_sphere_samples=12,
    )
    N = 4
    feat = torch.randn(N, 4, 8)
    out = readout.get_output(atom_sphere_feature=feat)
    assert out["Fa"].shape == (N, 3)


def test_sphere_sample_with_core_mmax_lt_lmax():
    """Core emits full (lmax+1)^2 node coeffs even when message SO2 uses mmax < lmax."""
    from enerzyme.models.presets.so2 import escn
    from enerzyme.models.mp.equivariant import SphereSampleReadout

    torch.manual_seed(0)
    lmax, mmax = 2, 1
    sphere_channels = 16
    core = escn(
        dim_embedding=16,
        num_rbf=8,
        sphere_channels=sphere_channels,
        hidden_channels=32,
        edge_channels=16,
        lmax=lmax,
        mmax=mmax,
        num_layers=1,
    )
    readout = SphereSampleReadout(
        output_fields={"Ea"},
        built_layers=[core],
        head_type="escn_mlp",
        num_sphere_samples=16,
    )
    N = 4
    Za = torch.tensor([1, 6, 8, 1])
    atom_embedding = torch.randn(N, 16)
    idx_i, idx_j = [], []
    for i in range(N):
        for j in range(N):
            if i != j:
                idx_i.append(i)
                idx_j.append(j)
    idx_i = torch.tensor(idx_i)
    idx_j = torch.tensor(idx_j)
    Ra = torch.randn(N, 3)
    vij = Ra[idx_j] - Ra[idx_i]
    Dij = torch.linalg.norm(vij, dim=1).clamp(min=1e-6)
    rbf = torch.exp(-((Dij.unsqueeze(1) - torch.linspace(0, 5, 8)) ** 2))
    out = core.get_output(
        atom_embedding=atom_embedding,
        Za=Za,
        rbf=rbf,
        idx_i_sr=idx_i,
        idx_j_sr=idx_j,
        vij_sr=vij,
    )
    assert out["atom_sphere_feature"].shape == (N, (lmax + 1) ** 2, sphere_channels)
    ea = readout.get_output(atom_sphere_feature=out["atom_sphere_feature"])["Ea"]
    assert ea.shape == (N,)
    assert torch.isfinite(ea).all()


def test_sphere_sample_with_core_energy_rotation_invariance():
    """Geometry rotation leaves SphereSampleReadout Ea approximately invariant."""
    from enerzyme.models.presets.so2 import escn
    from enerzyme.models.mp.equivariant import SphereSampleReadout

    torch.manual_seed(0)
    core = escn(
        dim_embedding=16,
        num_rbf=8,
        sphere_channels=16,
        hidden_channels=32,
        edge_channels=16,
        lmax=2,
        mmax=2,
        num_layers=1,
    )
    readout = SphereSampleReadout(
        output_fields={"Ea"},
        built_layers=[core],
        head_type="escn_mlp",
        num_sphere_samples=32,
    )
    N = 4
    Za = torch.tensor([1, 6, 8, 1])
    atom_embedding = torch.randn(N, 16)
    idx_i, idx_j = [], []
    for i in range(N):
        for j in range(N):
            if i != j:
                idx_i.append(i)
                idx_j.append(j)
    idx_i = torch.tensor(idx_i)
    idx_j = torch.tensor(idx_j)
    Ra = torch.randn(N, 3)
    vij = Ra[idx_j] - Ra[idx_i]
    Dij = torch.linalg.norm(vij, dim=1).clamp(min=1e-6)
    rbf = torch.exp(-((Dij.unsqueeze(1) - torch.linspace(0, 5, 8)) ** 2))

    out0 = core.get_output(
        atom_embedding=atom_embedding,
        Za=Za,
        rbf=rbf,
        idx_i_sr=idx_i,
        idx_j_sr=idx_j,
        vij_sr=vij,
    )
    e0 = readout.get_output(atom_sphere_feature=out0["atom_sphere_feature"])["Ea"]

    q, _ = torch.linalg.qr(torch.randn(3, 3))
    if torch.det(q) < 0:
        q[:, 0] *= -1
    Ra_r = Ra @ q.T
    vij_r = Ra_r[idx_j] - Ra_r[idx_i]
    out1 = core.get_output(
        atom_embedding=atom_embedding,
        Za=Za,
        rbf=rbf,
        idx_i_sr=idx_i,
        idx_j_sr=idx_j,
        vij_sr=vij_r,
    )
    e1 = readout.get_output(atom_sphere_feature=out1["atom_sphere_feature"])["Ea"]
    assert torch.allclose(e0, e1, atol=1e-4, rtol=1e-4)


def _head(**kwargs):
    from enerzyme.models.mp.equivariant import SphereSampleReadout

    return SphereSampleReadout({"Ea"}, [], lmax=1, sphere_channels=1, **kwargs).double()


def test_legacy_checkpoint_and_explicit_lebedev():
    from enerzyme.models.mp.precision_tables import rebuild_precision_tables

    legacy = _head()
    assert legacy.num_sphere_samples == 128 and "integration_weights" not in legacy.state_dict()
    _head(quadrature="fibonacci").load_state_dict(legacy.state_dict())
    new = _head(quadrature="lebedev")
    assert new.num_sphere_samples == 110
    with pytest.raises(RuntimeError, match="integration_weights"):
        new.load_state_dict(_head(num_sphere_samples=110).state_dict())
    with pytest.raises(RuntimeError, match="integration_weights"):
        _head(num_sphere_samples=110).load_state_dict(new.state_dict())
    # A failing torch load can already have copied some buffers.
    new = _head(quadrature="lebedev")
    canonical = new.sphharm_weights.clone()
    new.float()
    restored, report = rebuild_precision_tables(new)
    assert torch.equal(canonical, restored.sphharm_weights)
    assert {item["kind"] for item in report["changes"]} == {"lebedev"}
    new.integration_weights[0] += .001
    restored, report = rebuild_precision_tables(new)
    assert torch.equal(new.integration_weights.double(), restored.integration_weights)
    assert report["unmatched"] == ["integration_weights"]


@pytest.mark.parametrize("kwargs", [
    dict(quadrature="missing"), dict(quadrature="lebedev", num_sphere_samples=128),
    dict(num_sphere_samples=0), dict(num_sphere_samples=1.5), dict(num_sphere_samples=True),
])
def test_invalid_quadrature(kwargs):
    with pytest.raises(ValueError):
        _head(**kwargs)


def test_weighted_scalar_and_vector_quadrature():
    head = _head(quadrature="lebedev", num_sphere_samples=14, head_type="dense",
                 vector_output_fields={"vector"}, use_bias=False)
    for parameter in head.parameters():
        parameter.data.fill_(1.)
    x = torch.randn(2, 4, 1, dtype=torch.double, requires_grad=True)
    values = head.get_output(x)
    # Integral of n_i n_j is delta_ij / 3 with probability normalization.
    torch.testing.assert_close(values["Ea"], x[:, 0, 0] / (4*torch.pi)**.5)
    torch.testing.assert_close(values["vector"], x[:, 1:, 0] / (12*torch.pi)**.5)
    assert torch.autograd.gradcheck(lambda x: tuple(head.get_output(x).values()), (x,))


def test_l1_nonlinear_readout_has_a_finite_grid_residual():
    from scripts.audits.escn_readout import native

    old = native("fibonacci", 128)
    new = native("lebedev", 110)
    assert old["rotation_gradient"] > 1.e-5 and old["inversion_gradient"] > 1.e-6
    assert new["rotation_gradient"] < 1.e-13
    assert abs(old["energy"]-new["energy"]) > 1.e-6


def _report(model):
    from enerzyme.models.mp.recipe import analyze_symmetry

    report = analyze_symmetry(model)
    return report["values"]["post_sequence[0].Ea"], report["derivatives"]["gradient_consistency"]


def test_finite_quadrature_and_energy_gradient_are_separate_contracts():
    from enerzyme.certification import load_model
    from enerzyme.models.mp.equivariant import SphereSampleReadout

    model = load_model(CONFIG/"escn_sphere_readout_example.yaml", init_seed=42)
    node, gradient = _report(model)
    assert node["issue"]["actions"] == ["rotation", "inversion"] and gradient == "certified"
    for head, rule in (("escn_mlp", "sphere_antipodal"), ("dense", "sphere_invariant")):
        readout = SphereSampleReadout({"Ea", "Qa"}, [model], head_type=head, quadrature="lebedev")
        model.post_sequence[0] = readout.eval()
        node, gradient = _report(model)
        assert node["rule"] == rule and gradient == "certified"
        if head == "escn_mlp":
            assert node["issue"]["actions"] == ["rotation"]
        else:
            assert "issue" not in node
        readout.sphharm_weights[0, 1] += .1
        node, gradient = _report(model)
        assert node["rule"] is None and gradient == "unknown"
    readout._sample = lambda x: x.detach()
    assert _report(model)[1] == "unknown"


def test_ffn_scalar_is_independent_of_higher_degrees():
    from enerzyme.certification import load_model

    model = load_model(CONFIG/"equiformer_v2_ffn_readout_example.yaml", init_seed=42).double()
    layer = model.post_sequence[0]
    node, gradient = _report(model)
    assert node["rule"] == "sphere_invariant" and "issue" not in node
    assert gradient == "conditional"  # There is a separate detached max in the Core.
    x = torch.randn(2, 9, layer.sphere_channels, dtype=torch.double, requires_grad=True)
    y = layer.get_output(x)["Ea"]
    h = layer.ffn
    expected = torch.nn.functional.linear(torch.nn.functional.silu(h.gating_linear(x[:, 0])),
                                          h.so3_linear_2.weight[0], h.so3_linear_2.bias)
    torch.testing.assert_close(y, expected.flatten())
    actual, = torch.autograd.grad(y.sum(), x)
    assert not actual[:, 1:].count_nonzero() and actual[:, 0].count_nonzero()
    h.s2_act.scalar_act = torch.nn.Identity()
    node, gradient = _report(model)
    assert node["rule"] is None and gradient == "unknown"
