"""Pre-Core DPA4C radial projection, direct calls and old checkpoints."""

from copy import deepcopy

import pytest
import torch

from enerzyme.models.dpa4c.defaults import DISTANCE_EPS, ENVELOPE_EXPONENT
from enerzyme.models.ff import get_ff_core
from enerzyme.models.layers.dpa4c_radial import DPA4CRadialLayer
from enerzyme.models.mp.basis.envelope import C3CutoffEnvelope
from enerzyme.models.mp.basis.radial import BesselC3RadialBasis
from enerzyme.models.presets.cartesian_tensor import dpa4c
from enerzyme.diagnostics.harness import build


def _old_state(model):
    state = model.state_dict()
    prefix = f"pre_sequence.{model._direct_rbf_index}."
    for key in list(state):
        if key.startswith(prefix):
            state["blocks.0." + key[len(prefix):]] = state.pop(key)
    return state


@pytest.mark.parametrize("basis, modes", [("bessel", 0), ("gaussian", 2)])
def test_smoothed_distance_and_direct_inputs(basis, modes, monkeypatch):
    torch.manual_seed(31)
    settings = dict(dim_embedding=8, basis_type=basis, n_radial=5, radial_modes=modes)
    core = dpa4c(**settings).double()
    layer = core.pre_sequence[core._direct_rbf_index]
    assert len(core.pre_sequence) == 1
    assert isinstance(layer, DPA4CRadialLayer)
    assert not any(hasattr(core.blocks[0], key) for key in ("radial", "radial_basis", "envelope"))
    assert layer.radial is core.radial
    i, j = torch.tensor([0, 1, 2, 2]), torch.tensor([1, 0, 0, 1])
    x = torch.randn(3, 8, dtype=torch.double)
    vectors = torch.tensor(
        [[0.0, 0.0, 0.0], [1e-8, -1e-8, 0.0], [1.2, 0.1, -0.9], [6.5, 0.0, 0.0]],
        dtype=torch.float32,
        requires_grad=True,
    )
    direct = (x, i, j, vectors)
    actual = layer({"atom_embedding": x, "vij_sr": vectors, "Dij_sr": torch.ones(4)})
    rho = torch.sqrt((vectors.double() ** 2).sum(-1) + DISTANCE_EPS**2)
    ref_basis = BesselC3RadialBasis(
        6.0, 5, basis, exponent=ENVELOPE_EXPONENT, apply_envelope=False
    ).double()
    ref_basis.load_state_dict(layer.radial_basis.state_dict())
    shared, profiles = core.radial(ref_basis(rho))
    rbf = shared if profiles is None else torch.cat([shared, profiles], dim=-1)
    window = C3CutoffEnvelope(6.0, ENVELOPE_EXPONENT).double()(rho)
    torch.testing.assert_close(actual["rbf"], rbf, atol=0, rtol=0)
    torch.testing.assert_close(actual["edge_envelope_weight"], window, atol=0, rtol=0)
    torch.testing.assert_close(actual["smooth_edge_direction"], vectors.double() / rho[:, None], atol=0, rtol=0)
    raw = core.raw_descriptor(*direct)
    torch.testing.assert_close(core.get_output(*direct)["atom_feature"], raw, atol=0, rtol=0)
    calls = []
    handle = layer.register_forward_hook(lambda *_: calls.append(1))
    result = core.get_output(*direct, rbf=rbf, edge_envelope_weight=window[:, None])
    assert not calls
    torch.testing.assert_close(result["atom_feature"], raw, atol=0, rtol=0)
    zero = torch.zeros_like(window)
    isolated = core.get_output(*direct, edge_envelope_weight=zero)["atom_feature"]
    assert calls == [1]
    assert not isolated[:, :-10].count_nonzero()
    assert (isolated[:, -10:-8] == 0.5).all()
    zeros = torch.zeros_like(rbf)
    override = core.get_output(*direct, rbf=zeros)["atom_feature"]
    assert calls == [1, 1]
    expected = core.get_output(*direct, rbf=zeros, edge_envelope_weight=window)["atom_feature"]
    torch.testing.assert_close(override, expected, atol=0, rtol=0)
    handle.remove()
    restored = dpa4c(**settings).double()
    restored.load_state_dict(_old_state(core), strict=True)
    torch.testing.assert_close(restored.raw_descriptor(*direct), raw, atol=0, rtol=0)

    def unexpected_norm(*args):
        pytest.fail("the angular path recomputed the prepared distance")

    monkeypatch.setattr("enerzyme.models.dpa4c.blocks.smooth_norm", unexpected_norm)
    cached = restored.get_output(*direct)["atom_feature"]
    torch.testing.assert_close(cached, raw, atol=0, rtol=0)
    torch.testing.assert_close(
        torch.autograd.grad(cached.sum(), vectors),
        torch.autograd.grad(raw.sum(), vectors),
        atol=0,
        rtol=0,
    )


def test_legacy_stack_checkpoint_and_radial_contract():
    _, params, layers = deepcopy(get_ff_core("dpa4c"))
    settings = dict(n_radial=5, basis_type="gaussian", radial_modes=2)
    layers[0]["params"] = {"cutoff_sr": 7.0}
    next(layer for layer in layers if layer["name"] == "DPA4CRadial")["params"] = settings
    explicit = build("dpa4c", layers, params).double()
    legacy = deepcopy([layer for layer in layers if layer["name"] != "DPA4CRadial"])
    next(layer for layer in legacy if layer["name"] == "Core")["params"].update(settings)
    implicit = build("dpa4c", legacy, params).double()
    implicit.load_state_dict(_old_state(explicit), strict=True)
    assert sum(isinstance(layer, DPA4CRadialLayer) for layer in implicit.pre_sequence) == 1
    torch.testing.assert_close(implicit.state_dict(), explicit.state_dict(), atol=0, rtol=0)
    deferred = deepcopy(legacy)
    deferred.insert(2, {"name": "DPA4CRadial"})
    rebound = build("dpa4c", deferred, params).double()
    rebound.load_state_dict(explicit.state_dict(), strict=True)
    assert rebound.radial_modes == 2
    assert rebound.pre_sequence[rebound._direct_rbf_index].radial_basis.basis_type == "gaussian"
    duplicate = _old_state(explicit)
    duplicate.update(explicit.state_dict())
    with pytest.raises(RuntimeError, match="duplicate radial"):
        implicit.load_state_dict(duplicate)
    next(layer for layer in layers if layer["name"] == "Core")["params"]["n_radial"] = 4
    with pytest.raises(ValueError, match="matching"):
        build("dpa4c", layers, params)
    legacy[0]["params"]["cutoff_sr"] = 5.0
    with pytest.raises(ValueError, match="cutoff_sr"):
        build("dpa4c", legacy, params)
    with pytest.raises(ValueError, match="num_rbf"):
        DPA4CRadialLayer(dim_embedding=8, radial_modes=2, num_rbf=8)
