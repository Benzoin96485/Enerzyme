"""The two DPA4 C³ windows, per-degree gates and legacy checkpoint paths."""

import pytest
import torch

from enerzyme.models.ff import build_model
from enerzyme.models.layers import DPA4ProjectionLayer, DPA4RadialLayer
from enerzyme.models.mp.basis.envelope import C3CutoffEnvelope
from enerzyme.models.mp.basis.radial import BesselC3RadialBasis
from enerzyme.models.mp.ops.geometry import smooth_norm
from enerzyme.models.presets.so2 import dpa4


CORE = dict(channels=8, lmax=2, mmax=1, n_blocks=1, mixing_layers=1, ffn_neurons=16)
RADIAL = dict(n_radial=6, basis_type="gaussian", envelope_exponent=4)


def _build(providers, **options):
    layers = [
        {"name": "RangeSeparation"},
        {"name": "RandomAtomEmbedding"},
        *providers,
        {"name": "Core", "params": {**CORE, **options}},
        {"name": "SimpleReadout", "params": {"output_fields": ["Ea"], "head_type": "dense"}},
        {"name": "EnergyReduce"},
        {"name": "Force"},
    ]
    return build_model("dpa4", layers, dict(dim_embedding=8, max_Za=20, cutoff_sr=6.0), verbose=0).double()


@pytest.mark.parametrize("family", ["bessel", "gaussian"])
def test_dpa4_radial_fullgraph_with_mixed_geometry(family):
    basis = DPA4RadialLayer(6.0, 6, family, 4).double()
    project = DPA4ProjectionLayer(num_rbf=6, lmax=2, channels=8).double()
    pipeline = torch.nn.Sequential(basis, project)
    raw = torch.tensor([[0., 0., 0.], [1e-8, 1e-9, 0.], [1.3, 0.1, -0.5], [6., 0., 0.], [7., 0., 0.]])
    v = raw.requires_grad_()
    fields = {"vij_sr": v, "atom_embedding": torch.zeros(2, 8, dtype=torch.double)}
    ref = BesselC3RadialBasis(6.0, 6, family, exponent=6).double()
    length = smooth_norm(v.double())
    expected = ref(length)
    window = C3CutoffEnvelope(6.0, exponent=4).double()(length)

    def run(op):
        out = op(fields)
        torch.testing.assert_close(out["rbf"], expected, atol=0, rtol=0)
        torch.testing.assert_close(out["edge_envelope_weight"], window, atol=0, rtol=0)
        torch.testing.assert_close(out["smooth_edge_length"], length, atol=0, rtol=0)
        assert out["edge_radial_features"].shape == (len(v), 3, 8)
        loss = out["edge_radial_features"].square().sum() + out["edge_envelope_weight"].sum()
        gradient, = torch.autograd.grad(loss, v, create_graph=True)
        mixed = torch.autograd.grad(gradient.sum(), (v, *pipeline.parameters()))
        assert all(torch.isfinite(tensor).all() for tensor in (gradient, *mixed))
        return gradient, mixed

    torch.testing.assert_close(run(torch.compile(pipeline, backend="eager", fullgraph=True)), run(pipeline))
    empty = pipeline({"vij_sr": v[:0]})
    assert empty["rbf"].shape == (0, 6) and empty["edge_radial_features"].shape == (0, 3, 8)


def test_dpa4_direct_inputs_are_independent_and_override_their_provider():
    torch.manual_seed(91)
    core = dpa4(dim_embedding=8, **CORE, **RADIAL).double().eval()
    basis, projection = core.pre_sequence
    assert core.requires.rbf and not core.requires.distances
    assert not any(k.startswith(("radial_basis.", "radial_feat_mlp.")) for k in core.embed.state_dict())
    i, j = torch.where(~torch.eye(4, dtype=torch.bool))
    args = dict(
        atom_embedding=torch.randn(4, 8, dtype=torch.double), Za=torch.tensor([1, 6, 8, 1]),
        idx_i_sr=i, idx_j_sr=j, vij_sr=torch.randn(len(i), 3, dtype=torch.double),
    )
    values = core.pre_sequence(args)
    features = dict(rbf=values["rbf"], edge_envelope_weight=values["edge_envelope_weight"])
    gates = values["edge_radial_features"]
    calls = []

    def record(module, inputs, output):
        calls.append(module)

    with basis.register_forward_hook(record), projection.register_forward_hook(record):
        reference = core.get_output(**args)
        assert calls == [basis, projection]
        calls.clear()
        supplied = core.get_output(**args, **features, edge_radial_features=gates)
        assert not calls
        torch.testing.assert_close(supplied, reference)
        from_basis = core.get_output(**args, **features)
        assert calls == [projection]
        torch.testing.assert_close(from_basis, reference)
        calls.clear()
        new = 0.3 * features["rbf"].detach().requires_grad_()
        inferred = core.get_output(**args, rbf=new)
        assert calls == [basis, projection]
        override = core.get_output(**args, rbf=new, edge_envelope_weight=features["edge_envelope_weight"])
        torch.testing.assert_close(inferred, override)
        grad, = torch.autograd.grad(inferred["atom_sphere_feature"].sum(), new)
        assert grad.abs().max() > 0
        # A missing envelope must not replace a caller's frame or length.
        frame = -values["edge_frame_vector"]
        length = values["smooth_edge_length"] * 1.25
        cached = dict(rbf=new, edge_frame_vector=frame, smooth_edge_length=length)
        missing_window = core.get_output(**args, **cached)
        complete = core.get_output(**args, **cached, edge_envelope_weight=features["edge_envelope_weight"])
        torch.testing.assert_close(missing_window, complete)


def test_dpa4_legacy_stack_load_and_random_frames():
    explicit = [{"name": "DPA4Radial", "params": RADIAL}, {"name": "DPA4Projection"}]
    torch.manual_seed(93)
    model = _build(explicit)
    torch.manual_seed(93)
    legacy = _build([], **RADIAL)
    torch.testing.assert_close(model.state_dict(), legacy.state_dict(), atol=0, rtol=0)
    # Make both the environmental RBF branch and the interaction gates visible.
    with torch.no_grad():
        model.embed.env_embed.output_proj.weight.normal_(std=0.03)
        model.blocks[0].module.so2_conv.post_mix.weight.normal_(std=0.1)
    previous = {
        ("embed." + key.split(".", 2)[2] if key.startswith(("pre_sequence.3.", "pre_sequence.4.")) else key): value
        for key, value in model.state_dict().items()
    }
    assert {"embed.radial_basis.freqs", "embed.radial_feat_mlp.net.0.weight"} <= previous.keys()
    legacy.load_state_dict(previous, strict=True)
    reference = torch.randn(4, 3, dtype=torch.double)
    i, j = torch.where(~torch.eye(4, dtype=torch.bool))
    offsets = 0.1 * torch.randn(len(i), 3, dtype=torch.double)

    def force_loss(op):
        torch.manual_seed(95)
        out = op(dict(
            Ra=reference.clone().requires_grad_(), Za=torch.tensor([1, 6, 8, 1]), offsets=offsets,
            idx_i=i, idx_j=j, batch_seg=torch.zeros(4, dtype=torch.long),
        ))
        grad = torch.autograd.grad(out["Fa"].square().sum() + out["E"].sum(), tuple(op.parameters()), allow_unused=True)
        named = dict(zip(dict(op.named_parameters()), grad))
        for key in ("pre_sequence.3.radial_basis.freqs", "pre_sequence.4.radial_feat_mlp.net.0.weight"):
            assert named[key].abs().max() > 0
        return out["E"], out["Fa"], named, torch.get_rng_state()

    torch.testing.assert_close(force_loss(model), force_loss(legacy), atol=0, rtol=0)


def test_dpa4_reject_inconsistent_radial_configuration():
    with pytest.raises(ValueError, match="n_radial must match"):
        _build([{"name": "DPA4Radial", "params": RADIAL}], n_radial=8)
    with pytest.raises(ValueError, match="must precede"):
        _build([{"name": "DPA4Projection"}, {"name": "DPA4Radial"}])
    with pytest.raises(ValueError, match="cutoff_sr must match"):
        _build([{"name": "DPA4Radial", "params": {"cutoff_sr": 4.5}}])
    model = _build([{"name": "DPA4Projection"}], **RADIAL)
    assert isinstance(model.pre_sequence[3], DPA4RadialLayer)
    assert isinstance(model.pre_sequence[4], DPA4ProjectionLayer)
