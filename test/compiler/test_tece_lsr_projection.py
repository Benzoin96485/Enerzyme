"""Grouped radial rotary attention and the two short-range ViSNet embeddings."""

from functools import partial
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from enerzyme.models.ff import build_model
from enerzyme.models.mp import fusion
from enerzyme.models.mp.equivariant.so2.rotary import rotary_score
from enerzyme.models.mp.fusion_cost import FORMAT, FusionPolicy, trace_fusions
from enerzyme.models.mp.nn.md_kernels import md_inference_kernels
from enerzyme.models.presets import default_params

_PATHS = {
    "tece": tuple(f"blocks.{i}.interaction.rejector.radial_proj" for i in range(2)),
    "visnet_lsrm": ("embed.neighborhood.distance_proj", "embed.edge_embedding.edge_proj"),
}


@pytest.mark.parametrize("phase_enabled", [True, False])
def test_rotary_score_against_complex_exponential(phase_enabled):
    rng = torch.Generator().manual_seed(76)
    q, k = [torch.randn(5, 9, 12, dtype=torch.double, generator=rng, requires_grad=True) for _ in range(2)]
    phase = torch.randn(5, 3, dtype=torch.double, generator=rng, requires_grad=True) if phase_enabled else None
    actual = rotary_score(q, k, phase, 2, 2, 3)
    x, y = (t.reshape(5, 9, 3, 4) for t in (q, k))
    ref = (x[:, :3] * y[:, :3]).sum(dim=(1, 3))
    for m, start, n in [(1, 3, 2), (2, 7, 1)]:
        a, b = (torch.complex(*t[:, start : start + 2 * n].chunk(2, dim=1)) for t in (x, y))
        if phase is not None:
            b = b * torch.exp(1j * m * phase[:, None, :, None])
        ref = ref + (a.conj() * b).real.sum(dim=(1, 3))
    torch.testing.assert_close(actual, ref)
    inputs = (q, k) if phase is None else (q, k, phase)
    torch.testing.assert_close(
        torch.autograd.grad(actual.square().sum(), inputs), torch.autograd.grad(ref.square().sum(), inputs)
    )


def _model(name, **overrides):
    params, layers = default_params(name)
    params.update(dim_embedding=8, num_rbf=4)
    options = next(x for x in layers if x["name"] == "Core")["params"]
    if name == "tece":
        options.update(num_channel=8, num_head=2, Lmax=1, lmax=1, mmax=1, radial_mlp=[8])
    else:
        options.update(num_layers=2, num_heads=2, long_layers=1, fragment_mode="precomputed")
    options.update(overrides)
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(163)
        model = build_model(name, layers, params, verbose=0).double()
        # Zero-initialized phases can hide a misrouted edge or head.
        if name == "tece" and options["use_graph_softmax"]:
            for block in model.blocks:
                for param in block.interaction.rejector.radial_proj.parameters():
                    param.normal_(0, 0.1)
    return model


def _step(model, n=4):
    model.zero_grad(set_to_none=True)
    p = next(model.parameters())
    pos = p.new_tensor([[0, 0, 0], [1.1, 0.2, 0.3], [0.3, 1.3, 0.1], [0.4, 0.3, 1.2]])[:n]
    z = torch.tensor([1, 6, 8, 7], device=p.device)[:n]
    j, i = torch.where(~torch.eye(n, dtype=torch.bool, device=p.device))
    ids = torch.tensor([0, 0, 1, 1], device=p.device)[:n]
    out = model(dict(Ra=pos.requires_grad_(), Za=z, idx_i=i, idx_j=j, batch_seg=z * 0, cluster_ids=ids, N=[n]))
    if model.training:
        (out["E"].square().mean() + (out["Fa"] - pos.cos()).square().mean()).backward()
    grads = {k.removeprefix("_orig_mod."): v.grad for k, v in model.named_parameters()}
    return out["E"].detach(), out["Fa"].detach(), grads


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
@pytest.mark.parametrize(
    "name,options", [("tece", {}), ("tece", dict(use_radial_phase=False)),
                     ("visnet_lsrm", {}), ("visnet_lsrm", dict(include_self=True))]
)
def test_projected_force_training(name, options, device):
    model = _model(name, **options).to(device)
    checkpoint = model.state_dict()
    ref, isolated = _step(model), _step(model, 1)
    fusion.compile_layers(model)
    model.load_state_dict(checkpoint, strict=True)
    assert model.layer_plan.projections == (_PATHS[name],)
    layers = [model.get_submodule(path) for path in _PATHS[name]]
    with (
        patch.object(fusion, "project_radial_group", wraps=fusion.project_radial_group) as grouped,
        patch.object(F, "linear", wraps=F.linear) as linear,
    ):
        actual = _step(model)
    grouped.assert_called_once()
    assert [id(w) for w in grouped.call_args.args[1]] == [id(m.weight) for m in layers]
    assert [id(b) for b in grouped.call_args.kwargs["biases"]] == [id(m.bias) for m in layers]
    called = {id(c.args[1]) for c in linear.call_args_list if len(c.args) > 1}
    assert all(id(m.weight) not in called and m.weight.grad.norm() > 0 for m in layers)
    torch.testing.assert_close(actual, ref, atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(_step(model, 1), isolated, atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize(
    "name,options",
    [
        ("tece", dict(use_graph_softmax=False)),
        ("tece", dict(num_layers=1)),
        ("visnet_lsrm", dict(neighbor_embedding=False)),
    ],
)
def test_no_group_without_two_direct_reads(name, options):
    model = _model(name, **options)
    assert not fusion.plan_layers(model).projections


def test_self_pairs_inserted_after_the_radial_basis_block_grouping():
    # Enabling self pairs after construction leaves the range layer unbound.
    model = _model("visnet_lsrm")
    model.embed.include_self = True
    assert not model.embed._self_pair_layer
    assert not fusion.plan_layers(model).projections
    expected = _step(model)
    fusion.compile_layers(model)
    torch.testing.assert_close(_step(model), expected, atol=1e-9, rtol=1e-9)


def test_supplied_self_pairs_remain_in_edge_projection_only():
    model = _model("visnet_lsrm")
    rng = torch.Generator().manual_seed(89)
    receiver = torch.tensor([0, 1, 1, 0, 2])
    sender = torch.tensor([1, 1, 0, 2, 2])
    vec = torch.randn(5, 3, dtype=torch.double, generator=rng)
    vec[receiver == sender] = 0
    basis = torch.randn(5, 4, dtype=torch.double, generator=rng, requires_grad=True)
    inputs = dict(
        atom_embedding=torch.randn(3, 8, dtype=torch.double, generator=rng),
        Za=torch.tensor([1, 6, 8]),
        idx_i_sr=receiver,
        idx_j_sr=sender,
        vij_sr=vec,
        Dij_sr=vec.norm(dim=1),
        rbf=basis,
    )

    def run(grouped):
        ctx = model.context(inputs)
        if grouped:
            fusion.plan_layers(model).prepare(model, ctx)
            assert ctx.cache["_projection_group"]
        state = model.embed(inputs, ctx)
        return state.scalar, state.edge, torch.autograd.grad(state.scalar.sum() + state.edge.sum(), basis)

    torch.testing.assert_close(run(True), run(False))


def test_lsrm_fp32_projection_requires_calibration():
    model = _model("visnet_lsrm").float()
    assert fusion.explain_layers(model)["projection_requires_calibration"] == ("float32",)
    expected = _step(model)
    fusion.compile_layers(model)
    with patch.object(fusion, "project_radial_group", wraps=fusion.project_radial_group) as grouped:
        actual = _step(model)
        grouped.assert_not_called()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "name,path,index",
    [
        ("tece", "blocks.0.interaction.rejector", 6),
        ("tece", _PATHS["tece"][0], 0),
        ("visnet_lsrm", "embed.neighborhood", 4),
        ("visnet_lsrm", "embed.edge_embedding", 2),
        ("visnet_lsrm", _PATHS["visnet_lsrm"][1], 0),
    ],
)
def test_late_hooks_receive_basis(name, path, index):
    model = fusion.compile_layers(_model(name))

    def shift(module, args, kwargs):
        assert not kwargs and args[index].shape == (12, 4)
        values = list(args)
        values[index] = values[index] + 0.25
        return tuple(values), kwargs

    with model.get_submodule(path).register_forward_pre_hook(shift, with_kwargs=True):
        with patch.object(fusion, "project_radial_group", wraps=fusion.project_radial_group) as grouped:
            actual = _step(model)
        grouped.assert_not_called()
        expected = _step(fusion.compile_layers(model, enabled=False))
    torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize(("name", "dtype"), [("tece", torch.float64), ("visnet_lsrm", torch.float32)])
def test_projection_policy_and_edge_budget(name, dtype):
    model = _model(name).to(dtype).eval().requires_grad_(False)
    expected = _step(model)
    fusion.compile_layers(model, policy=FusionPolicy())
    with trace_fusions() as events:
        _step(model)
    event = next(e for e in events if e["workload"]["rule"] == "radial_projection")
    row = dict(event, verified=True, plain_ms=[2.0] * 3, candidate_ms=[1.0] * 3, first_ms=1.0)
    fusion.compile_layers(model, policy=FusionPolicy(dict(format=FORMAT, records=[row])))
    with patch.object(fusion, "project_radial_group", wraps=fusion.project_radial_group) as grouped:
        with md_inference_kernels(edge_limit=3):
            limited = _step(model)
        grouped.assert_not_called()
        full = _step(model)
        grouped.assert_called_once()
    torch.testing.assert_close(limited, expected, rtol=0, atol=0)
    torch.testing.assert_close(full, expected)


def test_rotary_angles_follow_receiver_tiles():
    from enerzyme.models.mp.message import receiver_tiles
    from enerzyme.models.tece import interaction

    model = _model("tece").eval().requires_grad_(False)
    expected = _step(model)
    fusion.compile_layers(model)
    with (
        patch.object(interaction, "use_receiver_tiles", return_value=True),
        patch.object(interaction, "receiver_tiles", partial(receiver_tiles.receiver_tiles, edge_limit=3)),
    ):
        actual = _step(model)
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("name", _PATHS)
def test_compiled_native_fallback(name):
    model = _model(name)
    expected = _step(model)
    fusion.compile_layers(model)
    actual = _step(torch.compile(model, backend="eager"))
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-9)
