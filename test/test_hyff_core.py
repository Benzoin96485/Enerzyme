"""HyFF molecular, periodic, routing and mixed-derivative contracts."""

from pathlib import Path

import pytest
import torch
import yaml

from enerzyme.models.ff import build_model
from enerzyme.models.hyff import VARIANTS, build_params
from enerzyme.models.hyff.common import switch
from enerzyme.models.mp.core import ComposableCore
from enerzyme.models.mp.nn.element_experts import ElementMLP, element_groups


def tiny(preset, **kwargs):
    torch.manual_seed(17)
    params = build_params(preset)
    params.update(
        dim_embedding=12,
        tensor_channels=4,
        edge_channels=4,
        max_Za=8,
        num_rbf=8,
        mlp_hidden=17,
        radial_hidden=12,
        ffn_channels=6,
        readout_hidden=7,
    )
    params.update(kwargs)
    return build_model("hyff", build_params=params, verbose=0).double()


def sample(device="cpu"):
    pos = torch.tensor(
        [[0.0, 0.2, 0.3], [1.1, -0.2, 0.6], [-0.4, 1.3, 0.5], [3.9, 0.7, 0.1]],
        dtype=torch.float64,
        device=device,
        requires_grad=True,
    )
    i, j = torch.where(~torch.eye(len(pos), device=device, dtype=torch.bool))
    return dict(
        Ra=pos,
        Za=i.new_tensor([6, 1, 8, 1]),
        idx_i=i,
        idx_j=j,
        N=[4],
        Q=pos.new_tensor([-1.0]),
        S=pos.new_tensor([1.0]),
        batch_seg=i.new_zeros(4),
    )


@pytest.mark.parametrize("preset", VARIANTS)
def test_feature_force_training_and_reflection(preset):
    model = tiny(preset)
    assert isinstance(model, ComposableCore)
    assert model.head.output_fields == ("atom_feature",)
    data = sample()
    out = model(data)
    spec = model.feature_spec
    assert out["atom_feature"].shape == (4, spec.scalar_width, spec.num_taps)
    (out["Fa"].square().sum() + out["E"].sum()).backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    rot = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64))[0]
    rot[:, 0] *= -torch.linalg.det(rot)
    moved = model.eval()(dict(data, Ra=data["Ra"] @ rot + 2.0))
    torch.testing.assert_close(out["E"], moved["E"], atol=1e-9, rtol=1e-8)
    torch.testing.assert_close(out["Fa"] @ rot, moved["Fa"], atol=1e-9, rtol=1e-8)
    torch.testing.assert_close(out["Fa"].sum(0), torch.zeros(3, dtype=torch.double), atol=1e-10, rtol=0)


@pytest.mark.parametrize("preset", ["presto", "largo", "mol-flash", "mat-pro"])
def test_isolated_atom_and_disjoint_charged_batch(preset):
    model = tiny(preset).eval()
    data = sample()
    single = model(data)
    empty = data["idx_i"][:0]
    isolated = model(dict(Ra=data["Ra"][:1], Za=data["Za"][:1], idx_i=empty, idx_j=empty))
    assert torch.isfinite(isolated["E"]).all()
    assert torch.count_nonzero(isolated["Fa"]) == 0
    pair = model(
        dict(
            data,
            Ra=torch.cat((data["Ra"], data["Ra"][:1])),
            Za=torch.cat((data["Za"], data["Za"][:1])),
            N=[4, 1],
            batch_seg=torch.tensor([0, 0, 0, 0, 1]),
            Q=torch.tensor([-1.0, 0.0]),
            S=torch.tensor([1.0, 0.0]),
        )
    )
    torch.testing.assert_close(pair["E"], torch.cat((single["E"], isolated["E"])))
    torch.testing.assert_close(pair["Fa"][:4], single["Fa"])
    neutral = model(dict(data, Q=None, S=None))
    assert (neutral["E"] - single["E"]).abs().item() > 1.0e-9


@pytest.mark.parametrize("preset", ["vivace", "mat-flash", "mat-pro"])
def test_periodic_offsets_and_force_difference(preset):
    model = tiny(preset).eval()
    data = sample()
    pos = data["Ra"]
    translations = torch.zeros_like(pos)
    translations[2, 0] = 9.0
    offsets = translations[data["idx_i"]] - translations[data["idx_j"]]
    out = model(dict(data, Ra=pos + translations, offsets=offsets))
    base = model(data)
    torch.testing.assert_close(out["E"], base["E"])
    torch.testing.assert_close(out["Fa"], base["Fa"])
    eps = 1.0e-5
    shift = torch.zeros_like(pos)
    shift[1, 0] = eps
    delta = model(dict(data, Ra=pos + shift))["E"] - model(dict(data, Ra=pos - shift))["E"]
    torch.testing.assert_close(out["Fa"][1, 0], -delta.sum() / (2 * eps), atol=2e-9, rtol=2e-5)


@pytest.mark.parametrize("preset", ["andante", "mol-flash"])
def test_layer_pruning_matches_full_graph(preset):
    full = tiny(preset, prune_edges=False)
    pruned = tiny(preset, prune_edges=True)
    pruned.load_state_dict(full.state_dict())
    data = sample()
    a, b = full(data), pruned(data)
    for field in ("E", "Fa", "atom_feature"):
        torch.testing.assert_close(a[field], b[field])
    for model, out in ((full, a), (pruned, b)):
        out["Fa"].square().sum().backward()
    for left, right in zip(full.parameters(), pruned.parameters()):
        torch.testing.assert_close(left.grad, right.grad)


def test_element_routing_matches_individual_experts():
    bank = ElementMLP(4, 7, 8, 9).double()
    z = torch.tensor([2, 0, 3, 2, 0])
    x = torch.randn(5, 7, dtype=torch.float64)
    result = bank(x, element_groups(z))
    expected = []
    for row, k in zip(x, z):
        y = torch.nn.functional.silu(bank.first[k] @ row + bank.bias[k])
        expected.append(bank.second[k] @ y + bank.bias_out[k])
    torch.testing.assert_close(result, torch.stack(expected))
    result.sum().backward()
    assert torch.count_nonzero(bank.first.grad[1]) == 0


def test_yaml_and_controls():
    file = Path(__file__).parents[1] / "enerzyme/config/hyff_layers_example.yaml"
    cfg = yaml.safe_load(file.read_text())["Modelhub"]["internal_FFs"]["FF01"]
    model = build_model(cfg["architecture"], cfg["layers"], cfg["build_params"], verbose=0)
    assert model.double()(sample())["atom_feature"].shape == (4, 82, 1)
    assert model.blocks[0].expert.first.shape[0] == 4
    with pytest.raises(ValueError, match="atomic_numbers"):
        tiny("presto", atomic_numbers=[1, 1])
    with pytest.raises(ValueError, match="atomic_numbers"):
        tiny("presto", atomic_numbers=[1, 6])(sample())
    with pytest.raises(ValueError, match="cutoff"):
        tiny("mol-flash", cutoff_sr=4.0)
    with pytest.raises(ValueError, match="mmax"):
        tiny("mat-pro", lmax=1, mmax=2)


@pytest.mark.parametrize("c3", [True, False])
def test_switch_endpoints(c3):
    d = torch.tensor([3.0, 4.0], dtype=torch.float64, requires_grad=True)
    y = switch(d, 4.0, 1.0, c3)
    torch.testing.assert_close(y, d.new_tensor([1.0, 0.0]))
    for _ in range(3 if c3 else 2):
        y = torch.autograd.grad(y.sum(), d, create_graph=True)[0]
        torch.testing.assert_close(y, torch.zeros_like(d))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Graph replay")
@pytest.mark.parametrize("preset", ["presto", "mol-flash", "largo"])
def test_replay_crosses_cutoffs(preset):
    from enerzyme.models.hyff.inference import FixedGraph

    model = tiny(preset).cuda().eval()
    data = sample("cuda")
    captured = FixedGraph(model, data)
    for scale in (1.0, 0.96, 1.8, 0.6):
        pos = scale * data["Ra"]
        energy, forces = captured(pos)
        result = model(dict(data, Ra=pos))
        torch.testing.assert_close(result["E"], energy)
        torch.testing.assert_close(result["Fa"], forces)


@pytest.mark.parametrize("lmax", range(6))
def test_antipodal_product_matches_full_quadrature(lmax):
    from enerzyme.models.hyff.pro import grid_product, quadrature
    from enerzyme.models.mp.basis.angular import spherical_harmonics
    from enerzyme.models.mp.equivariant.s2.lebedev import load_lebedev_rule, resolve_lebedev_precision

    points, weights = load_lebedev_rule(resolve_lebedev_precision(lmax))
    y = spherical_harmonics(torch.from_numpy(points), lmax, layout="e3nn", normalization="component")
    x = torch.randn(3, (lmax + 1) ** 2, 8, dtype=torch.double)
    shift = torch.randn(3, 4, dtype=torch.double)
    a, b = (y @ x).chunk(2, -1)
    expected = (y.T * torch.from_numpy(weights)) @ (a * (b + shift[:, None]))
    even, odd, weights, restore = quadrature(lmax)
    assert 2 * len(weights) == len(points)
    result = grid_product(x, shift, (even, odd, weights, restore.argsort(), restore))
    torch.testing.assert_close(result, expected, atol=1e-11, rtol=1e-11)


def test_repeated_flash_radius_has_independent_switches():
    model = tiny("mol-flash", layer_cutoffs=[3.0, 3.0, 3.0, 5.0]).eval()
    data = sample()
    pos = data["Ra"].detach().clone()
    pos[-1] = pos[0] + pos.new_tensor([2.7, 0.0, 0.0])
    data["Ra"] = pos.requires_grad_()
    observed = []

    def record(module, args, out):
        # Coordination is the last pair of invariant inputs to each expert.
        observed.append(args[0][:, -2].detach())

    for block in model.blocks[:3]:
        block.expert.register_forward_hook(record)
    model(data)
    assert observed[0][0] > observed[1][0] > observed[2][0]
