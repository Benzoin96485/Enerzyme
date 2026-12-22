"""Sparse coupling tables, their live bindings and independent product rules."""

import pytest
import torch
from e3nn import o3

from enerzyme.models import layers as L
from enerzyme.models.freecg.cg import GroupSparseCG
from enerzyme.models.grace.readout import _power
from enerzyme.models.mp.equivariant.e3nn.channel_product import ChannelTensorProduct, WeightedSphericalChannels
from enerzyme.models.mp.equivariant.product_ladder import SparseCGProduct
from enerzyme.models.mp.recipe import analyze_symmetry, require_gradient_consistency, require_symmetry
from .test_recipe_moment_paths import _potential
from .test_recipe_product_paths import _compare_responses


@pytest.mark.parametrize("backend", ["native", "recipe", "inline"])
@pytest.mark.parametrize("name", ["allegro", "grace", "freecg"])
def test_sparse_paths(name, backend):
    model = _potential(name, backend)
    state = torch.get_rng_state()
    report = analyze_symmetry(model)
    assert torch.equal(torch.get_rng_state(), state)
    require_gradient_consistency(report)
    require_symmetry(report, "E(3)", "permutation")
    ad, graph = report["derivatives"], report["values"]
    active = ad["coordinate_activity"]
    assert set(ad["force_equivariance"].values()) == {"certified"}
    assert ad["continuity"]["status"] == "unknown"

    def nodes(kind):
        found = [key for key in active if graph[key]["operation"] == kind]
        assert found
        return found

    product = dict(allegro="channel_product", grace="sparse_cg", freecg="group_sparse_cg")[name]
    for key in nodes(product):
        sources = graph[key]["inputs"]
        assert len(sources) == 2 and all(active[k] == "tracked" for k in sources)
    if name == "allegro":
        edge = graph[nodes("EdgeEnergyReduceLayer")[0]]
        assert edge["layout_inputs"] == ["input.Za"]
        assert [active[k] for k in edge["inputs"]] == ["tracked", "discrete"]
        assert edge["inputs"][1].endswith("." + edge["literal"]["center"])
        assert all(active[k] == "tracked" for k in nodes("weighted_channels"))
    elif name == "grace":
        assert any(len(set(graph[k]["inputs"])) == 1 for k in nodes(product))
        for key in nodes("species_linear"):
            x, species = graph[key]["inputs"]
            assert active[x] == "tracked" and species == "input.Za" and active[species] != "tracked"
        assert nodes("GRACERadialLayer")[0] in ad["continuity"]["sites"]
    else:
        assert all(active[k] == "tracked" for k in nodes("roll_channels"))


@pytest.mark.parametrize("backend", ["recipe", "inline"])
@pytest.mark.parametrize("name", ["allegro", "grace", "freecg"])
def test_live_coupling_mutations(name, backend):
    model = _potential(name, backend)
    kind = dict(allegro=WeightedSphericalChannels, grace=SparseCGProduct, freecg=GroupSparseCG)[name]
    module = next(m for m in model.modules() if type(m) is kind)
    if name == "allegro":
        module.component_slices = module.component_slices[::-1]
    elif name == "grace":
        module.cg_1.flatten()[0] += 1
    else:
        table = next(t for key, t in module.tp.named_buffers() if "_w3j_" in key)
        table.view(-1)[0] += 1
    report = analyze_symmetry(model)
    assert report["unsupported"]
    with pytest.raises(ValueError):
        require_gradient_consistency(report)


def test_live_group_roll_and_readout():
    model = _potential("freecg", "recipe")
    next(m for m in model.modules() if type(m) is GroupSparseCG).offset += 1
    assert "roll" in analyze_symmetry(model)["unsupported"]
    model = _potential("grace", "inline")
    next(m for m in model.modules() if type(m) is L.GRACEEnergyReadout).mlp[0] = torch.nn.Identity()
    with pytest.raises(ValueError):
        require_gradient_consistency(analyze_symmetry(model))


def test_signed_fractional_density_is_only_branchwise():
    report = analyze_symmetry(_potential("grace_fs", "inline"))
    require_gradient_consistency(report)
    sites = report["derivatives"]["continuity"]["sites"]
    head = next(report["values"][k]["literal"] for k in sites
                if report["values"][k]["operation"] == "GRACEEnergyReadout")
    eps = head["epsilon"]
    power = next(n for n in head["exponents"] if not n.is_integer())
    x = torch.tensor([-eps / 2, 0., eps / 2], dtype=torch.double)
    torch.testing.assert_close(_power(x, power, eps), x.sign() * eps**power, rtol=1.e-14, atol=0.)


def _inputs(*shape):
    return torch.randn(*shape, dtype=torch.double, requires_grad=True)


@pytest.mark.parametrize("individual", [True, False])
def test_weighted_lift_scatter_and_edge_readout(individual):
    torch.manual_seed(78)
    module = WeightedSphericalChannels("0e+1o", 2, individual)
    y, w = _inputs(4, 4), _inputs(4, module.weight_numel)
    weights = w.reshape(4, 2, -1)
    lift = torch.cat((weights[..., 0] * y[:, :1],
                      (weights[..., -1:] * y[:, None, 1:]).flatten(1)), dim=1)
    idx = torch.tensor([1, 0, 1, 1])
    summed = torch.stack((lift[1], lift[0] + lift[2] + lift[3], torch.zeros_like(lift[0])))
    _compare_responses(summed, module(y, w, idx, 3), (y, w))
    reduce = L.EdgeEnergyReduceLayer(avg_num_neighbors=3., pair_symmetry=individual)
    result = reduce.get_output(lift, idx, torch.tensor([6, 1, 8]))["Ea"]
    _compare_responses(summed / (6. if individual else 3.)**.5, result, (y, w))


@pytest.mark.parametrize("individual", [True, False])
def test_channel_product_responses(individual):
    torch.manual_seed(79)
    layer = ChannelTensorProduct("0e+1o", "0e+1o", "0e+1o", 2, individual).double()
    weight = layer.tp.weight if individual else layer.path_weight
    scales = weight.reshape(layer.num_paths, -1).expand(-1, 2)
    left, right = [_inputs(3, 2, 1), _inputs(3, 2, 3)], [_inputs(3, 2, 1), _inputs(3, 2, 3)]
    expected = [0, 0]
    for s, (i, j, k) in zip(scales, [(0, 0, 0), (1, 1, 0), (0, 1, 1), (1, 0, 1)], strict=True):
        cg = o3.wigner_3j(i, j, k, dtype=torch.double) * (2 * k + 1)**.5
        expected[k] += torch.einsum("nci,ncj,ijk,c->nck", left[i], right[j], cg, s)

    def pack(data):
        return torch.cat([block.flatten(1) for block in data], 1)

    _compare_responses(pack(expected), layer(pack(left), pack(right)), (*left, *right, weight))


@pytest.mark.parametrize("alias", [True, False])
@pytest.mark.parametrize("share", [True, False])
def test_tower_product_responses(alias, share):
    torch.manual_seed(80)
    layer = SparseCGProduct(2, 2, 2, 2).double()
    left = [_inputs(2, 2, 2 * degree + 1) for degree in range(3)]
    right = left if alias else [_inputs(*v.shape) for v in left]
    expected = [0, 0, 0]
    for p, (i, j, k) in enumerate(layer.paths):
        cg = o3.wigner_3j(i, j, k, dtype=torch.double)
        term = torch.einsum("nci,ncj,ijk->nck", left[i], right[j], cg)
        expected[k] += term * layer.path_weight[p] * layer.path_norm[p]
    actual = layer(left, right, fold_exchange=alias, share_pairs=share)
    variables = left if alias else left + right
    _compare_responses(torch.cat(expected, -1), torch.cat(actual, -1), (*variables, layer.path_weight))


def test_grouped_product_responses():
    torch.manual_seed(81)
    layer = GroupSparseCG(4, 2).double()
    x, y = _inputs(3, 8, 4), _inputs(3, 8, 4)
    groups = []
    for g in range(2):
        left, right = (t[..., 2*g:2*g+2].split([3, 5], dim=1) for t in (x, y))
        output = [0, 0]
        weights = layer.tp_weight[g].reshape(-1, 2, 2, 2)
        for path, w in zip(layer.tp.instructions, weights, strict=True):
            i, j, k = path.i_in1, path.i_in2, path.i_out
            cg = o3.wigner_3j(i + 1, j + 1, k + 1, dtype=torch.double).float().double()
            output[k] += path.path_weight * torch.einsum("niu,njv,ijk,uvw->nkw", left[i], right[j], cg, w)
        groups.append(torch.cat(output, dim=1))
    expected = torch.cat(groups, dim=-1).roll(layer.offset, -1)
    _compare_responses(expected, layer(x, y), (x, y, layer.tp_weight))
