"""Coordinate responses for Cartesian densities, path sums, and long-range fields."""

from itertools import product

import pytest
import torch
from torch import nn

from enerzyme.models import layers as L
from enerzyme.models.layers.electrostatics import CHARGE_BALANCE_EPS, neutral_charge_equilibration
from enerzyme.models.mp.basis.cartesian import multi_indices
from enerzyme.models.mp.equivariant.body_order import InvariantSymmetrizer
from enerzyme.models.mp.nn.norm import DensityNormalize
from enerzyme.models.mp.nonlocal_.pima import apply_multipoles, prepare_multipoles
from enerzyme.models.mp.ops.powers import packed_power_density
from enerzyme.models.mp.recipe import analyze_symmetry, require_gradient_consistency, require_symmetry
from enerzyme.models.mp.recipe.cartesian_moments import _PackedPathMix, contract
from enerzyme.models.mp.recipe.cartesian_symmetry import check_inline
from enerzyme.models.mp.recipe.ir import check_recipe
from enerzyme.models.mp.recipe.rules import matches
from enerzyme.models.reann.density import packed_power_tables
from ..certification.test_model_symmetry import _model
from .test_recipe_product_paths import _compare_responses


@pytest.mark.parametrize("backend", ["native", "recipe"])
@pytest.mark.parametrize("mode", ["damped", "uniform_prior"])
def test_tensor_charge_policy_survives_audit(backend, mode):
    model = _model("tensornet2", backend, charge_balance=mode).eval()
    report = analyze_symmetry(model)
    require_gradient_consistency(report)
    require_symmetry(report, "E(3)", "permutation")
    ad = report["derivatives"]
    taps = [k for k, v in report["values"].items() if v["operation"] == "equilibrate_charge"]
    assert taps
    for key in taps:
        assert report["values"][key]["literal"] == {"epsilon": CHARGE_BALANCE_EPS, "mode": mode}
        assert key not in ad["continuity"]["sites"]
    model.embed.charge_head.charge_balance = "legacy"
    with pytest.raises(ValueError, match="charge_balance"):
        require_gradient_consistency(analyze_symmetry(model))


@pytest.mark.parametrize("backend", ["native", "recipe", "inline"])
@pytest.mark.parametrize("name", ["reann", "equireann", "cace", "camp", "tensornet2", "visnet_pima"])
def test_cartesian_and_field_paths(name, backend):
    model = _model(name, backend).eval()
    before = torch.get_rng_state()
    report = analyze_symmetry(model)
    assert torch.equal(torch.get_rng_state(), before)
    require_gradient_consistency(report)
    require_symmetry(report, "E(3)", "permutation")
    ad, graph = report["derivatives"], report["values"]
    active = ad["coordinate_activity"]
    assert ad["continuity"]["status"] == "unknown"
    sites = ad["continuity"]["sites"]

    def nodes(op):
        keys = [key for key in active if graph[key]["operation"] == op]
        assert keys
        return keys

    if name in ("reann", "equireann", "cace"):
        for key in nodes("shell_filter" if name == "cace" else "power_filter"):
            assert active[key] == "fixed" and graph[key]["inputs"] == []
            assert [active[x] for x in graph[key]["layout_inputs"]] == ["tracked"]
        for key in nodes("density_invariants" if name == "cace" else "power_norm"):
            assert active[key] == "tracked"
    elif name == "camp":
        key, = nodes("CAMPRadialLayer")
        assert key in sites and graph[key]["literal"]["window_before_projection"]
        assert all(active[x] == "tracked" for x in nodes("cartesian_path_mix"))
    elif name == "tensornet2":
        for key in nodes("equilibrate_charge"):
            assert graph[key]["literal"] == {"epsilon": CHARGE_BALANCE_EPS, "fallback": "uniform"}
            assert key in sites
        key, = nodes("WeightedCoulombEnergyLayer")
        assert set(graph[key]["inputs"]) == {"input.Ra", "input.batch_seg", "Core.charge_channels"}
        layer = next(m for m in model.modules() if type(m) is L.WeightedCoulombEnergyLayer)
        layer.pairs = "directed"
        directed = analyze_symmetry(model)
        require_gradient_consistency(directed)
        assert set(directed["values"][key]["inputs"]) == {
            "input.idx_i", "input.idx_j", "pre_sequence[0].Dij", "Core.charge_channels"}
        layer.layer_weights = [0.]
        with pytest.raises(ValueError, match="nonzero weight sum"):
            require_gradient_consistency(analyze_symmetry(model))
    else:
        kernel, = nodes("multipole_kernel")
        selection, vector = graph[kernel]["inputs"]
        assert selection in sites and active[selection] == "discrete"
        assert active[vector] == active[kernel] == "tracked"
        for key in nodes("multipole_field"):
            operator = graph[key]["inputs"][1]
            assert graph[operator]["inputs"] == [kernel]


@pytest.mark.parametrize("backend", ["native", "recipe", "inline"])
def test_corrupt_cartesian_maps_are_rejected(backend):
    model = _model("cace", backend)
    symmetrizer = next(m for m in model.modules() if type(m) is InvariantSymmetrizer)
    symmetrizer.prefactor_2[0] += 1e-6
    bad = analyze_symmetry(model)
    with pytest.raises(ValueError, match="prefactor_2"):
        require_symmetry(bad, "rotation")
    with pytest.raises(ValueError, match="prefactor_2"):
        require_gradient_consistency(bad)
    model = _model("equireann", backend)
    if backend == "inline":
        # The ordinary inline plan uses the ordered product. Only the
        # optional compression rewrite reads the multinomial counts.
        _, programs = check_recipe(model.recipe_spec)
        program = programs["orbital"]
        packed = next(edit.apply(program) for rule, edit in matches(program, True, algebra=True)
                      if rule.name == "symmetric_powers")
        check_inline(packed, model.blocks[0].fn)
        model.blocks[0].fn.op_powers.counts[1] += 1
        require_gradient_consistency(analyze_symmetry(model))
        with pytest.raises(ValueError, match="counts"):
            check_inline(packed, model.blocks[0].fn)
        model.blocks[0].fn.op_powers.degree += 1
    else:
        model.embed.multiplicities[1] += 1
    with pytest.raises(ValueError, match="multiplicities|powers"):
        require_gradient_consistency(analyze_symmetry(model))
    model = _model("camp", backend)
    radial = next(m for m in model.modules() if type(m) is L.CAMPRadialLayer)
    radial.banks[0].paths[0][0] = nn.Softmax(dim=0)
    with pytest.raises(ValueError):
        require_gradient_consistency(analyze_symmetry(model))


def test_cached_tempered_activation_cannot_hide_a_detach():
    model = _model("reann", "native")
    activation = model.blocks[0].shared.blocks[0][0].activation
    activation._activation_fn = lambda x: x.detach()
    with pytest.raises(ValueError):
        require_gradient_consistency(analyze_symmetry(model))


def test_multipole_spec_must_describe_the_live_operator():
    model = _model("visnet_pima", "inline")
    geometry = model.embed.geometry
    geometry.multipoles = dict(geometry.multipoles, cutoff=2.)
    with pytest.raises(ValueError, match="multipole geometry"):
        require_gradient_consistency(analyze_symmetry(model))
    model = _model("visnet_pima", "recipe", pima_backend="sparse", pima_charge_charge=True, pima_switch_width=2.)
    report = analyze_symmetry(model)
    require_gradient_consistency(report)
    kernel = report["values"]["geometry.multipoles"]
    assert kernel["port"]["irrep"] == "multipole:4"
    assert kernel["literal"]["backend"] == "sparse"
    assert kernel["literal"]["switch_width"] == 2.
    model.blocks[-1].switch_width = 0.
    with pytest.raises(ValueError, match="multipole response"):
        require_gradient_consistency(analyze_symmetry(model))
    model.blocks[-1].switch_width = 2.
    model.blocks[-1].input_fields = ("idx_j", "idx_i", "vij_lr")
    with pytest.raises(ValueError):
        require_gradient_consistency(analyze_symmetry(model))


@pytest.mark.parametrize("backend", ["native", "recipe", "inline"])
def test_post_projection_switch_is_c2_at_cutoff(backend):
    model = _model("camp", backend).eval()
    radial = next(m for m in model.modules() if type(m) is L.CAMPRadialLayer)
    radial.switch_width = 1.
    report = analyze_symmetry(model)
    require_gradient_consistency(report)
    terms = [v for v in report["values"].values() if v["operation"] == "CAMPRadialLayer"]
    assert terms[0]["literal"]["switch_width"] == 1.
    r = torch.tensor([radial.cutoff_sr - d for d in (2., 1., .5, 0.)], dtype=torch.double, requires_grad=True)
    args = (torch.tensor([6, 8]), r, torch.zeros(4, dtype=torch.long), torch.ones(4, dtype=torch.long))
    gates = radial.get_rbf(*args)
    radial.switch_width = 0.
    reference = radial.get_rbf(*args).detach()
    assert reference[-1].norm() > 0.
    reference[2] *= .5
    reference[3] = 0.
    torch.testing.assert_close(gates, reference)
    slope, = torch.autograd.grad(gates.sum(), r, create_graph=True)
    curvature, = torch.autograd.grad(slope.sum(), r)
    assert slope[-1] == 0 and curvature[-1] == 0


@pytest.mark.parametrize("width", [-1., 6., float("inf"), float("nan"), True, "1."])
def test_invalid_switch_width(width):
    from enerzyme.models.mp.nonlocal_.pima import PIMABlock

    with pytest.raises(ValueError, match="switch_width"):
        L.CAMPRadialLayer(4, 8, 5., path_counts=[1], switch_width=width)
    with pytest.raises(ValueError, match="switch_width"):
        PIMABlock(4, 1, 5., switch_width=width)


def test_zero_window_does_not_erase_biased_path_projections():
    model = _model("camp", "recipe")
    radial = next(m for m in model.modules() if type(m) is L.CAMPRadialLayer)
    r = torch.tensor([radial.cutoff_sr], dtype=torch.float64)
    bank = radial.banks[0]
    assert not bank.radial.expand_distances(r).any()
    with torch.no_grad():
        bank.paths[0][-1].weight.zero_()
        bank.paths[0][-1].bias.fill_(1.)
    out = radial.get_rbf(torch.tensor([6, 8]), r, torch.tensor([0]), torch.tensor([1]))
    assert (out[0, :radial.dim_embedding] == 1.).all()


def test_density_divisor_only_replaces_exact_zero():
    norm = DensityNormalize(alpha=1., beta=-1.).double()
    x = torch.ones(3, 2, dtype=torch.float64, requires_grad=True)
    d = x.new_tensor([[1.], [1. + 2**-34], [.9]], requires_grad=True)
    y = norm(x, d)
    torch.testing.assert_close(y[0], x[0] / 1e-9)
    torch.testing.assert_close(y[1], -x[1] * 2**34)
    dd, = torch.autograd.grad(y.sum(), d)
    assert dd[0] == 0
    torch.testing.assert_close(dd[1:], 2 / (1 - d[1:]).square())


def test_packed_orbital_norm_matches_every_ordered_component():
    torch.manual_seed(91)
    v = torch.randn(5, 3, dtype=torch.double, requires_grad=True)
    radial = torch.randn(5, 2, dtype=torch.double, requires_grad=True)
    weights = torch.randn(4, 2, 3, dtype=torch.double, requires_grad=True)
    i = torch.tensor([0, 0, 1, 1, 0])
    parts, norms = [], []
    for degree, matrix in enumerate(weights):
        powers = torch.stack([v[:, axes].prod(-1) for axes in product(range(3), repeat=degree)], 1)
        edges = powers.unsqueeze(-1) * radial[:, None]
        psi = edges.new_zeros(2, powers.size(1), 2).index_add(0, i, edges)
        parts.append(psi)
        norms.append((psi @ matrix).square().sum(1))
    index, counts, shells = packed_power_tables(3)
    selected = torch.cat(parts, 1)[:, index] * counts.double().sqrt()[None, :, None]
    out = packed_power_density(selected, weights, shells)
    _compare_responses(sum(norms), out, (v, radial, weights))


def test_density_polynomials_against_full_tensors_through_order_four():
    torch.manual_seed(85)
    indices = list(multi_indices(3))
    density = torch.randn(2, 2, len(indices), 3, dtype=torch.double, requires_grad=True)
    flat = density.transpose(2, 3).reshape(-1, len(indices))

    def moment(degree):
        lookup = [indices.index(tuple(axes.count(k) for k in range(3))) for axes in product(range(3), repeat=degree)]
        return flat[:, lookup].reshape(len(flat), *([3] * degree))

    a, b, c = map(moment, (1, 2, 3))
    columns = [flat[:, 0], *(t.flatten(1).square().sum(1) for t in (a, b, c)),
               torch.einsum("bi,bj,bij->b", a, a, b), torch.einsum("bi,bjk,bijk->b", a, b, c),
               torch.einsum("bi,bjk,bil,bjkl->b", a, b, b, c)]
    expected = torch.stack(columns, 1).view(2, 2, 3, -1).transpose(2, 3)
    _compare_responses(expected, InvariantSymmetrizer(3, 4).double()(density), (density,))


def test_partial_contraction_repeated_paths_accumulate_both_pullbacks():
    torch.manual_seed(14)
    a = torch.randn(5, 3, 2, dtype=torch.double, requires_grad=True)
    b = torch.randn(5, 3, 3, 2, dtype=torch.double, requires_grad=True)
    mix = _PackedPathMix(2, 2).double()
    first = contract(a, b.flatten(1, 2), 1, 2)
    second = contract(a, b.transpose(1, 2).flatten(1, 2), 1, 2)
    actual = mix(torch.cat([first, second], -1))
    ref = torch.einsum("eic,eijc->ejc", a, b * mix.weight[0] + b.transpose(1, 2) * mix.weight[1])
    _compare_responses(ref, actual, (a, b, mix.weight))


def test_charge_balance_response_and_zero_sum_switch():
    q = torch.tensor([.1, -.4], dtype=torch.double)
    w = q.new_tensor([2.e-6, 1.e-6])
    dq, dw = q.new_tensor([.7, .3]), q.new_tensor([.2, -.4])
    target = q.new_ones(2)
    deficit, denom = 1 - q.sum(), w.sum() + CHARGE_BALANCE_EPS
    value, response = torch.autograd.functional.jvp(
        lambda x, y: neutral_charge_equilibration(x, y, target), (q, w), (dq, dw))
    torch.testing.assert_close(1 - value.sum(), deficit * CHARGE_BALANCE_EPS / denom)
    torch.testing.assert_close(response, dq + (dw * deficit - w * dq.sum()) / denom
                               - w * deficit * dw.sum() / denom.square())
    zero = torch.zeros_like(q)
    torch.testing.assert_close(neutral_charge_equilibration(zero, zero, target), target / 2)
    assert neutral_charge_equilibration(zero, w * 1e-10, target).sum() < 1e-9


@pytest.mark.parametrize("reaction", [False, True])
def test_weighted_coulomb_directed_and_unordered_charge_responses(reaction):
    r = torch.tensor([[1.2, .3, .1], [-.8, .4, .2]], dtype=torch.double, requires_grad=True)
    q = r.new_tensor([[.3, .2, .4, -.7], [-.8, .6, -.1, .1]], requires_grad=True)
    dist = (r[0] - r[1]).norm()
    options = dict(layer_weights=[1., 3.], damping_cutoff=4., cutoff=6., epsilon_solvent=2.,
                   reaction_field=reaction, Hartree_in_E=1., Bohr_in_R=2.)
    # Each directed edge gets half the pair energy. Expand the stage weights by hand.
    kernel = 1 / dist
    if reaction:
        kernel = kernel + dist**2 / (5 * 6**3) - 6 / (5 * 6)
    pair = kernel * (1 - torch.exp(-dist**2 / (16 - dist**2)))
    expected = (pair * (q[0] * q[1] * q.new_tensor([1, 1, 3, 3])).sum() / 8).expand(2)
    layer = L.WeightedCoulombEnergyLayer(**options)
    _compare_responses(expected, layer.get_E_coul_a(r, q), (r, q))
    layer = L.WeightedCoulombEnergyLayer(pairs="directed", **options)
    edges = dict(idx_i=torch.tensor([0, 1]), idx_j=torch.tensor([1, 0]), Dij_lr=dist.expand(2))
    _compare_responses(expected, layer.get_E_coul_a(r, q, **edges), (r, q))


@pytest.mark.parametrize("charges", [False, True])
@pytest.mark.parametrize("backend", ["dense", "sparse"])
def test_multipole_geometry_and_source_responses(charges, backend):
    # Two images of the same directed pair, a reverse edge, a self pair, and an excluded pair.
    torch.manual_seed(16)
    i, j = torch.tensor([0, 0, 1, 0, 1]), torch.tensor([1, 1, 0, 0, 0])
    v = torch.tensor([[.4, -.5, .7], [.7, .1, .2], [-.4, .5, -.7], [0., 0., 0.], [4., 0., 0.]],
                     dtype=torch.double, requires_grad=True)
    m = torch.randn(2, 3 + int(charges), 2, dtype=v.dtype, requires_grad=True)
    operator, left, right = prepare_multipoles(i, j, v, 2, v.dtype, 3., charges, backend)
    out = apply_multipoles(m, operator, left, right)
    # Reference directly in terms of the displacement, without constructing kernel blocks.
    r = v[:3].norm(dim=1)[:, None, None]
    d = v[:3, :, None]
    mu = m[j[:3], -3:]
    dot = (d * mu).sum(1, keepdim=True)
    vector = mu / r**3 - 3 * dot * d / r**5
    if charges:
        q = m[j[:3], :1]
        vector = torch.cat([q / r + dot / r**3, vector - q * d / r**3], 1)
    _compare_responses(torch.zeros_like(m).index_add(0, i[:3], vector), out, (v, m))
    detached = apply_multipoles(m, operator.detach(), left, right)
    torch.testing.assert_close(detached, out)
    assert torch.autograd.grad(detached.sum(), v, allow_unused=True)[0] is None
    dv, = torch.autograd.grad(out.sum(), v)
    assert dv[:3].norm() > 0 and not dv[3:].any()
