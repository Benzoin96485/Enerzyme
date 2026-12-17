"""Schema and execution contracts for independent local and nonlocal operators."""

import json
from pathlib import Path

import pytest
import torch

from enerzyme.models.mp.basis.angular import RealSphericalHarmonics
from enerzyme.models.mp.basis.envelope import polynomial_transition
from enerzyme.models.mp.equivariant import L0Contraction
from enerzyme.models.mp.recipe import build_recipe, check_recipe, load_recipe


CONFIG = Path(__file__).resolve().parents[1] / "enerzyme/config"


@pytest.mark.parametrize("name", ["so3krates", "so3lr", "efa", "so3lr_efa"])
def test_spherical_schema(name):
    jsonschema = pytest.importorskip("jsonschema")
    ff = load_recipe(CONFIG / f"recipe_{name}.yaml")["Modelhub"]["internal_FFs"]["FF01"]
    p = ff["build_params"]
    spec = dict(p["recipe"], channels=p["dim_embedding"], num_rbf=p["num_rbf"], cutoff=p["cutoff_sr"])
    jsonschema.validate(spec, json.loads((CONFIG / "recipes/recipe.schema.json").read_text()))
    check_recipe(spec)


def _spec(ops, returns, **kwargs):
    return dict(
        schema=2,
        channels=3,
        num_rbf=4,
        cutoff=3.0,
        edge_convention="receiver_i",
        vectors=False,
        blocks={"update": dict(ops=ops, returns=returns)},
        schedule=["update"],
        **kwargs,
    )


def _sphc(**kwargs):
    return dict({"degrees": [2, 1, 2], "edge_sign": 1, "init": "weighted_sum"}, **kwargs)


def test_coordinate_names_remain_available_without_sphc():
    # Existing recipes may already use "sh" for a scalar expansion.
    spec = _spec([["chi", "sum_receiver", "sh"]], ["chi"], radial_inputs=[dict(name="sh", width=3)])
    core = build_recipe(spec)
    assert not core.requires.vectors
    assert core.requires.fields == ("recipe_sh",)
    out = core.get_output(
        atom_embedding=torch.zeros(2, 3),
        idx_i_sr=torch.tensor([0]),
        idx_j_sr=torch.tensor([1]),
        Dij_sr=torch.ones(1),
        rbf=torch.zeros(1, 4),
        recipe_sh=torch.ones(1, 3),
    )
    torch.testing.assert_close(out["atom_feature"], torch.tensor([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]]))


@pytest.mark.parametrize("sign", [-1, 1])
def test_weighted_initial_state_preserves_degree_order_and_multiplicity(sign):
    # No explicit "sh" read in the block. The embedding still needs edge vectors.
    spec = _spec(
        [["y", "sphc_gate", "chi", "x"], ["inv", "sphc_invariants", "y"]],
        {"chi": "y", "x": "inv"},
        sphc=_sphc(edge_sign=sign),
        window_kind="phys",
    )
    core = build_recipe(spec).double()
    i, j = torch.tensor([0, 0, 1]), torch.tensor([1, 2, 2])
    x = torch.arange(9, dtype=torch.double).reshape(3, 3) / 7
    vec = torch.tensor([[1, 0, 0], [0, 1, 1], [1, 2, 0]], dtype=torch.double, requires_grad=True)
    d = vec.norm(dim=-1)
    out = core.get_output(atom_embedding=x, idx_i_sr=i, idx_j_sr=j, vij_sr=vec, Dij_sr=d, rbf=x.new_zeros(3, 4))
    degrees = [2, 1, 2]
    sh = RealSphericalHarmonics(degrees)(sign * vec)
    initial = x.new_zeros(3, 13).index_add(0, i, polynomial_transition(vec.norm(dim=-1), 3.0)[:, None] * sh)
    expected = torch.cat([value * gate for value, gate in zip(initial.split([5, 3, 5], -1), x.split(1, -1))], -1)
    scalar = L0Contraction(degrees).double()(expected)
    torch.testing.assert_close(out["atom_sphere_feature"], expected)
    torch.testing.assert_close(out["atom_feature"], scalar)
    torch.testing.assert_close(
        torch.autograd.grad(out["atom_feature"].sum(), vec)[0], torch.autograd.grad(scalar.sum(), vec)[0]
    )


def test_nonlocal_recipe_without_spherical_features_or_edges():
    spec = _spec(
        [
            ["q", "linear_no_bias", "x", 4],
            ["k", "linear_no_bias", "x", 4],
            ["y", "euclidean_attention", "q", "k", "x", {"lebedev_num": 6, "max_frequency": 2.0}],
        ],
        ["y"],
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(4)
        core = build_recipe(spec).double()
        x = torch.randn(5, 3, dtype=torch.double, requires_grad=True)
        pos = torch.randn_like(x, requires_grad=True)
    batch = torch.tensor([0, 1, 0, 0, 1])
    empty = torch.empty(0, dtype=torch.long)

    def run(features, coordinates, ids, counts):
        return core.get_output(
            atom_embedding=features,
            idx_i_sr=empty,
            idx_j_sr=empty,
            Dij_sr=x.new_empty(0),
            rbf=x.new_empty(0, 4),
            Ra=coordinates,
            batch_seg=ids,
            N=counts,
        )["atom_feature"]

    selected = batch == 0
    a = run(x, pos, batch, [3, 2])[selected]
    b = run(x[selected], pos[selected] + 15.0, batch[selected], [3])
    torch.testing.assert_close(a, b)
    for grad in torch.autograd.grad(a.square().sum(), (x, pos)):
        assert grad[selected].norm() > 0
        assert torch.count_nonzero(grad[~selected]) == 0


@pytest.mark.parametrize(
    ("options", "reason"),
    [
        (dict(sphc=_sphc(degrees=[])), "degrees"),
        (dict(sphc=_sphc(degrees=[1, True])), "degrees"),
        (dict(sphc=_sphc(degrees=[5])), "degrees"),
        (dict(sphc=_sphc(init="constant")), "init"),
        (dict(sphc=_sphc(edge_sign=True)), "edge_sign"),
        (dict(sphc=_sphc(), sphere={}), "layout"),
        (dict(window_kind="unknown"), "window_kind"),
        (dict(window_kind="phys", window_exponent=5), "window_exponent"),
        (dict(sphc=_sphc(), radial_inputs=[dict(name="chi", width=1)]), "unique radial"),
    ],
)
def test_invalid_coordinate_options(options, reason):
    with pytest.raises(ValueError, match=reason):
        check_recipe(_spec([], ["x"], **options))


@pytest.mark.parametrize(
    ("op", "reason"),
    [
        (["y", "linear_no_bias", "chi", 3], "cannot mix"),
        (["y", "sub", "chi", "sh"], "identical"),
        (["y", "sphc_invariants", "x"], "coordinates"),
        (["y", "sphc_gate", "sh", "x"], "same domain"),
        (["y", "sphc_gate", "sh", "window"], "one scalar"),
        (["y", "head_mul", "window", "sh"], "head_mul"),
        (["y", "head_linear", "x", 2], "divide"),
        (["y", "divide", "x", 0], "nonzero"),
        (["y", "zero_linear", "chi", 3], "0e"),
        (["y", "layer_norm", "x", -1.0], "positive eps"),
        ([["a", "b"], "split_widths", "x", [1, 1]], "partition"),
        ([["a", "b"], "split_widths", "chi", [5, 8]], "partition"),
        (["y", "euclidean_attention", "x", "x", "x", {}], "even"),
        (["y", "euclidean_attention", "x", "rbf", "x", {}], "queries"),
        (["y", "euclidean_attention", "x", "x", "x", {"bias": False}], "options"),
    ],
)
def test_invalid_coordinate_operations(op, reason):
    with pytest.raises(ValueError, match=reason):
        check_recipe(_spec([op], {"chi": "chi", "x": "x"}, sphc=_sphc()))
