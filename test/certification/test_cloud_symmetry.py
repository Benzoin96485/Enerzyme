"""Lifted center motion, Cartesian state and persistent pair memory transform together."""

import json

import pytest
import torch

from enerzyme.models.mp.recipe import analyze_symmetry, require_gradient_consistency, require_symmetry
from enerzyme.models.mp.recipe.clouds import lower_clouds
from enerzyme.models.mp.recipe.ir import check_recipe
from ..compiler.test_recipe_algebra import spec_for
from ..recipe_models.test_recipe_tucip import _edited_block, batch, spec, step, tiny


@pytest.fixture(autouse=True)
def seed():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(105)
        yield


def _observe(model, data):
    states = []

    def record(module, args, result):
        graph = args[1].cache["cloud_fixed"][0]
        states.append((graph, result))

    handles = [b.register_forward_hook(record) for b in model.blocks]
    try:
        return step(model, data), states
    finally:
        for handle in handles:
            handle.remove()


@pytest.mark.parametrize("backend", ["native", "recipe"])
def test_moving_clouds_and_persistent_pair_memory(backend):
    model, data = tiny(backend), batch()
    before = torch.get_rng_state()
    report = analyze_symmetry(model)
    assert torch.equal(torch.get_rng_state(), before)
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    require_symmetry(report, "E(3)", "permutation")
    assert report["values"]["Core.Ea"]["rule"] == "cloud_readout"
    assert report["graph"]["paired_triples"] and report["graph"]["anisotropic"]
    assert report["graph"]["periodic"] is False
    assert report["steps"][0]["returns"]["mu"] in report["values"]["Core.Ea"]["inputs"]
    (e, f, grads), reference = _observe(model, data)
    assert analyze_symmetry(model) == report
    perm = torch.tensor([3, 1, 0, 4, 2])
    roles = report["graph"]["roles"]
    site = (perm[:, None] * roles + torch.arange(roles)).flatten()
    t = f.new_tensor([.41, -.28, .72])
    for sign in (1, -1):
        r = sign * f.new_tensor([[2, -1, 2], [2, 2, -1], [-1, 2, 2]]) / 3
        moved = dict(data, Ra=data["Ra"][perm] @ r + t, Za=data["Za"][perm])
        actual, states = _observe(model, moved)
        torch.testing.assert_close(actual, (e, f[perm] @ r, grads), atol=2e-9, rtol=1e-8)
        for (old, a), (new, b) in zip(reference, states, strict=True):
            v, q, mu, sigma = a.equi
            expected = (torch.einsum("ij,nic->njc", r, v[site]),
                        torch.einsum("ij,nikc,kl->njlc", r, q[site], r),
                        mu[site] @ r + t, r.T @ sigma[site] @ r)
            torch.testing.assert_close((b.scalar, b.equi), (a.scalar[site], expected), atol=1e-10, rtol=1e-9)
            # A permutation also changes the order of the internal Verlet list.
            src = old.i * len(site) + old.j
            dst = site[new.i] * len(site) + site[new.j]
            torch.testing.assert_close(src.sort().values, dst.sort().values)
            edge = src.argsort()[dst.argsort().argsort()]
            w, memory = a.edge
            torch.testing.assert_close(b.edge, (w[edge], torch.einsum("ij,nic->njc", r, memory[edge])),
                                       atol=1e-10, rtol=1e-9)


def test_shared_custom_cloud_transitions_and_mixed_parity_terms():
    doc = spec()
    block = doc["blocks"]["first"]
    _edited_block(block)
    doc.update(blocks={"shared": block}, schedule=["shared", "shared"])
    block["ops"].extend([
        ["size", "contract", "sigma", {"equation": "iic->c"}],
        ["power", "contract", "sigma", "v", "v", {"equation": "ijc,ic,jc->c"}],
        ["gain", "contract", "size", "power", {"equation": "c,c->c"}],
        ["polar", "contract", "gain", "v", {"equation": "c,ic->ic"}],
    ])
    block["returns"]["v"] = "polar"
    report = analyze_symmetry(doc)
    require_symmetry(report, "E(3)", "permutation")
    assert report["values"]["1.shared.power"]["inputs"] == [
        "0.shared.shape", "0.shared.polar", "0.shared.polar",
    ]
    assert report["values"]["0.shared.center"]["literal"] == .2


def test_mobile_sites_use_the_same_polar_update_on_a_parent_graph():
    report = analyze_symmetry(spec_for("mobile_sites"))
    require_symmetry(report, "E(3)", "permutation")
    assert report["values"]["1.interact.delta"]["rule"] == "site_pairs"
    assert report["values"]["2.interact.next_offset"]["rule"] == "site_update"


def test_cloud_checks_reject_unverified_variants():
    model = tiny(dropout=.1)
    with pytest.raises(ValueError, match="conditional.*dropout"):
        require_symmetry(analyze_symmetry(model), "permutation")
    require_symmetry(analyze_symmetry(model.eval()), "E(3)", "permutation")
    direct = analyze_symmetry(tiny(direct_forces=True))
    with pytest.raises(ValueError, match="direct cloud force"):
        require_symmetry(direct, "rotation")
    with pytest.raises(ValueError, match="direct cloud force"):
        require_gradient_consistency(direct)
    with pytest.raises(ValueError, match="nonperiodic"):
        require_symmetry(analyze_symmetry(model, stress=True), "rotation")
    model.blocks[0].v_msg_out.bias = torch.nn.Parameter(torch.zeros(model.blocks[0].d_v))
    with pytest.raises(ValueError, match="bias-free"):
        require_symmetry(analyze_symmetry(model), "rotation")
    model = tiny()
    model.blocks[0].eye3[0, 0] = 2
    with pytest.raises(ValueError, match="preferred direction"):
        require_symmetry(analyze_symmetry(model), "rotation")
    model = tiny()
    block = check_recipe(model.recipe_spec)[1]["layer0"]
    block.ops = block.ops[:-1]
    block.returns = (*block.returns[:4], "sigma", *block.returns[5:])
    model.blocks[0].fn = lower_clouds(block)
    with pytest.raises(ValueError, match="lifted graph"):
        require_symmetry(analyze_symmetry(model), "rotation")
