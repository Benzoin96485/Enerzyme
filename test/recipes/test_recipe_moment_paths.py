"""Source derivatives through selected triples, local order blocks and Cartesian moments."""

import math

import pytest
import torch
from torch.nn import functional as F

from enerzyme.models.ff import build_model
from enerzyme.models.mp.equivariant.body_order import vector_tensor_invariants
from enerzyme.models.mp.equivariant.cartesian import packed_l2_to_stf
from enerzyme.models.mp.equivariant.so2.dynamic import DynamicRadialDegreeMixer
from enerzyme.models.mp.equivariant.sph.layer_norm import EquivariantDegreeRMSNorm
from enerzyme.models.mp.ops.softmax import segment_envelope_gated_softmax
from enerzyme.models.mp.recipe import analyze_symmetry, require_gradient_consistency, require_symmetry
from enerzyme.models.mp.recipe.stf import product
from ..certification.test_model_symmetry import _model
from .test_recipe_product_paths import _compare_responses


def _potential(name, backend):
    if backend == "inline":
        return _model(name, backend).eval()
    return build_model(name, build_params={"block_backend": backend}, verbose=0).double().eval()


@pytest.mark.parametrize("backend", ["native", "recipe", "inline"])
@pytest.mark.parametrize("name", ["dpa3", "dpa4", "dpa4c", "hyff"])
def test_moment_paths(name, backend):
    model = _potential(name, backend)
    before = torch.get_rng_state()
    report = analyze_symmetry(model)
    assert torch.equal(torch.get_rng_state(), before)
    require_gradient_consistency(report)
    ad, graph = report["derivatives"], report["values"]
    active = ad["coordinate_activity"]
    assert ad["continuity"]["status"] == "unknown"
    sites = ad["continuity"]["sites"]

    def nodes(kind):
        found = [key for key in active if graph[key]["operation"] == kind]
        assert found
        return found

    if name != "hyff":
        radial = graph[nodes(name.upper() + "RadialLayer")[0]]
        assert radial["layout_inputs"][0].endswith(".atom_embedding")
        assert set(radial["inputs"]).isdisjoint(radial["layout_inputs"])
    if name == "dpa4":
        assert report["outputs"]["E"]["checks"]["rotation"] == "unknown"
        assumed = analyze_symmetry(model, assume_spherical_activation=True)
        checks = assumed["outputs"]["E"]["checks"]
        assert checks["rotation"] == "conditional" and checks["inversion"] == "violated"
        assert set(ad["fp32_reductions"]) == set(nodes("degree_rms") + nodes("attention"))
        assert set(ad["fp32_reductions"]) <= set(sites)
        for key in nodes("dynamic_degree_mix"):
            assert all(active[k] == "tracked" for k in graph[key]["inputs"])
        return

    require_symmetry(report, "E(3)", "permutation")
    assert not ad["fp32_reductions"]
    if name == "dpa3":
        responses = set()
        for key in nodes("outgoing") + nodes("incoming") + nodes("sum_triplets"):
            source, incidence = graph[key]["inputs"]
            assert active[key] == active[source] and active[incidence] == "discrete"
            responses.add(active[key])
            selection = graph[incidence]
            assert selection["rule"] == "triplets" and incidence in sites
            assert selection["literal"]["strict"] and selection["literal"]["include_self"]
            assert selection["literal"]["cutoff"] == radial["literal"]["angle"][1]
            assert any(k.endswith("Dij_sr") for k in selection["inputs"])
        # First-layer atomic embeddings are fixed. Gathering by a
        # distance-selected row must not manufacture a smooth response.
        assert responses == {"fixed", "tracked"}
        assert set(nodes("clamp")) <= set(sites)
    if name == "dpa4c":
        for key in nodes("cartesian_harmonics"):
            direction, = graph[key]["inputs"]
            assert direction.endswith(".bond_vector" if backend == "inline" else ".smooth_edge_direction")
            assert active[direction] == "tracked"
        assert all(active[k] == "tracked" for k in nodes("vector_tensor_invariants") + nodes("gaunt_bispectrum"))
    if name == "hyff":
        assert set(nodes("clamp") + nodes("switch_window") + nodes("HyFFRadialLayer")) <= set(sites)
        assert all(active[k] == "tracked" for k in nodes("stf_apply") + nodes("stf_trace_cube"))


@pytest.mark.parametrize("backend", ["recipe", "inline"])
def test_corrupt_constant_tables_block_the_certificate(backend):
    inline = backend == "inline"
    model = _potential("dpa4c", backend)
    readout = model.blocks[0].fn.op_cubic222 if inline else model.blocks[0].readout
    readout.coupling.flatten()[-1] += 1
    with pytest.raises(ValueError, match="coupling"):
        require_gradient_consistency(analyze_symmetry(model))
    model = _potential("hyff", backend)
    basis = model.blocks[0].fn.op_q.basis if inline else model.embed.stf
    basis[0, 0, 0] += 1
    with pytest.raises(ValueError, match="basis"):
        require_gradient_consistency(analyze_symmetry(model))


@pytest.mark.parametrize("backend", ["recipe", "inline"])
def test_unreviewed_attention_and_order_map(backend):
    model = _potential("dpa4", backend)
    inline = backend == "inline"
    block = model.blocks[1].fn if inline else model.blocks[0].module.so2_conv
    layer = block.op_alpha if inline else block.aggregate
    original = layer.weights
    layer.weights = lambda *args: original(*args).detach()
    with pytest.raises(ValueError, match="alpha"):
        require_gradient_consistency(analyze_symmetry(model))
    del layer.weights
    mixer = block.op_mixed if inline else block.radial_mixer
    mixer.kernel_dense_index[0] += 1
    with pytest.raises(ValueError, match="kernel_dense_index"):
        require_gradient_consistency(analyze_symmetry(model))


def test_calibration_frame_and_norm_are_live():
    model = _potential("dpa4c", "native")
    model.head.calib_scale[0] = 0
    with pytest.raises(ValueError, match="calib_scale"):
        require_gradient_consistency(analyze_symmetry(model))
    model = _potential("dpa4", "recipe")
    model.head.norm.balance_weight[-1] += 1
    with pytest.raises(ValueError, match="balance_weight"):
        require_gradient_consistency(analyze_symmetry(model))
    model.embed.wigner_calc._basis_A[0, 0] += 1
    with pytest.raises(ValueError, match="_basis_A"):
        require_gradient_consistency(analyze_symmetry(model))


@pytest.mark.parametrize("ordered", [False, True])
@pytest.mark.parametrize("weighted", [False, True])
def test_null_mass_vjp_including_ties_masks_and_empty_receivers(ordered, weighted):
    torch.manual_seed(11)
    dst = torch.tensor([0, 0, 0, 2, 2, 3])
    logits = torch.randn(6, 2, 3)
    logits[1] = logits[0]
    logits.requires_grad_()
    bias = torch.randn(2, 3, requires_grad=True)
    env = torch.tensor([.8, .8, .4, -.4, .9, .5], requires_grad=True)
    source = torch.tensor([2., 2., 1., 3., -.7, 4.], requires_grad=True)
    mask = torch.tensor([1, 1, 1, 1, 1, 0])
    alpha = segment_envelope_gated_softmax(
        logits, env, dst, 4, bias, 0.2, source if weighted else None, mask, ordered_sum=ordered)
    weight = env.clamp_min(0).square() * mask
    if weighted:
        weight = weight * source.clamp_min(0)
    mass = logits.exp() * weight[:, None, None]
    total = mass.new_zeros(4, 2, 3).index_add(0, dst, mass) + F.softplus(bias) + .2
    expected = mass / total[dst]
    variables = [logits, env, bias] + ([source] if weighted else [])
    _compare_responses(expected, alpha, variables)
    if weighted:
        assert torch.autograd.grad(alpha.sum(), source)[0][:3].abs().min() > 0


@pytest.mark.parametrize("magnitude", [1., 1.e-4])
def test_degree_norm_floor_and_centering(magnitude):
    torch.manual_seed(3)
    norm = EquivariantDegreeRMSNorm(2, 4, 2, eps=.01)
    x = (magnitude * torch.randn(3, 9, 2, 4)).requires_grad_()
    center = x[:, :1] - x[:, :1].mean(-1, keepdim=True)
    y = torch.cat([center, x[:, 1:]], dim=1)
    blocks = y.split([1, 3, 5], dim=1)
    energy = sum(z.square().mean((1, 3), keepdim=True) for z in blocks) / 3
    expected = torch.cat([z * norm.scale[degree]
                          for degree, z in enumerate(blocks)], dim=1) / energy.clamp_min(.01).sqrt()
    expected = torch.cat([expected[:, :1] + norm.bias, expected[:, 1:]], dim=1)
    _compare_responses(expected, norm(x), (x, norm.scale, norm.bias))


@pytest.mark.parametrize("mode,rank", [("degree", 0), ("degree_channel", 0), ("degree_channel", 2)])
def test_signed_order_kernel_response(mode, rank):
    torch.manual_seed(9)
    mixer = DynamicRadialDegreeMixer(2, 1, 3, mode=mode, rank=rank).double()
    x, r = [torch.randn(4, 7, 3, dtype=torch.double, requires_grad=True) for _ in range(2)]
    kernel = (r[:, :3].flatten(1) @ mixer.weight).reshape(4, 13, -1)
    if rank:
        kernel = kernel @ mixer.channel_basis
    expected = []
    for features, block in zip(x.split([3, 2, 2], 1), [kernel[:, :9], kernel[:, 9:], kernel[:, 9:]], strict=True):
        d = features.shape[1]
        expected.append(torch.einsum("eic,eioc->eoc", features, block.reshape(4, d, d, -1)))
    result = mixer(x, r)
    _compare_responses(torch.cat(expected, dim=1), result, (x, r, *mixer.parameters()))
    assert torch.count_nonzero(torch.autograd.grad(result.sum(), r)[0][:, 3:]) == 0


@pytest.mark.parametrize("shared", [False, True])
def test_stf_response_including_singular_tensors(shared):
    torch.manual_seed(4)
    x = torch.randn(4, 3, 1 if shared else 2, dtype=torch.double, requires_grad=True)
    y = torch.randn(4, 3, 2, dtype=torch.double, requires_grad=True)
    packed = torch.randn(4, 5, 2, dtype=torch.double)
    packed[0] = 0
    packed.requires_grad_()
    basis = packed_l2_to_stf(torch.eye(5, dtype=x.dtype))
    q = packed_l2_to_stf(packed.transpose(1, 2))
    xy = x.transpose(1, 2).unsqueeze(-1) * y.transpose(1, 2).unsqueeze(-2)
    stf = (xy + xy.mT) / 2 - (x * y).sum(1)[..., None, None] * torch.eye(3, dtype=x.dtype) / 3
    expected = torch.einsum("ncij,kij->nkc", stf, basis)
    _compare_responses(expected, product(basis, "stf_outer", shared, x, y), (x, y))
    applied = (q @ x.transpose(1, 2).unsqueeze(-1)).squeeze(-1)
    _compare_responses(applied.transpose(1, 2), product(basis, "stf_apply", shared, x, packed), (x, packed))
    cubic = (q @ q @ q).diagonal(dim1=-1, dim2=-2).sum(-1)
    _compare_responses(cubic, product(basis, "stf_trace_cube", False, packed), (packed,))


def test_signed_vector_tensor_response():
    torch.manual_seed(8)
    x = torch.randn(3, 3, 2, dtype=torch.double, requires_grad=True)
    packed = torch.randn(3, 5, 3, dtype=torch.double, requires_grad=True)
    q = packed_l2_to_stf(packed.transpose(1, 2))
    qx = q @ x.unsqueeze(1)
    cubic = -(x.transpose(1, 2).unsqueeze(1) @ qx).permute(0, 2, 3, 1).flatten(1) / math.sqrt(5)
    quartic = qx.square().sum(2).flatten(1)
    for ref, out in zip((cubic, quartic), vector_tensor_invariants(x, packed), strict=True):
        _compare_responses(ref, out, (x, packed))
