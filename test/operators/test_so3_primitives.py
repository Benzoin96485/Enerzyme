import copy

import pytest
import torch


@pytest.mark.parametrize("correlation", [1, 2, 3])
def test_species_indexed_mace_contraction_matches_one_hot_force_training(correlation):
    from e3nn.o3 import Irreps
    from enerzyme.models.mp.equivariant.e3nn.symmetric_contraction import SymmetricContraction

    torch.manual_seed(42)
    product = SymmetricContraction(Irreps("3x0e+3x1o"), Irreps("3x0e+3x1o"),
                                   correlation, num_elements=5).double()
    labels = torch.tensor([3, 1, 3, 0])
    attrs = torch.nn.functional.one_hot(labels, num_classes=5).double()
    channels = torch.randn(4, 3, 4, dtype=torch.float64, requires_grad=True)

    def quantities(species):
        result = product(channels, attrs, species)
        force, = torch.autograd.grad(result.square().sum(), channels, create_graph=True)
        derivatives = torch.autograd.grad(force.square().sum(), tuple(product.parameters()))
        return (result, force, *derivatives)

    for actual, expected in zip(quantities(labels), quantities(None)):
        torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("order", [3, 4])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA contraction"))])
def test_scalar_attribute_contraction_matches_instrumented_einsum(dtype, order, device):
    from e3nn.o3 import Irreps
    from enerzyme.models.mp.equivariant.e3nn.symmetric_contraction import Contraction

    torch.manual_seed(128)
    reps = Irreps("4x0e+4x1o+4x2e" if order == 3 else "4x0e+4x1o")
    m = Contraction(reps, Irreps("1o"), order, num_elements=1).to(device, dtype)
    x = torch.randn(7, reps.dim // 4, 4, dtype=dtype, device=device).transpose(1, 2).requires_grad_()
    y = torch.randn(7, 1, dtype=dtype, device=device, requires_grad=True)
    probe = torch.randn(7, 12, dtype=dtype, device=device)

    def evaluate():
        value = m(x, y)
        dx, dy = torch.autograd.grad(value, (x, y), probe, create_graph=True)
        mixed = torch.autograd.grad(dx.sum() + dy.sum(), tuple(m.parameters()))
        return value, dx, dy, *mixed

    if dtype == torch.float64:
        assert m._shared_element(x, y)
    elif device == "cuda":
        assert not m._shared_element(x, y)
    got = evaluate()
    observed = []
    with m.contractions_weighting[0].register_forward_hook(
        lambda _, args, result: observed.append(tuple(args[-1].shape))
    ):
        expected = evaluate()
    assert observed == [(7, 1)]
    for actual, original in zip(got, expected):
        torch.testing.assert_close(actual, original)


def test_scalar_attribute_contraction_observes_policies_and_an_edited_graph(monkeypatch):
    from e3nn.o3 import Irreps
    from enerzyme.models.mp.equivariant.e3nn import symmetric_contraction as sc

    torch.manual_seed(14)
    layer = sc.Contraction(Irreps("3x0e+3x1o"), Irreps("0e"), 3, num_elements=1).float()
    x, y = torch.randn(5, 3, 4), torch.randn(5, 1)
    monkeypatch.setattr(sc, "full_precision_matmul", lambda: False)
    assert not layer._shared_element(x, y)
    baseline = layer(x, y)
    monkeypatch.setattr(sc, "full_precision_matmul", lambda: True)
    assert layer._shared_element(x, y)
    with torch.autocast("cpu"):
        assert not layer._shared_element(x, y)
    actual = layer(x, y)
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, baseline)

    # Subclasses can change the call while retaining the generated code.
    branch = layer.contractions_features[-1]

    class Negated(torch.fx.GraphModule):
        def __call__(self, *args, **kwargs):
            return -super().__call__(*args, **kwargs)

    layer.contractions_features[-1] = Negated(branch, copy.deepcopy(branch.graph))
    torch.testing.assert_close(layer(x, y), -baseline)
    layer.contractions_features[-1] = branch

    # Editing a generated class leaves branch.code unchanged.
    with monkeypatch.context() as patch:
        old = type(branch).forward
        patch.setattr(type(branch), "forward", lambda *args: -old(*args))
        torch.testing.assert_close(layer(x, y), -baseline)

    # A recompiled graph can change the expression without changing its shape.
    output = next(n for n in branch.graph.nodes if n.op == "output")
    with branch.graph.inserting_before(output):
        output.args = (branch.graph.call_function(torch.neg, output.args),)
    branch.recompile()
    assert not layer._shared_element(x, y)
    torch.testing.assert_close(layer(x, y), -baseline)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA contraction")
def test_shared_cuda_contraction_skips_scalar_only_products():
    from e3nn.o3 import Irreps
    from enerzyme.models.mp.equivariant.e3nn.symmetric_contraction import Contraction

    layer = Contraction(Irreps("3x0e"), Irreps("0e"), 3, num_elements=1).double().cuda()
    x = torch.randn(7, 3, 1, device="cuda", dtype=torch.float64)
    y = x.new_ones((7, 1))
    assert not layer._shared_element(x, y)
    assert layer(x, y).shape == (7, 3)


def test_shared_contraction_respects_broadcasts_and_dynamic_tables():
    from e3nn.o3 import Irreps
    from enerzyme.models.mp.equivariant.e3nn.symmetric_contraction import Contraction

    layer = Contraction(Irreps("3x0e + 3x1o"), Irreps("0e"), 3, num_elements=1).double()
    x, y = torch.randn(5, 3, 4, dtype=torch.double), torch.randn(5, 1, dtype=torch.double)
    assert layer._shared_element(x, y)
    tied = copy.deepcopy(layer)
    tied.weights[0] = tied.weights[-1]  # tensordot broadcasts one path over two
    assert not tied._shared_element(x, y)
    assert tied(x, y).shape == (5, 3)

    truncated = copy.deepcopy(layer)
    truncated.U_matrix_2 = truncated.U_matrix_2[:1]
    assert not truncated._shared_element(x, y)
    assert truncated(x, y).shape == (5, 3)

    calls = []
    lookup = layer.U_tensors

    def read(n):
        calls.append(n)
        return lookup(n)

    layer.U_tensors = read
    layer(x, y)
    assert calls == [3, 2, 1]


@pytest.mark.parametrize("name", ["0", "weights_max"])
def test_shared_contraction_reads_parametrized_weights_once(name):
    from e3nn.o3 import Irreps
    from torch.nn.utils.parametrize import register_parametrization
    from enerzyme.models.mp.equivariant.e3nn.symmetric_contraction import Contraction

    layer = Contraction(Irreps("3x0e+3x1o"), Irreps("0e"), 3, num_elements=1).double()
    target = layer.weights if name == "0" else layer
    register_parametrization(target, name, torch.nn.Dropout(0.5))
    x = torch.randn(5, 3, 4, dtype=torch.float64)
    y = torch.randn(5, 1, dtype=x.dtype)
    before = torch.get_rng_state()
    assert not layer._shared_element(x, y)
    assert torch.equal(before, torch.get_rng_state())
    result = layer(x, y)
    after = torch.get_rng_state()
    torch.set_rng_state(before)
    with layer.contractions_weighting[0].register_forward_hook(lambda *args: None):
        reference = layer(x, y)
    assert torch.equal(after, torch.get_rng_state())
    torch.testing.assert_close(result, reference, rtol=0, atol=0)


def test_coefficient_mapping_shapes():
    from enerzyme.models.mp.equivariant import CoefficientMapping

    device = torch.device("cpu")
    mapping = CoefficientMapping([2], [2], device)
    # l=0..2 with |m|<=min(l,2): 1 + 3 + 5 = 9
    assert len(mapping.l_harmonic) == 9
    assert mapping.m_size[0].item() == 3  # l=0,1,2 real m=0
    assert mapping.to_m.shape == (9, 9)
    idx = mapping.coefficient_idx(1, 1)
    assert len(idx) == 1 + 3  # l=0 + l=1


def test_so2_conv_output_shape():
    from enerzyme.models.mp.equivariant import SO2Conv

    m = 1
    sphere_channels = 4
    hidden_channels = 8
    edge_channels = 6
    lmax_list = [2]
    mmax_list = [2]
    conv = SO2Conv(
        m, sphere_channels, hidden_channels, edge_channels, lmax_list, mmax_list, torch.nn.SiLU()
    )
    # for m=1, lmax=2: coefficients = lmax-m+1 = 2; channels = 2 * sphere_channels
    num_channels = (2 - 1 + 1) * sphere_channels
    num_edges = 5
    x_m = torch.randn(num_edges, 2, num_channels)
    x_edge = torch.randn(num_edges, edge_channels)
    out = conv(x_m, x_edge)
    assert out.shape == (num_edges, 2, num_channels)


def test_rotate_inverse_roundtrip():
    from enerzyme.models.mp.equivariant import SO3_Embedding, SO3_Rotation, init_edge_rot_mat

    torch.manual_seed(0)
    device = torch.device("cpu")
    dtype = torch.float64
    lmax = 2
    num_channels = 3
    num_edges = 4
    vij = torch.randn(num_edges, 3, dtype=dtype)
    vij = vij / torch.linalg.norm(vij, dim=1, keepdim=True).clamp(min=1e-8)
    rot_mat = init_edge_rot_mat(vij)
    so3_rot = SO3_Rotation(rot_mat, lmax)

    x = SO3_Embedding(num_edges, [lmax], num_channels, device, dtype)
    x.embedding = torch.randn(num_edges, (lmax + 1) ** 2, num_channels, dtype=dtype)
    original = x.embedding.clone()

    from enerzyme.models.mp.equivariant import CoefficientMapping

    mapping = CoefficientMapping([lmax], [lmax], device)
    x._rotate([so3_rot], [lmax], [lmax])
    x._rotate_inv([so3_rot], mapping)
    assert torch.allclose(x.embedding, original, atol=1e-5, rtol=1e-5)


def test_init_edge_rot_mat_orthonormal():
    from enerzyme.models.mp.equivariant import init_edge_rot_mat

    torch.manual_seed(1)
    vij = torch.randn(7, 3)
    R = init_edge_rot_mat(vij)
    assert R.shape == (7, 3, 3)
    eye = torch.eye(3).expand(7, -1, -1)
    assert torch.allclose(R @ R.transpose(1, 2), eye, atol=1e-5)
    assert torch.allclose(torch.det(R), torch.ones(7), atol=1e-5)


def test_real_sh_and_l0_shapes():
    from enerzyme.models.mp.equivariant import L0Contraction, RealSphericalHarmonics

    degrees = [1, 2, 3]
    sh = RealSphericalHarmonics(degrees)
    m_tot = sum(2 * l + 1 for l in degrees)
    y = sh(torch.randn(4, 3))
    assert y.shape == (4, m_tot)
    inv = L0Contraction(degrees)(y)
    assert inv.shape == (4, len(degrees))
    assert torch.isfinite(inv).all()


def test_spookynet_d_layout_matches_legacy_closed_form():
    """spookynet_d must match the historical chemistry-d closed form."""
    import math

    from enerzyme.models.mp.equivariant import spherical_harmonics

    torch.manual_seed(0)
    dtype = torch.float64
    v = torch.randn(16, 3, dtype=dtype)
    pij = v / v.norm(dim=-1, keepdim=True)
    got = spherical_harmonics(
        pij, degrees=[2], layout="spookynet_d", normalize_input=False
    )
    sqrt3 = math.sqrt(3.0)
    sqrt3half = 0.5 * sqrt3
    ref = torch.stack(
        [
            sqrt3 * pij[:, 0] * pij[:, 1],
            sqrt3 * pij[:, 0] * pij[:, 2],
            sqrt3 * pij[:, 1] * pij[:, 2],
            0.5 * (3 * pij[:, 2] * pij[:, 2] - 1.0),
            sqrt3half * (pij[:, 0] * pij[:, 0] - pij[:, 1] * pij[:, 1]),
        ],
        dim=-1,
    )
    assert torch.allclose(got, ref, atol=1e-12, rtol=1e-12)


def test_spherical_harmonics_so3krates_matches_module():
    from enerzyme.models.mp.equivariant import RealSphericalHarmonics, spherical_harmonics

    torch.manual_seed(1)
    degrees = [1, 2, 3]
    vecs = torch.randn(5, 3, dtype=torch.float64)
    mod = RealSphericalHarmonics(degrees)
    y_fn = spherical_harmonics(vecs, degrees, layout="so3krates")
    assert torch.allclose(y_fn, mod(vecs), atol=1e-12, rtol=1e-12)


def test_l0_cg_rep_follows_degrees_list_order():
    """cg_rep must track caller degree order, not np.unique sorted order."""
    from enerzyme.models.mp.equivariant import L0Contraction

    degrees = [3, 1, 2]
    l0 = L0Contraction(degrees, dtype=torch.float64)
    # Expected layout: l=3 (7), l=1 (3), l=2 (5) → m_tot = 15
    assert l0.cg_rep.shape == (15,)
    assert l0.segment_ids.tolist() == (
        [0] * 7 + [1] * 3 + [2] * 5
    )
    # Each segment's CG block equals the block for that degree alone
    for seg, d in enumerate(degrees):
        alone = L0Contraction([d], dtype=torch.float64)
        mask = l0.segment_ids == seg
        assert torch.allclose(l0.cg_rep[mask], alone.cg_rep)

