import pytest
import torch
from e3nn import o3

from enerzyme.models.mp.equivariant.cg import coupling_paths, wigner_3j, wigner_6j


@pytest.mark.parametrize("degrees", [(0, 1, 1), (1, 1, 2), (2, 1, 2), (3, 2, 4)])
def test_real_couplings_follow_e3nn_and_orthonormal_columns(degrees):
    normalized = wigner_3j(*degrees, dtype=torch.float64)
    reference = o3.wigner_3j(*degrees, dtype=torch.float64)
    torch.testing.assert_close(normalized, reference, atol=0, rtol=0)
    cg = wigner_3j(*degrees, dtype=torch.float64, normalized=False).flatten(0, 1)
    eye = torch.eye(cg.shape[1], dtype=cg.dtype)
    torch.testing.assert_close(cg.T @ cg, eye, atol=1e-13, rtol=0)
    normalized.zero_()
    torch.testing.assert_close(wigner_3j(*degrees), reference.to(torch.get_default_dtype()), atol=0, rtol=0)


def test_path_table_matches_e3nn_with_repeated_irreps_and_both_parities():
    ir = [o3.Irrep(s) for s in ("0e", "2e", "1o", "2o", "1o")]
    expected = tuple((i, j, k) for i, a in enumerate(ir) for j, b in enumerate(ir)
                     for k, c in enumerate(ir) if c in a * b)
    assert coupling_paths(ir, ir, ir) == expected


def test_six_j_recoupling_coefficient():
    assert float(wigner_6j(1, 1, 1, 1, 1, 1)) == 1 / 6


@pytest.mark.parametrize("degrees", [(0, 0, 0), (1, 1, 2), (1, 2, 2), (3, 1, 2), (1, 1, 4)])
def test_gaunt_agrees_with_direct_sphere_quadrature(degrees):
    from math import pi
    from enerzyme.models.mp.equivariant.cg import gaunt
    from enerzyme.models.mp.equivariant.s2.lebedev import load_lebedev_rule

    xyz, weights = load_lebedev_rule(13)
    xyz = torch.as_tensor(xyz, dtype=torch.float64)
    harmonics = [o3.spherical_harmonics(l, xyz, normalize=False, normalization="integral") for l in degrees]
    integral = torch.einsum("n,ni,nj,nk->ijk", torch.as_tensor(weights) * (4 * pi), *harmonics)
    torch.testing.assert_close(gaunt(*degrees, dtype=torch.float64), integral, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("dtype", [None, torch.float64])
def test_cubic_scalar_path_order_and_final_irrep_filter(dtype):
    from math import sqrt
    from unittest.mock import patch

    from enerzyme.models.mp.equivariant.e3nn import tools

    # Distinct inputs distinguish the three placements of the scalar.
    x, y, z = torch.arange(1., 13., dtype=dtype).reshape(3, 4)
    with patch.object(tools, "wigner_3j", wraps=tools.wigner_3j) as calls:
        _, u = tools.U_matrix_real("0e + 1o", "0e", 3, dtype=dtype)
    assert not any(call.args[0] == 3 for call in calls.call_args_list)
    expected = torch.stack([
        x[0] * y[0] * z[0],
        x[1:].dot(y[1:]) * z[0] / sqrt(3),
        x[0] * y[1:].dot(z[1:]) / sqrt(3),
        y[0] * x[1:].dot(z[1:]) / sqrt(3),
    ])
    torch.testing.assert_close(torch.einsum("ijkp,i,j,k->p", u, x, y, z), expected)


def test_coupling_preserves_first_group_promotion_and_path_order():
    from enerzyme.models.mp.equivariant.e3nn.tools import U_matrix_real

    inputs = "0e + 1o + 0e"
    a, x, b, y, c, z = U_matrix_real(inputs, "0e + 1o", 1, dtype=torch.float16)
    assert (str(a), str(b), str(c)) == ("0e", "1o", "0e")
    assert x.dtype == torch.get_default_dtype() and y.dtype == z.dtype == torch.float16
    _, v = U_matrix_real(inputs, "1o", 1, dtype=torch.float16)
    torch.testing.assert_close(v, y, atol=0, rtol=0)
    assert x[0, 0] == z[-1, 0] == 1
    with pytest.raises(ValueError, match="No coupling paths"):
        U_matrix_real("0e", "1o", 2)
