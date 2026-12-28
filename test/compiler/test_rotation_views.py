"""Native degree rotations retain the literal advanced-indexing and cat semantics."""

from unittest.mock import patch

import pytest
import torch

from enerzyme.models.mp.equivariant.rotation.so3_rotation import DegreeRotation
from enerzyme.models.mp.equivariant.so2.coefficient_mapping import CoefficientMapping
from enerzyme.models.mp.equivariant.sph.embedding import SO3_Embedding


def _sphere(x, dtype=None):
    sphere = SO3_Embedding(0, [3], x.shape[-1], x.device, dtype or x.dtype)
    sphere.set_embedding(x)
    return sphere


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("edges,transpose,rescale", [(5, False, False), (5, True, True), (0, True, False)])
def test_rotation_views_match_literal_values_and_mixed_gradients(dtype, edges, transpose, rescale):
    torch.manual_seed(31)
    x = torch.randn(edges, 16, 7, dtype=dtype, requires_grad=True)
    w = torch.randn(edges, 16, 16, dtype=dtype, requires_grad=True)
    reduced = CoefficientMapping([3], [2], x.device)
    full = CoefficientMapping([3], [3], x.device)
    index = full.coefficient_idx(3, 2)
    scale = full.get_rotate_inv_rescale(3, 2, dtype=dtype)

    def run(native):
        inverse = w.transpose(1, 2)
        if not transpose:
            inverse = inverse.contiguous()
        if native:
            rotation = DegreeRotation((w, inverse), 3, rescale, full)
            sphere = _sphere(x)
            with patch.object(torch, "cat", side_effect=AssertionError("unnecessary copy")):
                sphere._rotate([rotation], [3], [2])
                local = sphere.embedding
                sphere._rotate_inv([rotation], reduced)
            assert sphere.mmax_list == [3]
            y = sphere.embedding
            assert rotation.inverse_matrix(3, 2).is_contiguous()
        else:
            empty = x.new_empty(0)
            local = torch.cat((empty, torch.bmm(w[:, index, :], x[:, :16])), dim=1)
            back = inverse[:, :, index]
            if rescale:
                back = back * scale
            y = torch.cat((empty, torch.bmm(back, local[:, :14])), dim=1)
        first = torch.autograd.grad(y.square().sum(), (x, w), create_graph=True)
        second = torch.autograd.grad(first[0].square().sum(), (x, w))
        return local, y, first, second

    torch.testing.assert_close(run(True), run(False), rtol=0, atol=0, check_stride=True)


@pytest.mark.parametrize("index", [
    torch.tensor([-1, 0, 1]), torch.tensor([0, 1], dtype=torch.int32),
    torch.arange(16) % 2 == 0, torch.tensor([2, 2, 1]),
])
def test_mutated_mapping_retains_advanced_index_semantics(index):
    w = torch.randn(3, 16, 16)
    rotation = DegreeRotation((w, w), 3)
    rotation.mapping.coefficient_idx(3, 2)
    rotation.mapping._mask_indices_cache = index
    assert torch.equal(rotation.matrix(3, 2), w[:, index, :])
    assert torch.equal(rotation.inverse_matrix(3, 2), w[:, :, index])


def test_custom_rotation_cannot_alias_the_input_or_suppress_type_promotion():
    x = torch.randn(3, 16, 5)
    w = torch.randn(3, 16, 16)
    rotation = DegreeRotation((w, w), 3)
    sphere = _sphere(x, torch.float64)
    sphere._rotate([rotation], [3], [3])
    assert torch.equal(sphere.embedding, torch.bmm(w, x).double())
    assert sphere.embedding.dtype == torch.float64
    with torch.autocast("cpu"):
        sphere = _sphere(x)
        sphere._rotate([rotation], [3], [3])
        assert sphere.embedding.dtype == x.dtype

    rotation.rotate = rotation.rotate_inv = lambda value, ell, m: value
    sphere = _sphere(x)
    sphere._rotate([rotation], [3], [3])
    assert sphere.embedding.data_ptr() != x.data_ptr()
    local = sphere.embedding
    sphere._rotate_inv([rotation], rotation.mapping)
    assert sphere.embedding.data_ptr() != local.data_ptr()


def test_multiple_resolutions_keep_their_own_column_ranges():
    x = torch.randn(3, 13, 5)
    w, v = torch.randn(3, 9, 9), torch.randn(3, 4, 4)
    rotations = [DegreeRotation((m, m), ell) for m, ell in ((w, 2), (v, 1))]
    mapping = CoefficientMapping([2, 1], [1, 1], x.device)
    sphere = SO3_Embedding(0, [2, 1], 5, x.device, x.dtype)
    sphere.set_embedding(x)
    sphere._rotate(rotations, [2, 1], [1, 1])
    index = rotations[0].mapping.coefficient_idx(2, 1)
    a, b = torch.bmm(w[:, index], x[:, :9]), torch.bmm(v, x[:, 9:])
    assert torch.equal(sphere.embedding, torch.cat((a, b), 1))
    sphere._rotate_inv(rotations, mapping)
    expected = torch.cat((torch.bmm(w[:, :, index], a), torch.bmm(v, b)), 1)
    assert torch.equal(sphere.embedding, expected)


def test_prepared_degree_rotation_remains_traceable():
    w = torch.randn(2, 16, 16)
    mapping = CoefficientMapping([3], [3], w.device)
    mapping.coefficient_idx(3, 2)

    def matrices(value):
        rotation = DegreeRotation((value, value.transpose(1, 2)), 3, mapping=mapping)
        return rotation.matrix(3, 2), rotation.inverse_matrix(3, 2)

    compiled = torch.compile(matrices, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(w), matrices(w), atol=0, rtol=0)
    torch.testing.assert_close(torch.vmap(matrices)(w[None]), tuple(x[None] for x in matrices(w)), atol=0, rtol=0)

    reduced = CoefficientMapping([3], [2], w.device)

    def roundtrip(sphere, value):
        rotation = DegreeRotation((value, value.transpose(1, 2)), 3, mapping=mapping)
        sphere._rotate([rotation], [3], [2])
        sphere._rotate_inv([rotation], reduced)
        return sphere.embedding

    x = torch.randn(2, 16, 5)
    compiled = torch.compile(roundtrip, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(_sphere(x), w), roundtrip(_sphere(x), w), atol=0, rtol=0)
