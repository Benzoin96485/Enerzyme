"""Row-local contractions. Layouts and contraction paths are fixed before tracing."""

import torch

from .scatter import component_sum


def contract(inputs, shapes, steps, output_shape):
    """Apply a precomputed path of unary or binary Einstein sums.

    The first axis always enumerates rows in the current domain. Never infer
    dimensions from a nonempty example, including on an empty neighbor list.
    """
    rows = inputs[0].shape[0]
    tensors = [x.reshape(rows, *shape) for x, shape in zip(inputs, shapes)]
    for equation, positions in steps:
        tensors.append(torch.einsum(equation, *(tensors[k] for k in positions)))
    return tensors[-1].reshape(rows, *output_shape)


def factored_sum(shared, other, index, size, position, shapes, steps, output_shape):
    """Move a row-constant argument out of a grouped bilinear contraction."""
    if not index.numel():
        # Ordinary empty scatter returns an independent zero. In particular
        # the shared argument must not acquire a new zero parameter gradient.
        return other.new_zeros((size, *output_shape))
    pooled = component_sum(other, index, size)
    args = (pooled, shared) if position else (shared, pooled)
    return contract(args, shapes, steps, output_shape)


def dot(x, y, dim=-1):
    """Contract matching axes, retaining the row and any free axes."""
    return (x * y).sum(dim)


def component_head_dot(x, y, heads):
    """Reduce the orthogonal component axis and the channels within each head."""
    product = (x * y).unflatten(-1, (heads, y.size(-1) // heads))
    return product.flatten(1, -3).sum((1, -1))


def outer(left, right):
    """Per-channel Cartesian dyad, also accepting two unchannelled vectors."""
    return left.unsqueeze(2) * right.unsqueeze(1)


def packed_outer(left, right):
    return outer(left, right).flatten(1, 2)


def quadratic_form(left, matrix, right):
    """Per-row xᵀ A y for Cartesian vectors and one matrix per row."""
    if left.ndim == 2:
        projection = torch.bmm(matrix, right.unsqueeze(-1)).squeeze(-1)
        return dot(left, projection)
    return dot(left, torch.bmm(matrix, right), 1)


def project_first(vector, matrix):
    """Contract a polar vector into the first axis of Cartesian matrix channels."""
    return dot(vector.unsqueeze(2), matrix, 1)
