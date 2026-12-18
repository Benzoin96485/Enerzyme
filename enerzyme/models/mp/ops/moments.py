"""Receiver moments from scalar channels and angular basis functions."""

import torch

from .scatter import scatter_sum


def outer_sum(left, right, receiver, num_nodes):
    """Sum edge-wise outer products into flat, row-major receiver features."""
    values = (left.unsqueeze(-1) * right.unsqueeze(1)).flatten(1)
    return scatter_sum(values, receiver, num_nodes)


def scalar_tp_sum(features, harmonics, weights, receiver, num_nodes, degrees, channel_major=False, *, window=None, order=None):
    """Reduce a component-normalized 0e × Y_l product one irrep at a time.

    There is one uvu path per output degree. The component normalization
    cancels the scalar Clebsch–Gordan coefficient. Read either path-major
    or channel-major radial projections without transposing the edge table.
    """
    # Share a single scaled scalar bank across all degrees. The full angular
    # edge tensor and its windowed copy never need to coexist.
    if window is not None:
        features = features * window
    if channel_major:
        chunks = weights.unflatten(-1, (features.shape[-1], len(degrees))).unbind(-1)
    else:
        chunks = weights.split(features.shape[-1], -1)
    if order is not None:
        # The harmonic outputs and the radial bank can have different
        # permutations. Reorder views, never the edge-sized tensors.
        chunks = tuple(chunks[slot] for slot in order)
    terms = [
        outer_sum(w * features, harmonics[:, degree**2 : (degree + 1) ** 2], receiver, num_nodes)
        for degree, w in zip(degrees, chunks)
    ]
    return torch.cat(terms, dim=-1)


def density_sum(radial, angular, pair, receiver, num_nodes, widths, gates=None):
    """Form Cartesian moments by degree, without a full edge density.

    Scale the chemical channels before the outer product when a shell gate
    is present. Concatenate only after reduction, preserving radial-major order.
    """
    if gates is not None:
        gates = gates.unflatten(-1, (len(widths), pair.shape[-1]))
    terms = []
    for degree, y in enumerate(angular.squeeze(-1).split(widths, 1)):
        basis = (radial.unsqueeze(-1) * y.unsqueeze(1)).flatten(1)
        scale = pair if gates is None else pair * gates[:, degree]
        pooled = outer_sum(basis, scale, receiver, num_nodes)
        terms.append(pooled.unflatten(1, (radial.shape[1], widths[degree], pair.shape[1])))
    return torch.cat(terms, dim=2).flatten(1, 2)
