"""Smooth scalar features of a receiver's weighted coordination number."""

import torch


def coordination(degree, typical):
    """Logarithmic and saturating responses to a per-atom neighbor count."""
    return torch.stack((torch.log1p(degree / typical), degree / (degree + typical)), -1)


def coordination_scale(degree, exponent, reference):
    """Channel-wise fractional powers of a reference count over the local count."""
    ratio = torch.log((1 + reference) / (1 + degree))
    return torch.exp(ratio * exponent.sigmoid())
