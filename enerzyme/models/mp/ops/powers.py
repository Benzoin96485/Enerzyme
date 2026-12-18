"""Channel projections shared by all components of a Cartesian tensor power."""

import torch


def project_power(part, matrix):
    """Apply a channel map independently to all components in this shell."""
    projection = part.flatten(0, 1) @ matrix.to(part)
    return projection.unflatten(0, (part.shape[0], part.shape[1]))


def power_density(values, weight, widths):
    """Reduce per degree without concatenating the projected channels."""
    result = None
    offset = 0
    for degree, width in enumerate(widths):
        part = values.narrow(1, offset, width)
        norm = project_power(part, weight[degree]).square().sum(dim=1)
        result = norm if result is None else result + norm
        offset += width
    return result


def packed_power_density(values, weight, shell):
    """Contract multiplicity-scaled representatives in one batched matrix product."""
    projection = torch.bmm(values.transpose(0, 1), weight.to(values)[shell])
    return projection.square().sum(0)
