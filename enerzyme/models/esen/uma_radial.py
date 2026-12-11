"""Value and distance derivative of frozen eSEN radial filters by element pair."""
import torch


@torch.no_grad()
def radial_table(radial, embed, elements, intervals=256):
    """Cubic Hermite coefficients. Fit in FP64 to retain smooth radial forces."""
    from torch.func import functional_call, jvp

    device = embed.sphere.weight.device
    grid = torch.linspace(0., 6., intervals + 1, device=device, dtype=torch.float64)
    width = radial.net[-1].out_features
    table = torch.empty(len(elements)**2, intervals, 4, width, device=device, dtype=torch.float32)
    parameters = {name: p.double() for name, p in radial.named_parameters()}
    source = embed.source(elements).double()
    target = embed.target(elements).double()
    centers = embed.basis.offset.double()
    for i, a in enumerate(source):
        for j, b in enumerate(target):
            def response(distance):
                basis = torch.exp(embed.basis.coeff * (distance[:, None] - centers).square())
                inputs = torch.cat((basis, a.expand(len(grid), -1), b.expand(len(grid), -1)), -1)
                return functional_call(radial, parameters, inputs)

            value, slope = jvp(response, (grid,), (torch.ones_like(grid),))
            slope = slope * (6. / intervals)
            delta = value[1:] - value[:-1]
            coeff = torch.stack((value[:-1], slope[:-1], 3 * delta - 2 * slope[:-1] - slope[1:],
                                 slope[:-1] + slope[1:] - 2 * delta), 1)
            table[i * len(elements) + j].copy_(coeff)
    return table


def sample_radial(table, pair, distance, derivative=False):
    if distance.is_cuda:
        from .uma_radial_cuda import interpolate
        return interpolate(table, pair, distance, derivative)
    intervals = table.shape[1]
    coord = distance * (intervals / 6.)
    index = coord.long().clamp(0, intervals - 1)
    t = (coord - index)[:, None]
    a, b, c, d = table[pair, index].unbind(1)
    if derivative:
        return (intervals / 6.) * (b + t * (2 * c + 3 * t * d))
    return a + t * (b + t * (c + t * d))
