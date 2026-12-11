"""CUDA evaluation of the frozen cubic radial filters."""
import torch
import triton
import triton.language as tl


@triton.jit
def _sample(coeff, pairs, distances, output, intervals: tl.constexpr, width: tl.constexpr,
            derivative: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * block + tl.arange(0, block)
    coordinate = tl.load(distances + row) * (intervals / 6.)
    knot = tl.minimum(tl.maximum(coordinate.to(tl.int32), 0), intervals - 1)
    t = coordinate - knot
    pair = tl.load(pairs + row).to(tl.int64)
    base = coeff + (pair * intervals + knot) * (4 * width) + col
    b = tl.load(base + width, col < width, 0.)
    c = tl.load(base + 2 * width, col < width, 0.)
    d = tl.load(base + 3 * width, col < width, 0.)
    if derivative:
        value = (b + t * (2. * c + 3. * t * d)) * (intervals / 6.)
    else:
        value = tl.load(base, col < width, 0.) + t * (b + t * (c + t * d))
    tl.store(output + row * width + col, value, col < width)


def interpolate(table, pairs, distances, derivative):
    width = table.shape[-1]
    result = torch.empty((len(distances), width), device=distances.device,
                         dtype=torch.float32 if derivative else torch.float16)
    with torch.cuda.device(distances.device):
        _sample[(len(distances), triton.cdiv(width, 256))](
            table, pairs, distances, result, table.shape[1], width, derivative, 256)
    return result
