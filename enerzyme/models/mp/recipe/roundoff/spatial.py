"""Direct spatial operators and their coordinate pullbacks for CPU replay.

The conditional model uses dot products and explicit mean/variance
formulas. A vendor convolution or fused normalization kernel can follow
a different rounding path. Only input gradients are supported.
"""

from math import prod

from flint import arb
import numpy as np


def _valid_1d(engine, x, weight, bias, groups):
    n, inputs, length = x.shape
    outputs, width, k = weight.shape
    if inputs != groups*width or outputs % groups or length < k or not k:
        raise ValueError("Incompatible grouped convolution shapes.")
    # One row per example and window, contiguous blocks of channels per group.
    frames = np.lib.stride_tricks.sliding_window_view(x, k, axis=-1)
    windows = length-k+1
    patches = frames.transpose(0, 2, 1, 3).reshape(n*windows, groups, width*k).swapaxes(0, 1)
    kernels = weight.reshape(groups, outputs//groups, width*k).swapaxes(1, 2)
    shift = None if bias is None else bias.reshape(groups, 1, outputs//groups)
    value = engine.matmul(patches, kernels, shift)
    return value.swapaxes(0, 1).reshape(n, windows, outputs).swapaxes(1, 2)


def convolution(engine, args, backward):
    if backward:
        dy, x, w, _, stride, pad, dilation, transposed, extra, groups, mask = args
        if list(mask) != [True, False, False]:
            raise ValueError("Expected only the convolution input VJP.")
    else:
        x, w, bias, stride, pad, dilation, transposed, extra, groups = args
    if (x.ndim != 3 or w.ndim != 3 or list(stride) != [1] or list(pad) != [0]
            or list(dilation) != [1] or transposed or list(extra) != [0] or groups < 1):
        raise ValueError("Expected unpadded, unit-stride and unit-dilation convolution in one dimension.")
    if not backward:
        return _valid_1d(engine, x, w, bias, groups)
    # Each dy[i,t] contributes to dx[j,t+s] with the original w[i,j,s].
    # Flip only the spatial axis. Exchange channels within each group.
    outputs, width, k = w.shape
    wt = w.reshape(groups, outputs//groups, width, k).swapaxes(1, 2)[..., ::-1]
    padded = np.pad(dy, ((0, 0), (0, 0), (k-1, k-1)), constant_values=arb(0))
    dx = _valid_1d(engine, padded, wt.reshape(groups*width, outputs//groups, k), None, groups)
    return dx, None, None


def global_average(engine, args, backward):
    """Full image mean, without padding, custom divisor or extra windows."""
    if backward:
        dy, *args = args
    x, kernel, *rest = args
    stride, padding, ceil_mode, _, divisor = rest + [[], [0, 0], False, True, None][len(rest):]
    shape = x.shape[-2:]
    if (tuple(kernel) != shape or stride and tuple(stride) != shape or any(padding)
            or ceil_mode or divisor is not None or not prod(shape)):
        raise ValueError("Expected global average pooling with the default divisor.")
    if backward:
        return np.broadcast_to(engine.divide(dy, arb(prod(shape))), x.shape).copy()
    return engine.reduce(x, [-2, -1], True, mean=True)


def group_norm(engine, args, backward):
    """Reduce each group over its channels and all spatial positions."""
    if backward:
        dy, x, mean, inv, weight, n, channels, spatial, groups, mask = args
    else:
        x, weight, bias, n, channels, spatial, groups, eps = args
    if (x.shape[:2] != (n, channels) or prod(x.shape[2:]) != spatial
            or groups < 1 or channels % groups or not spatial):
        raise ValueError("Incompatible group normalization layout.")
    size = channels//groups*spatial
    shape = (n, groups, size)

    def affine(t):
        return None if t is None else np.repeat(t, spatial).reshape(1, groups, size)

    if backward:
        dx, _, _ = engine.normalize("native_layer_norm_backward", (
            dy.reshape(shape), x.reshape(shape), [size], mean[..., None], inv[..., None], affine(weight), None, mask))
        return dx.reshape(x.shape), None, None
    y, mean, inv = engine.normalize("native_layer_norm", (x.reshape(shape), [size], affine(weight), affine(bias), eps))
    return y.reshape(x.shape), mean[..., 0], inv[..., 0]
