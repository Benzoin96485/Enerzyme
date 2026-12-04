"""Optional untruncated radial kernels for molecular D3 and D4 force inference."""
from functools import lru_cache

import torch

from ...mp.nn.md_kernels import compiler_unavailable


_unavailable_devices = set()


@lru_cache(maxsize=4)
def _bj_kernel(d3, derivative):
    try:
        make_one = torch.cuda.jiterator._create_jit_fn
        make_two = torch.cuda.jiterator._create_multi_output_jit_fn
    except AttributeError:
        return None
    # D3 supplies C8/C6. D4 supplies its square root. Keep the epsilon and
    # pair-counting conventions used by each model.
    radius = "sqrt(pair + T(1e-10))" if d3 else "pair"
    ratio = "pair" if d3 else "pair * pair"
    scale = "T(-0.5)" if d3 else "T(1)"
    # D3's settings are Python scalars. D4's fitted values already live on
    # device. Both signatures use the same radial expression.
    defaults = dict(s6=1., s8=1., a1=1., a2=1.) if d3 else {}
    arguments = "T r, T pair, T s6, T s8, T a1, T a2"
    body = f"""
        T t = a1 * {radius} + a2;
        T w8 = s8 * ({ratio});
        T t2 = t*t, t4 = t2*t2;
        T r2 = r*r, r4 = r2*r2, r6 = r4*r2;
        T inv6 = T(1) / (r6 + t4*t2);
        T inv8 = T(1) / (r4*r4 + t4*t4);
        T weight = {scale} * (s6*inv6 + w8*inv8);
    """
    if derivative:
        return make_two(f"""
            template <typename T> void bj_radial_slope({arguments}, T& value, T& slope_over_r) {{
                {body}
                value = weight;
                slope_over_r = {scale} * (-T(6)*s6*r4*inv6*inv6 - T(8)*w8*r6*inv8*inv8);
            }}""", num_outputs=2, **defaults)
    return make_one(f"""
        template <typename T> T bj_radial({arguments}) {{
            {body}
            return weight;
        }}""", **defaults)


@lru_cache(maxsize=4)
def _cn_kernel(d3, derivative):
    try:
        make = torch.cuda.jiterator._create_jit_fn
    except AttributeError:
        return None
    if d3:
        value = "-k1 * (rr / r) * expo * count * count" if derivative else "count"
        return make(f"""
            template <typename T> T d3_cn(T r, T ri, T rj, T k1) {{
                T rr = (ri + rj) / r;
                T expo = exp(-k1 * (rr - T(1)));
                T count = T(1) / (T(1) + expo);
                return {value};
            }}""", k1=16.)
    value = ("-(kn / T(1.7724538509055160273)) * den * exp(-x*x) / radius" if derivative
             else "den * T(0.5) * (T(1) + erf(x))")
    return make(f"""
        template <typename T> T d4_cn(T r, T ri, T rj, T eni, T enj,
                                      T k2, T k4, T k5, T k6, T kn) {{
            T radius = k2 * (ri + rj);
            T diff = abs(eni - enj) + k5;
            T den = k4 * exp(-diff*diff / k6);
            T x = -kn * (r - radius) / radius;
            return {value};
        }}""", k2=1., k4=1., k5=1., k6=1., kn=1.)


def _launch(kernel, distance, *inputs, **constants):
    if (kernel is None or torch.is_grad_enabled() or distance.device in _unavailable_devices
            or any(t.dtype != distance.dtype for t in inputs)):
        return None
    try:
        return kernel(distance, *inputs, **constants)
    except RuntimeError as error:
        if not compiler_unavailable(error):
            raise
        _unavailable_devices.add(distance.device)
        return None


def fused_bj(distance, pair, parameters, *, d3, derivative):
    """Return the BJ weight, optionally with (d weight/dr)/r, or request eager evaluation."""
    kernel = _bj_kernel(d3, derivative)
    if d3:
        s6, s8, a1, a2 = parameters
        return _launch(kernel, distance, pair, s6=s6, s8=s8, a1=a1, a2=a2)
    return _launch(kernel, distance, pair, *parameters)


def fused_d3_cn(distance, ri, rj, k1, *, derivative):
    return _launch(_cn_kernel(True, derivative), distance, ri, rj, k1=k1)


def fused_d4_cn(layer, distance, ri, rj, eni, enj, *, derivative):
    return _launch(_cn_kernel(False, derivative), distance, ri, rj, eni, enj,
                   k2=layer.k2, k4=layer.k4, k5=layer.k5, k6=layer.k6, kn=layer.kn)
