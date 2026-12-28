"""Eager molecular dynamics kernels for evaluating energies and coordinate forces."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache

import torch

from .guards import can_inline, recompute_vjp

GATHER_SCHEDULES = ("channels_last", "segmented")
CUDA_CHANNEL_SCHEDULES = ("joint", "grouped", *GATHER_SCHEDULES, "direct", "polynomial")
CHANNEL_SCHEDULES = (*CUDA_CHANNEL_SCHEDULES, "bmm")
# Explicit whole-model controls reuse the same local schedules as a measured plan.
COMBINATIONS = ("polynomial_lift", "polynomial_segmented")

_nvrtc_unavailable = set()
_edge_limit = ContextVar("enerzyme_md_edge_limit", default=0)
_enabled = ContextVar("enerzyme_md_kernels", default=None)
_products = ContextVar("enerzyme_channel_products", default=False)
_layouts = ContextVar("enerzyme_frozen_irrep_layouts", default=None)
_solid = ContextVar("enerzyme_frozen_spherical_harmonics", default=None)
_rms = ContextVar("enerzyme_frozen_rms", default=None)
_linears = ContextVar("enerzyme_grouped_irrep_linears", default=None)
_swish = ContextVar("enerzyme_scaled_swish", default=None)
_tables = ContextVar("enerzyme_md_tables", default=None)


@contextmanager
def stage_md_tables():
    """Keep tables alive while warming and capturing one private, frozen model.

    Keep the returned storage alive during replay. Never edit weights through
    foreign arrays or .data, which bypass PyTorch version checks.
    """
    tables = {}
    token = _tables.set(tables)
    try:
        yield tables
    finally:
        _tables.reset(token)


def staged_tables():
    return _tables.get()


@contextmanager
def md_inference_kernels(enabled=True, edge_limit=0):
    """Scope first-coordinate-derivative inference to this calculator call."""
    token = _enabled.set(bool(enabled))
    budget = _edge_limit.set(edge_limit)
    try:
        yield
    finally:
        _edge_limit.reset(budget)
        _enabled.reset(token)


@contextmanager
def channel_product_kernels(schedule="joint"):
    """Opt in to channel contraction for inference or training, including force losses."""
    if schedule not in CHANNEL_SCHEDULES and schedule not in COMBINATIONS:
        raise ValueError("Select a channel product schedule from " + ", ".join((*CHANNEL_SCHEDULES, *COMBINATIONS)))
    counts = dict(attempts=0, executed=0, launches=0, reordered=0, segmented=0)
    token = _products.set((schedule, counts))
    try:
        yield counts
    finally:
        _products.reset(token)


@contextmanager
def _counted(key):
    counts = dict(attempts=0, executed=0)
    token = key.set(counts)
    try:
        yield counts
    finally:
        key.reset(token)


def grouped_irrep_linears():
    """Opt in to shared-input e3nn projections on CPU or CUDA, including force training."""
    return _counted(_linears)


def scaled_swish_kernels():
    """Opt in to CUDA scaled Swish for evaluation or energy and force training."""
    return _counted(_swish)


@contextmanager
def _frozen_trial(key):
    counts = dict(attempts=0, forward=0, vjp=0, higher=0)
    token = key.set(counts)
    try:
        yield counts
    finally:
        key.reset(token)


def frozen_irrep_layouts():
    """Try fused projection layouts on private, frozen e3nn graphs."""
    return _frozen_trial(_layouts)


def layout_trial():
    return _layouts.get()


def frozen_irrep_rms():
    """Opt in to flat irrep RMS on private frozen CUDA graphs."""
    return _frozen_trial(_rms)


def frozen_spherical_harmonics():
    """Opt in to normalized real harmonics on private frozen CUDA graphs."""
    return _frozen_trial(_solid)


def solid_trial():
    return _solid.get()


def rms_trial():
    return _rms.get()


def linear_trial():
    active = _linears.get()
    return active if active is not None and allow_eager_kernels() else None


def checkpoint_kernel_call(fn):
    """Use the forward kernel choice each time a checkpoint recomputes a tile."""
    # A force loss can trigger recomputation more than once and outside
    # the original context. Avoid capturing unrelated caller context.
    enabled, products, linears = _enabled.get(), _products.get(), _linears.get()
    swish = _swish.get()

    def run(*args):
        mode = _enabled.set(enabled)
        active = _products.set(products)
        projections = _linears.set(linears)
        activations = _swish.set(swish)
        try:
            return fn(*args)
        finally:
            _swish.reset(activations)
            _linears.reset(projections)
            _products.reset(active)
            _enabled.reset(mode)

    return run


def md_edge_limit(edge_count):
    """Return the requested budget only for a graph large enough to split."""
    if torch.compiler.is_compiling():
        return 0
    limit = _edge_limit.get()
    return limit if limit and edge_count > limit else 0


def allow_eager_kernels():
    """Respect a calculator's explicit opt-out for kernels also safe in training."""
    return _enabled.get() is not False


def md_kernel_settings():
    """Execution context for offline policy checks, including explicit opt-out."""
    settings = dict(enabled=_enabled.get(), edge_limit=_edge_limit.get())
    if _layouts.get() is not None:
        settings["frozen_irrep_layouts"] = True
    if _solid.get() is not None:
        settings["frozen_spherical_harmonics"] = True
    if _rms.get() is not None:
        settings["frozen_irrep_rms"] = True
    if _linears.get() is not None:
        settings["grouped_irrep_linears"] = True
    if _swish.get() is not None:
        settings["scaled_swish"] = True
    if _products.get():
        settings["channel_products"] = _products.get()[0]
    return settings


def md_cuda_enabled(x):
    return _enabled.get() is True and _cuda_enabled(x)


def channel_schedule(*, receiver=False):
    active = _products.get()
    if active and active[0] in COMBINATIONS:
        if receiver and active[0] == "polynomial_segmented":
            return "segmented"
        return "polynomial"
    return active[0] if active else "joint"


def product_trial():
    """Retain the explicit dispatch counter with the corresponding forward."""
    active = _products.get()
    return active[1] if active else None


def lift_trial():
    """Counters for the explicit joint lift and polynomial replay control."""
    active = _products.get()
    return active[1] if active and active[0] == "polynomial_lift" else None


def _product_event(launches=None, *, reordered=False, segmented=False, shared_right=False, packed_cg=False,
                   polynomial=False):
    active = _products.get()
    if active:
        counts = active[1]
        if launches is None:
            counts["attempts"] += 1
            if polynomial:
                counts["polynomial_attempts"] = counts.get("polynomial_attempts", 0) + 1
        else:
            counts["executed"] += 1
            counts["launches"] += launches
            counts["reordered"] += int(reordered)
            counts["segmented"] += int(segmented)
            if shared_right:
                counts["shared_right"] = counts.get("shared_right", 0) + 1
            if packed_cg:
                counts["packed_cg"] = counts.get("packed_cg", 0) + 1
            if polynomial:
                counts["polynomial"] = counts.get("polynomial", 0) + 1


def channel_kernel_enabled(x, training, *, planned=False, portable=False):
    if (planned or _products.get()) and allow_eager_kernels():
        if portable and x.device.type == "cpu":
            return (x.dtype in (torch.float32, torch.float64) and not torch.is_autocast_enabled("cpu")
                    and getattr(torch.autograd.forward_ad, "_current_level", 0) < 0
                    and not torch._C._are_functorch_transforms_active())
        return _cuda_enabled(x)
    return not portable and not training and md_cuda_enabled(x)


def _cuda_enabled(x):
    return (x.is_cuda and torch.version.cuda is not None
            and x.dtype in (torch.float32, torch.float64) and not torch.is_autocast_enabled()
            and not torch._C._functorch.is_legacy_batchedtensor(x)
            and getattr(torch.autograd.forward_ad, "_current_level", 0) < 0
            and not torch._C._are_functorch_transforms_active())


def plain_md_tree(module, tensor, classes):
    """Rebatch only standard pointwise modules without observable callbacks."""
    return (not torch.compiler.is_compiling() and md_cuda_enabled(tensor)
            and all(type(m) in classes and not m.training and can_inline(m) for m in module.modules()))


@lru_cache(maxsize=1)
def _swish_kernels():
    try:
        make_kernel = torch.cuda.jiterator._create_jit_fn
        make_multi = torch.cuda.jiterator._create_multi_output_jit_fn
    except AttributeError:
        return None
    forward = make_kernel("""
        template <typename T> T scaled_swish(T x, T a, T b) {
            return (a * x) * (T(1) / (T(1) + exp(-(b * x))));
        }""")
    # Match sigmoid_backward and keep both products rounded before
    # addition. Contracting one as an FMA can erase a cancellation.
    derivative = """
            T s = T(1) / (T(1) + exp(-(b * x)));
            T u = g * s;
            T v = (g * (a * x)) * (T(1) - s) * s;
            T h = sizeof(T) == 4 ? T(__fadd_rn(u * a, v * b)) : T(__dadd_rn(u * a, v * b));
    """
    backward = make_kernel("""
        template <typename T> T scaled_swish_grad(T g, T x, T a, T b) {
        """ + derivative + """
            return h;
        }""")
    backward_all = make_multi("""
        template <typename T> void scaled_swish_full_grad(T g, T x, T a, T b,
                                                         T& dx, T& da, T& db) {
        """ + derivative + """
            dx = h;
            da = u * x;
            db = v * x;
        }""", num_outputs=3)
    # VJP of dx with no incoming adjoints on the two parameter gradients.
    # Keep the two summands for each channel parameter separate until AFTER
    # the broadcast reductions, as in the original graph.
    force = make_multi("""
        template <typename T> void scaled_swish_force_grad(
                T t, T g, T x, T a, T b,
                T& dg, T& dx, T& da0, T& da1, T& db0, T& db1) {
            T s = T(1) / (T(1) + exp(-(b * x)));
            T r = T(1) - s;
            T u = a * x, h = g * u;
            T ta = t * a, tb = t * b;
            T p = tb * r * s;
            T m = g * p;
            T left = ta * g;
            T right = (tb * h) * (T(1) - T(2) * s);
            T w = sizeof(T) == 4 ? T(__fadd_rn(left, right)) : T(__dadd_rn(left, right));
            T z = w * r * s;
            dg = sizeof(T) == 4 ? T(__fadd_rn(ta * s, p * u)) : T(__dadd_rn(ta * s, p * u));
            dx = sizeof(T) == 4 ? T(__fadd_rn(m * a, z * b)) : T(__dadd_rn(m * a, z * b));
            da0 = t * (g * s);
            da1 = m * x;
            db0 = t * (h * r * s);
            db1 = z * x;
        }""", num_outputs=6)
    return forward, backward, backward_all, force


def compiler_unavailable(error):
    message = str(error).lower()
    return any(part in message for part in ("nvrtc", "invalid device function", "no kernel image",
                                             "no cuda-capable", "ptx was compiled with"))


class _FusedSwish(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha, beta):
        ctx.save_for_backward(x, alpha, beta)
        return _swish_kernels()[0](x, alpha, beta)

    @staticmethod
    def backward(ctx, grad):
        x, alpha, beta = ctx.saved_tensors
        nx, na, nb = ctx.needs_input_grad
        if (not torch.is_grad_enabled() and _cuda_enabled(grad) and not grad.is_neg()
                and x.device not in _nvrtc_unavailable):
            try:
                if not (na or nb):
                    return _swish_kernels()[1](grad, x, alpha, beta), None, None
                dx, da, db = _swish_kernels()[2](grad, x, alpha, beta)
                return dx if nx else None, da if na else None, db if nb else None
            except RuntimeError as error:
                if not compiler_unavailable(error):
                    raise
                _nvrtc_unavailable.add(x.device)
        return _swish_vjp(grad, x, alpha, beta, nx, na, nb)


def _swish_vjp(grad, x, alpha, beta, nx=True, na=True, nb=True):
    # Rebuild in the order of the original graph for higher derivatives.
    # Multiplying two large x values before (1-s) can give inf * 0.
    ax = alpha * x if nx or nb else None
    s = (beta * x).sigmoid()
    u = grad * s if nx or na else None
    v = torch.ops.aten.sigmoid_backward(grad * ax, s) if nx or nb else None
    return u * alpha + v * beta if nx else None, u * x if na else None, v * x if nb else None


class _SwishVJP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, g, x, a, b):
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(g, x, a, b)
        return tuple(_swish_kernels()[2](g, x, a, b))

    @staticmethod
    def backward(ctx, t, ya, yb):
        if t is ya is yb is None:
            return (None,) * 4
        g, x, a, b = ctx.saved_tensors
        if (t is not None and ya is None and yb is None and not torch.is_grad_enabled()
                and _cuda_enabled(t) and not t.is_neg() and x.device not in _nvrtc_unavailable):
            try:
                dg, dx, da0, da1, db0, db1 = _swish_kernels()[3](t, g, x, a, b)
                return (dg if ctx.needs_input_grad[0] else None, dx,
                        da0.sum_to_size(a.shape) + da1.sum_to_size(a.shape),
                        db0.sum_to_size(b.shape) + db1.sum_to_size(b.shape))
            except RuntimeError as error:
                if not compiler_unavailable(error):
                    raise
                _nvrtc_unavailable.add(x.device)
        return recompute_vjp(_swish_vjp, (g, x, a, b), (t, ya, yb))


class _ForceSwish(_FusedSwish):
    @staticmethod
    def backward(ctx, grad):
        if (torch.is_grad_enabled() and all(ctx.needs_input_grad) and _cuda_enabled(grad)
                and not grad.is_neg() and grad.device not in _nvrtc_unavailable):
            try:
                return _SwishVJP.apply(grad, *ctx.saved_tensors)
            except RuntimeError as error:
                if not compiler_unavailable(error):
                    raise
                _nvrtc_unavailable.add(grad.device)
        return _FusedSwish.backward(ctx, grad)


def try_md_swish(x, alpha, beta, *, force_loss=False):
    # When x itself broadcasts, the reference reduces the two contributions
    # to dx separately. A single fused sum has a different rounding order.
    if (_cuda_enabled(x) and x.device not in _nvrtc_unavailable and alpha.dtype == x.dtype == beta.dtype
            and x.ndim and alpha.ndim == 1 and alpha.shape == beta.shape
            and len(alpha) in (1, x.shape[-1]) and x.device == alpha.device == beta.device
            and not (x.is_neg() or alpha.is_neg() or beta.is_neg())
            and not (torch._C._functorch.is_legacy_batchedtensor(alpha)
                     or torch._C._functorch.is_legacy_batchedtensor(beta))):
        if _swish_kernels() is not None:
            try:
                return (_ForceSwish if force_loss else _FusedSwish).apply(x, alpha, beta)
            except RuntimeError as error:
                if not compiler_unavailable(error):
                    raise
                _nvrtc_unavailable.add(x.device)


def scaled_swish(x, alpha, beta, training):
    active = _swish.get()
    if active is not None and allow_eager_kernels() and not torch.jit.is_tracing():
        active["attempts"] += 1
        y = try_md_swish(x, alpha, beta, force_loss=True)
        if y is not None:
            active["executed"] += 1
            return y
    elif not training and md_cuda_enabled(x):
        return md_swish(x, alpha, beta)
    return alpha * x * torch.sigmoid(beta * x)


def md_swish(x, alpha, beta):
    y = try_md_swish(x, alpha, beta)
    return y if y is not None else alpha * x * torch.sigmoid(beta * x)
