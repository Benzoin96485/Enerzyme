"""Recover FP64 fixed harmonic tables without changing learned coefficients."""

from functools import lru_cache
import re

import torch


def _widen(t):
    if t.is_complex():
        return t.cdouble()
    return t.double() if t.is_floating_point() else t


def _lookups(model):
    """Resolve the tables that eager evaluation will read, without warming the source."""
    from ..layers.atom_embedding import NuclearEmbedding

    for name, layer in model.named_modules():
        if type(layer) is not NuclearEmbedding or layer.training:
            continue
        key = layer._table_key()
        ready = key is not None and key == getattr(layer, "_embedding_key", None)
        with torch.no_grad():
            table = layer.embedding if ready else layer._table().detach()
        yield name, table


def evaluation_buffers(model):
    """Fingerprint effective lookup values, including a cold or invalidated cache."""
    tables = {f"{key}.embedding" if key else "embedding": t for key, t in _lookups(model)}
    for name, value in model.named_buffers():
        yield name, tables.get(name, value)


def _pin_lookups(replica, model):
    """Preserve precomputed input operands on a private measurement copy."""
    paths = []
    for name, table in _lookups(model):
        layer = replica.get_submodule(name)
        layer.embedding = table.detach().to(layer.element_embedding, copy=True)
        layer._embedding_key = layer._table_key()
        if layer._embedding_key is None:
            raise ValueError("Use ordinary evaluation tensors for a fixed lookup control.")
        paths.append(f"{name}.embedding" if name else "embedding")
    return paths


def _stored_double(model):
    """Promote a private copy, preserving even nonpersistent quadrature tables."""
    from .calibration import _copy_model

    control = _copy_model(model)._apply(_widen)
    restored = []
    with torch.no_grad():
        for name in ("named_parameters", "named_buffers"):
            original = dict(getattr(model, name)(remove_duplicate=False))
            widened = dict(getattr(control, name)(remove_duplicate=False))
            if original.keys() != widened.keys():
                raise ValueError("Promotion changed the registered tensor names.")
            for path, tensor in original.items():
                value, stored = widened[path], _widen(tensor)
                if (value.dtype, value.device, value.shape) != (stored.dtype, stored.device, stored.shape):
                    raise ValueError(f"Cannot form an FP64 control for {path}.")
                if not torch.equal(value, stored):
                    # Some layers rebuild tables in _apply. The same
                    # coefficients must appear in both executions.
                    value.copy_(stored)
                    restored.append(path)
            if restored and any(not torch.equal(widened[k], _widen(v)) for k, v in original.items()):
                raise ValueError("Inconsistent values after promoting shared tensors.")
    return control, restored


def _control_double(model):
    """Use the same learned coefficients, stored tables and evaluation lookups."""
    control, restored = _stored_double(model)
    lookups = _pin_lookups(control, model)
    return control, restored, lookups


def _grids(model):
    from .equivariant.s2.grid import SO3Grid
    from .equivariant.s2.lebedev import S2LebedevProjector, lebedev_tensors
    from .equivariant.s2.sample_readout import SphereSampleReadout, _sample_tables
    from .nonlocal_.attention import _EuclideanAttentionKernel
    from .recipe.spherical import _GridMap

    @lru_cache(maxsize=None)
    def build(degree, order, norm, shape, rescale, local, dtype):
        return SO3Grid(degree, order, normalization=norm, resolution_list=list(shape),
                       rescale_by_mmax=rescale, use_m_primary=local, table_dtype=dtype)

    @lru_cache(maxsize=None)
    def lebedev(degree, precision, norm):
        return S2LebedevProjector(degree, precision, normalization=norm, table_dtype=torch.float64)

    for prefix, layer in model.named_modules():
        if isinstance(layer, _EuclideanAttentionKernel) and layer.integration == "lebedev":
            tables = lebedev_tensors(layer.lebedev_num, device="cpu", dtype=torch.float64)
            for attr, new in zip(("_grid_u", "_grid_w"), tables, strict=True):
                yield "lebedev", prefix, attr, getattr(layer, attr), new.float(), new
            continue
        if type(layer) is SphereSampleReadout and layer.quadrature == "lebedev":
            tables = _sample_tables("lebedev", layer.num_sphere_samples, layer.lmax)
            for attr, new in zip(("sphere_points", "integration_weights", "sphharm_weights"), tables):
                current = getattr(layer, attr)
                if current is not None:
                    yield "lebedev", prefix, attr, current, new.float(), new
            continue
        if type(layer) is S2LebedevProjector:
            table = lebedev(layer.lmax, layer.precision, layer.normalization)
            for attr in ("to_grid_mat", "from_grid_mat"):
                new = getattr(table, attr)
                yield "lebedev", prefix, attr, getattr(layer, attr), new.float(), new
            continue
        if type(layer) is _GridMap and layer.lebedev and hasattr(layer, "grid_spec"):
            table = lebedev(*layer.grid_spec)
            new = table.to_grid_mat if layer.to_grid else table.from_grid_mat
            yield "lebedev", prefix, "matrix", layer.matrix, new.float(), new
            continue
        if type(layer) is SO3Grid:
            spec = (layer.lmax, layer.mmax, layer.normalization,
                    (layer.lat_resolution, layer.long_resolution),
                    layer.rescale_by_mmax, layer.use_m_primary)
            names = [("to_grid_mat", "to_grid_mat"), ("from_grid_mat", "from_grid_mat")]
        elif type(layer) is _GridMap and not layer.lebedev and hasattr(layer, "grid_spec"):
            spec = layer.grid_spec
            names = [("matrix", "to_grid_mat" if layer.to_grid else "from_grid_mat")]
        else:
            continue
        # Some native stacks also store unused, under-resolved projectors.
        degree, order, _, (lat, lon), _, _ = spec
        if lat % 2 or lat < 2 * (degree + 1) or lon <= 2 * order:
            continue
        for attr, ref in names:
            current = getattr(layer, attr)
            if current.dtype != torch.float64 or current.requires_grad:
                continue
            old = getattr(build(*spec, torch.float32), ref)
            new = getattr(build(*spec, torch.float64), ref)
            yield "spherical", prefix, attr, current, old, new


def _couplings(model):
    from e3nn import o3

    from .equivariant.cg import wigner_3j
    from .equivariant.e3nn.symmetric_contraction import SymmetricContraction
    from .equivariant.e3nn.tools import U_matrix_real
    from .equivariant.product_ladder import SparseCGProduct
    from .equivariant.rotation.wigner_cg import WignerD
    from .equivariant.rotation.wigner_quaternion import WignerDCalculator
    from .equivariant.sph.tensor_product import Simple_TensorProduct_oTchannel

    @lru_cache(maxsize=None)
    def symmetric(inputs, output, degree, dtype):
        return U_matrix_real(inputs, o3.Irreps(str(output)), degree, dtype=dtype)[-1]

    def wigner(name, t, degrees):
        reference = wigner_3j(*degrees, dtype=torch.float64, device="cpu")
        return "wigner", prefix, name, t, reference.float(), reference

    for prefix, layer in model.named_modules():
        if isinstance(layer, (o3.TensorProduct, Simple_TensorProduct_oTchannel)):
            for name, table in layer.named_buffers():
                match = re.fullmatch(r"_w3j_(\d+)_(\d+)_(\d+)", name.split(".")[-1])
                if match:
                    yield wigner(name, table, tuple(map(int, match.groups())))
        elif type(layer) is WignerD and layer.wigner_type == "recursive":
            for k in range(2, layer.lmax + 1):
                yield wigner(f"CG_{k}", getattr(layer, f"CG_{k}"), (1, k - 1, k))
        elif type(layer) is WignerDCalculator and layer.lmax == 2:
            yield wigner("_quadrupole_cg", layer._quadrupole_cg, (1, 1, 2))
        elif type(layer) is SparseCGProduct:
            for i, degrees in enumerate(layer.paths):
                yield wigner(f"cg_{i}", getattr(layer, f"cg_{i}"), degrees)
        elif type(layer) is SymmetricContraction:
            for i, (part, (_, ir)) in enumerate(zip(layer.contractions, layer.irreps_out, strict=True)):
                for degree in range(1, part.correlation + 1):
                    name = f"contractions.{i}.U_matrix_{degree}"
                    table = part.U_tensors(degree)
                    args = part.coupling_irreps, ir, degree
                    yield ("symmetric", prefix, name, table,
                           symmetric(*args, torch.float32), symmetric(*args, torch.float64))


def _bessel(model):
    """Treat the fixed roots and their normalizers as a single table."""
    from .basis.fourier_bessel import (
        SphericalBesselRadial, SphericalFourierBesselBasis, spherical_bessel_normalizer, spherical_bessel_zeros,
    )
    from ..layers.rbf import SphericalBesselRBFLayer
    from .basis.radial import SphericalBesselBasis

    for prefix, layer in model.named_modules():
        if type(layer) in (SphericalBesselBasis, SphericalBesselRBFLayer):
            shape = layer.max_l, layer.num_rbf
        elif type(layer) in (SphericalFourierBesselBasis, SphericalBesselRadial):
            shape = layer.num_spherical, layer.num_radial
        else:
            continue
        roots = spherical_bessel_zeros(*shape)
        pair = ((layer.zeros, torch.from_numpy(roots)),
                (layer.normalizer, torch.from_numpy(spherical_bessel_normalizer(roots))))
        # Do not repair just one half of a customized or learned pair.
        matched = all(not t.requires_grad and (torch.equal(t.cpu(), ref) or torch.equal(t.cpu(), ref.float().double()))
                      for t, ref in pair)
        for attr, (current, new) in zip(("zeros", "normalizer"), pair, strict=True):
            yield "bessel", prefix, attr, current, new.float() if matched else None, new


def _restore_tables(model):
    """In-place on a private copy only. Never replace an edited checkpoint tensor."""
    changes, skipped, seen = [], [], set()
    with torch.no_grad(), torch.device("cpu"):
        for walk in (_grids, _couplings, _bessel):
            for kind, owner, attr, current, old, new in walk(model):
                if id(current) in seen or current.dtype != torch.float64 or current.requires_grad:
                    continue
                seen.add(id(current))
                key = f"{owner}.{attr}" if owner else attr
                live = current.detach().cpu()
                if torch.equal(live, new):
                    continue
                if not (old is not None and torch.equal(live, old.double()) and new.shape == live.shape
                        and new.dtype == torch.float64 and torch.isfinite(new).all()):
                    skipped.append(key)
                    continue
                changes.append(dict(table=key, kind=kind, max_change=float((new - live).abs().max())))
                current.copy_(new)
    return dict(changes=changes, unmatched=skipped)


def _fp64_reductions(model):
    """Known normalization sites whose published implementation forces FP32."""
    from .aggregate import EnvelopeGated
    from .equivariant.sph.layer_norm import EquivariantDegreeRMSNorm, RMSNorm
    from .recipe.lower_v2 import _FocusWeights

    for path, layer in model.named_modules():
        if type(layer) in (EnvelopeGated, _FocusWeights, RMSNorm, EquivariantDegreeRMSNorm):
            if not getattr(layer, "preserve_fp64", False):
                yield path, layer


def rebuild_precision_tables(model, *, quadrature_order=None, preserve_fp64=False):
    """Return a fresh FP64 model and a record of regenerated fixed coefficients.

    Regenerate only recognized FP32 rounding patterns, including those already
    widened by model.double(). By default keep the same shapes, learned
    parameters, grid resolutions and angular conventions. Report custom
    tables left untouched. With quadrature_order, also refine the typed
    s2_grid and s2_project pairs up to the requested minimum order.
    With preserve_fp64, retain double inputs at supported RMS normalization
    and envelope softmax sites that normally reduce in single precision.
    Drop any active layer fusion plan on the copy. Recalibrate it for
    the new dtype and tensor shapes before enabling it again.
    This changes floating predictions and needs a separate accuracy check.
    Reapply after loading weights to include nonpersistent buffers.
    """
    if type(preserve_fp64) is not bool:
        raise ValueError("Use a boolean preserve_fp64.")
    result, _ = _stored_double(model)
    record = _restore_tables(result)
    if getattr(result, "layer_plan", None) is not None:
        result.layer_plan = None
        record["cleared_layer_plan"] = True
    if quadrature_order is not None:
        from .precision_grids import refine_grids

        record["quadrature"] = refine_grids(result, quadrature_order)
    if preserve_fp64:
        record["preserve_fp64"] = sites = []
        for path, layer in _fp64_reductions(result):
            layer.preserve_fp64 = True
            sites.append(dict(path=path, operator=type(layer).__name__))
    return result, record
