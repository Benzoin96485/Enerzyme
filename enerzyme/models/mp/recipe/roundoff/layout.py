"""Index, storage and selection rules shared by real and rounded replay."""

from math import prod
import operator

from flint import arb
import numpy as np
import torch

from .arithmetic import balls, elementwise


def _integer(value):
    if not isinstance(value, arb) or not value.is_integer() or not (-2**63 <= value < 2**63):
        raise ValueError("Expected a uniquely determined int64 index.")
    return int(value.unique_fmpz())


def _floor(value):
    result = value.floor()
    if not result.is_integer():
        raise ValueError("Ambiguous floor at a bin boundary.")
    return result


def sorted_padding(node, mutated):
    """Only observe sorted +inf pads through a finite cutoff and its own filter."""
    aten = torch.ops.aten
    if node.target != aten.masked_fill.Scalar or node.args[2] != np.inf or node in mutated:
        return False
    for order in node.users:
        if order.target not in (aten.sort.default, aten.sort.stable) or order in mutated:
            return False
        for pair in order.users:
            if pair.target != operator.getitem or pair in mutated:
                return False
            if pair.args[1] == 1:
                continue
            if pair.args[1] != 0:
                return False
            pending = [pair]
            while pending:
                values = pending.pop()
                guards = {u for u in values.users if u not in mutated and u.target in (aten.lt.Scalar, aten.le.Scalar)
                          and type(u.args[1]) in (float, int) and np.isfinite(u.args[1])}
                for user in values.users:
                    # An open slice can be an alias or an explicit slice
                    # depending on the tracer. Follow the view and require
                    # the cutoff to test the selected entries themselves.
                    if (user.target in (aten.alias.default, aten.slice.Tensor) and user not in mutated
                            and user.args[0] is values and not user.kwargs):
                        pending.append(user)
                    elif user in guards:
                        continue
                    elif (user.target != aten.index.Tensor or user.args[0] is not values
                          or len(user.args[1]) != 1 or user.args[1][0] not in guards):
                        return False
    return bool(node.users)


def _along(axis, indices, ndim):
    return (slice(None),) * (axis % ndim) + (indices,)


def _diagonal(x, offset=0, dim1=0, dim2=1):
    result = np.diagonal(x, offset=offset, axis1=dim1, axis2=dim2)
    if x.flags.writeable:
        result.flags.writeable = True
    return result


def _dense_view(x, shape, strides):
    """Recover a storage permutation, without permitting overlapping writes."""
    if not x.size:
        # No addresses or writes exist to distinguish empty storage layouts.
        return x.reshape(tuple(shape))
    order = np.argsort(strides)[::-1]
    view = x.reshape(tuple(shape[i] for i in order)).transpose(np.argsort(order))
    if any(n > 1 and s*view.itemsize != t for n, s, t in zip(shape, strides, view.strides, strict=True)):
        raise ValueError("Expected a dense temporary.")
    if x.size and not np.shares_memory(x, view):
        raise ValueError("Temporary lost storage aliasing.")
    return view


def _fresh_storage(node):
    """Only dense allocations with a known zero offset may be reinterpreted."""
    aten = torch.ops.aten
    if node.target != aten.as_strided.default:
        return False
    source = node.args[0]
    if source.target == aten.copy_.default:
        source = source.args[0]
    return source.target in (aten.new_zeros.default, aten.zeros.default, aten.new_empty_strided.default)


def _storage_view(x, shape, strides, offset):
    # CopySlices can expose a leading block in another factorization,
    # e.g. (1, L, N*C) -> (N, 1, C). Keep a view on the original storage.
    if 0 < len(shape) <= x.ndim and x.size:
        steps = [s//x.itemsize for s in x.strides]
        starts = [(offset//s) % n if s else 0 for s, n in zip(steps, x.shape)]
        drop = x.ndim - len(shape)
        sizes = tuple(shape) + (1,)*drop
        increments = (*strides, *steps[len(shape):])
        if (sum(a*b for a, b in zip(starts, steps)) == offset
                and all(i+k <= n and (k == 1 or s == t)
                        for i, k, n, s, t in zip(starts, sizes, x.shape, increments, steps, strict=True))):
            result = x[tuple(slice(i, i+k) for i, k in zip(starts, sizes))]
            return result.squeeze(axis=tuple(range(len(shape), x.ndim))) if drop else result
    if offset != 0:
        raise ValueError("Unverified strided offset.")
    flat = x.ravel(order="K")
    size = prod(shape)
    if size > flat.size or (x.size and not np.shares_memory(flat, x)):
        raise ValueError("Expected a dense temporary with sufficient storage.")
    return _dense_view(flat[:size], shape, strides)


def _discrete(target, args, kwargs):
    """Reuse ATen index semantics only when every operand and result is discrete."""
    def tensor(x):
        if isinstance(x, np.ndarray) and x.dtype.kind in "iub":
            return torch.from_numpy(x.copy())
        if isinstance(x, (list, tuple)) and all(type(i) is int for i in x):
            return list(x)
        if x is None or type(x) in (int, bool):
            return x
        raise ValueError("Expected a proved integer or boolean operand.")

    values = target(*(tensor(x) for x in args), **kwargs)

    def result(x):
        if x.is_floating_point() or x.is_complex():
            raise ValueError("Expected an exact discrete operation.")
        return balls(x)

    return tuple(map(result, values)) if isinstance(values, tuple) else result(values)


def _key(indices):
    return tuple(slice(None) if i is None else i for i in indices)


def _scatter(x, axis, indices):
    grid = list(np.indices(indices.shape, sparse=True))
    grid[axis] = indices
    return tuple(grid)


def _assign(dest, index, values):
    """A repeated overwrite has no portable choice of winning source."""
    indices = np.arange(dest.size).reshape(dest.shape)[index]
    if np.unique(indices).size != indices.size:
        raise ValueError("Repeated destination in nonaccumulating indexed assignment.")
    dest[index] = values.item() if indices.ndim == 0 and isinstance(values, np.ndarray) else values
    return dest


def _extremum(x, axis, keep, maximum):
    """Return both the value and a proved first winning index."""
    indices = np.expand_dims(_argmin(-x if maximum else x, axis), axis)
    values = np.take_along_axis(x, indices, axis=axis)
    return (values, indices) if keep else (values.squeeze(axis), indices.squeeze(axis))


def _argmin(x, axis):
    y = np.moveaxis(x, axis, -1)
    idx = np.argmin(y, axis=-1)
    for row, i in zip(y.reshape(-1, y.shape[-1]), idx.flat, strict=True):
        if any(not (row[i] < z or (j > i and row[i] == z))
               for j, z in enumerate(row) if j != i):
            raise ValueError("Ambiguous helper axis.")
    return idx


def _ascending_order(x, axis, stable):
    values = np.moveaxis(x, axis, -1)
    order = np.argsort(values, axis=-1, kind="stable")
    selected = np.take_along_axis(values, order, axis=-1)
    if any(not (a < b or (stable and a == b and i < j)) for a, b, i, j in zip(
            selected[..., :-1].flat, selected[..., 1:].flat, order[..., :-1].flat, order[..., 1:].flat)):
        raise ValueError("Ambiguous order in a real-valued sort.")
    return np.moveaxis(selected, -1, axis), np.moveaxis(order, -1, axis)


def _maximum_pair(u, v):
    """Preserve a winning operand's identity only on disjoint intervals."""
    if u is None or v > u:
        return v
    return u if u > v else u.max(v)


class Layout:
    """Interpret ATen views and writes with checked aliasing and initialization."""

    def initialized_args(self, op, args):
        if self.index_buffers:
            def initialized(x):
                if not np.ma.isMaskedArray(x):
                    return x
                if np.ma.is_masked(x):
                    raise ValueError("Read from an uninitialized index buffer or temporary.")
                return x.data

            # Index offsets can be assembled by writing the initial 0
            # and the cumulative counts through two disjoint views.
            overwrite = op == "index_put_" and not (len(args) > 3 and args[3])
            i = int(op in ("select", "slice", "copy_", "fill_", "zero_", "index_copy_", "index_fill_", "scatter_")
                    or overwrite)
            args = (*args[:i], *torch.fx.node.map_aggregate(args[i:], initialized))
        return args

    def layout(self, target, op, args, kwargs):
        x = args[0]
        a = args[1] if len(args) > 1 else None
        b = args[2] if len(args) > 2 else None
        if op == "_assert_async":
            # A live graph guard can be a precondition for later arithmetic,
            # even though it returns no tensor. Never trust the tracing input.
            condition = np.asarray(x)
            if condition.dtype.kind != "b" or condition.size != 1 or not condition.item():
                raise ValueError("Expected a proved true boolean assertion.")
            return None
        if op in ("alias", "detach"):
            return x
        if op in ("clone", "lift_fresh_copy"):
            return x.copy(order="C" if kwargs.get("memory_format") == torch.contiguous_format else "K")
        if op in ("view", "_unsafe_view"):
            y = x.reshape(tuple(a))
            if self.written and x.size and not np.shares_memory(x, y):
                raise ValueError("Reshape lost storage aliasing.")
            return y
        if op == "as_strided":
            if not self.fresh_storage or len(args) != 4:
                raise ValueError("Unverified strided alias.")
            return _storage_view(x, a, b, args[3])
        if op == "new_empty_strided":
            if self.result_dtype != self.dtype:
                raise ValueError("Unverified strided buffer dtype.")
            self.index_buffers = True
            return _dense_view(np.ma.masked_all(tuple(a), dtype=object), a, b)
        if op in ("empty", "empty_like", "new_empty"):
            shape = x.shape if op == "empty_like" else (x if op == "empty" else a)
            if self.result_dtype not in (torch.long, self.dtype):
                raise ValueError("Unverified empty buffer dtype.")
            self.index_buffers = True
            return np.ma.masked_all(tuple(shape), dtype=np.int64 if self.result_dtype == torch.long else object)
        if op == "zero_":
            x[...] = arb(0) if x.dtype == object else 0
            return x
        if op == "copy_":
            x[...] = a
            return x
        if op == "fill_":
            if isinstance(a, np.ndarray):
                a = a.item()
            elif x.dtype == object:
                a = self.scalar(a)
            x[...] = a
            return x
        if op == "roll":
            return np.roll(x, tuple(a) if b else a[0], axis=tuple(b) if b else None)
        if op == "flip":
            # ATen materializes the reversal. A negative-stride view
            # would incorrectly propagate writes to the original tensor.
            return np.flip(x, axis=tuple(a)).copy()
        if op == "t":
            return x.T
        if op == "transpose":
            return x.swapaxes(a, b)
        if op == "permute":
            return x.transpose(tuple(a))
        if op == "expand":
            return np.broadcast_to(x, tuple(x.shape[i-len(a)] if s == -1 else s for i, s in enumerate(a)))
        if op == "repeat":
            return np.tile(x, tuple(a)).copy()
        if op == "unsqueeze":
            return np.expand_dims(x, a)
        if op == "squeeze":
            return np.squeeze(x, axis=a) if a is None or x.shape[a] == 1 else x
        if op == "cat":
            # ATen ignores 1D empty placeholders even on higher-rank axes.
            pieces = [part for part in x if part.shape != (0,)]
            return np.concatenate(pieces or x, axis=a or 0)
        if op == "stack":
            return np.stack(x, axis=a or 0)
        if op == "block_diag":
            if not x or any(v.ndim > 2 or v.dtype != object for v in x):
                raise ValueError("Expected real scalar, vector or matrix blocks.")
            blocks = [np.atleast_2d(v) for v in x]
            shape = tuple(sum(t.shape[i] for t in blocks) for i in range(2))
            result = np.full(shape, arb(0), dtype=object)
            row, col = 0, 0
            for block in blocks:
                h, w = block.shape
                result[row:row+h, col:col+w] = block
                row += h
                col += w
            return result
        if op in ("split", "split_with_sizes"):
            dim = b or 0
            cuts = range(a, x.shape[dim], a) if op == "split" else np.cumsum(a)[:-1]
            return np.split(x, list(cuts), axis=dim)
        if op == "unbind":
            return tuple(np.moveaxis(x, a or 0, 0))
        if op == "nonzero":
            if x.dtype.kind not in "iub":
                raise ValueError("Expected a discrete nonzero mask.")
            return np.argwhere(x)
        if op == "sort" and x.dtype == object:
            if kwargs.get("descending") or b:
                raise ValueError("Expected an ascending sort.")
            return _ascending_order(x, a if a is not None else kwargs.get("dim", -1), kwargs.get("stable"))
        if op in ("bitwise_and", "bitwise_or", "logical_and", "bitwise_not", "any", "all", "bincount", "cumsum",
                  "sort", "unique_consecutive", "_unique2", "repeat_interleave", "floor_divide", "remainder",
                  "searchsorted", "triu_indices") or (
                op in ("clamp", "clamp_min", "clamp_max", "max", "min", "div", "where", "sum") and
                self.result_dtype is not None and not self.result_dtype.is_floating_point) or (
                op == "_to_copy" and x.dtype.kind in "iub" and self.result_dtype in (torch.long, torch.bool)) or (
                op in ("add", "sub", "mul", "eq", "ne", "lt", "le", "ge", "gt") and
                np.asarray(x).dtype.kind in "iub" and np.asarray(a).dtype.kind in "iub"):
            return _discrete(target, args, kwargs)
        if op == "_to_copy" and x.dtype.kind in "iub" and kwargs.get("dtype") == self.dtype:
            return balls(torch.from_numpy(x.copy()).to(self.dtype))
        if op == "floor" and x.dtype == object:
            return elementwise(_floor, x)
        if op == "_to_copy" and x.dtype == object and kwargs.get("dtype") == torch.long:
            return elementwise(_integer, x).astype(np.int64)
        if op == "eye" and kwargs.get("dtype") == self.dtype:
            return balls(torch.eye(*args, **kwargs))
        if op == "argmin":
            if a is None or b:
                raise ValueError("Expected argmin along one axis without keepdim.")
            return _argmin(x, a)
        if op == "arange":
            if not all(type(k) is int and abs(k) <= 2**24 for k in args):
                raise ValueError("Expected an exactly representable integer range.")
            if kwargs.get("dtype") not in (None, torch.int32, torch.int64, self.dtype):
                raise ValueError("Unexpected index type.")
            return balls(torch.arange(*args, **kwargs))
        if op in ("zeros", "ones", "new_zeros", "new_ones", "new_full", "full", "full_like",
                  "zeros_like", "ones_like", "scalar_tensor"):
            shape = () if op == "scalar_tensor" else (x.shape if op.endswith("like") else
                                                      a if op.startswith("new") else x)
            val = (x if op == "scalar_tensor" else b if op == "new_full" else a if "full" in op
                   else int("ones" in op))
            if self.result_dtype is not None and not self.result_dtype.is_floating_point:
                return balls(torch.full(tuple(shape), val, dtype=self.result_dtype))
            if (self.inactive_fill or self.empty_max) and val == -np.inf:
                return np.full(shape, arb.neg_inf(), dtype=object)
            if self.overwritten:
                # Non-finite scratch padding is never a usable operand.
                self.index_buffers = True
                return np.ma.masked_all(tuple(shape), dtype=object)
            return np.full(shape, self.scalar(val), dtype=object)
        if op == "constant_pad_nd":
            pads = [(0, 0)] * x.ndim
            for i in range(len(a)//2):
                pads[-1-i] = tuple(a[i*2:i*2+2])
            crop = tuple(slice(max(0, -lo), min(hi, 0) or None) for lo, hi in pads)
            pad = [(max(0, lo), max(0, hi)) for lo, hi in pads]
            return np.pad(x[crop], pad, constant_values=self.scalar(b or 0))
        if op in ("index", "embedding", "index_select", "gather"):
            if op == "index":
                return x[_key(a)]
            if op == "embedding":
                return x[a]
            return np.take(x, b, axis=a) if op == "index_select" else np.take_along_axis(x, b, axis=a)
        if op == "slice":
            return x[_along(a, slice(*args[2:]), x.ndim)]
        if op == "select":
            # A scalar select is still an alias, including writes to offsets.
            pos = b if b >= 0 else x.shape[a] + b
            return x[_along(a, slice(pos, pos+1), x.ndim)].squeeze(axis=a)
        if op == "diagonal":
            return _diagonal(x, *args[1:])
        if op == "diagonal_backward":
            out = np.full(a, arb(0), dtype=object)
            _diagonal(out, *args[2:])[...] = x
            return out
        if op in ("slice_backward", "select_backward"):
            out = np.full(a, arb(0), dtype=object)
            index = slice(*args[3:]) if op == "slice_backward" else args[3]
            # A scalar write into an object array stores the array itself
            # unless the scalar is extracted. Preserve its adjoint label.
            out[_along(b, index, len(a))] = x.item() if x.ndim == 0 else x
            return out
        if op in ("index_put", "index_put_"):
            out = x if op.endswith("_") else x.copy()
            if len(args) > 3 and args[3]:
                return self.accumulate(out, _key(a), b)
            return _assign(out, _key(a), b)
        if op in ("index_fill", "index_fill_", "index_copy_"):
            dest = x if op.endswith("_") else x.copy()
            idx = _along(a, b, x.ndim)
            if op == "index_copy_":
                return _assign(dest, idx, args[3])
            dest[idx] = self.scalar(args[3]) if x.dtype == object else args[3]
            return dest
        if op in ("index_add", "index_add_"):
            dest = x if op.endswith("_") else x.copy()
            return self.accumulate(dest, _along(a, b, x.ndim), args[3])
        if op in ("scatter", "scatter_", "scatter_add_", "scatter_add", "scatter_reduce"):
            idx = _scatter(x, a, b)
            if op in ("scatter", "scatter_"):
                dest = x if op.endswith("_") else x.copy()
                if isinstance(args[3], np.ndarray):
                    if args[3].shape != b.shape:
                        raise ValueError("Expected an index per scatter operand.")
                    return _assign(dest, idx, args[3])
                dest[idx] = self.scalar(args[3]) if x.dtype == object else args[3]
                return dest
            if op in ("scatter_add", "scatter_add_"):
                dest = x if op.endswith("_") else x.copy()
                if args[3].shape != b.shape:
                    raise ValueError("Expected an index per scatter_add operand.")
                if dest.dtype.kind in "iu" and dest.dtype == args[3].dtype:
                    np.add.at(dest, idx, args[3])
                    return dest
                return self.accumulate(dest, idx, args[3])
            if args[4] != "amax" or args[3].shape != b.shape:
                raise ValueError("Expected a maximum with one index per input.")
            out = x.copy()
            if not kwargs.get("include_self", True):
                out[idx] = None
            np.frompyfunc(_maximum_pair, 2, 1).at(out, idx, args[3])
            if any(not t.is_finite() for t in out.flat):
                raise ValueError("Nonfinite scatter maximum or empty group.")
            return out
        return NotImplemented
