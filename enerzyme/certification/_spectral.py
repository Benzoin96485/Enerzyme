"""Arb enclosures of real matrix gains, including interval-valued entries."""

import numpy as np
from flint import arb, arb_mat


def _frobenius(entries):
    return sum((v.abs_upper()**2 for v in entries), arb(0)).sqrt().upper()


def _verified_gain(gram):
    """Use floating eigenpairs only to propose a change of basis.

    Put G = W^T W, L >= ||Q^T Q - I|| and B >= ||G Q - Q D||.
    If L < 1, Q is invertible. In its basis, G differs from the
    diagonal D by at most B / sqrt(1-L) in operator norm. This gives
    an upper bound on the spectral radius for every G in the ball.
    """
    try:
        a = np.asarray(gram.mid().tolist(), dtype=float)
        if not np.isfinite(a).all() or not a.any():
            return None
        d, q = np.linalg.eigh(a)
    except (np.linalg.LinAlgError, OverflowError, FloatingPointError):
        return None
    n = gram.nrows()
    if (d.shape != (n,) or q.shape != (n, n)
            or not np.isfinite(d).all() or not np.isfinite(q).all()):
        return None
    # Verify the binary64 entries themselves. No floating result, even
    # orthogonality or the ordering of eigenvalues, is assumed accurate.
    basis = arb_mat(q.tolist())
    diag = list(map(arb, d.tolist()))
    error = basis.transpose()*basis
    for i in range(n):
        error[i, i] = error[i, i]-1
    loss = _frobenius(error)
    if not loss < 1:
        return None
    residual = _frobenius(
        x-y*diag[i % n] for i, (x, y) in enumerate(zip(gram*basis, basis, strict=True))
    )
    sigma = max(abs(v) for v in diag)
    return (sigma+residual/(1-loss).sqrt()).sqrt().upper()


def spectral(w):
    """Enclose the largest singular value using the smaller Gram matrix."""
    if not w.nrows() or not w.ncols():
        return arb(0)
    if w.nrows() < w.ncols():
        w = w.transpose()
    if w.ncols() == 1:
        return _frobenius(w)
    gram = w.transpose()*w
    bound = _verified_gain(gram)
    if bound is not None and bound.is_finite():
        return bound
    # Schatten-16 fallback works without a finite binary64 proposal.
    square = gram*gram
    return _frobenius(square*square).sqrt().sqrt().sqrt().upper()
