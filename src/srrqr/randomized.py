"""Randomized strong RRQR: choose the columns on a sketch, then factor M."""
import numbers

import numpy as np

from . import _core
import warnings

from ._api import (SRRQRResult, SRRQRWarning, _as_matrix, _certify, _check_f,
                   _check_rank, _check_tol, _qr, srrqr)


def fwht(X):
    """Orthonormal fast Walsh-Hadamard transform along axis 0 (rows = 2^p)."""
    X = np.array(X, dtype=np.float64, copy=True)
    m = X.shape[0]
    if m == 0 or m & (m - 1):
        raise ValueError("the number of rows must be a power of 2")
    h = 1
    while h < m:
        Y = X.reshape(m // (2 * h), 2, h, -1)
        a = Y[:, 0].copy()
        Y[:, 0] += Y[:, 1]
        Y[:, 1] = a - Y[:, 1]
        h *= 2
    return X / np.sqrt(m)


def sketch(M, d, kind="srht", rng=None):
    """Return a d x n sketch S @ M (S is an oblivious subspace embedding).

    kind="srht": subsampled randomized Hadamard transform, O(m n log m)
    (rows are zero-padded to a power of 2); kind="gaussian": dense Gaussian.
    """
    rng = np.random.default_rng(rng)
    m, n = M.shape
    if kind == "gaussian":
        return rng.standard_normal((d, m)) @ M / np.sqrt(d)
    if kind != "srht":
        raise ValueError(f"kind must be 'srht' or 'gaussian', got {kind!r}")
    mp = 1 << max(0, int(np.ceil(np.log2(max(m, 1)))))
    X = np.zeros((mp, n))
    X[:m] = rng.choice([-1.0, 1.0], size=m)[:, None] * M
    X = fwht(X)
    rows = rng.choice(mp, size=min(d, mp), replace=False)
    return np.sqrt(mp / rows.size) * X[rows]


def randomized_srrqr(M, f=2.0, tol=None, rank=None, d=None, kind="srht", rng=None,
                     certify=True, relative_tol=True):
    """Randomized strong RRQR (sketch-and-select).

    The column permutation and k are computed by :func:`srrqr` on a sketch
    ``S @ M`` with d rows (default ``min(m, 5 n)``); then ``M[:, perm]`` is
    factored by an economic Householder QR.  With ``certify=True`` the strong
    RRQR bounds are then enforced on M itself with (usually zero or very few)
    additional interchanges, so the guarantees are deterministic; with
    ``certify=False`` they only hold with high probability (with f inflated by
    a factor depending on the embedding quality).

    Useful when m >> n.  Returns an :class:`SRRQRResult`.
    """
    M = _as_matrix(M)
    m, n = M.shape
    f = _check_f(f)
    if tol is not None and rank is not None:
        raise ValueError("give either tol or rank, not both")
    rank = _check_rank(rank, m, n)
    if d is None:
        d = min(m, 5 * n)
    if isinstance(d, bool) or not isinstance(d, numbers.Integral) or d < 1:
        raise ValueError("d must be a positive integer")
    if d < n and rank is None:
        warnings.warn("randomized_srrqr: d < n, the sketch cannot reveal a rank larger than d",
                      SRRQRWarning, stacklevel=2)
    if d >= m:                         # sketching would not reduce anything
        res = srrqr(M, f=f, tol=tol, rank=rank, relative_tol=relative_tol)
        res.info["sketched"] = False
        return res

    M_sk = sketch(M, int(d), kind=kind, rng=rng)
    tol_sk = _check_tol(tol, m, n)
    if rank is not None:
        r = min(rank, min(M_sk.shape))
        sk = srrqr(M_sk, f=f, rank=r)
    else:
        sk = srrqr(M_sk, f=f, tol=tol_sk, relative_tol=relative_tol)
    perm, k = sk.perm, (rank if rank is not None else sk.k)

    Q, R = _qr(M, perm)
    stats = _core.new_stats()
    if certify:
        max_swaps = 50 * n * max(1, int(np.ceil(np.log2(n + 1))))
        thresh = None
        if rank is None:       # tolerance measured on M itself, not on the sketch
            thresh = tol_sk * (float(np.linalg.norm(M, axis=0).max()) if relative_tol else 1.0)
        Q, R, perm, k, cert = _certify(M, Q, R, perm, k, f, stats, max_swaps, thresh=thresh)
    else:
        cert = _core.certificate(R, k)
        cert["certified"] = cert["rho_hat"] <= f
    info = dict(method="randomized", kind=kind, d=int(d), sketched=True,
                sketch_swaps=sk.info.get("swaps", 0), **stats, **cert)
    return SRRQRResult(Q, R, np.asarray(perm, dtype=np.intp), int(k), f, info)
