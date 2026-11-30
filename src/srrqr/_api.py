"""Public API: input validation, rank selection, final QR and certification."""
import numbers
import warnings
from dataclasses import dataclass, field

import numpy as np
import scipy.linalg as sla
from scipy.linalg import solve_triangular

from . import _core

EPS = _core.EPS
METHODS = ("qrcp", "gu-eisenstat")


class SRRQRWarning(RuntimeWarning):
    """Emitted when the result is numerically questionable."""


@dataclass
class SRRQRResult:
    """Strong rank-revealing QR factorization  ``M[:, perm] = Q @ R``.

    ``R[:k, :k]`` (A) is upper triangular with positive diagonal,
    ``R[:k, k:]`` is B and ``R[k:, k:]`` is C.  The factorization satisfies
    (with the exact, recomputed quantities)

    * ``|inv(A) @ B|_ij <= f``  and  ``||C[:, j]|| * ||inv(A)[i, :]|| <= f``
    * ``sigma_i(A) >= sigma_i(M) / q1``,  ``sigma_j(C) <= sigma_{k+j}(M) * q1``
      with ``q1 = sqrt(1 + 2 f^2 k (n - k))``.

    The object can be unpacked: ``Q, R, perm, k = srrqr(M)``.
    """
    Q: np.ndarray
    R: np.ndarray
    perm: np.ndarray
    k: int
    f: float
    info: dict = field(default_factory=dict)

    def __iter__(self):
        return iter((self.Q, self.R, self.perm, self.k))

    @property
    def A(self):
        return self.R[:self.k, :self.k]

    @property
    def B(self):
        return self.R[:self.k, self.k:]

    @property
    def C(self):
        return self.R[self.k:, self.k:]

    @property
    def columns(self):
        """Indices of the k selected columns of M (column subset selection)."""
        return self.perm[:self.k]

    @property
    def q1(self):
        n = self.R.shape[1]
        return float(np.sqrt(1.0 + 2.0 * self.f ** 2 * self.k * (n - self.k)))

    def permutation_matrix(self):
        """P such that M @ P = Q @ R."""
        n = self.perm.size
        P = np.zeros((n, n))
        P[self.perm, np.arange(n)] = 1.0
        return P

    def interpolative(self):
        """T (k x n) with M ~= M[:, columns] @ T  (interpolative decomposition),
        |T| <= f.  T[:, perm] = [I, inv(A) B]."""
        n = self.perm.size
        T = np.empty((self.k, n))
        T[:, self.perm[:self.k]] = np.eye(self.k)
        if self.k < n:
            T[:, self.perm[self.k:]] = solve_triangular(self.A, self.B, lower=False)
        return T

    def null_space(self):
        """Approximate right null space basis  P [-inv(A) B; I]  (n x (n-k)),
        with entries bounded by f (Gu & Eisenstat, Sec. 1.2)."""
        n = self.perm.size
        W = np.zeros((n, n - self.k))
        if self.k:
            W[self.perm[:self.k]] = -solve_triangular(self.A, self.B, lower=False)
        W[self.perm[self.k:]] = np.eye(n - self.k)
        return W


# --------------------------------------------------------------------------- #
# validation helpers
# --------------------------------------------------------------------------- #
def _as_matrix(M):
    if hasattr(M, "toarray") and not isinstance(M, np.ndarray):
        raise TypeError("sparse matrices are not supported; pass M.toarray()")
    try:
        M = np.asarray(M)
    except Exception as exc:          # pragma: no cover - exotic inputs
        raise TypeError(f"cannot convert input to an array: {exc}") from None
    if M.ndim != 2:
        raise ValueError(f"M must be a 2-D array, got an array with shape {M.shape}")
    if np.iscomplexobj(M):
        raise TypeError("complex matrices are not supported (real matrices only)")
    if M.dtype == object or not (np.issubdtype(M.dtype, np.number) or M.dtype == bool):
        try:
            M = M.astype(np.float64)
        except (TypeError, ValueError):
            raise TypeError(f"M must contain real numbers, got dtype {M.dtype}") from None
    M = np.array(M, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(M)):
        raise ValueError("M contains NaN or infinite values")
    return M


def _check_f(f):
    if isinstance(f, bool) or not isinstance(f, numbers.Real):
        raise TypeError(f"f must be a real number, got {type(f).__name__}")
    f = float(f)
    if not np.isfinite(f) or f <= 1.0:
        raise ValueError(f"f must be a finite number > 1, got {f}")
    return f


def _check_tol(tol, m, n):
    if tol is None:
        return max(m, n) * EPS
    if isinstance(tol, bool) or not isinstance(tol, numbers.Real):
        raise TypeError(f"tol must be a real number, got {type(tol).__name__}")
    tol = float(tol)
    if not np.isfinite(tol) or tol < 0:
        raise ValueError(f"tol must be a finite number >= 0, got {tol}")
    return tol


def _check_rank(rank, m, n):
    if rank is None:
        return None
    if isinstance(rank, bool) or not isinstance(rank, numbers.Integral):
        raise TypeError(f"rank must be an integer, got {type(rank).__name__}")
    rank = int(rank)
    if not 0 <= rank <= min(m, n):
        raise ValueError(f"rank must satisfy 0 <= rank <= min(m, n) = {min(m, n)}, got {rank}")
    return rank


def _qr(M, perm):
    """Economic QR of M[:, perm] with a non-negative diagonal."""
    Q, R = sla.qr(M[:, perm], mode="economic")
    return _fix_signs(Q, R)


def _fix_signs(Q, R):
    p = min(R.shape)
    d = np.sign(np.diag(R[:p, :p])).copy()
    d[d == 0] = 1.0
    return Q * d, R * d[:, None]


def _rank_from_qrcp(R, thresh):
    """Smallest k such that max_{j >= k} ||R[k:, j]|| <= thresh."""
    p, n = R.shape
    tail = np.sqrt(np.cumsum((R[::-1] ** 2), axis=0)[::-1])   # tail[i, j] = ||R[i:, j]||
    cmax = np.triu(tail).max(axis=1)                          # max_{j >= k} ||R[k:, j]||
    above = np.nonzero(cmax > thresh)[0]
    return 0 if above.size == 0 else int(above[-1]) + 1


# --------------------------------------------------------------------------- #
# main entry point
# --------------------------------------------------------------------------- #
def srrqr(M, f=2.0, tol=None, rank=None, method="qrcp", relative_tol=True,
          max_rounds=5):
    """Strong rank-revealing QR factorization  ``M[:, perm] = Q @ R``.

    Parameters
    ----------
    M : array_like, shape (m, n)
        Real matrix (any shape).  It is copied, never modified.
    f : float > 1, default 2
        Bound on the entries of ``inv(A) @ B`` and on
        ``||C[:, j]|| * ||inv(A)[i, :]||``.  Smaller f gives a better
        factorization at the price of more column interchanges.
    tol : float >= 0, optional
        Numerical-rank tolerance: k is chosen so that every column of C has
        norm ``<= tol * max_j ||M[:, j]||`` (or ``<= tol`` if
        ``relative_tol=False``).  Default ``max(m, n) * eps``.  Cannot be
        combined with ``rank``.
    rank : int, optional
        Fixed numerical rank k (``0 <= rank <= min(m, n)``).
    method : {"qrcp", "gu-eisenstat"}
        ``"qrcp"`` (default, fast): LAPACK QR with column pivoting followed by
        strong interchanges (Gu & Eisenstat, Algorithm 4 as a post-processor).
        ``"gu-eisenstat"``: Algorithm 5 of the paper (pure NumPy, slower),
        followed by the same certification.
    relative_tol : bool, default True
    max_rounds : int
        Maximum number of (QR, certification) rounds.

    Returns
    -------
    SRRQRResult
        ``Q`` (m x p), ``R`` (p x n), ``perm``, ``k`` with p = min(m, n), and an
        ``info`` dict (number of interchanges, exact rho_hat, ...).  The bounds
        are checked on R recomputed by a fresh QR of ``M[:, perm]``.
    """
    M = _as_matrix(M)
    m, n = M.shape
    f = _check_f(f)
    if tol is not None and rank is not None:
        raise ValueError("give either tol or rank, not both")
    rank = _check_rank(rank, m, n)
    tol = _check_tol(tol, m, n)
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    if isinstance(relative_tol, (np.ndarray,)) or not isinstance(relative_tol, (bool, np.bool_)):
        raise TypeError("relative_tol must be a bool")
    if isinstance(max_rounds, bool) or not isinstance(max_rounds, numbers.Integral) or max_rounds < 1:
        raise ValueError("max_rounds must be a positive integer")

    stats = _core.new_stats()
    info = dict(method=method)
    if m == 0 or n == 0:
        return SRRQRResult(np.zeros((m, 0)), np.zeros((0, n)), np.arange(n), 0, f,
                           dict(info, **stats, rho_hat=0.0, certified=True))

    scale = float(np.linalg.norm(M, axis=0).max()) if relative_tol else 1.0
    thresh = tol * scale
    max_swaps = 50 * n * max(1, int(np.ceil(np.log2(n + 1))))

    if method == "qrcp":
        Q, R, perm = sla.qr(M, mode="economic", pivoting=True)
        Q, R = _fix_signs(Q, R)
        k = rank if rank is not None else _rank_from_qrcp(R, thresh)
    else:
        R_work = M.copy()
        perm, k = _core.algorithm5(R_work, f, thresh, rank, stats, max_swaps)
        Q, R = _qr(M, perm)

    Q, R, perm, k, cert = _certify(M, Q, R, perm, k, f, stats, max_swaps, max_rounds,
                                   thresh=None if rank is not None else thresh)
    info.update(stats, **cert, threshold=thresh)
    return SRRQRResult(Q, R, np.asarray(perm, dtype=np.intp), int(k), f, info)


def _certify(M, Q, R, perm, k, f, stats, max_swaps, max_rounds=5, thresh=None):
    """Enforce rho_hat <= f on the R-factor of M[:, perm] (exact quantities),
    re-running Algorithm 4 interchanges and a fresh QR if necessary.

    If ``thresh`` is given (tolerance mode), also enforce
    max_j ||C[:, j]|| <= thresh by increasing k, as the outer loop of
    Algorithm 5 does (interchanges done after k was chosen may change C)."""
    m, n = M.shape
    p = min(m, n)
    rounds = 0
    stats.setdefault("rank_extensions", 0)
    while True:
        if 0 < k < n:
            if np.abs(np.diag(R)[:k]).min() == 0.0:
                raise ValueError(f"rank={k} exceeds the exact rank of M (A_k is singular)")
            for rounds in range(1, max_rounds + 1):
                sub_perm, rho0 = _core.fixed_rank_interchanges(R.copy(), k, f, stats, max_swaps)
                if rho0 <= f:
                    break
                perm = perm[sub_perm]
                Q, R = _qr(M, perm)
        if thresh is None or k >= p:
            break
        C = R[k:, k:]
        if np.linalg.norm(C, axis=0).max() <= thresh:
            break
        # extend A_k with the dominant columns of C (QR with column pivoting on C)
        _, Rc, pc = sla.qr(C, mode="economic", pivoting=True)
        perm = np.array(perm, copy=True)
        perm[k:] = perm[k:][pc]
        k += max(1, _rank_from_qrcp(Rc, thresh))
        Q, R = _qr(M, perm)
        stats["rank_extensions"] += 1
    cert = _core.certificate(R, k)
    cert["certified"] = cert["rho_hat"] <= f
    cert["certify_rounds"] = rounds
    if not cert["certified"]:
        warnings.warn("srrqr: the strong RRQR bound could not be certified "
                      f"after {max_rounds} rounds (rho_hat={cert['rho_hat']:.3g} > f={f})",
                      SRRQRWarning, stacklevel=3)
    if k > 0:
        dmin = float(np.abs(np.diag(R)[:k]).min())
        cert["sigma_min_estimate"] = dmin
        if dmin <= max(m, n) * EPS * float(np.linalg.norm(M, axis=0).max()):
            warnings.warn(f"srrqr: k={k} exceeds the numerical rank of M; A_k is "
                          "numerically singular (diagonal entry at rounding level)",
                          SRRQRWarning, stacklevel=3)
    return Q, R, perm, k, cert
