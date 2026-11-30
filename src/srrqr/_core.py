"""Numerical kernels of the strong RRQR algorithms (Gu & Eisenstat, 1996).

Notation follows the paper: for a permuted R-factor

        R = [ A_k  B_k ]
            [  0   C_k ]

* AB      = A_k^{-1} B_k                     (k x (n-k))
* omega_i = 1 / ||row i of A_k^{-1}||        (k,)
* gamma_j = ||column j of C_k||              (stored for ABSOLUTE column index)

rho_hat(R, k) = max_{i,j} max(|AB_ij|, gamma_j / omega_i).

Everything here works in place on a float64 array R whose first rows are upper
triangular.  The public, validated entry point is :func:`srrqr.srrqr`.
"""
import numpy as np
from scipy.linalg import solve_triangular

EPS = np.finfo(np.float64).eps
TOL3Z = np.sqrt(EPS)          # LAPACK threshold for recomputing column norms


# --------------------------------------------------------------------------- #
# Elementary transformations
# --------------------------------------------------------------------------- #
def householder_column(R, k):
    """Zero R[k+1:, k] with a Householder reflector applied to R[k:, k:].

    The vector is computed without cancellation (Parlett's formula, as in
    LAPACK dlarfg) and the resulting diagonal entry is ``||R[k:, k]|| >= 0``.
    """
    x = R[k:, k]
    alpha = x[0]
    xnorm = np.linalg.norm(x[1:])
    if xnorm == 0.0:
        if alpha < 0:
            R[k, k:] = -R[k, k:]
        return
    beta = np.hypot(alpha, xnorm)
    if alpha <= 0:
        v0 = alpha - beta
    else:
        v0 = -xnorm * (xnorm / (alpha + beta))
    tau = 2.0 * v0 * v0 / (xnorm * xnorm + v0 * v0)
    v = x / v0
    v[0] = 1.0
    block = R[k:, k + 1:]
    if block.shape[1]:
        block -= np.outer(v, tau * (v @ block))
    R[k, k] = beta
    R[k + 1:, k] = 0.0


def givens(a, b):
    """(c, s, r) with [c s; -s c] @ [a; b] = [r; 0] and r >= 0."""
    r = np.hypot(a, b)
    if r == 0.0:
        return 1.0, 0.0, 0.0
    return a / r, b / r, r


def exact_omega(A):
    """omega_i(A) = 1 / ||row i of A^{-1}|| for an upper-triangular A."""
    Ainv = solve_triangular(A, np.eye(A.shape[0]), lower=False)
    return 1.0 / np.linalg.norm(Ainv, axis=1)


def rho_hat(AB, gamma_C, omega):
    """max(|AB_ij|, gamma_j / omega_i) and its (i, j) location."""
    if AB.size == 0:
        return 0.0, -1, -1
    W = np.maximum(np.abs(AB), np.outer(1.0 / omega, gamma_C))
    i, j = np.unravel_index(np.argmax(W), W.shape)
    return float(W[i, j]), int(i), int(j)


def new_stats():
    return dict(swaps=0, gamma_recomputed=0, omega_recomputed=0)


# --------------------------------------------------------------------------- #
# Working state: R, column permutation and column norms of C
# --------------------------------------------------------------------------- #
class Work:
    """In-place working state shared by Algorithms 4 and 5."""

    def __init__(self, R, stats, max_swaps):
        self.R = R
        self.m, self.n = R.shape
        self.perm = np.arange(self.n)
        self.gamma = np.linalg.norm(R, axis=0)
        self.gamma_ref = self.gamma.copy()
        self.stats = stats
        self.max_swaps = max_swaps

    # -- bookkeeping --------------------------------------------------------- #
    def swap(self, a, b):
        if a == b:
            return
        for arr in (self.perm, self.gamma, self.gamma_ref):
            arr[[a, b]] = arr[[b, a]]
        self.R[:, [a, b]] = self.R[:, [b, a]]

    def downdate(self, row, cols):
        """gamma[cols]: ||R[row:, j]|| -> ||R[row+1:, j]||, with the LAPACK
        (dlaqp2) safeguard: recompute when cancellation may have destroyed
        the accuracy (Gu & Eisenstat, Sec. 5.2)."""
        if cols.size == 0:
            return
        R, gamma, gref = self.R, self.gamma, self.gamma_ref
        g = gamma[cols]
        with np.errstate(divide='ignore', invalid='ignore'):
            temp = np.where(g > 0, np.maximum(1.0 - (np.abs(R[row, cols]) / g) ** 2, 0.0), 0.0)
            temp2 = np.where(gref[cols] > 0, temp * (g / gref[cols]) ** 2, 0.0)
        new = g * np.sqrt(temp)
        bad = temp2 <= TOL3Z
        if np.any(bad):
            bc = cols[bad]
            exact = (np.linalg.norm(R[row + 1:, bc], axis=0)
                     if row + 1 < self.m else np.zeros(bc.size))
            new[bad] = exact
            gref[bc] = exact
            self.stats['gamma_recomputed'] += int(bad.sum())
        gamma[cols] = new

    def exact_quantities(self, k):
        """Recompute AB, omega and gamma[k:] from R (no updating)."""
        R = self.R
        A = R[:k, :k]
        AB = solve_triangular(A, R[:k, k:], lower=False)
        omega = exact_omega(A)
        g = np.linalg.norm(R[k:, k:], axis=0) if k < self.m else np.zeros(self.n - k)
        self.gamma[k:] = g
        self.gamma_ref[k:] = g
        return AB, omega

    # -- Algorithm 4 inner loop ---------------------------------------------- #
    def inner_loop(self, k, AB, omega, f):
        while True:
            rho, i, j = rho_hat(AB, self.gamma[k:], omega)
            if rho <= f:
                return AB, omega, rho
            if self.stats['swaps'] >= self.max_swaps:
                raise RuntimeError(
                    "srrqr: maximum number of interchanges reached; this should "
                    "not happen for f > 1 (please report this matrix)")
            self.stats['swaps'] += 1
            AB, omega = self.interchange(AB, omega, k, i, j)

    def interchange(self, AB, omega, k, i, j):
        """Interchange column i of A_k with column j of C_k (absolute column
        k + j): reduction of Sec. 4.2 followed by the modification of
        Sec. 4.3.  ``k`` is the current size of A_k."""
        R, m, n = self.R, self.m, self.n

        # reduction  j -> 0
        if j > 0:
            self.swap(k, k + j)
            AB[:, [0, j]] = AB[:, [j, 0]]

        # reduction  i -> k-1 : cyclic shift + Givens retriangularisation
        if i < k - 1:
            order = np.r_[np.arange(i + 1, k), i]
            R[:, i:k] = R[:, order]
            self.perm[i:k] = self.perm[order]
            omega[i:k] = omega[order]
            AB[i:k, :] = AB[order, :]
            for ii in range(i, k - 1):
                c, s, r = givens(R[ii, ii], R[ii + 1, ii])
                rows = R[ii:ii + 2, ii + 1:]
                top = c * rows[0] + s * rows[1]
                rows[1] = -s * rows[0] + c * rows[1]
                rows[0] = top
                R[ii, ii], R[ii + 1, ii] = r, 0.0
            if R[k - 1, k - 1] < 0:
                R[k - 1, k - 1:] = -R[k - 1, k - 1:]

        # zero the first column of C below its diagonal (norms unchanged)
        if k < m:
            householder_column(R, k)

        # modification: interchange columns k-1 and k
        kk = k - 1
        ga = R[kk, kk]
        mu = R[kk, k] / ga
        nu = R[k, k] / ga if k < m else 0.0
        rho = np.hypot(mu, nu)
        ga_bar = ga * rho
        b1 = R[:kk, kk].copy()
        c1 = R[kk, k + 1:].copy()
        c2 = R[k, k + 1:].copy() if k < m else np.zeros(n - k - 1)
        c1_bar = (mu * c1 + nu * c2) / rho
        c2_bar = (nu * c1 - mu * c2) / rho

        cols = np.arange(k + 1, n)
        if k < m:
            self.downdate(k, cols)          # gamma <- ||R[k+1:, j]||

        self.swap(kk, k)
        R[kk, kk] = ga_bar
        R[kk, k] = ga * mu / rho
        R[kk, k + 1:] = c1_bar
        if k < m:
            R[k, kk] = 0.0
            R[k, k] = ga * nu / rho
            R[k, k + 1:] = c2_bar

        # A^{-1} B
        u = solve_triangular(R[:kk, :kk], b1, lower=False) if kk > 0 else np.zeros(0)
        u1 = AB[:kk, 0].copy()
        AB[:kk, 0] = (nu ** 2 * u - mu * u1) / rho ** 2
        AB[kk, 0] = mu / rho ** 2
        AB[kk, 1:] = c1_bar / ga_bar
        if kk > 0:
            AB[:kk, 1:] += (nu * np.outer(u, c2_bar) - np.outer(u1, c1_bar)) / ga_bar

        # gamma
        self.gamma[k] = self.gamma_ref[k] = ga * nu / rho
        if cols.size:
            self.gamma[cols] = np.hypot(self.gamma[cols], c2_bar)

        # omega, recomputed if the modifying formula suffers from cancellation
        omega[kk] = ga_bar
        if kk > 0:
            u_bar = u1 + mu * u
            a = omega[:kk] ** -2.0
            val = a + (u_bar / ga_bar) ** 2 - (u / ga) ** 2
            if np.any(val <= TOL3Z * a):
                omega[:kk] = exact_omega(R[:k, :k])[:kk]
                self.stats['omega_recomputed'] += 1
            else:
                omega[:kk] = 1.0 / np.sqrt(val)
        return AB, omega


# --------------------------------------------------------------------------- #
# Algorithms
# --------------------------------------------------------------------------- #
def algorithm5(R, f, thresh, rank, stats, max_swaps):
    """Gu & Eisenstat Algorithm 5 on R (modified in place).

    Stops when max_j gamma_j(C_k) <= thresh, or when k == rank if ``rank`` is
    not None.  Returns (perm, k)."""
    work = Work(R, stats, max_swaps)
    m, n = R.shape
    kmax = min(m, n)
    AB = np.zeros((0, n))
    omega = np.zeros(0)
    k = 0
    while k < kmax:
        jrel = int(np.argmax(work.gamma[k:]))
        if rank is not None:
            if k >= rank:
                break
        elif work.gamma[k + jrel] <= thresh:
            break
        work.swap(k, k + jrel)
        if k > 0 and jrel > 0:
            AB[:, [0, jrel]] = AB[:, [jrel, 0]]
        householder_column(R, k)

        # updating formulas (Sec. 4.1)
        ga = R[k, k]
        cT = R[k, k + 1:]
        if k == 0:
            AB = (cT / ga)[None, :]
            omega = np.array([ga])
        else:
            u, U = AB[:, 0], AB[:, 1:]
            AB = np.vstack([U - np.outer(u, cT) / ga, cT / ga])
            omega = np.append(1.0 / np.sqrt(omega ** -2.0 + (u / ga) ** 2), ga)
        work.downdate(k, np.arange(k + 1, n))
        k += 1
        AB, omega, _ = work.inner_loop(k, AB, omega, f)
    return work.perm, k


def fixed_rank_interchanges(R, k, f, stats, max_swaps):
    """Gu & Eisenstat Algorithm 4 (fixed k) on an upper-triangular R
    (modified in place), starting from exactly computed quantities.
    Returns (perm, rho_hat_exact_at_start)."""
    work = Work(R, stats, max_swaps)
    AB, omega = work.exact_quantities(k)
    rho0 = rho_hat(AB, work.gamma[k:], omega)[0]
    if rho0 > f:
        work.inner_loop(k, AB, omega, f)
    return work.perm, rho0


def certificate(R, k):
    """Exact rho_hat, max|A^{-1}B|, max gamma_j/omega_i and max ||C(:, j)||."""
    p, n = R.shape
    if k == 0 or k >= n:
        return dict(rho_hat=0.0, max_abs_AinvB=0.0, max_gamma_over_omega=0.0,
                    c_max_col_norm=float(np.linalg.norm(R, axis=0).max()) if k == 0 and n else 0.0)
    A = R[:k, :k]
    AB = solve_triangular(A, R[:k, k:], lower=False)
    omega = exact_omega(A)
    g = np.linalg.norm(R[k:, k:], axis=0) if k < p else np.zeros(n - k)
    ratio = np.outer(1.0 / omega, g)
    return dict(rho_hat=float(max(np.abs(AB).max(), ratio.max())),
                max_abs_AinvB=float(np.abs(AB).max()),
                max_gamma_over_omega=float(ratio.max()),
                c_max_col_norm=float(g.max()))
