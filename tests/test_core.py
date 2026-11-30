"""Tests of the numerical kernels WITHOUT the final certification (which
would otherwise hide a bug in the updating / modifying formulas)."""
import numpy as np
import pytest
from scipy.linalg import solve_triangular

from conftest import EPS, graded, kahan
from srrqr import _core


def _r_factor(M, perm):
    R = np.linalg.qr(M[:, perm], mode="r")
    d = np.sign(np.diag(R))
    d[d == 0] = 1
    return R * d[:, None]


def _check_core_output(M, R, perm, k, f):
    m, n = M.shape
    p = min(m, n)
    nM = np.linalg.norm(M, 2)
    # R must be the R-factor of M[:, perm] (this catches permutation bugs)
    assert np.linalg.norm(M[:, perm].T @ M[:, perm] - R.T @ R) <= 1e3 * n * EPS * nM ** 2
    assert np.all(np.tril(R[:, :k], -1) == 0)      # only the first k columns are triangular
    cert = _core.certificate(R[:p], k)
    assert cert["rho_hat"] <= f * (1 + 1e-8)


@pytest.mark.parametrize("seed", range(30))
def test_algorithm5_fixed_rank(seed):
    rng = np.random.default_rng(seed)
    M = graded(40, 25, 10, rng)
    k = int(rng.integers(1, 25))
    f = 1.0001
    R = M.copy()
    stats = _core.new_stats()
    perm, kk = _core.algorithm5(R, f, 0.0, k, stats, 10 ** 6)
    assert kk == k
    _check_core_output(M, R, perm, k, f)


def test_algorithm5_swaps_on_kahan():
    M = kahan(50, 1.2)
    R = M.copy()
    stats = _core.new_stats()
    perm, k = _core.algorithm5(R, 1.01, 0.0, 49, stats, 10 ** 6)
    assert stats["swaps"] > 0
    _check_core_output(M, R, perm, k, 1.01)


@pytest.mark.parametrize("seed", range(30))
def test_fixed_rank_interchanges(seed):
    rng = np.random.default_rng(seed)
    M = graded(35, 20, 8, rng)
    k = int(rng.integers(1, 20))
    R0 = _r_factor(M, np.arange(20))
    R = R0.copy()
    stats = _core.new_stats()
    perm, _ = _core.fixed_rank_interchanges(R, k, 1.0001, stats, 10 ** 6)
    _check_core_output(M, R, perm, k, 1.0001)


def test_updated_quantities_track_exact_ones():
    """After every interchange the updated A^{-1}B, omega and gamma must match
    the recomputed ones."""
    errs = []
    orig = _core.Work.interchange

    def checked(self, AB, omega, k, i, j):
        AB, omega = orig(self, AB, omega, k, i, j)
        A = self.R[:k, :k]
        AB_x = solve_triangular(A, self.R[:k, k:])
        w_x = _core.exact_omega(A)
        g_x = np.linalg.norm(self.R[k:, k:], axis=0)
        errs.append((np.abs(AB - AB_x).max() / max(1, np.abs(AB_x).max()),
                     np.abs(omega / w_x - 1).max(),
                     np.abs(self.gamma[k:] - g_x).max() / max(g_x.max(), 1e-300)))
        return AB, omega

    _core.Work.interchange = checked
    try:
        for seed in range(10):
            rng = np.random.default_rng(seed)
            M = graded(30, 20, 10, rng)
            _core.algorithm5(M.copy(), 1.0001, 0.0, 10, _core.new_stats(), 10 ** 6)
    finally:
        _core.Work.interchange = orig
    errs = np.array(errs)
    assert len(errs) > 10
    assert errs[:, 0].max() < 1e-10       # A^{-1} B
    assert errs[:, 1].max() < 1e-10       # omega
    assert errs[:, 2].max() < 1e-6        # gamma (LAPACK-style downdating, ~sqrt(eps))


@pytest.mark.parametrize("eps_x", [1e-5, 1e-7, 1e-9])
def test_householder_no_cancellation(eps_x):
    """x nearly parallel to e1: the naive v0 = x0 - ||x|| cancels and the
    reflector is no longer orthogonal; the second column exposes it."""
    X = np.array([[1.0, 0.0], [eps_x, 1.0], [0.0, 0.0]])
    R = X.copy()
    _core.householder_column(R, 0)
    assert np.all(R[1:, 0] == 0)
    assert R[0, 0] == pytest.approx(np.hypot(1.0, eps_x), rel=4 * EPS)
    assert np.linalg.norm(R[:, 1]) == pytest.approx(1.0, rel=4 * EPS)       # norm preserved
    assert R[0, 0] * R[0, 1] == pytest.approx(eps_x, rel=1e-12)            # inner product preserved
