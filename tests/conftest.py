import numpy as np
import pytest
from scipy.linalg import solve_triangular

EPS = np.finfo(float).eps


def kahan(n, theta=1.2, perturb=True):
    """Kahan matrix; the diagonal perturbation (as in MATLAB's gallery) makes
    QR with column pivoting keep the identity permutation."""
    s, c = np.sin(theta), np.cos(theta)
    K = np.triu(-c * np.ones((n, n)), 1) + np.eye(n)
    K = np.diag(s ** np.arange(n)) @ K
    if perturb:
        K += np.diag(25 * EPS * (n - np.arange(n)))
    return K


def graded(m, n, decay, rng):
    """Q @ triu(randn) with geometrically graded rows: QRCP is far from
    optimal and many strong interchanges are needed for f close to 1."""
    T = np.triu(rng.standard_normal((n, n))) * np.logspace(0, -decay, n)[:, None]
    T = np.vstack([T, np.zeros((m - n, n))])
    return np.linalg.qr(rng.standard_normal((m, m)))[0] @ T


def low_rank(m, n, r, noise, rng):
    U = np.linalg.qr(rng.standard_normal((m, r)))[0]
    V = np.linalg.qr(rng.standard_normal((n, r)))[0]
    return U @ np.diag(np.logspace(0, -2, r)) @ V.T + noise * rng.standard_normal((m, n))


def assert_strong_rrqr(M, res, f=None, check_sv=True):
    """Check every guarantee of a strong RRQR from scratch."""
    Q, R, perm, k = res
    f = res.f if f is None else f
    m, n = M.shape
    p = min(m, n)
    nM = max(np.linalg.norm(M, 2), 1e-300)
    assert sorted(perm.tolist()) == list(range(n))
    assert Q.shape == (m, p) and R.shape == (p, n)
    assert np.linalg.norm(Q.T @ Q - np.eye(p)) < 1e3 * p * EPS
    assert np.linalg.norm(M[:, perm] - Q @ R) <= 1e3 * max(m, n) * EPS * nM
    assert np.allclose(np.tril(R[:, :p], -1), 0)
    assert np.all(np.diag(R[:k, :k]) > 0)
    if 0 < k < n:
        A, B = R[:k, :k], R[:k, k:]
        C = R[k:, k:]
        AB = solve_triangular(A, B)
        winv = np.linalg.norm(solve_triangular(A, np.eye(k)), axis=1)
        g = np.linalg.norm(C, axis=0) if C.size else np.zeros(n - k)
        slack = 1 + 1e-8
        assert np.abs(AB).max() <= f * slack
        assert np.outer(winv, g).max() <= f * slack
        if check_sv:
            q1 = np.sqrt(1 + 2 * f ** 2 * k * (n - k))
            sM = np.linalg.svd(M, compute_uv=False)
            sA = np.linalg.svd(A, compute_uv=False)
            noise = 10 * max(m, n) * EPS * sM[0]
            ok = sM[:k] > noise
            assert np.all(sM[:k][ok] / sA[ok] <= q1 * slack)
            if C.size:
                sC = np.linalg.svd(C, compute_uv=False)
                j = min(sC.size, n - k)
                assert np.all(sC[:j] <= q1 * np.maximum(sM[k:k + j], noise) * slack)


@pytest.fixture
def rng():
    return np.random.default_rng(12345)
