import numpy as np
import pytest

from conftest import EPS, assert_strong_rrqr, graded, kahan, low_rank
from srrqr import srrqr

METHODS = ["qrcp", "gu-eisenstat"]


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("shape", [(40, 25), (25, 25), (12, 30), (1, 5), (5, 1)])
@pytest.mark.parametrize("f", [1.01, 2.0, 10.0])
def test_random_fixed_rank(method, shape, f, rng):
    M = rng.standard_normal(shape)
    for k in sorted({0, 1, min(shape) // 2, min(shape)}):
        res = srrqr(M, f=f, rank=k, method=method)
        assert res.k == k
        assert res.info["certified"]
        assert_strong_rrqr(M, res)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("n, theta", [(10, 0.4), (31, 0.4), (10, 1.2), (31, 1.2), (60, 1.2)])
def test_kahan_requires_interchanges(method, n, theta):
    M = kahan(n, theta)
    res = srrqr(M, f=1.05, rank=n - 1, method=method)
    assert_strong_rrqr(M, res)


def test_kahan_qrcp_alone_is_not_strong():
    """QRCP keeps the identity on Kahan: the post-processing must swap."""
    M = kahan(60, 1.2)
    res = srrqr(M, f=1.05, rank=59)
    assert res.info["swaps"] > 0
    assert_strong_rrqr(M, res)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("seed", range(25))
def test_graded_many_swaps(method, seed):
    rng = np.random.default_rng(seed)
    m = int(rng.integers(10, 50))
    n = int(rng.integers(4, m))
    k = int(rng.integers(1, n))
    M = graded(m, n, rng.uniform(2, 12), rng)
    res = srrqr(M, f=1.0001, rank=k, method=method)
    assert_strong_rrqr(M, res)


def test_swaps_actually_exercised():
    total = 0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        M = graded(30, 20, 10, rng)
        total += srrqr(M, f=1.0001, rank=10, method="gu-eisenstat").info["swaps"]
    assert total > 0


@pytest.mark.parametrize("method", METHODS)
def test_numerical_rank_detection(method, rng):
    M = low_rank(80, 50, 12, 1e-10, rng)
    res = srrqr(M, tol=1e-7, method=method)
    assert res.k == 12
    assert_strong_rrqr(M, res)
    # default tolerance (max(m,n)*eps): the noise is above it -> full rank
    assert srrqr(M, method=method).k == 50


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("seed", range(40))
def test_tolerance_contract(method, seed):
    """In tol mode every column of C must be below the threshold, even after
    the certification interchanges (regression test)."""
    rng = np.random.default_rng(seed)
    m = int(rng.integers(10, 60))
    n = int(rng.integers(4, m))
    M = graded(m, n, rng.uniform(2, 14), rng)
    tol = 10 ** rng.uniform(-12, -2)
    res = srrqr(M, f=1 + rng.uniform(1e-4, 1), tol=tol, method=method)
    thresh = tol * np.linalg.norm(M, axis=0).max()
    if res.k < n:
        assert np.linalg.norm(res.C, axis=0).max() <= thresh
    assert_strong_rrqr(M, res, check_sv=False)


def test_absolute_tolerance(rng):
    M = 1e3 * low_rank(60, 30, 8, 1e-9, rng)
    assert srrqr(M, tol=1e-4, relative_tol=False).k == 8


@pytest.mark.parametrize("method", METHODS)
def test_rank_deficient_exact(method, rng):
    M = rng.standard_normal((30, 7)) @ rng.standard_normal((7, 20))
    res = srrqr(M, method=method)
    assert res.k == 7
    assert_strong_rrqr(M, res)


def test_unpacking_and_helpers(rng):
    M = rng.standard_normal((30, 12))
    res = srrqr(M, rank=5, f=1.5)
    Q, R, perm, k = res
    P = res.permutation_matrix()
    assert np.allclose(M @ P, Q @ R)
    assert np.array_equal(res.columns, perm[:5])
    T = res.interpolative()
    assert np.abs(T).max() <= 1.5 * (1 + 1e-8)
    assert np.allclose(T[:, res.columns], np.eye(5))
    W = res.null_space()
    assert W.shape == (12, 7) and np.abs(W).max() <= 1.5 * (1 + 1e-8)
    # M W = Q [0; C] : residual bounded by ||C||
    assert np.linalg.norm(M @ W, 2) <= np.linalg.norm(res.C, 2) * np.sqrt(1 + 1.5 ** 2 * 5 * 7) * (1 + 1e-8)
    assert res.A.shape == (5, 5) and res.B.shape == (5, 7) and res.C.shape == (7, 7)


def test_interpolative_exact_low_rank(rng):
    M = rng.standard_normal((40, 6)) @ rng.standard_normal((6, 25))
    res = srrqr(M)
    assert np.allclose(M, M[:, res.columns] @ res.interpolative(), atol=1e-10 * np.abs(M).max())


def test_methods_agree_on_rank(rng):
    M = low_rank(70, 40, 15, 1e-11, rng)
    assert srrqr(M, tol=1e-8).k == srrqr(M, tol=1e-8, method="gu-eisenstat").k == 15


def test_report_matrices_kahan_large():
    """Kahan 400 padded to 2000 x 400 (setting of the semester report)."""
    M = np.vstack([kahan(400), np.zeros((1600, 400))])
    res = srrqr(M, tol=1e-6, relative_tol=False)
    assert_strong_rrqr(M, res)
    assert res.info["certified"]
