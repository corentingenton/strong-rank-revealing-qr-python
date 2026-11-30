import numpy as np
import pytest

from conftest import assert_strong_rrqr, graded, kahan, low_rank
from srrqr import randomized_srrqr, sketch
from srrqr.randomized import fwht


def test_fwht_is_orthonormal(rng):
    X = rng.standard_normal((64, 3))
    H = fwht(np.eye(64))
    assert np.allclose(H @ H.T, np.eye(64))
    assert np.allclose(fwht(X), H @ X)


def test_fwht_requires_power_of_two():
    with pytest.raises(ValueError):
        fwht(np.ones((6, 2)))


@pytest.mark.parametrize("kind", ["srht", "gaussian"])
def test_sketch_preserves_norms(kind, rng):
    M = rng.standard_normal((1000, 5))       # m not a power of 2 (padding)
    S = sketch(M, 200, kind=kind, rng=0)
    assert S.shape == (200, 5)
    s, sS = np.linalg.svd(M, compute_uv=False), np.linalg.svd(S, compute_uv=False)
    assert np.all(np.abs(sS / s - 1) < 0.5)


@pytest.mark.parametrize("kind", ["srht", "gaussian"])
def test_randomized_low_rank(kind, rng):
    M = low_rank(2000, 40, 10, 1e-10, rng)
    res = randomized_srrqr(M, tol=1e-7, kind=kind, rng=1)
    assert res.info["sketched"] and res.k == 10
    assert_strong_rrqr(M, res)


def test_randomized_certified_on_hard_matrix():
    rng = np.random.default_rng(3)
    M = graded(1500, 30, 10, rng)
    res = randomized_srrqr(M, f=1.01, rank=15, rng=2)
    assert res.info["certified"]
    assert_strong_rrqr(M, res)


def test_randomized_kahan():
    M = np.vstack([kahan(100), np.zeros((924, 100))])
    res = randomized_srrqr(M, tol=1e-6, relative_tol=False, rng=0)
    assert_strong_rrqr(M, res)


@pytest.mark.parametrize("seed", range(40))
def test_randomized_tolerance_contract(seed):
    """The tolerance is enforced on M itself, not only on the sketch."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(4, 40))
    M = np.vstack([graded(n + 5, n, rng.uniform(2, 14), rng)] * 20)
    tol = 10 ** rng.uniform(-12, -2)
    res = randomized_srrqr(M, f=1 + rng.uniform(1e-4, 1), tol=tol, d=3 * n, rng=seed)
    if res.k < n:
        assert np.linalg.norm(res.C, axis=0).max() <= tol * np.linalg.norm(M, axis=0).max()
    assert_strong_rrqr(M, res, check_sv=False)


def test_randomized_small_matrix_falls_back(rng):
    M = rng.standard_normal((20, 10))
    res = randomized_srrqr(M, rank=4)
    assert res.info["sketched"] is False
    assert_strong_rrqr(M, res)


def test_randomized_uncertified_flag(rng):
    M = low_rank(1000, 30, 8, 1e-9, rng)
    res = randomized_srrqr(M, rank=8, certify=False, rng=0)
    assert "certified" in res.info
    assert np.allclose(M[:, res.perm], res.Q @ res.R)


def test_randomized_bad_d(rng):
    with pytest.raises(ValueError):
        randomized_srrqr(rng.standard_normal((100, 5)), d=0)
