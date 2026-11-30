import warnings

import numpy as np
import pytest

from srrqr import SRRQRWarning, randomized_srrqr, srrqr


@pytest.mark.parametrize("bad, exc", [
    (np.arange(5.0), ValueError),                       # 1-D
    (np.zeros((2, 2, 2)), ValueError),                  # 3-D
    (np.ones((3, 3)) + 1j, TypeError),                  # complex
    (np.array([[1.0, np.nan], [0, 1]]), ValueError),    # NaN
    (np.array([[1.0, np.inf], [0, 1]]), ValueError),    # inf
    (np.array([["a", "b"]]), TypeError),                # strings
])
def test_bad_matrix(bad, exc):
    with pytest.raises(exc):
        srrqr(bad)


def test_sparse_rejected():
    sp = pytest.importorskip("scipy.sparse")
    with pytest.raises(TypeError, match="toarray"):
        srrqr(sp.eye(4, format="csr"))


@pytest.mark.parametrize("f", [1.0, 0.5, -2, np.inf, np.nan])
def test_bad_f_value(f):
    with pytest.raises(ValueError):
        srrqr(np.eye(3), f=f)


@pytest.mark.parametrize("f", ["2", None, True])
def test_bad_f_type(f):
    with pytest.raises(TypeError):
        srrqr(np.eye(3), f=f)


@pytest.mark.parametrize("rank, exc", [(-1, ValueError), (4, ValueError),
                                       (1.5, TypeError), (True, TypeError)])
def test_bad_rank(rank, exc):
    with pytest.raises(exc):
        srrqr(np.ones((3, 5)), rank=rank)


@pytest.mark.parametrize("tol, exc", [(-1e-3, ValueError), (np.nan, ValueError), ("1e-3", TypeError)])
def test_bad_tol(tol, exc):
    with pytest.raises(exc):
        srrqr(np.eye(3), tol=tol)


def test_tol_and_rank_exclusive():
    with pytest.raises(ValueError, match="either"):
        srrqr(np.eye(3), tol=1e-6, rank=2)


def test_bad_method():
    with pytest.raises(ValueError, match="method"):
        srrqr(np.eye(3), method="svd")


def test_input_not_modified(rng):
    M = rng.standard_normal((20, 10))
    M0 = M.copy()
    srrqr(M, rank=5, f=1.01)
    srrqr(M, rank=5, method="gu-eisenstat")
    randomized_srrqr(np.vstack([M] * 10), rank=5)
    assert np.array_equal(M, M0)


def test_integer_list_and_float32_inputs():
    res = srrqr([[1, 2, 3], [4, 5, 6], [7, 8, 10]])
    assert res.k == 3 and res.R.dtype == np.float64
    res = srrqr(np.eye(4, dtype=np.float32), rank=2)
    assert res.R.dtype == np.float64


@pytest.mark.parametrize("shape", [(0, 3), (3, 0), (0, 0)])
def test_empty(shape):
    Q, R, perm, k = srrqr(np.zeros(shape))
    assert k == 0 and Q.shape == (shape[0], 0) and R.shape == (0, shape[1])


def test_zero_matrix():
    res = srrqr(np.zeros((5, 4)))
    assert res.k == 0


def test_rank_above_exact_rank_raises():
    with pytest.raises(ValueError, match="exact rank"):
        srrqr(np.zeros((5, 4)), rank=2)


def test_rank_above_numerical_rank_warns(rng):
    M = np.outer(rng.standard_normal(6), rng.standard_normal(5))
    with pytest.warns(SRRQRWarning, match="numerical rank"):
        srrqr(M, rank=3)


def test_no_warning_in_normal_use(rng):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        srrqr(rng.standard_normal((30, 20)))
