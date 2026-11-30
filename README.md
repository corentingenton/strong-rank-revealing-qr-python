# Strong Rank-Revealing QR (SRRQR) in Python

[![tests](https://github.com/corentingenton/strong-rank-revealing-qr-python/actions/workflows/tests.yml/badge.svg)](https://github.com/corentingenton/strong-rank-revealing-qr-python/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A NumPy/SciPy implementation of the **strong rank-revealing QR (sRRQR)
factorization** of Gu & Eisenstat (1996) — a pivoted QR decomposition with
guaranteed bounds, useful for **numerical rank determination, column subset
selection (CSSP), interpolative decomposition (ID), low-rank approximation**
and approximate null spaces:

```
M[:, perm] = Q @ R,      R = [ A  B ]      A : k x k upper triangular
                             [ 0  C ]
```

such that, for a user-chosen `f > 1`,

* every entry of `inv(A) @ B` is bounded by `f`,
* `||C[:, j]|| * ||inv(A)[i, :]|| <= f`,
* `sigma_i(A) >= sigma_i(M) / q1` and `sigma_j(C) <= q1 * sigma_{k+j}(M)`,
  with `q1 = sqrt(1 + 2 f^2 k (n-k))`.

Unlike ordinary QR with column pivoting (which fails, e.g., on Kahan
matrices), these bounds are **guaranteed** and are **checked on the returned
factors** before the function returns.

## Installation

```bash
pip install git+https://github.com/corentingenton/strong-rank-revealing-qr-python
```

Requires Python ≥ 3.10, NumPy ≥ 1.22, SciPy ≥ 1.8.

## Quick start

```python
import numpy as np
from srrqr import srrqr

M = np.random.default_rng(0).standard_normal((500, 80))

res = srrqr(M)                 # numerical rank with tol = max(m, n) * eps
res = srrqr(M, tol=1e-8)       # columns of C have norm <= 1e-8 * max_j ||M[:, j]||
res = srrqr(M, rank=20, f=1.1) # fixed rank, tighter bound

Q, R, perm, k = res            # the result can be unpacked
np.allclose(M[:, perm], Q @ R) # True

res.columns          # indices of the k selected columns (column subset selection)
res.interpolative()  # T with M ≈ M[:, res.columns] @ T, |T| <= f
res.null_space()     # approximate right null space, entries bounded by f
res.A, res.B, res.C  # blocks of R
res.info             # number of interchanges, exact rho_hat, max |inv(A) B|, ...
```

### Methods

| `method=` | what it does | cost |
|---|---|---|
| `"qrcp"` (default) | LAPACK QR with column pivoting, then strong interchanges (Algorithm 4 of the paper as a post-processor) | ≈ one QRCP |
| `"gu-eisenstat"` | Algorithm 5 of the paper (pure NumPy, rank found on the fly) | slower, reference implementation |

Both are followed by the same certification: the R-factor of `M[:, perm]` is
recomputed by a Householder QR and the bounds are verified with exactly
recomputed `inv(A) B`, row norms of `inv(A)` and column norms of `C`.

### Randomized variant (m ≫ n)

```python
from srrqr import randomized_srrqr
res = randomized_srrqr(M, tol=1e-8, d=None, kind="srht", rng=0)
```

The columns are selected on a sketch `S @ M` (subsampled randomized Hadamard
transform computed with a fast Walsh–Hadamard transform, or Gaussian), then
`M[:, perm]` is factored. With `certify=True` (default) the bounds are then
enforced on `M` itself, so the guarantees are deterministic.

### Input checking

`M` must be a real 2-D array-like with finite entries (it is copied and
converted to float64, never modified). Complex and sparse inputs, NaN/inf,
`f <= 1`, `rank` outside `[0, min(m, n)]` or `tol` and `rank` given together
raise an error. A `SRRQRWarning` is emitted if the requested rank exceeds the
numerical rank of `M`.

## Numerical details

Compared with a direct transcription of the paper, the implementation

* updates the column permutation with exactly the same operations as `R`;
* computes Householder vectors without cancellation (Parlett's formula);
* downdates column norms with the LAPACK `xLAQP2` safeguard and recomputes them
  when cancellation could make them inaccurate (Gu & Eisenstat, §5.2) —
  a naive `sqrt(gamma**2 - c**2)` produces NaNs on Kahan matrices;
* guards the row-norm update of `inv(A)` against cancellation;
* certifies the final factorization with recomputed quantities.

## Tests

```bash
pip install -e ".[test]"
pytest
```

The test suite checks every guarantee from scratch on random, graded, Kahan and
rank-deficient matrices of all shapes, including cases that require many
interchanges, and tests the kernels without the final certification
(which would otherwise mask errors in the updating formulas).

## Origin and disclaimer

This implementation was first written by hand as a semester project of the
Master in Computational Science and Engineering at
[EPFL](https://www.epfl.ch) (Fall 2024). It was then reviewed, corrected
(column-permutation bookkeeping, numerically safe norm downdating, final
certification) and packaged with the help of
[Claude](https://claude.ai) (Anthropic).

The semester project was supervised by
[Prof. Laura Grigori](https://people.epfl.ch/laura.grigori)
([HPNALGS chair](https://www.epfl.ch/labs/hpnalgs/), EPFL) and
[Zhipeng Xue](https://people.epfl.ch/zhipeng.xue), whom I thank for their
guidance and their help in correcting the implementation.

**Disclaimer.** The code is extensively tested (every guarantee of the
factorization is checked from scratch on the returned factors), but it may
still contain mistakes. It is provided "as is", without warranty of any kind.
If you find a bug or an inaccuracy, please open an
[issue](https://github.com/corentingenton/strong-rank-revealing-qr-python/issues)
or write to [corentin.genton@ik.me](mailto:corentin.genton@ik.me).

## Citing

If you use this code in academic work, please cite the original paper and,
if you wish, this repository (GitHub's *"Cite this repository"* button uses
[CITATION.cff](CITATION.cff)).

## References

* M. Gu and S. C. Eisenstat, *Efficient algorithms for computing a strong
  rank-revealing QR factorization*, SIAM J. Sci. Comput. 17(4):848–869, 1996.
* X. Xing, *Strong rank revealing QR decomposition* (MATLAB), MATLAB Central
  File Exchange 69139 — reference implementation that inspired the
  interchange step.
* L. Grigori and Z. Xue, *Randomized strong rank-revealing QR for column
  subset selection and low-rank matrix approximation*,
  [arXiv:2503.18496](https://arxiv.org/abs/2503.18496), 2025 — the
  sketch-and-select approach behind `randomized_srrqr`.

## License

[MIT](LICENSE): free to use, modify and redistribute, including commercially;
just keep the copyright notice.
