"""Strong rank-revealing QR factorization (Gu & Eisenstat, 1996).

>>> import numpy as np
>>> from srrqr import srrqr
>>> M = np.random.default_rng(0).standard_normal((100, 30))
>>> Q, R, perm, k = srrqr(M, rank=10)
>>> bool(np.allclose(M[:, perm], Q @ R))
True
"""
from ._api import SRRQRResult, SRRQRWarning, srrqr
from .randomized import randomized_srrqr, sketch

__all__ = ["srrqr", "randomized_srrqr", "sketch", "SRRQRResult", "SRRQRWarning"]
__version__ = "0.1.0"
