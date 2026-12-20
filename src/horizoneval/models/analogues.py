"""The method of analogues (Lorenz 1969): find the past moments that looked most like now, and forecast what
followed them.

Delay vectors of the last `dim` values; the forecast is the mean of what followed the `k` nearest past vectors.
Nonlinear and non-parametric, so it can use what lies in the phases of a series (the logistic map, a deterministic
function of its last value with a flat spectrum, is forecast almost perfectly). The naive-forecaster benchmark uses
it as the positive control of the surrogate test: a model that has phase skill where there is phase skill to find.
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from horizoneval.registry import forecaster

DIM, K = 3, 5


def analogue_forecast(Y: np.ndarray, h: int, dim: int = DIM, k: int = K) -> np.ndarray:
    _N, n = Y.shape
    M = n - dim - h + 1  # past delay vectors whose h following values are all known
    if M < k:
        return np.repeat(Y[:, -1:], h, axis=1)
    E = sliding_window_view(Y, dim, axis=1)[:, :M]  # (N, M, dim)
    fut = sliding_window_view(Y[:, dim:], h, axis=1)[:, :M]  # (N, M, h): what followed each vector
    d = ((E - Y[:, None, -dim:]) ** 2).sum(axis=2)
    near = np.argpartition(d, k - 1, axis=1)[:, :k]
    return np.take_along_axis(fut, near[:, :, None], axis=1).mean(axis=1)


@forecaster("analogues")
def analogues(Y: np.ndarray, h: int, period: int | None = None) -> np.ndarray:
    return analogue_forecast(Y, h)
