"""A plain linear forecaster: least-squares AR(p) with intercept on the first differences, fitted per series.

The linear control of the naive-forecaster benchmark: whatever it gains, a linear model gets, so it must show no
phase skill in the surrogate test and no arrow of time.
"""

import numpy as np

from horizoneval.registry import forecaster

P = 16


@forecaster("linear_ar")
def linear_ar(Y: np.ndarray, h: int, period: int | None = None) -> np.ndarray:
    from horizoneval.ladder import ar_forecast

    p = int(max(1, min(P, (Y.shape[1] - 2) // 8)))
    return ar_forecast(Y, h, 1, np.arange(1, p + 1))
