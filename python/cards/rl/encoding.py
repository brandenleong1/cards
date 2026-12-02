from __future__ import annotations

import numpy as np


def one_hot_encode(size: int, arr: np.ndarray, axis: int = 0, **kwargs) -> np.ndarray:
    if arr.ndim <= 1:
        out = np.zeros((size,), **kwargs)
        if arr.size:
            out[arr.astype(np.intp, copy = False)] = 1
        return out

    def one_hot_slice(arr: np.ndarray) -> np.ndarray:
        out = np.zeros((size,), **kwargs)
        if len(arr):
            out[arr] = 1
        return out

    return np.apply_along_axis(func1d = one_hot_slice, axis = axis, arr = arr)

