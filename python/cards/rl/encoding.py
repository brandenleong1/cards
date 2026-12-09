from __future__ import annotations

import functools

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


@functools.lru_cache(maxsize = None)
def seat_rotation(num_players: int, turn_idx: int) -> np.ndarray:
    return (np.arange(num_players) + turn_idx) % num_players


def rotate_seats(arr: np.ndarray, turn_idx: int, axis: int = 0) -> np.ndarray:
    return np.take(arr, seat_rotation(arr.shape[axis], turn_idx), axis = axis)

