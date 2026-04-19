import os
import numpy as np

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def pad_or_trim(array, target_len, pad_value=0):
    current_len = len(array)
    if current_len == target_len:
        return array
    if current_len > target_len:
        return array[:target_len]

    pad_shape = (target_len - current_len,) + array.shape[1:]
    pad = np.full(pad_shape, pad_value, dtype=array.dtype)
    return np.concatenate([array, pad], axis=0)