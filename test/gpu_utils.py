# SPDX-License-Identifier: Apache-2.0
"""helpers shared by the GPU tests: bfloat16 data as bit patterns (numpy has
no bfloat16) and rounding tolerances."""

import numpy as np


def bf16_round(x: np.ndarray) -> np.ndarray:
    """round float32 values to the nearest bfloat16 (ties to even)."""
    u = x.astype(np.float32).view(np.uint32).astype(np.uint64)
    u = ((u + 0x7fff + ((u >> 16) & 1)) >> 16) << 16
    return u.astype(np.uint32).view(np.float32)


def to_tv(x: np.ndarray, dtype):
    """device tensor of dtype from a numpy array (bfloat16 from float32
    values already representable in bfloat16)."""
    from cumm import dtypes
    from cumm import tensorview as tv
    if dtype == dtypes.bfloat16:
        bits = (x.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
        return tv.from_numpy(bits).type_view(tv.bfloat16).cuda()
    return tv.from_numpy(x).cuda()


def from_tv(ten, dtype) -> np.ndarray:
    from cumm import dtypes
    from cumm import tensorview as tv
    if dtype == dtypes.bfloat16:
        bits = ten.cpu().type_view(tv.uint16).numpy()
        return (bits.astype(np.uint32) << 16).view(np.float32)
    return ten.cpu().numpy()


def rounding_eps(dtype):
    from cumm import dtypes
    if dtype == dtypes.float16:
        return 2.0**-11
    if dtype == dtypes.bfloat16:
        return 2.0**-8
    return 2.0**-24


def gen_data(rng, shape, dtype) -> np.ndarray:
    """uniform(-1, 1) values exactly representable in dtype, as a numpy
    array (float32 for bfloat16)."""
    from cumm import dtypes
    x = rng.uniform(-1, 1, size=shape)
    if dtype == dtypes.bfloat16:
        return bf16_round(x)
    return x.astype(dtypes.get_npdtype(dtype))


def zeros_tv(shape, dtype):
    from cumm import tensorview as tv
    return tv.zeros(list(shape), dtype.tv_dtype, 0)


def rounding_atol(dtype_out, dtype_acc, k, scale) -> float:
    """absolute tolerance from the rounding of the accumulator and output.
    scale is max |reference|; a wrong kernel misses by about scale.
    """
    scale = max(1.0, scale)
    return scale * (4 * rounding_eps(dtype_acc) * np.sqrt(k) +
                    2 * rounding_eps(dtype_out))
