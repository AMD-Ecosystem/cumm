# SPDX-License-Identifier: Apache-2.0
"""GPU GEMM tests: build a set of prebuilt kernels and compare every kernel
with a numpy reference, for plain, transposed, split-K and gather/scatter
(shuffle) problems with sizes that are not tile multiples.

Set CUMM_TEST_BUILD_DIR to keep the built module between runs.
"""

import os
from pathlib import Path
from typing import List

import numpy as np
import pytest

from cumm.constants import CUMM_CPU_ONLY_BUILD

pytestmark = pytest.mark.skipif(CUMM_CPU_ONLY_BUILD,
                                reason="needs a GPU build of cumm")

_BUILD_ROOT = Path(
    os.getenv("CUMM_TEST_BUILD_DIR",
              str(Path(__file__).parent / "build" / "test_gemm")))


def _simt_params():
    from cumm.gemm import kernel
    from cumm.gemm.main import (GemmAlgoParams, gen_gemm_params,
                                gen_shuffle_params)
    res = []
    for ds in ["f32,f32,f32,f32,f32", "f16,f16,f16,f32,f32",
               "f16,f16,f16,f16,f16"]:
        res += gen_gemm_params((64, 64, 8) if ds.startswith("f32") else
                               (64, 64, 16), (32, 32, 8), 2, ds,
                               kernel.GemmAlgo.Simt, None)
    for ta in [False, True]:
        res.append(
            GemmAlgoParams((128, 128, 8), (32, 64, 8), 2,
                           "f32,f32,f32,f32,f32", ta, False, False,
                           kernel.GemmAlgo.Simt, None, splitk_serial=True))
    res += gen_gemm_params((64, 64, 32), (32, 32, 32), 2, "s8,s8,s32,s32,s32",
                           kernel.GemmAlgo.SimtDP4A, None)
    res += gen_shuffle_params((64, 128, 8), (32, 64, 8),
                              ["f32,f32,f32,f32,f32"], 2,
                              kernel.GemmAlgo.Simt, None)
    res += gen_shuffle_params((64, 64, 16), (32, 32, 8),
                              ["f16,f16,f16,f32,f32"], 2,
                              kernel.GemmAlgo.Simt, None)
    return res


def build_gemm_module(params, name: str):
    import pccm
    from cumm.common import get_hip_build_kwargs
    from cumm.gemm.main import GemmMainUnitTest
    cu = GemmMainUnitTest(params)
    # a namespace per module: pybind11 refuses two modules binding the same
    # C++ type in one process.
    cu.namespace = f"gemm_test.{name}"
    build_dir = _BUILD_ROOT / name
    lib = pccm.builder.build_pybind([cu],
                                     build_dir / name,
                                     build_dir=build_dir / "build",
                                     pybind_file_suffix=".cc",
                                     verbose=False,
                                     disable_anno=True,
                                     std="c++17",
                                     **get_hip_build_kwargs())
    return getattr(lib.gemm_test, name).GemmMainUnitTest


@pytest.fixture(scope="module")
def simt_lib():
    params = _simt_params()
    lib = build_gemm_module(params, "gemm_simt")
    return lib, params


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


def _eps(dtype):
    from cumm import dtypes
    if dtype == dtypes.float16:
        return 2.0**-11
    if dtype == dtypes.bfloat16:
        return 2.0**-8
    return 2.0**-24


def _atol(dtype_c, dtype_acc, k, scale):
    """absolute tolerance from the rounding of the accumulator and output.
    scale is max |reference|; a wrong kernel misses by about scale.
    """
    from cumm import dtypes
    scale = max(1.0, scale)
    return scale * (4 * _eps(dtype_acc) * np.sqrt(k) + 2 * _eps(dtype_c))


def run_gemm_case(lib, desp, m, n, k, split_k_slices=1, seed=0):
    from cumm import dtypes
    from cumm import tensorview as tv
    rng = np.random.default_rng(seed)
    dta = dtypes.get_dtype_from_tvdtype(desp.dtype_a)
    dtc = dtypes.get_dtype_from_tvdtype(desp.dtype_c)
    dtacc = dtypes.get_dtype_from_tvdtype(desp.dacc)
    dtb = dtypes.get_dtype_from_tvdtype(desp.dtype_b)
    npa = np.float32 if dta == dtypes.bfloat16 else dtypes.get_npdtype(dta)
    npc = np.float32 if dtc == dtypes.bfloat16 else dtypes.get_npdtype(dtc)
    shuffle = desp.shuffle_type
    ShuffleStrideType = tv.gemm.ShuffleStrideType
    if dta == dtypes.int8:
        def gen(shape):
            return rng.integers(-2, 3, size=shape).astype(np.int8)
    elif dta == dtypes.bfloat16:
        def gen(shape):
            return bf16_round(rng.uniform(-1, 1, size=shape))
    else:
        def gen(shape):
            return rng.uniform(-1, 1, size=shape).astype(npa)
    keep = []
    params = tv.gemm.GemmParams()
    params.algo_desp = desp
    params.split_k_slices = split_k_slices
    if shuffle == ShuffleStrideType.ShuffleAC:
        rows = m + 37
        a = gen([rows, k])
        b = gen([n, k]) if desp.trans_b else gen([k, n])
        a_inds = rng.permutation(rows)[:m].astype(np.int32)
        c_inds = rng.permutation(rows)[:m].astype(np.int32)
        bm = b.T if desp.trans_b else b
        ref_rows = a[a_inds].astype(np.float64) @ bm.astype(np.float64)
        c = np.zeros([rows, n], dtype=npc)
        ref = c.astype(np.float64)
        ref[c_inds] = ref_rows
        keep += [a_inds, c_inds]
        params.a_inds = tv.from_numpy(a_inds).cuda()
        params.c_inds = tv.from_numpy(c_inds).cuda()
    elif shuffle == ShuffleStrideType.ShuffleAB:
        # wgrad-like: C[k_a, k_b] = A[a_inds].T @ B[b_inds]
        rows = k + 29
        a = gen([rows, m])
        b = gen([rows, n])
        a_inds = rng.permutation(rows)[:k].astype(np.int32)
        b_inds = rng.permutation(rows)[:k].astype(np.int32)
        ref = a[a_inds].T.astype(np.float64) @ b[b_inds].astype(np.float64)
        c = np.zeros([m, n], dtype=npc)
        keep += [a_inds, b_inds]
        params.a_inds = tv.from_numpy(a_inds).cuda()
        params.b_inds = tv.from_numpy(b_inds).cuda()
    else:
        a = gen([k, m]) if desp.trans_a else gen([m, k])
        b = gen([n, k]) if desp.trans_b else gen([k, n])
        am = a.T if desp.trans_a else a
        bm = b.T if desp.trans_b else b
        ref = am.astype(np.float64) @ bm.astype(np.float64)
        c = np.zeros([m, n], dtype=npc)
    keep += [a, b, c]
    a_tv = to_tv(a, dta)
    b_tv = to_tv(b, dtb)
    c_tv = to_tv(c, dtc)
    params.a = a_tv
    params.b = b_tv
    params.c = c_tv
    if desp.split_k_serial and split_k_slices > 1:
        ws = desp.query_workspace_size(m, n, k, split_k_slices)
        params.workspace = tv.zeros([ws], tv.uint8, 0)
    lib.matmul2(params)
    lib.device_synchronize()
    out = from_tv(c_tv, dtc).astype(np.float64)
    if dta == dtypes.int8:
        atol = 0
    else:
        atol = _atol(dtc, dtacc, k, np.abs(ref).max())
    np.testing.assert_allclose(out, ref, rtol=0, atol=atol,
                               err_msg=str(desp))


def test_simt_all_kernels(simt_lib):
    lib, _ = simt_lib
    desps = lib.get_all_algo_desp()
    assert len(desps) > 0
    for desp in desps:
        count = 0
        for m, n, k in [(129, 67, 77), (1000, 130, 264), (128, 64, 256)]:
            if not desp.supported(m, n, k):
                continue
            run_gemm_case(lib, desp, m, n, k)
            count += 1
        assert count > 0, str(desp)


def test_simt_split_k(simt_lib):
    lib, _ = simt_lib
    count = 0
    for desp in lib.get_all_algo_desp():
        if not desp.split_k_serial:
            continue
        run_gemm_case(lib, desp, 200, 136, 1024, split_k_slices=4)
        count += 1
    assert count > 0


def _device_algos():
    from cumm import tensorview as tv
    from cumm.constants import CUMM_HIP_BUILD
    from cumm.gemm.algospec.core import get_available_algo_str_from_gfx
    if not CUMM_HIP_BUILD:
        return []
    return get_available_algo_str_from_gfx(tv.get_device_arch())


def _matrix_params(algo):
    from cumm.gemm import kernel
    from cumm.gemm.algospec.core import TensorOp
    from cumm.gemm.main import (GemmAlgoParams, gen_gemm_params,
                                gen_shuffle_params)
    top = TensorOp((16, 16, 16))
    res = []
    for ds in ["f16,f16,f16,f32,f32", "f16,f16,f32,f32,f32",
               "bf16,bf16,bf16,f32,f32", "bf16,bf16,f32,f32,f32"]:
        res += gen_gemm_params((64, 64, 32), (32, 32, 32), 2, ds, algo, top)
    res += gen_gemm_params((128, 128, 32), (64, 64, 32), 2,
                           "f16,f16,f16,f32,f32", algo, top)
    res += gen_gemm_params((128, 64, 32), (64, 32, 32), 2,
                           "bf16,bf16,bf16,f32,f32", algo, top)
    for ta in [False, True]:
        res.append(
            GemmAlgoParams((64, 64, 32), (32, 32, 32), 2,
                           "f16,f16,f16,f32,f32", ta, False, False, algo, top,
                           splitk_serial=True))
    res += gen_shuffle_params((64, 64, 32), (32, 32, 32),
                              ["f16,f16,f16,f32,f32", "bf16,bf16,bf16,f32,f32"],
                              2, algo, top)
    return res


@pytest.mark.parametrize("algo_name", ["AmdMfma"])
def test_matrix_instruction_kernels(algo_name):
    """the AMD matrix-instruction family the device supports."""
    from cumm.gemm import kernel
    if algo_name not in _device_algos():
        pytest.skip(f"device has no {algo_name}")
    algo = kernel.GemmAlgo(algo_name)
    lib = build_gemm_module(_matrix_params(algo),
                            f"gemm_{algo_name.lower()}")
    desps = lib.get_all_algo_desp()
    assert len(desps) > 0
    for desp in desps:
        count = 0
        for m, n, k in [(136, 72, 96), (1000, 136, 264)]:
            if not desp.supported(m, n, k):
                continue
            run_gemm_case(lib, desp, m, n, k)
            count += 1
        assert count > 0, str(desp)
        if desp.split_k_serial:
            run_gemm_case(lib, desp, 200, 136, 1024, split_k_slices=4)
