# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# Native setup/tensor-lifecycle adapter adapted from the Addmv scalar regression adapter (same CANN-2.0 license).
# Python adaptation and numerical regression cases: Ivan Yampolskiy.
"""Opt-in numerical regression against an explicitly selected native libopapi.

After installing the PR build and sourcing its CANN environment, run:
  CANN_RUN_NPU_TESTS=1 CANN_TEST_OPAPI_LIBRARY=/absolute/path/to/libopapi.so \
    python3 -m unittest discover -s THIS_TEST_DIRECTORY -p 'test_*.py' -v

Without the opt-in flag this module neither loads CANN nor initializes a device.
The printed library SHA-256 identifies the artifact actually exercised.
"""

import ctypes as C
import ctypes.util
import hashlib
import os
from pathlib import Path
import unittest

import numpy as np


@unittest.skipUnless(
    os.environ.get("CANN_RUN_NPU_TESTS") == "1",
    "explicit native NPU test opt-in required",
)
class _NativeCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        library = Path(os.environ["CANN_TEST_OPAPI_LIBRARY"])
        if not library.is_absolute() or not library.is_file():
            raise ValueError(
                "CANN_TEST_OPAPI_LIBRARY must name the absolute PR-built library"
            )
        print(
            "Native libopapi SHA-256:", hashlib.sha256(library.read_bytes()).hexdigest()
        )
        cls.runtime = C.CDLL("libascendcl.so", mode=C.RTLD_GLOBAL)
        cls.opapi = C.CDLL(str(library), mode=C.RTLD_GLOBAL)
        signatures = {
            "aclInit": [C.c_void_p],
            "aclFinalize": [],
            "aclrtSetDevice": [C.c_int32],
            "aclrtResetDevice": [C.c_int32],
            "aclrtCreateStream": [C.POINTER(C.c_void_p)],
            "aclrtDestroyStream": [C.c_void_p],
            "aclrtSynchronizeStream": [C.c_void_p],
            "aclrtMalloc": [C.POINTER(C.c_void_p), C.c_size_t, C.c_int],
            "aclrtFree": [C.c_void_p],
            "aclrtMemcpy": [C.c_void_p, C.c_size_t, C.c_void_p, C.c_size_t, C.c_int],
        }
        for name, args in signatures.items():
            fn = getattr(cls.runtime, name)
            fn.argtypes, fn.restype = args, C.c_int
        status = cls.runtime.aclInit(C.c_void_p())
        if status != 0:
            raise RuntimeError(f"aclInit failed: {status}")
        cls.addClassCleanup(cls.runtime.aclFinalize)
        cls.device = int(os.environ.get("CANN_TEST_DEVICE_ID", "0"))
        status = cls.runtime.aclrtSetDevice(cls.device)
        if status != 0:
            raise RuntimeError(f"aclrtSetDevice failed: {status}")
        cls.addClassCleanup(cls.runtime.aclrtResetDevice, cls.device)
        cls.stream = C.c_void_p()
        status = cls.runtime.aclrtCreateStream(C.byref(cls.stream))
        if status != 0:
            raise RuntimeError(f"aclrtCreateStream failed: {status}")
        cls.addClassCleanup(cls.runtime.aclrtDestroyStream, cls.stream)
        cls.create_tensor = cls.opapi.aclCreateTensor
        cls.create_tensor.argtypes = [
            C.POINTER(C.c_int64),
            C.c_uint64,
            C.c_int,
            C.POINTER(C.c_int64),
            C.c_int64,
            C.c_int,
            C.POINTER(C.c_int64),
            C.c_uint64,
            C.c_void_p,
        ]
        cls.create_tensor.restype = C.c_void_p
        cls.destroy_tensor = cls.opapi.aclDestroyTensor
        cls.destroy_tensor.argtypes, cls.destroy_tensor.restype = [C.c_void_p], C.c_int
        cls.create_scalar = cls.opapi.aclCreateScalar
        cls.create_scalar.argtypes, cls.create_scalar.restype = (
            [C.c_void_p, C.c_int],
            C.c_void_p,
        )
        cls.destroy_scalar = cls.opapi.aclDestroyScalar
        cls.destroy_scalar.argtypes, cls.destroy_scalar.restype = [C.c_void_p], C.c_int

    def _check(self, status):
        self.assertEqual(status, 0)

    def _allocate(self, size):
        ptr = C.c_void_p()
        self._check(self.runtime.aclrtMalloc(C.byref(ptr), size, 0))
        self.addCleanup(self.runtime.aclrtFree, ptr)
        return ptr

    def _tensor(self, values, dtype=np.float32, nz=False):
        data = np.array(values, dtype=dtype, copy=True, order="C")
        storage = data
        if nz:
            if (
                data.dtype != np.float16
                or data.ndim != 2
                or any(v % 16 for v in data.shape)
            ):
                raise ValueError("NZ cases require aligned 2D FP16 data")
            k, n = data.shape
            storage = np.ascontiguousarray(
                data.reshape(k // 16, 16, n // 16, 16).transpose(2, 0, 1, 3)
            )
        memory = self._allocate(storage.nbytes)
        self._check(
            self.runtime.aclrtMemcpy(
                memory,
                storage.nbytes,
                C.c_void_p(storage.ctypes.data),
                storage.nbytes,
                1,
            )
        )
        dims = (C.c_int64 * data.ndim)(*data.shape)
        element_strides = [1] * data.ndim
        for axis in range(data.ndim - 2, -1, -1):
            element_strides[axis] = data.shape[axis + 1] * element_strides[axis + 1]
        strides = (C.c_int64 * data.ndim)(*element_strides)
        storage_dims = (C.c_int64 * storage.ndim)(*storage.shape)
        tensor = self.create_tensor(
            dims,
            data.ndim,
            1 if data.dtype == np.float16 else 0,
            strides,
            0,
            29 if nz else 2,
            storage_dims,
            storage.ndim,
            memory,
        )
        self.assertTrue(tensor)
        self.addCleanup(self.destroy_tensor, tensor)
        return C.c_void_p(tensor), memory, data.shape

    def _scalar(self, value):
        data = C.c_double(value)
        scalar = self.create_scalar(C.byref(data), 11)  # ACL_DOUBLE
        self.assertTrue(scalar)
        self.addCleanup(self.destroy_scalar, scalar)
        return C.c_void_p(scalar)

    def _verify_provider(self, name):
        class Info(C.Structure):
            _fields_ = [
                ("filename", C.c_char_p),
                ("base", C.c_void_p),
                ("symbol", C.c_char_p),
                ("address", C.c_void_p),
            ]

        dl = C.CDLL(ctypes.util.find_library("dl"))
        dl.dladdr.argtypes, dl.dladdr.restype = [C.c_void_p, C.POINTER(Info)], C.c_int
        info = Info()
        self.assertNotEqual(
            dl.dladdr(C.cast(getattr(self.opapi, name), C.c_void_p), C.byref(info)), 0
        )
        self.assertEqual(
            Path(info.filename.decode()).resolve(),
            Path(os.environ["CANN_TEST_OPAPI_LIBRARY"]).resolve(),
        )

    def _execute(self, name, args, argtypes):
        self._verify_provider(name + "GetWorkspaceSize")
        self._verify_provider(name)
        query = getattr(self.opapi, name + "GetWorkspaceSize")
        query.argtypes = argtypes + [C.POINTER(C.c_uint64), C.POINTER(C.c_void_p)]
        query.restype = C.c_int
        size, executor = C.c_uint64(), C.c_void_p()
        self._check(query(*args, C.byref(size), C.byref(executor)))
        workspace = self._allocate(size.value) if size.value else C.c_void_p()
        run = getattr(self.opapi, name)
        run.argtypes, run.restype = (
            [C.c_void_p, C.c_uint64, C.c_void_p, C.c_void_p],
            C.c_int,
        )
        self._check(run(workspace, size.value, executor, self.stream))
        self._check(self.runtime.aclrtSynchronizeStream(self.stream))

    def _read(self, tensor, dtype=np.float32):
        _, memory, shape = tensor
        result = np.empty(shape, dtype=dtype)
        self._check(
            self.runtime.aclrtMemcpy(
                C.c_void_p(result.ctypes.data), result.nbytes, memory, result.nbytes, 2
            )
        )
        return result


class TestScalarCoefficients(_NativeCase):
    def _evaluate(
        self, input_value, mat_value, alpha, beta, expected, rtol=0, atol=1e-4
    ):
        self_tensor = self._tensor([[input_value]])
        mat = self._tensor([[mat_value]])
        vec = self._tensor([[1.0]])
        out = self._tensor([[np.nan]])
        args = [
            self_tensor[0],
            mat[0],
            vec[0],
            self._scalar(beta),
            self._scalar(alpha),
            out[0],
            0,
        ]
        self._execute("aclnnAddmm", args, [C.c_void_p] * 6 + [C.c_int8])
        np.testing.assert_allclose(self._read(out), [[expected]], rtol=rtol, atol=atol)

    def test_small_nonzero_alpha(self):
        for alpha in (1e-8, -1e-8):
            with self.subTest(alpha=alpha):
                self._evaluate(0.0, 1e10, alpha, 0.0, 1e10 * alpha)

    def test_small_nonzero_beta(self):
        for beta in (1e-8, -1e-8):
            with self.subTest(beta=beta):
                self._evaluate(1e10, 0.0, 0.0, beta, 1e10 * beta)

    def test_coefficients_near_one(self):
        coefficient = float(np.nextafter(np.float32(1), np.float32(2)))
        expected = np.float32(1e8 * coefficient)
        self._evaluate(0.0, 1e8, coefficient, 0.0, expected)
        self._evaluate(1e8, 0.0, 0.0, coefficient, expected)

    def test_exact_zero_still_ignores_disabled_nan_inputs(self):
        self._evaluate(np.nan, np.nan, 0.0, 0.0, 0.0)
        self._evaluate(3.0, np.nan, 0.0, 1.0, 3.0)
        self._evaluate(np.nan, 3.0, 1.0, 0.0, 3.0)

    def test_double_precision_small_coefficients(self):
        # 1e-40 is a normal double, a float subnormal and far below float epsilon.
        # Routing on the truncated float value selects the zero graph and returns
        # 0; routing on the double value applies the coefficient. 1e10 * 1e-40 =
        # 1e-30 is a single rounding of the same two FP32 operands, so the exact
        # product can be asserted instead of an absolute tolerance.
        expected = np.float32(np.float32(1e10) * np.float32(1e-40))
        self._evaluate(0.0, 1e10, 1e-40, 0.0, expected, atol=0)
        self._evaluate(1e10, 0.0, 0.0, 1e-40, expected, atol=0)

    def test_double_precision_unit_neighbor_coefficients(self):
        # 1+2^-24 is a double neighbour of one whose float conversion is exactly
        # 1.0f. Routing must not treat it as zero (the baseline epsilon test did
        # for smaller values) and the magnitude must stay unchanged, because the
        # float multiplier really is 1.0f. Whether the extra multiply is skipped
        # is a kernel-count property; it is not observable numerically.
        near_one = 1.0 + 2.0**-24
        self.assertEqual(np.float32(near_one), np.float32(1.0))
        self.assertNotEqual(near_one, 1.0)
        self._evaluate(0.0, 1e8, near_one, 0.0, np.float32(1e8), atol=0)
        self._evaluate(1e8, 0.0, 0.0, near_one, np.float32(1e8), atol=0)

    def test_subnormal_underflow_coefficient_still_multiplies(self):
        # 1e-46 is nonzero as a double but truncates to 0.0f in the Muls/Axpy
        # multiplier. The coefficient must still reach the multiply: with an Inf
        # matmul that produces NaN instead of the zero-graph fill.
        tiny = 1e-46
        self._evaluate(0.0, np.inf, tiny, 0.0, np.nan)
        self._evaluate(np.inf, 0.0, 0.0, tiny, np.nan)

    def _expect_aliased(self, bias, left, right, alpha, beta, expected, cube):
        source, mat1, mat2 = (
            self._tensor(bias),
            self._tensor(left),
            self._tensor(right),
        )
        args = [
            source[0],
            mat1[0],
            mat2[0],
            self._scalar(beta),
            self._scalar(alpha),
            source[0],
            cube,
        ]
        self._execute("aclnnAddmm", args, [C.c_void_p] * 6 + [C.c_int8])
        np.testing.assert_array_equal(self._read(source), expected)

    def test_near_unit_float_coefficient_scaling_is_preserved(self):
        # nextafter(1.0f, 2.0f) is FP32-representable, so the multiplier really is
        # 1+2^-23 and 2^20 * (1+2^-23) = 2^20 + 2^-3 is exact. Aliased output keeps
        # the GemmV3 gate and the FMM gate (DAV_3510 only) applicable, and every
        # scaling-free route (FMM add, GemmV3, matmul-with-bias) or an over-eager
        # unit shortcut shows up as an exact one-ULP difference.
        near_one = float(np.nextafter(np.float32(1), np.float32(2)))
        expected = np.float32(2.0**20 + 2.0**-3)
        for cube in (0, 3):
            with self.subTest(coefficient="alpha", cube=cube):
                self._expect_aliased(
                    np.zeros((16, 16), dtype=np.float32),
                    np.full((16, 16), 2.0**10, dtype=np.float32),
                    np.eye(16, dtype=np.float32) * 2.0**10,
                    near_one,
                    1.0,
                    np.full((16, 16), expected, dtype=np.float32),
                    cube,
                )
            with self.subTest(coefficient="beta", cube=cube):
                self._expect_aliased(
                    np.full((16, 16), 2.0**20, dtype=np.float32),
                    np.zeros((16, 16), dtype=np.float32),
                    np.zeros((16, 16), dtype=np.float32),
                    1.0,
                    near_one,
                    np.full((16, 16), expected, dtype=np.float32),
                    cube,
                )

    def test_inplace_and_full_bias_coefficients_near_one(self):
        # Full 2D bias is FMM-compatible on 950; aliasing is a GemmV3 condition.
        # Numerics alone do not prove route selection; retain device route traces.
        near_one = float(np.nextafter(np.float32(1), np.float32(2)))
        for inplace in (False, True):
            for cube in (0, 3):
                for alpha, beta in ((1.0, 1.0), (near_one, 1.0), (1.0, near_one)):
                    with self.subTest(
                        inplace=inplace, alpha=alpha, beta=beta, cube=cube
                    ):
                        bias = np.full((32, 32), 2**20, dtype=np.float32)
                        left = np.eye(32, dtype=np.float32)
                        right = np.full((32, 32), 2**20, dtype=np.float32)
                        source, mat1, mat2 = (
                            self._tensor(bias),
                            self._tensor(left),
                            self._tensor(right),
                        )
                        out = (
                            source
                            if inplace
                            else self._tensor(np.full_like(bias, np.nan))
                        )
                        args = [
                            source[0],
                            mat1[0],
                            mat2[0],
                            self._scalar(beta),
                            self._scalar(alpha),
                            out[0],
                            cube,
                        ]
                        self._execute("aclnnAddmm", args, [C.c_void_p] * 6 + [C.c_int8])
                        expected = np.float32(beta) * bias + np.float32(alpha) * (
                            left @ right
                        )
                        np.testing.assert_allclose(
                            self._read(out), expected, rtol=0, atol=0
                        )

    def _weight_nz(self, alpha, beta, right, bias_value=1024):
        bias = np.full((32, 32), bias_value, dtype=np.float16)
        left = np.ones((32, 32), dtype=np.float16)
        if alpha == 0:
            left.fill(np.nan)
        if beta == 0:
            bias.fill(np.nan)
        out = self._tensor(np.full((32, 32), np.nan), dtype=np.float16)
        args = [
            self._tensor(bias, dtype=np.float16)[0],
            self._tensor(left, dtype=np.float16)[0],
            self._tensor(right, dtype=np.float16, nz=True)[0],
            self._scalar(beta),
            self._scalar(alpha),
            out[0],
            0,
        ]
        self._execute("aclnnAddmmWeightNz", args, [C.c_void_p] * 6 + [C.c_int8])
        expected = np.zeros((32, 32), dtype=np.float32)
        if alpha != 0:
            expected += alpha * (left.astype(np.float32) @ right.astype(np.float32))
        elif beta != 0:
            # Measured on Ascend910B3 / CANN 9.3.0-beta.1: on the WeightNZ route
            # with beta != 0 the matmul operand is still multiplied by alpha, so
            # an alpha of exactly 0 does not discard it and 0 * NaN propagates.
            # The unpatched baseline library behaves the same here, so this is
            # documented platform behaviour rather than an effect of the exact
            # coefficient comparison; beta == 0 keeps the route that drops it.
            expected += np.float32(alpha) * (
                left.astype(np.float32) @ right.astype(np.float32)
            )
        if beta != 0:
            expected += beta * bias.astype(np.float32)
        np.testing.assert_array_equal(
            self._read(out, np.float16), expected.astype(np.float16)
        )

    def test_weight_nz_representable_small_beta_and_exact_zero(self):
        small = float(np.nextafter(np.float16(0), np.float16(1)))
        # alpha=1 exercises the real matmul scaling in the WeightNZ graph; alpha=0
        # still takes that route when beta != 0 (measured on 910B3 / CANN
        # 9.3.0-beta.1, see _weight_nz), so its NaN operand propagates by design.
        # Zero matmul keeps the small beta contribution visible.
        for alpha in (0.0, 1.0):
            for beta in (0.0, small, -small):
                with self.subTest(alpha=alpha, beta=beta):
                    self._weight_nz(alpha, beta, np.zeros((32, 32), dtype=np.float16))
        # Nonuniform data independently protects the actual ND -> NZ packing.
        right = (np.arange(1024).reshape(32, 32) % 7).astype(np.float16)
        self._weight_nz(1.0, 0.0, right)

    def test_weight_nz_small_nonzero_beta_keeps_bias_term(self):
        # 1e-8 is far below float epsilon yet nonzero, so the WeightNZ beta==0
        # route, which drops the bias term entirely, must not be selected. A NaN
        # bias makes that route decision observable without depending on the
        # pending FP16 coefficient-rounding contract: the beta=0 control in
        # test_weight_nz_representable_small_beta_and_exact_zero returns 0, while
        # beta=+/-1e-8 here must propagate NaN.
        zeros = np.zeros((32, 32), dtype=np.float16)
        for beta in (1e-8, -1e-8):
            with self.subTest(beta=beta):
                self._weight_nz(1.0, beta, zeros, bias_value=np.nan)

    @unittest.skipUnless(
        os.environ.get("CANN_TEST_WEIGHT_NZ_HIGH_PRECISION_CONTRACT") == "1",
        "higher-precision FP16 coefficient contract awaits maintainer agreement",
    )
    def test_weight_nz_beta_below_fp16_range_contract_probe(self):
        # Known unresolved Nov 1 observation: beta=1e-8 narrows to FP16 zero.
        # Enable this proposed-reference probe separately; do not count its skip
        # or the representable-subnormal control as resolution of that failure.
        self._weight_nz(1.0, 1e-8, np.zeros((32, 32), dtype=np.float16))


if __name__ == "__main__":
    unittest.main()
