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

    def _tensor(self, values):
        data = np.ascontiguousarray(values, dtype=np.float32)
        memory = self._allocate(data.nbytes)
        self._check(
            self.runtime.aclrtMemcpy(
                memory, data.nbytes, C.c_void_p(data.ctypes.data), data.nbytes, 1
            )
        )
        dims = (C.c_int64 * data.ndim)(*data.shape)
        element_strides = [1] * data.ndim
        for axis in range(data.ndim - 2, -1, -1):
            element_strides[axis] = data.shape[axis + 1] * element_strides[axis + 1]
        strides = (C.c_int64 * data.ndim)(*element_strides)
        tensor = self.create_tensor(
            dims, data.ndim, 0, strides, 0, 2, dims, data.ndim, memory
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

    def _execute(self, name, args, argtypes):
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

    def _read(self, tensor):
        _, memory, shape = tensor
        result = np.empty(shape, dtype=np.float32)
        self._check(
            self.runtime.aclrtMemcpy(
                C.c_void_p(result.ctypes.data), result.nbytes, memory, result.nbytes, 2
            )
        )
        return result


class TestScalarCoefficients(_NativeCase):
    def _evaluate(self, input_value, mat_value, alpha, beta, expected):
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
        np.testing.assert_allclose(self._read(out), [[expected]], rtol=0, atol=1e-4)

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


if __name__ == "__main__":
    unittest.main()
