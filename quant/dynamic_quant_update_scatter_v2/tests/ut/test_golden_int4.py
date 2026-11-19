#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import importlib.util
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np


def load_reference():
    path = Path(__file__).resolve().parents[1] / "assets" / "golden.py"
    spec = importlib.util.spec_from_file_location("dqv2_test_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestInt4Reference(unittest.TestCase):
    def test_wire_nibbles_without_ml_dtypes(self):
        load_reference()
        with patch.dict(sys.modules, {"ml_dtypes": None}):
            ref = load_reference()
        self.assertIsNone(ref._int4)
        expected = np.arange(-8, 8, dtype=np.int8)
        for values in (expected, expected[:-1]):
            for wire in (values.view(np.uint8), values.view(np.uint8) & 15):
                actual = ref._unpack_int4(ref._pack_int4(wire), values.size)
                self.assertEqual(actual.dtype, np.int8)
                np.testing.assert_array_equal(actual, values)

    def test_native_output_keeps_int4_dtype(self):
        ref = load_reference()
        if ref._int4 is None:
            self.skipTest("native INT4 dtype unavailable")
        values = np.arange(-8, 8, dtype=np.int8)
        actual = ref._unpack_int4(ref._pack_int4(values), values.size)
        self.assertEqual(actual.dtype.name, "int4")
        np.testing.assert_array_equal(actual.astype(np.int8), values)


if __name__ == "__main__":
    unittest.main()
