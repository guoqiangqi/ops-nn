#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host regression tests for the kernel UT generator's binary file contract."""

import itertools
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch
from torch.nn import functional as functional


class TestGeneratedInputDtypes(unittest.TestCase):
    def test_cli_files_match_requested_dtype_and_gradient(self):
        generator = Path(__file__).with_name("gen_data.py")
        cases = itertools.product(
            ("float16", "float32"), ((128,), (2, 3)), (0.01, -0.2)
        )
        for dtype_name, shape, slope in cases:
            with self.subTest(dtype=dtype_name, shape=shape, slope=slope):
                with tempfile.TemporaryDirectory() as output_dir:
                    subprocess.run(
                        [
                            sys.executable,
                            "-c",
                            "import runpy, sys; import numpy as np; "
                            "np.random.seed(41); sys.argv = sys.argv[1:]; "
                            "runpy.run_path(sys.argv[0], run_name='__main__')",
                            str(generator),
                            ",".join(map(str, shape)),
                            dtype_name,
                            str(slope),
                        ],
                        cwd=output_dir,
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    dtype = np.dtype(dtype_name)
                    arrays = []
                    for filename in (
                        "input_gradients.bin",
                        "input_features.bin",
                        "golden.bin",
                    ):
                        path = Path(output_dir) / filename
                        self.assertEqual(
                            path.stat().st_size, np.prod(shape) * dtype.itemsize
                        )
                        arrays.append(np.fromfile(path, dtype=dtype).reshape(shape))

                    gradients, features, golden = arrays
                    tensor = torch.tensor(
                        features.astype(np.float32), requires_grad=True
                    )
                    output = functional.leaky_relu(tensor, negative_slope=slope)
                    output.backward(torch.tensor(gradients.astype(np.float32)))
                    expected = tensor.grad.numpy().astype(dtype)
                    np.testing.assert_array_equal(golden, expected)

    def test_empty_shapes_only_check_cli_success_and_zero_byte_outputs(self):
        # Empty binary files carry no dtype information and no numeric gradient.
        # Keep this separate from the eight meaningful nonempty dtype cases.
        generator = Path(__file__).with_name("gen_data.py")
        for dtype_name, slope in itertools.product(
            ("float16", "float32"), (0.01, -0.2)
        ):
            with self.subTest(dtype=dtype_name, slope=slope):
                with tempfile.TemporaryDirectory() as output_dir:
                    result = subprocess.run(
                        [sys.executable, str(generator), "0", dtype_name, str(slope)],
                        cwd=output_dir,
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    for filename in (
                        "input_gradients.bin",
                        "input_features.bin",
                        "golden.bin",
                    ):
                        self.assertEqual(
                            (Path(output_dir) / filename).stat().st_size, 0
                        )


if __name__ == "__main__":
    unittest.main()
