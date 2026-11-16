# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""NPU unit regressions for the installed deterministic ACLNN package.

Run directly after sourcing the custom vendor environment. INDEXPUT_TEST_DEVICE
selects the device; these tests do not import or invoke ops-test-kit.
"""

import os
import sys
import unittest
from pathlib import Path

import torch
import torch_npu  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "assets" / "determ"))
from golden import deterministic_e2e_golden  # noqa: E402
from run_v5_api_edges import DirectAclnn  # noqa: E402

ACL_FORMAT_NCHW = 0
ACL_FORMAT_NCL = 47
NCHW_SHAPE = (5, 2, 3, 65)
NCL_SHAPE = (5, 3, 65)
EMPTY_SELF_SHAPE = (5, 65)
UPDATE_INDICES = (3, 1, 3)
PATTERN_PERIOD = 17
PATTERN_CENTER = 8
PATTERN_SCALE = 8
REPETITIONS = 3


class DeterministicIndexPutNpuTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = int(os.environ.get("INDEXPUT_TEST_DEVICE", "0"))
        torch.npu.set_device(cls.device)
        torch.npu.set_compile_mode(jit_compile=False)
        torch.use_deterministic_algorithms(True)
        vendor = os.environ.get("ASCEND_CUSTOM_OPP_PATH", "").split(":")[0]
        if not vendor:
            raise RuntimeError("source the installed custom vendor environment")
        cls.api = DirectAclnn(Path(vendor))

    def check_format(self, shape, tensor_format, accumulate):
        count = 1
        for extent in shape:
            count *= extent
        x = (
            (torch.arange(count).float() % PATTERN_PERIOD - PATTERN_CENTER)
            / PATTERN_SCALE
        ).reshape(shape)
        indices = [torch.tensor(UPDATE_INDICES)]
        values = x[: len(UPDATE_INDICES)].clone().neg()
        expected = deterministic_e2e_golden(x, indices, values, accumulate)[0]
        previous = None
        for _ in range(REPETITIONS):
            work = x.npu()
            self.api(
                work,
                [i.npu() for i in indices],
                values.npu(),
                accumulate,
                tensor_format,
            )
            actual = work.cpu()
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            bits = actual.contiguous().view(torch.uint8)
            if previous is not None:
                self.assertTrue(torch.equal(bits, previous))
            previous = bits.clone()

    def test_nchw_first(self):
        self.check_format(NCHW_SHAPE, ACL_FORMAT_NCHW, False)

    def test_nchw_accumulate(self):
        self.check_format(NCHW_SHAPE, ACL_FORMAT_NCHW, True)

    def test_ncl_first(self):
        self.check_format(NCL_SHAPE, ACL_FORMAT_NCL, False)

    def test_ncl_accumulate(self):
        self.check_format(NCL_SHAPE, ACL_FORMAT_NCL, True)

    def check_empty(self, accumulate):
        original = torch.ones(EMPTY_SELF_SHAPE)
        work = original.npu()
        indices = [torch.empty(0, dtype=torch.int64, device=work.device)]
        values = torch.empty((0, EMPTY_SELF_SHAPE[1]), device=work.device)
        self.api(work, indices, values, accumulate)
        self.assertTrue(torch.equal(work.cpu(), original))

    def test_empty_first(self):
        self.check_empty(False)

    def test_empty_accumulate(self):
        self.check_empty(True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
