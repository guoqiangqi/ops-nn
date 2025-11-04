#!/usr/bin/python3
# coding=utf-8
#
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

# python调用脚本，生成输入数据、真值数据，调用封装的模块

import os
import shutil
import unittest
import time
import numpy as np
import torch
import torch.utils.cpp_extension
import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests

PYTORCH_NPU_INSTALL_PATH = os.path.dirname(os.path.abspath(torch_npu.__file__))


def remove_build_path():
    default_build_root = torch.utils.cpp_extension.get_default_build_root()
    if os.path.exists(default_build_root):
        shutil.rmtree(default_build_root)


class TestCppExtensionsJIT(TestCase):

    def set_up(self):
        super().set_up()
        self.old_working_dir = os.getcwd()
        os.chdir(os.path.dirname(os.path.abspath(__file__)))

    def tear_down(self):
        super().tear_down()
        os.chdir(self.old_working_dir)

    def _test_jit_compile_extension_with_cpp(self):
        extra_ldflags = []
        extra_ldflags.append("-ltorch_npu")
        extra_ldflags.append(f"-L{PYTORCH_NPU_INSTALL_PATH}/lib")
        extra_include_paths = []
        extra_include_paths.append("./")
        extra_include_paths.append(os.path.join(PYTORCH_NPU_INSTALL_PATH, "include"))
        extra_include_paths.append(os.path.join(PYTORCH_NPU_INSTALL_PATH, "include/third_party/acl/inc"))

        module = torch.utils.cpp_extension.load(name="jit_extension",
                                                sources=["../extension_amp_update_scale.cpp"],
                                                extra_include_paths=extra_include_paths,
                                                extra_cflags=["-g"],
                                                extra_ldflags=extra_ldflags,
                                                verbose=True)
        # 输入数据
        torch.manual_seed(time.time())
        length = [1]
        low = np.iinfo(np.int32).min
        high = np.iinfo(np.int32).max
        current_scale = torch.rand(length, device='cpu', dtype=torch.float32)
        growth_tracker = torch.randint(low, high, length, device='cpu', dtype=torch.int32)
        found_inf = torch.rand(length, device='cpu', dtype=torch.float32)
        # 属性
        growthFactor = np.float32(np.random.rand())
        backoffFactor = np.float32(np.random.rand())
        growthInterval = np.random.randint(low, high + 1, dtype=np.int32)
        # 输出数据
        updatedScale_golden = 0
        updatedGrowthTracker_golden = 0
        # npu侧计算结果
        res = module.amp_update_scale_jit(current_scale.npu(), growth_tracker.npu(), found_inf.npu(),
                                      growthFactor, backoffFactor, growthInterval)
        updatedScale_golden = res[0].cpu()
        updatedGrowthTracker_golden = res[1].cpu()

        # cpu侧计算结果
        if (found_inf >= 1):
            current_scale *= backoffFactor
            growth_tracker = 0
        else:
            successful = growth_tracker + 1
            if (successful == growthInterval):
                current_scale *= growthFactor
                growth_tracker = 0
            else:
                growth_tracker = successful

        updatedScale = current_scale
        updatedGrowthTracker = growth_tracker
        
        print("=============assert==============")
        print("updatedScale_golden:", updatedScale_golden)
        print("updatedScale:", updatedScale)
        print("updatedGrowthTracker_golden:", updatedGrowthTracker_golden)
        print("updatedGrowthTracker:", updatedGrowthTracker)

         # 结果对比
        self.assertRtolEqual(updatedScale_golden, updatedScale)
        self.assertRtolEqual(updatedGrowthTracker_golden, updatedGrowthTracker)

    def test_jit_compile_extension_with_cpp(self):
        self._test_jit_compile_extension_with_cpp()

    @classmethod
    def set_up_class(cls):
        super().set_up_class()
        remove_build_path()

    @classmethod
    def tear_down_class(cls):
        remove_build_path()


if __name__ == '__main__':
    run_tests()
