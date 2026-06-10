# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import os
import glob
import pytest
import torch


CACHE_DIR = os.path.expanduser("~/.cache/torch_extensions/")
TORCH_EXTENSION_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestCompilationLogging:

    @pytest.mark.skipif(not os.path.exists(CACHE_DIR), reason="JIT缓存目录未找到")
    def test_build_ninja_exists(self):
        ninja_files = glob.glob(os.path.join(CACHE_DIR, "**/build.ninja"), recursive=True)
        assert len(ninja_files) > 0, "未找到build.ninja"

    @pytest.mark.skipif(not os.path.exists(CACHE_DIR), reason="JIT缓存目录未找到")
    def test_build_ninja_content(self):
        ninja_files = glob.glob(os.path.join(CACHE_DIR, "**/build.ninja"), recursive=True)
        if ninja_files:
            with open(ninja_files[0]) as f:
                content = f.read()
            assert len(content) > 0, "构建文件为空"
            assert "c++" in content or "ninja" in content, "构建文件中缺少编译命令"

    @pytest.mark.skipif(not glob.glob(os.path.join(CACHE_DIR, "**/build.log"), recursive=True), reason="未找到build.log - ninja编译不生成build.log")
    def test_build_log_exists(self):
        build_logs = glob.glob(os.path.join(CACHE_DIR, "**/build.log"), recursive=True)
        assert len(build_logs) > 0, "未找到build.log"

    @pytest.mark.skipif(not os.path.exists(CACHE_DIR), reason="JIT缓存目录未找到")
    def test_build_log_contains_compile_info(self):
        build_logs = glob.glob(os.path.join(CACHE_DIR, "**/build.log"), recursive=True)
        if build_logs:
            with open(build_logs[0]) as f:
                content = f.read()
            assert "-std=c++17" in content or "-fPIC" in content, "构建日志中缺少编译标志"
            assert "-lascendcl" in content, "构建日志中缺少ascendcl链接信息"

    def test_verbose_mode_flag_in_builder(self, torch_npu_available, cann_ops_nn_available):
        if not torch_npu_available or not cann_ops_nn_available:
            pytest.skip("torch_npu或cann_ops_nn不可用")
        from cann_ops_nn.op_builder.builder import OpBuilder
        import inspect
        load_sig = inspect.signature(OpBuilder.load)
        assert "verbose" in load_sig.parameters, "OpBuilder.load中未找到verbose参数"

    def test_verbose_default_value(self, torch_npu_available, cann_ops_nn_available):
        if not torch_npu_available or not cann_ops_nn_available:
            pytest.skip("torch_npu或cann_ops_nn不可用")
        from cann_ops_nn.op_builder.builder import OpBuilder
        import inspect
        load_sig = inspect.signature(OpBuilder.load)
        verbose_param = load_sig.parameters["verbose"]
        assert verbose_param.default is True, "verbose默认值应为True"


class TestRuntimeLogging:

    def test_error_message_contains_context(self):
        import cann_ops_nn
        x1 = torch.empty(16, 16, dtype=torch.float16, device="meta")
        x2 = torch.empty(32, 16, dtype=torch.float16, device="meta")
        try:
            torch.ops.cann_ops_nn.fused_mat_mul(x1, x2)
        except RuntimeError as e:
            error_msg = str(e)
            assert len(error_msg) > 0, "错误信息为空"
            assert "维度" in error_msg or "dimension" in error_msg.lower() or "match" in error_msg.lower(), "错误信息缺少上下文"

    def test_mat_mul_dtype_error_message(self):
        import cann_ops_nn
        import torch
        x1 = torch.empty(16, 32, dtype=torch.float16, device="meta")
        x2 = torch.empty(32, 16, dtype=torch.float32, device="meta")
        try:
            torch.ops.cann_ops_nn.mat_mul_v3(x1, x2)
        except RuntimeError as e:
            error_msg = str(e)
            assert "dtype" in error_msg.lower() or "类型" in error_msg, "dtype错误信息缺少类型描述"

    @pytest.mark.skipif(not torch.npu.is_available(), reason="NPU不可用")
    def test_device_error_message_contains_context(self):
        import torch
        import torch_npu
        x1_cpu = torch.randn(16, 32)
        x2_npu = torch.randn(32, 16).npu()
        try:
            torch.ops.cann_ops_nn.mat_mul_v3(x1_cpu, x2_npu)
        except RuntimeError as e:
            error_msg = str(e)
            assert "NPU" in error_msg or "device" in error_msg.lower() or "PrivateUse1" in error_msg, "设备错误信息缺少上下文"
