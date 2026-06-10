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
import pytest
import torch


def _get_builder_instance(torch_npu_available, cann_ops_nn_available):
    if not torch_npu_available or not cann_ops_nn_available:
        pytest.skip("torch_npu 或 cann_ops_nn 不可用")
    from cann_ops_nn.op_builder.builder import OpBuilder
    builder_instance = None
    for subclass in OpBuilder.__subclasses__():
        try:
            builder_instance = subclass()
            break
        except Exception:
            continue
    if builder_instance is None:
        pytest.skip("没有可用的 OpBuilder 子类进行测试")
    return builder_instance


class TestOpBuilderBase:

    def test_op_builder_is_abstract(self, torch_npu_available, cann_ops_nn_available):
        if not torch_npu_available or not cann_ops_nn_available:
            pytest.skip("torch_npu 或 cann_ops_nn 不可用")
        from cann_ops_nn.op_builder.builder import OpBuilder
        with pytest.raises(TypeError):
            OpBuilder("test_op")

    def test_op_builder_has_abstract_methods(self, torch_npu_available, cann_ops_nn_available):
        if not torch_npu_available or not cann_ops_nn_available:
            pytest.skip("torch_npu 或 cann_ops_nn 不可用")
        from cann_ops_nn.op_builder.builder import OpBuilder
        abstract_methods = OpBuilder.__abstractmethods__
        assert "sources" in abstract_methods
        assert "schema" in abstract_methods
        assert "register_meta" in abstract_methods

    def test_as_library_exists(self, torch_npu_available, cann_ops_nn_available):
        if not torch_npu_available or not cann_ops_nn_available:
            pytest.skip("torch_npu 或 cann_ops_nn 不可用")
        from cann_ops_nn.op_builder import get_as_library
        assert get_as_library() is not None

    def test_as_library_namespace(self, torch_npu_available, cann_ops_nn_available):
        if not torch_npu_available or not cann_ops_nn_available:
            pytest.skip("torch_npu 或 cann_ops_nn 不可用")
        from cann_ops_nn.op_builder import get_as_library
        assert get_as_library().ns == "cann_ops_nn"

    def test_schema_registration(self, torch_npu_available, cann_ops_nn_available):
        if not torch_npu_available or not cann_ops_nn_available:
            pytest.skip("torch_npu 或 cann_ops_nn 不可用")
        from cann_ops_nn.op_builder.builder import OpBuilder
        builder = _get_builder_instance(torch_npu_available, cann_ops_nn_available)
        assert builder.name is not None
        assert hasattr(torch.ops.cann_ops_nn, builder.name)


class TestOpBuilderSchema:

    def test_fused_mat_mul_builder_schema(self, torch_npu_available, cann_ops_nn_available):
        if not torch_npu_available or not cann_ops_nn_available:
            pytest.skip("torch_npu 或 cann_ops_nn 不可用")
        pytest.skip("重复实例化OpBuilder会导致schema重复注册")
        from cann_ops_nn.ops.matmul.fused_mat_mul import FusedMatMulOpBuilder
        builder = FusedMatMulOpBuilder()
        schema = builder.schema()
        assert "fused_mat_mul" in schema
        assert "Tensor x1" in schema
        assert "Tensor x2" in schema

    def test_mat_mul_builder_schema(self, torch_npu_available, cann_ops_nn_available):
        if not torch_npu_available or not cann_ops_nn_available:
            pytest.skip("torch_npu 或 cann_ops_nn 不可用")
        pytest.skip("重复实例化OpBuilder会导致schema重复注册")
        from cann_ops_nn.ops.matmul.mat_mul_v3 import MatMulOpBuilder
        builder = MatMulOpBuilder()
        schema = builder.schema()
        assert "mat_mul_v3" in schema
        assert "Tensor self" in schema
        assert "Tensor mat2" in schema


class TestOpBuilderCxxArgs:

    def test_cxx_args_contain_fpic(self, torch_npu_available, cann_ops_nn_available):
        builder = _get_builder_instance(torch_npu_available, cann_ops_nn_available)
        assert "-fPIC" in builder.cxx_args()

    def test_cxx_args_contain_cxx17(self, torch_npu_available, cann_ops_nn_available):
        builder = _get_builder_instance(torch_npu_available, cann_ops_nn_available)
        assert "-std=c++17" in builder.cxx_args()

    def test_cxx_args_contain_abi_flag(self, torch_npu_available, cann_ops_nn_available):
        builder = _get_builder_instance(torch_npu_available, cann_ops_nn_available)
        expected_flag = f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}"
        assert expected_flag in builder.cxx_args()

    def test_cxx_args_contain_security_flags(self, torch_npu_available, cann_ops_nn_available):
        builder = _get_builder_instance(torch_npu_available, cann_ops_nn_available)
        cxx_args = builder.cxx_args()
        assert "-fstack-protector-all" in cxx_args
        assert "-fPIC" in cxx_args


class TestOpBuilderLdFlags:

    def test_ldflags_contain_ascendcl(self, torch_npu_available, cann_ops_nn_available):
        builder = _get_builder_instance(torch_npu_available, cann_ops_nn_available)
        assert "-lascendcl" in builder.extra_ldflags()

    def test_ldflags_contain_torch_npu(self, torch_npu_available, cann_ops_nn_available):
        builder = _get_builder_instance(torch_npu_available, cann_ops_nn_available)
        assert "-ltorch_npu" in builder.extra_ldflags()

    def test_ldflags_contain_cann_lib_path(self, torch_npu_available, cann_ops_nn_available):
        builder = _get_builder_instance(torch_npu_available, cann_ops_nn_available)
        ldflags = builder.extra_ldflags()
        assert any("-L" in flag and "lib64" in flag for flag in ldflags)


class TestOpBuilderIncludePaths:

    def test_include_paths_contain_cann(self, torch_npu_available, cann_ops_nn_available):
        builder = _get_builder_instance(torch_npu_available, cann_ops_nn_available)
        include_paths = builder.include_paths()
        assert len(include_paths) > 0
        assert any("include" in p for p in include_paths)

    def test_include_paths_contain_csrc_common(self, torch_npu_available, cann_ops_nn_available):
        builder = _get_builder_instance(torch_npu_available, cann_ops_nn_available)
        include_paths = builder.include_paths()
        assert any("csrc/common" in p for p in include_paths)

    def test_include_paths_contain_torch_npu(self, torch_npu_available, cann_ops_nn_available):
        builder = _get_builder_instance(torch_npu_available, cann_ops_nn_available)
        include_paths = builder.include_paths()
        assert any("torch_npu" in p for p in include_paths)


class TestOpBuilderLoadedOpsCache:

    def test_loaded_ops_is_dict(self, torch_npu_available, cann_ops_nn_available):
        if not torch_npu_available or not cann_ops_nn_available:
            pytest.skip("torch_npu 或 cann_ops_nn 不可用")
        from cann_ops_nn.op_builder.builder import OpBuilder
        assert isinstance(OpBuilder._loaded_ops, dict)

    def test_load_returns_cached_module(self, torch_npu_available, cann_ops_nn_available):
        if not torch_npu_available or not cann_ops_nn_available:
            pytest.skip("torch_npu 或 cann_ops_nn 不可用")
        from cann_ops_nn.op_builder.builder import OpBuilder
        builder = _get_builder_instance(torch_npu_available, cann_ops_nn_available)
        module1 = builder.load()
        module2 = builder.load()
        assert module1 is module2

    def test_load_verbose_parameter(self, torch_npu_available, cann_ops_nn_available):
        if not torch_npu_available or not cann_ops_nn_available:
            pytest.skip("torch_npu 或 cann_ops_nn 不可用")
        from cann_ops_nn.op_builder.builder import OpBuilder
        import inspect
        load_sig = inspect.signature(OpBuilder.load)
        assert "verbose" in load_sig.parameters
