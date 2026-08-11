# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#/

# =============================================================================
# ascend_requant/tests/ut/op_api/CMakeLists.txt
# =============================================================================
#
# NOTE: test_aclnn_ascend_requant.cpp is a standalone ACLNN integration test
# that requires a real NPU device and the auto-generated aclnn_ascend_requant.h
# header (produced by op_build during vendor package build). It is NOT a
# gtest-based unit test and cannot be compiled in the ops-nn UT framework
# (which uses gtest main from ut_main.cpp and stub libraries).
#
# The test source is preserved for standalone execution but is NOT registered
# with add_modules_ut_sources to avoid compilation failure in the UT framework.
# =============================================================================
message(STATUS "=== Debug: ops.quant.ascend_requant.tests.ut.op_api — standalone test, not registered in UT framework")
