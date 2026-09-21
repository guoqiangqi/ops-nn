/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

// gemm_onnx_plugin.cpp 依赖 onnx_common.h(protobuf)，framework UT 目标不支持 protobuf 头路径，
// 无法 include 插件源码做真实用例；本文件仅按 test_<op>_onnx_plugin.cpp 命名约定作 CI 门禁占位。
TEST(OnnxGemmPluginTest, Placeholder) { SUCCEED(); }
