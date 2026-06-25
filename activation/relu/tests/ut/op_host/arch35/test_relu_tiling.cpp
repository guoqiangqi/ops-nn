/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <fstream>
#include <vector>
#include "log/log.h"
#include <gtest/gtest.h>
#include "register/op_impl_registry.h"
#include "platform/platform_infos_def.h"
#include "ut_op_common.h"
#include "ut_op_util.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"

using namespace ut_util;
using namespace std;
using namespace ge;

class ReluTilingTest : public testing::Test {
 protected:
  static void SetUpTestCase() {
    std::cout << "ReluTilingTest SetUp" << std::endl;
  }

  static void TearDownTestCase() {
    std::cout << "ReluTilingTest TearDown" << std::endl;
  }
};

// 验证 Relu 算子的 tiling 函数已正确注册
TEST_F(ReluTilingTest, test_tiling_registered)
{
    std::string op_type("Relu");
    auto *opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str());
    ASSERT_NE(opImpl, nullptr) << "Relu op not registered";
    ASSERT_NE(opImpl->tiling, nullptr) << "Relu tiling function not registered";
}

// 验证 Relu 算子的 infer_shape 函数已正确注册
TEST_F(ReluTilingTest, test_infershape_registered)
{
    std::string op_type("Relu");
    auto *opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str());
    ASSERT_NE(opImpl, nullptr) << "Relu op not registered";
    ASSERT_NE(opImpl->infer_shape, nullptr) << "Relu infer_shape function not registered";
}
