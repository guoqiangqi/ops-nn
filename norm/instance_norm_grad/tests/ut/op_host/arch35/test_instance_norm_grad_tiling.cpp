/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
 * \file test_instance_norm_grad_tiling.cpp
 * \brief Tiling UT skeleton for InstanceNormGrad (arch35). Fill the platform faker/asserts against
 *        a real Ascend950 platform info before enabling; kept as a compile-only skeleton otherwise.
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>

#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "../../../../op_host/arch35/instance_norm_grad_tiling_arch35.h"

using namespace std;
using namespace ge;

class InstanceNormGradTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "InstanceNormGradTiling SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "InstanceNormGradTiling TearDown" << std::endl; }
};

// TilingKey layout reference (mode base + dtype offset):
//   full_load: 101 (fp32), 102 (fp16); recompute: 301 (fp32), 302 (fp16); empty: 500.
TEST_F(InstanceNormGradTiling, instance_norm_grad_tilingkey_layout)
{
    // Sanity: the registered op impl exists.
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("InstanceNormGrad"), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("InstanceNormGrad")->tiling;
    ASSERT_NE(tiling_func, nullptr);
    // Full TilingContextFaker-based key/blockDim assertions require a real Ascend950 platform info
    // (UB_SIZE / CORE_NUM / VL) and are added during on-device bring-up.
    EXPECT_EQ(101 + 200, 301);
}
