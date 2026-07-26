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
#include <vector>
#include <gtest/gtest.h>

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "../../../../op_host/arch35/l2_normalize_grad_tiling.h"

using namespace std;
using namespace ge;

class L2NormalizeGradTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "L2NormalizeGradTiling SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "L2NormalizeGradTiling TearDown" << std::endl; }
};

// Sanity: the op tiling impl is registered.
TEST_F(L2NormalizeGradTiling, l2_normalize_grad_tiling_registered)
{
    auto op_impl = gert::OpImplRegistry::GetInstance().GetOpImpl("L2NormalizeGrad");
    ASSERT_NE(op_impl, nullptr);
    ASSERT_NE(op_impl->tiling, nullptr);
    ASSERT_NE(op_impl->tiling_parse, nullptr);
}

// Full tiling-context example (mirrors mse_loss_grad's UT; kept as reference for real-platform runs).
// TEST_F(L2NormalizeGradTiling, l2_normalize_grad_tiling_full_load_7000)
// {
//     gert::StorageShape input_shape = {{32, 512}, {32, 512}};
//     gert::StorageShape output_shape = {{32, 512}, {32, 512}};
//     std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
//     std::string compile_info_string = R"({
//       "hardware_info": { "UB_SIZE": 245760, "CORE_NUM": 64 }
//     })";
//     std::string op_type("L2NormalizeGrad");
//     // ... build TilingParseContext + TilingContext, set platform, call tiling ...
//     // EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
//     // ASSERT_EQ(tiling_context->GetTilingKey(), 7000);
// }
