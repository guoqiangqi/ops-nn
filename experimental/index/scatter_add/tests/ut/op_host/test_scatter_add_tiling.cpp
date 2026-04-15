/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <iostream>
#include "log/log.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "experimental/index/scatter_add/op_kernel/scatter_add_tiling_data.h"
#include "experimental/index/scatter_add/op_kernel/scatter_add_tiling_key.h"
#include "platform/platform_info.h"

using namespace ge;

class ScatterAddTilingTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "ScatterAdd Tiling Test SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "ScatterAdd Tiling Test TearDown" << std::endl;
    }
};

TEST_F(ScatterAddTilingTest, test_tiling_float32_small)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend910B";
    optiCompilationInfo.soc_version = "Ascend910B";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910B"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto context = gert::TilingContextFaker()
                       .SetDeviceId(0)
                       .SetInputDesc(0, gert::TensorDesc({100}, ge::DT_FLOAT, ge::FORMAT_ND))
                       .SetInputDesc(1, gert::TensorDesc({50}, ge::DT_INT32, ge::FORMAT_ND))
                       .SetInputDesc(2, gert::TensorDesc({50}, ge::DT_FLOAT, ge::FORMAT_ND))
                       .Build();

    auto tilingFunc = optiling::TilingTemplatesRegistry::GetInstance().GetTilingFunc("ScatterAdd");
    ASSERT_NE(tilingFunc, nullptr);

    auto ret = tilingFunc(context.get());
    ASSERT_EQ(ret, ge::GRAPH_SUCCESS);

    auto tilingData = context->GetTilingData<ScatterAddTilingData>();
    ASSERT_NE(tilingData, nullptr);

    EXPECT_EQ(tilingData->varLength, 100);
    EXPECT_EQ(tilingData->totalLength, 50);
    EXPECT_GT(tilingData->blockLength, 0);
    EXPECT_GT(tilingData->ubTileLength, 0);

    std::cout << "Tiling data for float32 small:"
              << " varLength=" << tilingData->varLength << " totalLength=" << tilingData->totalLength
              << " blockLength=" << tilingData->blockLength << " ubTileLength=" << tilingData->ubTileLength
              << std::endl;
}

TEST_F(ScatterAddTilingTest, test_tiling_float32_large)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend910B";
    optiCompilationInfo.soc_version = "Ascend910B";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910B"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto context = gert::TilingContextFaker()
                       .SetDeviceId(0)
                       .SetInputDesc(0, gert::TensorDesc({1000000}, ge::DT_FLOAT, ge::FORMAT_ND))
                       .SetInputDesc(1, gert::TensorDesc({100000}, ge::DT_INT32, ge::FORMAT_ND))
                       .SetInputDesc(2, gert::TensorDesc({100000}, ge::DT_FLOAT, ge::FORMAT_ND))
                       .Build();

    auto tilingFunc = optiling::TilingTemplatesRegistry::GetInstance().GetTilingFunc("ScatterAdd");
    ASSERT_NE(tilingFunc, nullptr);

    auto ret = tilingFunc(context.get());
    ASSERT_EQ(ret, ge::GRAPH_SUCCESS);

    auto tilingData = context->GetTilingData<ScatterAddTilingData>();
    ASSERT_NE(tilingData, nullptr);

    EXPECT_EQ(tilingData->varLength, 1000000);
    EXPECT_EQ(tilingData->totalLength, 100000);

    std::cout << "Tiling data for float32 large:"
              << " varLength=" << tilingData->varLength << " totalLength=" << tilingData->totalLength
              << " blockLength=" << tilingData->blockLength << " ubTileLength=" << tilingData->ubTileLength
              << std::endl;
}

TEST_F(ScatterAddTilingTest, test_tiling_int32)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend910B";
    optiCompilationInfo.soc_version = "Ascend910B";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910B"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto context = gert::TilingContextFaker()
                       .SetDeviceId(0)
                       .SetInputDesc(0, gert::TensorDesc({1000}, ge::DT_INT32, ge::FORMAT_ND))
                       .SetInputDesc(1, gert::TensorDesc({100}, ge::DT_INT32, ge::FORMAT_ND))
                       .SetInputDesc(2, gert::TensorDesc({100}, ge::DT_INT32, ge::FORMAT_ND))
                       .Build();

    auto tilingFunc = optiling::TilingTemplatesRegistry::GetInstance().GetTilingFunc("ScatterAdd");
    ASSERT_NE(tilingFunc, nullptr);

    auto ret = tilingFunc(context.get());
    ASSERT_EQ(ret, ge::GRAPH_SUCCESS);

    auto tilingData = context->GetTilingData<ScatterAddTilingData>();
    ASSERT_NE(tilingData, nullptr);

    EXPECT_EQ(tilingData->varLength, 1000);
    EXPECT_EQ(tilingData->totalLength, 100);
    EXPECT_GT(tilingData->blockLength, 0);
    EXPECT_GT(tilingData->ubTileLength, 0);

    std::cout << "Tiling data for int32:"
              << " varLength=" << tilingData->varLength << " totalLength=" << tilingData->totalLength
              << " blockLength=" << tilingData->blockLength << " ubTileLength=" << tilingData->ubTileLength
              << std::endl;
}

TEST_F(ScatterAddTilingTest, test_tiling_multidim)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend910B";
    optiCompilationInfo.soc_version = "Ascend910B";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910B"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto context = gert::TilingContextFaker()
                       .SetDeviceId(0)
                       .SetInputDesc(0, gert::TensorDesc({4, 5, 6}, ge::DT_FLOAT, ge::FORMAT_ND))
                       .SetInputDesc(1, gert::TensorDesc({10}, ge::DT_INT32, ge::FORMAT_ND))
                       .SetInputDesc(2, gert::TensorDesc({10}, ge::DT_FLOAT, ge::FORMAT_ND))
                       .Build();

    auto tilingFunc = optiling::TilingTemplatesRegistry::GetInstance().GetTilingFunc("ScatterAdd");
    ASSERT_NE(tilingFunc, nullptr);

    auto ret = tilingFunc(context.get());
    ASSERT_EQ(ret, ge::GRAPH_SUCCESS);

    auto tilingData = context->GetTilingData<ScatterAddTilingData>();
    ASSERT_NE(tilingData, nullptr);

    EXPECT_EQ(tilingData->varLength, 120); // 4 * 5 * 6
    EXPECT_EQ(tilingData->totalLength, 10);

    std::cout << "Tiling data for multidim:"
              << " varLength=" << tilingData->varLength << " totalLength=" << tilingData->totalLength
              << " blockLength=" << tilingData->blockLength << " ubTileLength=" << tilingData->ubTileLength
              << std::endl;
}
