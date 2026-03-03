/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <gtest/gtest.h>
#include <cstdint>
#include "../../../op_kernel/lp_loss_tiling_data.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;

// 与 real_div 样例一致，将编译期信息结构体内联在 UT 中。
namespace optiling {
struct LpLossCompileInfo {
    int32_t totalCoreNum = 0;
    int64_t ubSize = 0;
    bool isRegbase = false;
};
} // namespace optiling

using namespace optiling;

class LpLossTiling : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "LpLossTiling SetUp" << endl;
    }

    static void TearDownTestCase()
    {
        cout << "LpLossTiling TearDown " << endl;
    }
};

TEST_F(LpLossTiling, ascend910b_test_tiling_fp16_001)
{
    // totalCoreNum=64, ubSize=262144
    optiling::LpLossCompileInfo compileInfo = {64, 262144, true};
    gert::TilingContextPara tilingContextPara(
        "LpLoss",
        {
            {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("p", Ops::Math::AnyValue::CreateFrom<int64_t>(1)),
            gert::TilingContextPara::OpAttr("reduction", Ops::Math::AnyValue::CreateFrom<std::string>("mean")),
        },
        &compileInfo);
    
    // 预期Tiling Key, 在lp_loss_tiling.cpp中SetTilingKey(1)
    uint64_t expectTilingKey = 1;
    
    // TilingData结构:
    // totalNum, coreNum, smallCoreDataNum, bigCoreDataNum, finalBigTileNum,
    // finalSmallTileNum, tileDataNum, smallTailDataNum, bigTailDataNum, tailBlockNum, reduction, bufferNum
    // 以当前平台计算结果为准。
    string expectTilingData = "8192 1 8192 8208 1 1 26176 8192 8208 0 1 1 ";
    
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}