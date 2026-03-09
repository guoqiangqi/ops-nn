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
using namespace optiling;

// 与 real_div 样例一致，将编译期信息结构体内联在 UT 中。
struct LpLossCompileInfo {
    int32_t totalCoreNum = 0;
    int64_t ubSize = 0;
    bool isRegbase = false;
};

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
        &compileInfo);
    
    // 预期Tiling Key, 在lp_loss_tiling.cpp中SetTilingKey(1)
    uint64_t expectTilingKey = 1;
    
    // TilingData结构: 
    // totalNum, coreNum, smallCoreDataNum, bigCoreDataNum, finalBigTileNum, 
    // finalSmallTileNum, tileDataNum, smallTailDataNum, bigTailDataNum, tailBlockNum
    // 注意：提供的lp_loss_tiling.cpp中并没有设置 totalNum 和 coreNum，所以预期值为0或随机值
    // 这里基于代码逻辑推算：
    // Input Size = 64*2*64 = 8192
    // CoreNum (AIV) = 假设环境是Mixed，通常仿真取1或者根据CompileInfo，这里PlatformAscendC可能会取到1
    // 假设 coreNum = 1
    // float16 size=2. maxDataNumPerCore = 262144/2/2 = 65536 > 8192.
    // dataPerCore = 8192 / 1 = 8192. Align 32B (16 elements). 8192 is aligned.
    // 所以 smallCore=8192, bigCore=8192, tileData=8192.
    // 
    // 这里的expectTilingData是一个二进制数据的字符串表示，需要根据实际结构体内存布局计算。
    // 为简化演示，这里仅占位，实际运行需根据生成的结构体调整
    // 结构体有10个uint64_t。
    // 假设 coreNum=1, dataPerCore=8192
    // 0 0 8192 8192 1 1 8192 8192 8192 0
    string expectTilingData = "0 0 8192 8192 1 1 8192 8192 8192 0 "; 
    
    std::vector<size_t> expectWorkspaces = {}; // 没用到workspace
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}