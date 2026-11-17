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
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_v3_tiling_helper.h"
#include "op_common/op_host/util/op_const_def.h"

using namespace optiling;
using namespace optiling::matmul_v3_advanced;

TEST(FusedMatMulCast32Fixpipe, OutputDtypeSelects1V2ForBothInputTypes)
{
    MatmulV3CompileInfo compileInfo{};
    compileInfo.npuArch = Ops::Base::DAV_3510;
    compileInfo.aicNum = 8;
    compileInfo.aivNum = 16;
    for (auto inputType : {ge::DT_FLOAT16, ge::DT_BF16}) {
        MatMulV3Args args{};
        args.aType = args.bType = inputType;
        args.cType = ge::DT_FLOAT;
        args.mValue = 256;
        args.nValue = 300;
        args.kValue = 256;
        MatMulV3RunInfo runInfo{};
        runInfo.singleCoreM = 128;
        runInfo.singleCoreN = 64;
        EXPECT_EQ(MatMulV3TilingHelper::GetL0C2Out(compileInfo, args, runInfo, false, nullptr),
                  MatMulV3L0C2Out::ND_FIXPIPE_1_2);
        EXPECT_TRUE(runInfo.splitM);

        args.nValue = 320; // FP32 output is 128-byte aligned.
        runInfo.splitM = false;
        EXPECT_EQ(MatMulV3TilingHelper::GetL0C2Out(compileInfo, args, runInfo, false, nullptr),
                  MatMulV3L0C2Out::ON_THE_FLY);
        EXPECT_FALSE(runInfo.splitM);
    }
}

TEST(FusedMatMulCast32Fixpipe, SplitKRequiresTensorApi)
{
    MatmulV3CompileInfo compileInfo{};
    compileInfo.aicNum = 8;
    MatMulV3Args args{};
    args.aFormat = args.bFormat = ge::FORMAT_ND;
    args.aType = args.bType = ge::DT_FLOAT;
    args.kValue = 4096;
    args.isHf32 = false;
    EXPECT_FALSE(MatMulV3TilingHelper::IsSplitSingleCoreK(compileInfo, args, false));
    EXPECT_TRUE(MatMulV3TilingHelper::IsSplitSingleCoreK(compileInfo, args, true));
}
