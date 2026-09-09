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
#include "matmul/quant_batch_matmul_v3/op_host/op_tiling/arch35/quant_batch_matmul_v3_tiling_util.h"

namespace {
optiling::QuantBatchMatmulInfo MakeNdMixInfo()
{
    optiling::QuantBatchMatmulInfo info{};
    info.bFormat = ge::FORMAT_ND;
    info.aDtype = ge::DT_INT8;
    info.bDtype = ge::DT_INT8;
    info.cDtype = ge::DT_BF16;
    info.scaleDtype = ge::DT_FLOAT;
    info.hasBias = true;
    info.biasDtype = ge::DT_INT32;
    return info;
}
} // namespace

TEST(QbmmMixNdCapability, Int8OutputsBiasAndTranspose)
{
    for (auto output : {ge::DT_FLOAT16, ge::DT_BF16}) {
        for (auto bias : {ge::DT_INT32, ge::DT_FLOAT, output}) {
            for (int transA : {0, 1}) {
                for (int transB : {0, 1}) {
                    auto info = MakeNdMixInfo();
                    info.cDtype = output;
                    info.biasDtype = bias;
                    info.transA = transA;
                    info.transB = transB;
                    EXPECT_TRUE(optiling::IsNdMixTensorapi(info));
                }
            }
        }
    }
}

TEST(QbmmMixNdCapability, Fp8PairsAndOutputs)
{
    for (auto a : {ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E5M2}) {
        for (auto b : {ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E5M2}) {
            for (auto output : {ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT}) {
                auto info = MakeNdMixInfo();
                info.aDtype = a;
                info.bDtype = b;
                info.cDtype = output;
                info.biasDtype = ge::DT_FLOAT;
                EXPECT_TRUE(optiling::IsNdMixTensorapi(info));
                info.biasDtype = ge::DT_INT32;
                EXPECT_FALSE(optiling::IsNdMixTensorapi(info));
            }
        }
    }
}

TEST(QbmmMixNdCapability, KeepExcludedModesAndNzSeparate)
{
    auto info = MakeNdMixInfo();
    info.bFormat = ge::FORMAT_FRACTAL_NZ;
    EXPECT_FALSE(optiling::IsNdMixTensorapi(info));
    EXPECT_FALSE(optiling::IsMixTensorapi(info)); // Existing NZ rejects INT32 bias.
    info.biasDtype = ge::DT_FLOAT;
    EXPECT_TRUE(optiling::IsMixTensorapi(info));
    info = MakeNdMixInfo();
    info.isPerBlock = true;
    EXPECT_FALSE(optiling::IsNdMixTensorapi(info));
    info = MakeNdMixInfo();
    info.isMxPerGroup = true;
    EXPECT_FALSE(optiling::IsNdMixTensorapi(info));
    info = MakeNdMixInfo();
    info.aDtype = info.bDtype = ge::DT_INT4;
    EXPECT_FALSE(optiling::IsNdMixTensorapi(info));
    info = MakeNdMixInfo();
    info.scaleDtype = ge::DT_FLOAT8_E8M0;
    EXPECT_FALSE(optiling::IsNdMixTensorapi(info));
    info = MakeNdMixInfo();
    info.cDtype = ge::DT_INT32;
    EXPECT_FALSE(optiling::IsNdMixTensorapi(info));
    info = MakeNdMixInfo();
    info.aDtype = ge::DT_HIFLOAT8;
    info.bDtype = ge::DT_FLOAT8_E4M3FN;
    info.biasDtype = ge::DT_FLOAT;
    EXPECT_FALSE(optiling::IsNdMixTensorapi(info));
    info.bDtype = ge::DT_HIFLOAT8;
    EXPECT_TRUE(optiling::IsNdMixTensorapi(info));
}
