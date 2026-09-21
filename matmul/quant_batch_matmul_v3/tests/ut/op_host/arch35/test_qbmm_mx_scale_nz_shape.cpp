/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include "exe_graph/runtime/shape.h"
#include "../../../../op_host/mx_scale_nz_shape.h"
#include "../../../../op_host/op_tiling/quant_batch_matmul_v3_tiling_cache.h"

using QuantBatchMatmul::CheckMxScaleNzShape;

TEST(QbmmMxScaleNzShape, ValidTailsAndBatchStorage)
{
    for (int64_t n : {1, 15, 16, 17, 127, 128, 4096}) {
        for (int64_t k : {1, 31, 32, 33, 63, 64, 65, 128, 4097}) {
            const int64_t kg = (k + 63) / 64;
            const int64_t n1 = (n + 15) / 16;
            EXPECT_TRUE(CheckMxScaleNzShape(gert::Shape({kg, n, 2}), gert::Shape({n1, kg, 16, 2}), n, k));
            EXPECT_TRUE(CheckMxScaleNzShape(gert::Shape({2, 3, kg, n, 2}),
                                            gert::Shape({2, 3, n1, kg, 16, 2}), n, k));
        }
    }
}

TEST(QbmmMxScaleNzShape, RejectsMalformedPrivateStorage)
{
    const gert::Shape view({2, 17, 2});
    EXPECT_FALSE(CheckMxScaleNzShape(view, gert::Shape({2, 17, 2}), 17, 128));
    EXPECT_FALSE(CheckMxScaleNzShape(view, gert::Shape({1, 2, 16, 2}), 17, 128));
    EXPECT_FALSE(CheckMxScaleNzShape(view, gert::Shape({2, 1, 16, 2}), 17, 128));
    EXPECT_FALSE(CheckMxScaleNzShape(view, gert::Shape({2, 2, 16, 16}), 17, 128));
    EXPECT_FALSE(CheckMxScaleNzShape(view, gert::Shape({2, 2, 32, 2}), 17, 128));
    EXPECT_FALSE(CheckMxScaleNzShape(gert::Shape({17, 2, 2}), gert::Shape({2, 2, 16, 2}), 17, 128));
    EXPECT_FALSE(CheckMxScaleNzShape(gert::Shape({3, 2, 17, 2}), gert::Shape({2, 2, 2, 16, 2}), 17, 128));
    EXPECT_FALSE(CheckMxScaleNzShape(gert::Shape({2}), gert::Shape({2, 2}), 17, 128));
    EXPECT_FALSE(CheckMxScaleNzShape(view, gert::Shape({2, 2, 16, 2}), 0, 128));
    EXPECT_FALSE(CheckMxScaleNzShape(view, gert::Shape({2, 2, 16, 2}), 17, -1));
}

TEST(QbmmMxScaleNzShape, CacheSeparatesScaleNdAndNz)
{
    optiling::QuantBatchMatmulInfo input;
    Ops::NN::Optiling::AiCoreParams cores{};
    input.scaleFormat = ge::FORMAT_ND;
    optiling::QuantBatchMatmulV3HashInput nd(input, cores);
    input.scaleFormat = ge::FORMAT_FRACTAL_NZ;
    optiling::QuantBatchMatmulV3HashInput nz(input, cores);
    EXPECT_FALSE(nd == nz);
    input.Reset();
    EXPECT_EQ(input.scaleFormat, ge::FORMAT_ND);
}

TEST(QbmmMxScaleNzShape, TransposedNdWeightUsesSamePackedStorage)
{
    for (int64_t n : {1, 15, 16, 17, 128, 5120}) {
        for (int64_t k : {1, 32, 64, 65, 2340}) {
            const int64_t kg = (k + 63) / 64;
            const gert::Shape storage({(n + 15) / 16, kg, 16, 2});
            EXPECT_TRUE(CheckMxScaleNzShape(gert::Shape({n, kg, 2}), storage, n, k, true));
            EXPECT_TRUE(CheckMxScaleNzShape(gert::Shape({3, n, kg, 2}),
                gert::Shape({3, (n + 15) / 16, kg, 16, 2}), n, k, true));
            if (n != kg) {
                EXPECT_FALSE(CheckMxScaleNzShape(gert::Shape({kg, n, 2}), storage, n, k, true));
            }
            EXPECT_FALSE(CheckMxScaleNzShape(gert::Shape({n, kg, 2}),
                gert::Shape({(n + 15) / 16, kg, 16, 16}), n, k, true));
        }
    }
}
