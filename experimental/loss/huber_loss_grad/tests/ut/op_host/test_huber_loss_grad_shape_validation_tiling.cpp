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
#include <vector>

#include "tiling_case_executor.h"

static bool RunHuberLossGradTiling(const gert::StorageShape& predictionsShape, const gert::StorageShape& targetsShape,
                                   ge::DataType predictionsDtype = ge::DT_FLOAT,
                                   ge::DataType targetsDtype = ge::DT_FLOAT)
{
    struct HuberLossGradCompileInfo {
    } compileInfo;
    const std::vector<gert::TilingContextPara::OpAttr> attrs = {
        {"delta", Ops::NN::AnyValue::CreateFrom<float>(1.0f)},
    };
    const gert::TilingContextPara tilingContextPara("HuberLossGrad",
                                                    {
                                                        {predictionsShape, predictionsDtype, ge::FORMAT_ND},
                                                        {targetsShape, targetsDtype, ge::FORMAT_ND},
                                                    },
                                                    {
                                                        {predictionsShape, predictionsDtype, ge::FORMAT_ND},
                                                    },
                                                    attrs, &compileInfo);
    TilingInfo tilingInfo;
    return ExecuteTiling(tilingContextPara, tilingInfo);
}

TEST(HuberLossGradShapeValidation, rejects_mismatched_input_dimensions)
{
    const gert::StorageShape predictionsShape = {{2, 4}, {2, 4}};
    const gert::StorageShape targetsShape = {{2, 3}, {2, 3}};

    EXPECT_FALSE(RunHuberLossGradTiling(predictionsShape, targetsShape));
}

TEST(HuberLossGradShapeValidation, rejects_mismatched_input_ranks)
{
    const gert::StorageShape predictionsShape = {{2, 4}, {2, 4}};
    const gert::StorageShape targetsShape = {{2, 4, 1}, {2, 4, 1}};

    EXPECT_FALSE(RunHuberLossGradTiling(predictionsShape, targetsShape));
}

TEST(HuberLossGradShapeValidation, rejects_unresolved_input_dimensions)
{
    const gert::StorageShape predictionsShape = {{-1, 4}, {-1, 4}};
    const gert::StorageShape targetsShape = {{-1, 4}, {-1, 4}};

    EXPECT_FALSE(RunHuberLossGradTiling(predictionsShape, targetsShape));
}

TEST(HuberLossGradShapeValidation, accepts_matching_concrete_shapes)
{
    const gert::StorageShape predictionsShape = {{2, 4}, {2, 4}};
    const gert::StorageShape targetsShape = {{2, 4}, {2, 4}};

    EXPECT_TRUE(RunHuberLossGradTiling(predictionsShape, targetsShape));
}

TEST(HuberLossGradShapeValidation, rejects_element_count_above_uint32_tiling_limit)
{
    const int64_t largeDim = (1LL << 31);
    const gert::StorageShape inputShape = {{2, largeDim}, {2, largeDim}};

    EXPECT_FALSE(RunHuberLossGradTiling(inputShape, inputShape, ge::DT_FLOAT16, ge::DT_FLOAT16));
}

TEST(HuberLossGradShapeValidation, rejects_aligned_byte_size_above_uint32_tiling_limit)
{
    const int64_t largeDim = (1LL << 30) + 1;
    const gert::StorageShape inputShape = {{2, largeDim}, {2, largeDim}};

    EXPECT_FALSE(RunHuberLossGradTiling(inputShape, inputShape));
}

TEST(HuberLossGradShapeValidation, rejects_unsupported_input_dtype)
{
    const gert::StorageShape inputShape = {{2, 4}, {2, 4}};

    EXPECT_FALSE(RunHuberLossGradTiling(inputShape, inputShape, ge::DT_INT32, ge::DT_INT32));
}

TEST(HuberLossGradShapeValidation, rejects_mismatched_input_dtypes)
{
    const gert::StorageShape inputShape = {{2, 4}, {2, 4}};

    EXPECT_FALSE(RunHuberLossGradTiling(inputShape, inputShape, ge::DT_FLOAT, ge::DT_FLOAT16));
}
