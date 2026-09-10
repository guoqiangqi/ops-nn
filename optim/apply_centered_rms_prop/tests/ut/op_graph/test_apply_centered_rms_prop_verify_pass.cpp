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
#include "../../../op_graph/apply_centered_rms_prop_proto.h"

namespace ge {
graphStatus VerifyApplyCenteredRMSProp(op::ApplyCenteredRMSProp op);
}
namespace {
constexpr const char* INPUT_NAMES[] = {"var", "mg", "ms", "mom", "lr", "rho", "momentum", "epsilon", "grad"};

ge::op::ApplyCenteredRMSProp MakeOp(const std::vector<int64_t>& shape = {2, 2, 2, 2})
{
    ge::op::ApplyCenteredRMSProp op("verify_test");
    for (size_t i = 0; i < 9; ++i) {
        ge::TensorDesc desc(ge::Shape(i >= 4 && i <= 7 ? std::vector<int64_t>{} : shape),
                            ge::FORMAT_ND, ge::DT_FLOAT);
        desc.SetOriginFormat(ge::FORMAT_ND);
        op.UpdateInputDesc(INPUT_NAMES[i], desc);
    }
    return op;
}

TEST(ApplyCenteredRMSPropVerify, RejectsEachNonNdStorageAndOriginFormat)
{
    for (size_t i = 0; i < 9; ++i) {
        for (bool origin : {false, true}) {
            auto op = MakeOp();
            ASSERT_EQ(ge::VerifyApplyCenteredRMSProp(op), ge::GRAPH_SUCCESS);
            auto desc = op.GetInputDescByName(INPUT_NAMES[i]);
            if (origin) {
                desc.SetOriginFormat(ge::FORMAT_NCHW);
            } else {
                desc.SetFormat(ge::FORMAT_NCHW);
            }
            op.UpdateInputDesc(INPUT_NAMES[i], desc);
            EXPECT_EQ(ge::VerifyApplyCenteredRMSProp(op), ge::GRAPH_FAILED) << i << ":" << origin;
        }
    }
}

TEST(ApplyCenteredRMSPropVerify, RejectsUnsupportedAndMixedDtypes)
{
    for (size_t i = 0; i < 9; ++i) {
        for (auto dtype : {ge::DT_INT32, ge::DT_FLOAT16, ge::DT_BF16}) {
            auto op = MakeOp();
            auto desc = op.GetInputDescByName(INPUT_NAMES[i]);
            desc.SetDataType(dtype);
            op.UpdateInputDesc(INPUT_NAMES[i], desc);
            EXPECT_EQ(ge::VerifyApplyCenteredRMSProp(op), ge::GRAPH_FAILED) << i << ":" << dtype;
        }
    }
    for (auto dtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
        auto op = MakeOp();
        for (auto name : INPUT_NAMES) {
            auto desc = op.GetInputDescByName(name);
            desc.SetDataType(dtype);
            op.UpdateInputDesc(name, desc);
        }
        EXPECT_EQ(ge::VerifyApplyCenteredRMSProp(op), ge::GRAPH_SUCCESS);
    }
}

TEST(ApplyCenteredRMSPropVerify, PreservesDynamicShapes)
{
    for (const auto& shape : std::vector<std::vector<int64_t>>{{-1, -1}, {-2}, {2, 2}, {}}) {
        auto op = MakeOp(shape);
        EXPECT_EQ(ge::VerifyApplyCenteredRMSProp(op), ge::GRAPH_SUCCESS);
    }
}

TEST(ApplyCenteredRMSPropVerify, RejectsKnownScalarShapeAndRankErrors)
{
    for (size_t i = 0; i < 9; ++i) {
        auto op = MakeOp();
        auto desc = op.GetInputDescByName(INPUT_NAMES[i]);
        desc.SetShape(ge::Shape({16}));
        op.UpdateInputDesc(INPUT_NAMES[i], desc);
        EXPECT_EQ(ge::VerifyApplyCenteredRMSProp(op), ge::GRAPH_FAILED) << i;
    }
    auto rankNine = MakeOp({1, 1, 1, 1, 1, 1, 1, 2, 2});
    EXPECT_EQ(ge::VerifyApplyCenteredRMSProp(rankNine), ge::GRAPH_FAILED);
}
} // namespace
