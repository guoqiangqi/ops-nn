/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef ADD_RMS_NORM_DYNAMIC_QUANT_INFER_TEST_UTIL_H
#define ADD_RMS_NORM_DYNAMIC_QUANT_INFER_TEST_UTIL_H

#include <array>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include "ut_op_common.h"

namespace AddRmsNormDynamicQuantInferTest {
struct ShapeCase {
    std::array<gert::Shape, 6> inputs = {gert::Shape({8, 64}), gert::Shape({8, 64}), gert::Shape({64}),
                                         gert::Shape({64}),    gert::Shape({64}),    gert::Shape({64})};
    std::vector<uint32_t> instances = {1, 1, 1, 0, 0, 0};
    std::vector<bool> mask;
};

inline void CheckShape(const char* opType, size_t outputCount, ShapeCase testCase, ge::graphStatus expectedStatus,
                       const std::vector<gert::Shape>& expected = {})
{
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType);
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape, nullptr);
    std::vector<gert::Shape*> inputs;
    for (size_t i = 0; i < testCase.instances.size(); ++i) {
        if (testCase.instances[i] != 0) {
            inputs.push_back(&testCase.inputs[i]);
        }
    }
    gert::InferShapeContextFaker faker;
    faker.SetOpType(opType)
        .NodeIoNum(inputs.size(), outputCount)
        .IrInstanceNum(testCase.instances, std::vector<uint32_t>(outputCount, 1))
        .InputShapes(inputs)
        .Attr("epsilon", 1e-6f)
        .Attr("output_mask", testCase.mask)
        .Attr("dst_type", static_cast<int64_t>(ge::DT_INT8));
    for (size_t i = 0; i < inputs.size(); ++i) {
        faker.NodeInputTd(i, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    for (size_t i = 0; i < outputCount; ++i) {
        faker.NodeOutputTd(i, ge::DT_UNDEFINED, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    auto holder = faker.Build();
    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    // Confirm absent optionals are absent in the callback, including beta after gaps.
    for (size_t i = 3; i < testCase.instances.size(); ++i) {
        const auto* shape = context->GetOptionalInputShape(i);
        ASSERT_EQ(shape != nullptr, testCase.instances[i] != 0) << "input " << i;
        if (shape != nullptr) {
            ASSERT_EQ(*shape, testCase.inputs[i]) << "input " << i;
        }
    }
    ASSERT_EQ(impl->infer_shape(context), expectedStatus);
    if (expectedStatus == ge::GRAPH_SUCCESS) {
        ASSERT_EQ(expected.size(), outputCount);
        for (size_t i = 0; i < outputCount; ++i) {
            ASSERT_NE(context->GetOutputShape(i), nullptr);
            EXPECT_EQ(*context->GetOutputShape(i), expected[i]) << "output " << i;
        }
    }
}

struct DtypeCase {
    std::array<ge::DataType, 6> inputs = {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
                                          ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16};
    std::vector<uint32_t> instances = {1, 1, 1, 0, 0, 0};
    ge::DataType dstType = ge::DT_INT8;
    bool setDstType = true;
};

inline void CheckDtype(const char* opType, size_t outputCount, const DtypeCase& testCase,
                       ge::graphStatus expectedStatus, const std::vector<ge::DataType>& expected = {})
{
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType);
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_datatype, nullptr);
    std::vector<ge::DataType> inputs;
    for (size_t i = 0; i < testCase.instances.size(); ++i) {
        if (testCase.instances[i] != 0) {
            inputs.push_back(testCase.inputs[i]);
        }
    }
    gert::InferDataTypeContextFaker faker;
    faker.SetOpType(opType)
        .NodeIoNum(inputs.size(), outputCount)
        .IrInstanceNum(testCase.instances, std::vector<uint32_t>(outputCount, 1))
        .Attr("epsilon", 1e-6f)
        .Attr("output_mask", std::vector<bool>{});
    if (testCase.setDstType) {
        faker.Attr("dst_type", static_cast<int64_t>(testCase.dstType));
    }
    for (size_t i = 0; i < inputs.size(); ++i) {
        faker.NodeInputTd(i, inputs[i], ge::FORMAT_ND, ge::FORMAT_ND);
    }
    for (size_t i = 0; i < outputCount; ++i) {
        faker.NodeOutputTd(i, ge::DT_UNDEFINED, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    auto holder = faker.Build();
    auto* context = holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(impl->infer_datatype(context), expectedStatus);
    if (expectedStatus == ge::GRAPH_SUCCESS) {
        ASSERT_EQ(expected.size(), outputCount);
        for (size_t i = 0; i < outputCount; ++i) {
            EXPECT_EQ(context->GetOutputDataType(i), expected[i]) << "output " << i;
        }
    }
}
} // namespace AddRmsNormDynamicQuantInferTest
#endif
