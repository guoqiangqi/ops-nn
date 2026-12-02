/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "../../../../add_rms_norm_dynamic_quant/tests/ut/op_host/add_rms_norm_dynamic_quant_infer_test_util.h"

namespace {
using namespace AddRmsNormDynamicQuantInferTest;
constexpr const char* kOpType = "AddRmsNormDynamicQuantV2";
constexpr size_t kOutputCount = 7;
} // namespace

TEST(AddRmsNormDynamicQuantV2UnifiedInfer, DefaultShapesWithoutOptionalInputs)
{
    ShapeCase testCase;
    CheckShape(kOpType, kOutputCount, testCase, ge::GRAPH_SUCCESS,
               {gert::Shape{8, 64}, gert::Shape{1}, gert::Shape{8, 64}, gert::Shape{8, 64}, gert::Shape{8, 64},
                gert::Shape{8}, gert::Shape{1}});
}

TEST(AddRmsNormDynamicQuantV2UnifiedInfer, DefaultShapesWithAllOptionalInputs)
{
    ShapeCase testCase;
    testCase.instances = {1, 1, 1, 1, 1, 1};
    CheckShape(kOpType, kOutputCount, testCase, ge::GRAPH_SUCCESS,
               {gert::Shape{8, 64}, gert::Shape{8, 64}, gert::Shape{8, 64}, gert::Shape{8, 64}, gert::Shape{8, 64},
                gert::Shape{8}, gert::Shape{8}});
}

TEST(AddRmsNormDynamicQuantV2UnifiedInfer, BetaAfterAbsentSmoothInputs)
{
    ShapeCase testCase;
    testCase.instances = {1, 1, 1, 0, 0, 1};
    CheckShape(kOpType, kOutputCount, testCase, ge::GRAPH_SUCCESS,
               {gert::Shape{8, 64}, gert::Shape{1}, gert::Shape{8, 64}, gert::Shape{8, 64}, gert::Shape{8, 64},
                gert::Shape{8}, gert::Shape{1}});
}

TEST(AddRmsNormDynamicQuantV2UnifiedInfer, OnlySecondOutputWithOptionalSecondSmooth)
{
    for (uint32_t smooth2 : {0U, 1U}) {
        SCOPED_TRACE(smooth2);
        ShapeCase testCase;
        testCase.instances = {1, 1, 1, 0, smooth2, 0};
        testCase.mask = {false, true, false, true};
        CheckShape(kOpType, kOutputCount, testCase, ge::GRAPH_SUCCESS,
                   {gert::Shape{1}, gert::Shape{8, 64}, gert::Shape{1}, gert::Shape{8, 64}, gert::Shape{8, 64},
                    gert::Shape{1}, gert::Shape{8}});
    }
}

TEST(AddRmsNormDynamicQuantV2UnifiedInfer, CompatibleUnknownDimensions)
{
    ShapeCase testCase;
    testCase.instances = {1, 1, 1, 1, 1, 1};
    testCase.inputs[0] = gert::Shape{-1, 64};
    testCase.inputs[1] = gert::Shape{8, -1};
    testCase.inputs[3] = gert::Shape{-1};
    testCase.inputs[4] = gert::Shape{-1};
    testCase.inputs[5] = gert::Shape{-2};
    CheckShape(kOpType, kOutputCount, testCase, ge::GRAPH_SUCCESS,
               {gert::Shape{-1, 64}, gert::Shape{-1, 64}, gert::Shape{-1, 64}, gert::Shape{-1, 64}, gert::Shape{-1, 64},
                gert::Shape{-1}, gert::Shape{-1}});
}

TEST(AddRmsNormDynamicQuantV2UnifiedInfer, UnknownRankWithExplicitMask)
{
    ShapeCase testCase;
    testCase.inputs[0] = gert::Shape{-2};
    testCase.inputs[1] = gert::Shape{-2};
    testCase.mask = {false, true, false, true};
    CheckShape(kOpType, kOutputCount, testCase, ge::GRAPH_SUCCESS,
               {gert::Shape{1}, gert::Shape{-2}, gert::Shape{1}, gert::Shape{-2}, gert::Shape{-2}, gert::Shape{1},
                gert::Shape{-2}});
}

TEST(AddRmsNormDynamicQuantV2UnifiedInfer, UnknownGammaRank)
{
    ShapeCase testCase;
    testCase.inputs[2] = gert::Shape{-2};
    CheckShape(kOpType, kOutputCount, testCase, ge::GRAPH_SUCCESS,
               {gert::Shape{8, 64}, gert::Shape{1}, gert::Shape{8, 64}, gert::Shape{8, 64}, gert::Shape{8, 64},
                gert::Shape{-2}, gert::Shape{1}});
}

TEST(AddRmsNormDynamicQuantV2UnifiedInfer, EmptyReductionAxis)
{
    ShapeCase testCase;
    testCase.inputs[0] = gert::Shape{3, 0};
    testCase.inputs[1] = gert::Shape{3, 0};
    testCase.inputs[2] = gert::Shape{0};
    CheckShape(kOpType, kOutputCount, testCase, ge::GRAPH_SUCCESS,
               {gert::Shape{3, 0}, gert::Shape{1}, gert::Shape{3, 0}, gert::Shape{3, 0}, gert::Shape{3, 0},
                gert::Shape{3}, gert::Shape{1}});
}

TEST(AddRmsNormDynamicQuantV2UnifiedInfer, VectorInputHasScalarScale)
{
    ShapeCase testCase;
    testCase.inputs[0] = gert::Shape{64};
    testCase.inputs[1] = gert::Shape{64};
    CheckShape(kOpType, kOutputCount, testCase, ge::GRAPH_SUCCESS,
               {gert::Shape{64}, gert::Shape{1}, gert::Shape{64}, gert::Shape{64}, gert::Shape{64}, gert::Shape{},
                gert::Shape{1}});
}

TEST(AddRmsNormDynamicQuantV2UnifiedInfer, RejectsIncompatibleInputShapes)
{
    const std::vector<std::pair<size_t, gert::Shape>> invalidShapes = {
        {1, gert::Shape{8, 63}}, {1, gert::Shape{8, 1, 64}}, {2, gert::Shape{}},
        {2, gert::Shape{2, 32}}, {2, gert::Shape{63}},       {3, gert::Shape{2, 32}},
        {3, gert::Shape{63}},    {4, gert::Shape{63}},       {5, gert::Shape{63}}};
    for (const auto& invalid : invalidShapes) {
        SCOPED_TRACE(invalid.first);
        ShapeCase testCase;
        testCase.instances = {1, 1, 1, 1, 1, 1};
        testCase.inputs[invalid.first] = invalid.second;
        CheckShape(kOpType, kOutputCount, testCase, ge::GRAPH_FAILED);
    }
    ShapeCase scalar;
    scalar.inputs[0] = gert::Shape{};
    scalar.inputs[1] = gert::Shape{};
    CheckShape(kOpType, kOutputCount, scalar, ge::GRAPH_FAILED);
}

TEST(AddRmsNormDynamicQuantV2UnifiedInfer, RejectsInvalidMaskLengthsBeforeRankHandling)
{
    for (bool unknownRank : {false, true}) {
        for (size_t length : {1U, 2U, 3U, 5U}) {
            SCOPED_TRACE(unknownRank);
            SCOPED_TRACE(length);
            ShapeCase testCase;
            if (unknownRank) {
                testCase.inputs[0] = gert::Shape{-2};
                testCase.inputs[1] = gert::Shape{-2};
            }
            testCase.mask = std::vector<bool>(length, true);
            CheckShape(kOpType, kOutputCount, testCase, ge::GRAPH_FAILED);
        }
    }
}

TEST(AddRmsNormDynamicQuantV2UnifiedInfer, RejectsDisabledQuantizedOutputsAndSmoothConflicts)
{
    for (bool unknownRank : {false, true}) {
        ShapeCase testCase;
        if (unknownRank) {
            testCase.inputs[0] = gert::Shape{-2};
            testCase.inputs[1] = gert::Shape{-2};
        }
        testCase.mask = std::vector<bool>(4, true);
        testCase.mask[0] = false;
        testCase.mask[1] = false;
        CheckShape(kOpType, kOutputCount, testCase, ge::GRAPH_FAILED);
        for (size_t index : {0U, 1U}) {
            SCOPED_TRACE(unknownRank);
            SCOPED_TRACE(index);
            ShapeCase conflict = testCase;
            conflict.mask = std::vector<bool>(4, true);
            conflict.mask[index] = false;
            conflict.instances[3 + index] = 1;
            CheckShape(kOpType, kOutputCount, conflict, ge::GRAPH_FAILED);
        }
    }
}

TEST(AddRmsNormDynamicQuantV2UnifiedInfer, RejectsOnlySmooth2WithDefaultMask)
{
    for (bool unknownRank : {false, true}) {
        ShapeCase testCase;
        testCase.instances = {1, 1, 1, 0, 1, 0};
        if (unknownRank) {
            testCase.inputs[0] = gert::Shape{-2};
            testCase.inputs[1] = gert::Shape{-2};
        }
        CheckShape(kOpType, kOutputCount, testCase, ge::GRAPH_FAILED);
    }
}

TEST(AddRmsNormDynamicQuantV2UnifiedInfer, InfersAllSupportedOutputTypes)
{
    for (ge::DataType inputType : {ge::DT_FLOAT16, ge::DT_BF16}) {
        for (ge::DataType outputType :
             {ge::DT_INT8, ge::DT_INT4, ge::DT_HIFLOAT8, ge::DT_FLOAT8_E5M2, ge::DT_FLOAT8_E4M3FN}) {
            SCOPED_TRACE(inputType);
            SCOPED_TRACE(outputType);
            DtypeCase testCase;
            testCase.inputs.fill(inputType);
            testCase.instances = {1, 1, 1, 1, 1, 1};
            testCase.dstType = outputType;
            CheckDtype(kOpType, kOutputCount, testCase, ge::GRAPH_SUCCESS,
                       {outputType, outputType, ge::DT_FLOAT, inputType, inputType, ge::DT_FLOAT, ge::DT_FLOAT});
        }
    }
}

TEST(AddRmsNormDynamicQuantV2UnifiedInfer, DefaultDtypeWithoutOptionalInputsOrDstType)
{
    DtypeCase testCase;
    testCase.setDstType = false;
    CheckDtype(kOpType, kOutputCount, testCase, ge::GRAPH_SUCCESS,
               {ge::DT_INT8, ge::DT_INT8, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT});
}

TEST(AddRmsNormDynamicQuantV2UnifiedInfer, DtypeChecksBetaAfterAbsentSmoothInputs)
{
    DtypeCase testCase;
    testCase.instances = {1, 1, 1, 0, 0, 1};
    CheckDtype(kOpType, kOutputCount, testCase, ge::GRAPH_SUCCESS,
               {ge::DT_INT8, ge::DT_INT8, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT});
    testCase.inputs[5] = ge::DT_BF16;
    CheckDtype(kOpType, kOutputCount, testCase, ge::GRAPH_FAILED);
}

TEST(AddRmsNormDynamicQuantV2UnifiedInfer, RejectsUnsupportedOrMismatchedInputTypes)
{
    DtypeCase testCase;
    testCase.inputs.fill(ge::DT_FLOAT);
    CheckDtype(kOpType, kOutputCount, testCase, ge::GRAPH_FAILED);
    for (size_t index = 1; index < 6; ++index) {
        SCOPED_TRACE(index);
        DtypeCase mismatch;
        mismatch.instances = {1, 1, 1, 1, 1, 1};
        mismatch.inputs[index] = ge::DT_BF16;
        CheckDtype(kOpType, kOutputCount, mismatch, ge::GRAPH_FAILED);
    }
    for (size_t index = 0; index < 3; ++index) {
        SCOPED_TRACE(index);
        DtypeCase undefined;
        undefined.inputs[index] = ge::DT_UNDEFINED;
        CheckDtype(kOpType, kOutputCount, undefined, ge::GRAPH_FAILED);
    }
}

TEST(AddRmsNormDynamicQuantV2UnifiedInfer, RejectsInvalidDstType)
{
    for (ge::DataType outputType : {static_cast<ge::DataType>(-1), ge::DT_FLOAT, ge::DT_INT32}) {
        SCOPED_TRACE(outputType);
        DtypeCase testCase;
        testCase.dstType = outputType;
        CheckDtype(kOpType, kOutputCount, testCase, ge::GRAPH_FAILED);
    }
}
