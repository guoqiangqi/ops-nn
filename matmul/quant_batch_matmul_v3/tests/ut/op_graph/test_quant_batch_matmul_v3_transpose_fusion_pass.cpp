/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "array_ops.h"
#include "graph/graph.h"
#include "matrix_calculation_ops.h"
#define private public
#include "platform/platform_info.h"
#undef private
#include "register/register_custom_pass.h"
#include "transformation_ops.h"
#include "../../../op_graph/fusion_pass/quant_batch_matmul_v3_transpose_fusion_pass.h"
#include "../../../../../tests/ut/common/ut_string_utils.h"

using namespace ge;
using namespace ge::fusion;
using namespace op;
using namespace ut_str;

namespace {
constexpr char QUANT_BATCH_MATMUL_V3_TRANSPOSE_FUSION_PASS_NAME[] = "QuantBatchMatmulV3TransposeFusionPass";
constexpr char QUANT_BATCH_MATMUL_V3_TRANSPOSE_LIMIT_FUSION_PASS_NAME[] =
    "QuantBatchMatmulV3TransposeLimitFusionPass";
constexpr char TEST_CSV_FILE[] = "test_quant_batch_matmul_v3_transpose_fusion_pass.csv";
#ifndef QUANT_BATCH_MATMUL_V3_TRANSPOSE_FUSION_PASS_CSV_PATH
#define QUANT_BATCH_MATMUL_V3_TRANSPOSE_FUSION_PASS_CSV_PATH ""
#endif
constexpr size_t CASE_FIELD_NUM = 26;
constexpr int64_t X1_INDEX = 0;
constexpr int64_t X2_INDEX = 1;
constexpr int64_t SCALE_INDEX = 2;
constexpr int64_t PERTOKEN_SCALE_INDEX = 5;

struct QuantBatchMatmulV3TransposeFusionPassParam {
    std::string caseName;
    std::string passName;
    std::vector<int64_t> x1Shape;
    DataType x1Dtype;
    std::vector<int64_t> x2Shape;
    DataType x2Dtype;
    std::vector<int64_t> scaleShape;
    DataType scaleDtype;
    std::vector<int64_t> x1ScaleShape;
    DataType x1ScaleDtype;
    std::vector<int64_t> outShape;
    DataType outDtype;
    bool transposeX1;
    bool transposeX2;
    bool bitcastX1;
    bool bitcastX2;
    bool reshapeScale;
    std::vector<int64_t> reshapeScaleShape;
    std::string reshapeScaleFrom;
    DataType dtypeAttr;
    int64_t groupSize;
    Status expectedStatus;
    int expectedTransposeCount;
    int expectedReshapeCount;
    bool expectedTransposeX1;
    bool expectedTransposeX2;
};

class TestQuantBatchMatmulV3TransposeFusionPass : public ops::QuantBatchMatmulV3TransposeFusionPass {
public:
    Status RunForTest(GraphPtr& graph, CustomPassContext& passContext)
    {
        return Run(graph, passContext);
    }
};

class TestQuantBatchMatmulV3TransposeLimitFusionPass : public ops::QuantBatchMatmulV3TransposeLimitFusionPass {
public:
    Status RunForTest(GraphPtr& graph, CustomPassContext& passContext)
    {
        return Run(graph, passContext);
    }
};

static std::string GetDirName(const std::string& path)
{
    auto pos = path.find_last_of("/\\");
    return pos == std::string::npos ? "." : path.substr(0, pos);
}

static std::vector<std::string> SplitCsvLine(const std::string& line)
{
    std::vector<std::string> fields;
    SplitStr2Vec(line, ",", fields);
    for (auto& field : fields) {
        field = Trim(field);
    }
    return fields;
}

static std::ifstream OpenCsvData()
{
    const std::vector<std::string> casePaths = {
        QUANT_BATCH_MATMUL_V3_TRANSPOSE_FUSION_PASS_CSV_PATH,
        GetDirName(__FILE__) + "/" + TEST_CSV_FILE,
        TEST_CSV_FILE,
        "../../../../matmul/quant_batch_matmul_v3/tests/ut/op_graph/" + std::string(TEST_CSV_FILE),
    };
    std::string triedPaths;
    for (const auto& casePath : casePaths) {
        if (casePath.empty()) {
            continue;
        }
        std::ifstream csvData(casePath, std::ios::in);
        if (csvData.is_open()) {
            return csvData;
        }
        if (!triedPaths.empty()) {
            triedPaths += ", ";
        }
        triedPaths += casePath;
    }
    throw std::runtime_error("Open csv file failed, tried: " + triedPaths);
}

static Status ToStatus(const std::string& value)
{
    if (value == "SUCCESS") {
        return SUCCESS;
    }
    if (value == "GRAPH_NOT_CHANGED") {
        return GRAPH_NOT_CHANGED;
    }
    if (value == "FAILED") {
        return FAILED;
    }
    throw std::runtime_error("Unsupported status: " + value);
}

static void SetPlatformSupport()
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optionalInfo;
    platformInfo.ai_core_intrinsic_dtype_map["Intrinsic_data_move_l12bt"] = {"float16"};
    platformInfo.ai_core_intrinsic_dtype_map["Intrinsic_mmad"] = {"s8s8"};
    optionalInfo.soc_version = "soc_version";
    fe::PlatformInfoManager::Instance().platform_info_map_.clear();
    fe::PlatformInfoManager::Instance().platform_info_map_["soc_version"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optionalInfo);
}

static void ClearPlatformSupport()
{
    fe::PlatformInfoManager::Instance().platform_info_map_.clear();
}

static std::vector<int64_t> ParseShapeValue(const std::string& value)
{
    return ParseInt64Vec(value);
}

static QuantBatchMatmulV3TransposeFusionPassParam ParseParam(const std::vector<std::string>& fields)
{
    if (fields.size() != CASE_FIELD_NUM) {
        throw std::runtime_error("Invalid csv column size.");
    }
    size_t index = 0;
    QuantBatchMatmulV3TransposeFusionPassParam param;
    param.caseName = fields[index++];
    param.passName = fields[index++];
    param.x1Shape = ParseShapeValue(fields[index++]);
    param.x1Dtype = ParseDtype(fields[index++], DT_UNDEFINED);
    param.x2Shape = ParseShapeValue(fields[index++]);
    param.x2Dtype = ParseDtype(fields[index++], DT_UNDEFINED);
    param.scaleShape = ParseShapeValue(fields[index++]);
    param.scaleDtype = ParseDtype(fields[index++], DT_UNDEFINED);
    param.x1ScaleShape = ParseShapeValue(fields[index++]);
    param.x1ScaleDtype = ParseDtype(fields[index++], DT_UNDEFINED);
    param.outShape = ParseShapeValue(fields[index++]);
    param.outDtype = ParseDtype(fields[index++], DT_UNDEFINED);
    param.transposeX1 = ParseBool(fields[index++]);
    param.transposeX2 = ParseBool(fields[index++]);
    param.bitcastX1 = ParseBool(fields[index++]);
    param.bitcastX2 = ParseBool(fields[index++]);
    param.reshapeScale = ParseBool(fields[index++]);
    param.reshapeScaleShape = ParseShapeValue(fields[index++]);
    param.reshapeScaleFrom = fields[index++];
    param.dtypeAttr = ParseDtype(fields[index++], DT_UNDEFINED);
    param.groupSize = ParseInt64OrDefault(fields[index++], -1);
    param.expectedStatus = ToStatus(fields[index++]);
    param.expectedTransposeCount = ParseIntOrDefault(fields[index++], 0);
    param.expectedReshapeCount = ParseIntOrDefault(fields[index++], 0);
    param.expectedTransposeX1 = ParseBool(fields[index++]);
    param.expectedTransposeX2 = ParseBool(fields[index++]);
    return param;
}

static std::vector<QuantBatchMatmulV3TransposeFusionPassParam> GetParams()
{
    std::ifstream csvData = OpenCsvData();

    std::vector<QuantBatchMatmulV3TransposeFusionPassParam> params;
    std::string line;
    while (std::getline(csvData, line)) {
        if (Trim(line).empty()) {
            continue;
        }
        auto fields = SplitCsvLine(line);
        if (!fields.empty() && fields[0] == "case_name") {
            continue;
        }
        params.emplace_back(ParseParam(fields));
    }
    return params;
}

static std::vector<std::pair<int64_t, int64_t>> MakeShapeRange(const std::vector<int64_t>& shape)
{
    std::vector<std::pair<int64_t, int64_t>> range;
    range.reserve(shape.size());
    for (auto dim : shape) {
        if (dim < 0) {
            range.emplace_back(1, -1);
        } else {
            range.emplace_back(dim, dim);
        }
    }
    return range;
}

static TensorDesc MakeTensorDesc(const std::vector<int64_t>& shape, DataType dtype, Format format = FORMAT_ND)
{
    TensorDesc desc(Shape(shape), format, dtype);
    desc.SetOriginFormat(format);
    desc.SetOriginShape(Shape(shape));
    desc.SetShapeRange(MakeShapeRange(shape));
    return desc;
}

static std::vector<int64_t> TransposeLastTwoDims(const std::vector<int64_t>& shape)
{
    auto transposedShape = shape;
    if (transposedShape.size() >= 2) {
        std::swap(transposedShape[transposedShape.size() - 1], transposedShape[transposedShape.size() - 2]);
    }
    return transposedShape;
}

static Constant MakeInt32Const(const char* name, const std::vector<int32_t>& values)
{
    TensorDesc desc(Shape({static_cast<int64_t>(values.size())}), FORMAT_ND, DT_INT32);
    Tensor tensor(desc, reinterpret_cast<uint8_t*>(const_cast<int32_t*>(values.data())),
        values.size() * sizeof(int32_t));
    return Constant(name).set_attr_value(tensor);
}

static Operator MakeData(const char* name, int64_t index, const TensorDesc& desc)
{
    auto data = Data(name).set_attr_index(index);
    data.UpdateInputDesc("x", desc);
    data.UpdateOutputDesc("y", desc);
    return data;
}

static Operator MakeTranspose(const char* name, const Operator& input, const TensorDesc& inputDesc,
    const TensorDesc& outputDesc)
{
    auto perm = MakeInt32Const((std::string(name) + "_perm").c_str(), {1, 0});
    auto transpose = Transpose(name).set_input_x(input).set_input_perm(perm);
    transpose.UpdateInputDesc("x", inputDesc);
    transpose.UpdateOutputDesc("y", outputDesc);
    return transpose;
}

static Operator MakeReshape(const char* name, const Operator& input, const TensorDesc& inputDesc,
    const TensorDesc& outputDesc, const std::vector<int64_t>& reshapeShape)
{
    std::vector<int32_t> shapeValues;
    shapeValues.reserve(reshapeShape.size());
    for (auto dim : reshapeShape) {
        shapeValues.push_back(static_cast<int32_t>(dim));
    }
    auto shape = MakeInt32Const((std::string(name) + "_shape").c_str(), shapeValues);
    auto reshape = Reshape(name).set_input_x(input).set_input_shape(shape);
    reshape.UpdateInputDesc("x", inputDesc);
    reshape.UpdateOutputDesc("y", outputDesc);
    return reshape;
}

static Operator MakeBitcast(const char* name, const Operator& input, const TensorDesc& inputDesc,
    const TensorDesc& outputDesc)
{
    auto bitcast = Bitcast(name).set_input_x(input).set_attr_type(outputDesc.GetDataType());
    bitcast.UpdateInputDesc("x", inputDesc);
    bitcast.UpdateOutputDesc("y", outputDesc);
    return bitcast;
}

static GraphPtr BuildGraph(const QuantBatchMatmulV3TransposeFusionPassParam& param)
{
    auto x1Desc = MakeTensorDesc(param.x1Shape, param.x1Dtype);
    auto x2Desc = MakeTensorDesc(param.x2Shape, param.x2Dtype);
    auto scaleDesc = MakeTensorDesc(param.scaleShape, param.scaleDtype);
    auto outDesc = MakeTensorDesc(param.outShape, param.outDtype);

    auto dataX1 = MakeData("dataX1", 0, x1Desc);
    auto dataX2 = MakeData("dataX2", 1, x2Desc);
    auto dataScale = MakeData("dataScale", 2, scaleDesc);

    std::vector<Operator> inputs{dataX1, dataX2, dataScale};

    Operator x1Input = dataX1;
    TensorDesc x1InputDesc = x1Desc;
    if (param.transposeX1) {
        auto transposeDesc = MakeTensorDesc(TransposeLastTwoDims(param.x1Shape), param.x1Dtype);
        x1Input = MakeTranspose("transpose_x1", x1Input, x1InputDesc, transposeDesc);
        x1InputDesc = transposeDesc;
    }
    if (param.bitcastX1) {
        auto bitcastDesc = x1InputDesc;
        bitcastDesc.SetDataType(DT_HIFLOAT8);
        x1Input = MakeBitcast("bitcast_x1", x1Input, x1InputDesc, bitcastDesc);
        x1InputDesc = bitcastDesc;
    }

    Operator x2Input = dataX2;
    TensorDesc x2InputDesc = x2Desc;
    if (param.transposeX2) {
        auto transposeDesc = MakeTensorDesc(TransposeLastTwoDims(param.x2Shape), param.x2Dtype);
        x2Input = MakeTranspose("transpose_x2", x2Input, x2InputDesc, transposeDesc);
        x2InputDesc = transposeDesc;
    }
    if (param.bitcastX2) {
        auto bitcastDesc = x2InputDesc;
        bitcastDesc.SetDataType(DT_HIFLOAT8);
        x2Input = MakeBitcast("bitcast_x2", x2Input, x2InputDesc, bitcastDesc);
        x2InputDesc = bitcastDesc;
    }

    Operator scaleInput = dataScale;
    TensorDesc scaleInputDesc = scaleDesc;
    if (param.reshapeScale) {
        const bool reshapeFromX2 = param.reshapeScaleFrom == "x2";
        const auto& reshapeInput = reshapeFromX2 ? dataX2 : dataScale;
        const auto& reshapeInputDesc = reshapeFromX2 ? x2Desc : scaleDesc;
        auto reshapeOutputDesc = MakeTensorDesc(param.reshapeScaleShape, reshapeInputDesc.GetDataType());
        scaleInput = MakeReshape("reshape_scale", reshapeInput, reshapeInputDesc, reshapeOutputDesc,
            param.reshapeScaleShape);
        scaleInputDesc = reshapeOutputDesc;
    }

    const bool hasX1Scale = !param.x1ScaleShape.empty();
    Operator x1ScaleInput;
    TensorDesc x1ScaleDesc;
    if (hasX1Scale) {
        x1ScaleDesc = MakeTensorDesc(param.x1ScaleShape, param.x1ScaleDtype);
        x1ScaleInput = MakeData("dataX1Scale", 3, x1ScaleDesc);
        inputs.push_back(x1ScaleInput);
    }

    auto quantBmmV3 = QuantBatchMatmulV3("QuantBatchMatmulV3")
                          .set_input_x1(x1Input)
                          .set_input_x2(x2Input)
                          .set_input_scale(scaleInput)
                          .set_attr_dtype(param.dtypeAttr)
                          .set_attr_transpose_x1(false)
                          .set_attr_transpose_x2(false);
    if (hasX1Scale) {
        quantBmmV3.set_input_pertoken_scale(x1ScaleInput);
    }
    if (param.groupSize >= 0) {
        quantBmmV3.set_attr_group_size(param.groupSize);
    }
    quantBmmV3.UpdateInputDesc("x1", x1InputDesc);
    quantBmmV3.UpdateInputDesc("x2", x2InputDesc);
    quantBmmV3.UpdateInputDesc("scale", scaleInputDesc);
    if (hasX1Scale) {
        quantBmmV3.UpdateInputDesc("pertoken_scale", x1ScaleDesc);
    }
    quantBmmV3.UpdateOutputDesc("y", outDesc);

    auto graph = std::make_shared<Graph>(param.caseName.c_str());
    graph->SetInputs(inputs).SetOutputs({quantBmmV3});
    return graph;
}

static int CountNodes(const GraphPtr& graph, const char* nodeType)
{
    int count = 0;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        if (node.GetType(type) == GRAPH_SUCCESS && type == nodeType) {
            count++;
        }
    }
    return count;
}

static GNode FindQuantBatchMatmulV3(const GraphPtr& graph)
{
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        if (node.GetType(type) == GRAPH_SUCCESS && type == "QuantBatchMatmulV3") {
            return node;
        }
    }
    throw std::runtime_error("QuantBatchMatmulV3 node is not found.");
}

static void ExpectTransposeAttrs(const QuantBatchMatmulV3TransposeFusionPassParam& param, GNode& node)
{
    bool transposeX1 = false;
    bool transposeX2 = false;
    ASSERT_EQ(node.GetAttr("transpose_x1", transposeX1), GRAPH_SUCCESS);
    ASSERT_EQ(node.GetAttr("transpose_x2", transposeX2), GRAPH_SUCCESS);
    EXPECT_EQ(transposeX1, param.expectedTransposeX1);
    EXPECT_EQ(transposeX2, param.expectedTransposeX2);
}

static std::string TestName(const testing::TestParamInfo<QuantBatchMatmulV3TransposeFusionPassParam>& info)
{
    std::string name = info.param.caseName;
    for (auto& ch : name) {
        if (!std::isalnum(static_cast<unsigned char>(ch))) {
            ch = '_';
        }
    }
    return name;
}
} // namespace

class QuantBatchMatmulV3TransposeFusionPassTest
    : public testing::TestWithParam<QuantBatchMatmulV3TransposeFusionPassParam> {};

TEST_P(QuantBatchMatmulV3TransposeFusionPassTest, RunFusionPass)
{
    const auto& param = GetParam();
    auto graph = BuildGraph(param);

    CustomPassContext passContext;
    Status status = SUCCESS;
    SetPlatformSupport();
    if (param.passName == QUANT_BATCH_MATMUL_V3_TRANSPOSE_LIMIT_FUSION_PASS_NAME) {
        passContext.SetPassName(QUANT_BATCH_MATMUL_V3_TRANSPOSE_LIMIT_FUSION_PASS_NAME);
        TestQuantBatchMatmulV3TransposeLimitFusionPass pass;
        status = pass.RunForTest(graph, passContext);
    } else {
        passContext.SetPassName(QUANT_BATCH_MATMUL_V3_TRANSPOSE_FUSION_PASS_NAME);
        TestQuantBatchMatmulV3TransposeFusionPass pass;
        status = pass.RunForTest(graph, passContext);
    }
    ClearPlatformSupport();

    ASSERT_EQ(status, param.expectedStatus);
    EXPECT_EQ(CountNodes(graph, "Transpose") + CountNodes(graph, "TransposeD"), param.expectedTransposeCount);
    EXPECT_EQ(CountNodes(graph, "Reshape"), param.expectedReshapeCount);

    auto quantNode = FindQuantBatchMatmulV3(graph);
    ExpectTransposeAttrs(param, quantNode);
}

INSTANTIATE_TEST_CASE_P(QuantBatchMatmulV3TransposeFusionPass, QuantBatchMatmulV3TransposeFusionPassTest,
    testing::ValuesIn(GetParams()), TestName);
