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
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "ge/compliant_node_builder.h"
#include "ge/es_graph_builder.h"
#include "graph/graph.h"
#define private public
#include "platform/platform_info.h"
#undef private
#include "register/register_custom_pass.h"
#include "../../../op_graph/fusion_pass/quant_batch_matmul_v3_transpose_fusion_pass.h"

using namespace ge;
using namespace ge::fusion;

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

static std::string Trim(const std::string& input)
{
    const auto first = std::find_if_not(input.begin(), input.end(), [](unsigned char ch) {
        return std::isspace(ch) != 0;
    });
    if (first == input.end()) {
        return "";
    }
    const auto last = std::find_if_not(input.rbegin(), input.rend(), [](unsigned char ch) {
        return std::isspace(ch) != 0;
    }).base();
    return std::string(first, last);
}

static void SplitStr2Vec(const std::string& input, const std::string& delimiter, std::vector<std::string>& output)
{
    output.clear();
    const auto delimiterLen = delimiter.size();
    std::string::size_type currPos = 0;
    std::string::size_type nextPos = input.find(delimiter, currPos);
    while (nextPos != std::string::npos) {
        output.emplace_back(input.substr(currPos, nextPos - currPos));
        currPos = nextPos + delimiterLen;
        nextPos = input.find(delimiter, currPos);
    }
    if (currPos <= input.size()) {
        output.emplace_back(input.substr(currPos));
    }
}

static bool ParseBool(const std::string& value)
{
    std::string lowered = Trim(value);
    std::transform(lowered.begin(), lowered.end(), lowered.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    return lowered == "true" || lowered == "1";
}

static int ParseIntOrDefault(const std::string& value, int defaultValue)
{
    const auto trimmed = Trim(value);
    if (trimmed.empty()) {
        return defaultValue;
    }
    try {
        return std::stoi(trimmed);
    } catch (const std::exception&) {
        return defaultValue;
    }
}

static int64_t ParseInt64OrDefault(const std::string& value, int64_t defaultValue)
{
    const auto trimmed = Trim(value);
    if (trimmed.empty()) {
        return defaultValue;
    }
    try {
        return static_cast<int64_t>(std::stoll(trimmed));
    } catch (const std::exception&) {
        return defaultValue;
    }
}

static std::vector<int64_t> ParseInt64Vec(const std::string& value)
{
    std::vector<int64_t> result;
    std::vector<std::string> items;
    SplitStr2Vec(Trim(value), " ", items);
    for (const auto& item : items) {
        const auto token = Trim(item);
        if (!token.empty()) {
            result.push_back(ParseInt64OrDefault(token, 0));
        }
    }
    return result;
}

static DataType ParseDtype(const std::string& value, DataType defaultValue)
{
    static const std::map<std::string, DataType> kDtypeMap = {
        {"DT_FLOAT16", DT_FLOAT16},
        {"DT_FLOAT", DT_FLOAT},
        {"DT_BF16", DT_BF16},
        {"DT_INT8", DT_INT8},
        {"DT_INT32", DT_INT32},
        {"DT_UINT64", DT_UINT64},
        {"DT_HIFLOAT8", DT_HIFLOAT8},
        {"DT_FLOAT8_E5M2", DT_FLOAT8_E5M2},
        {"DT_FLOAT8_E4M3FN", DT_FLOAT8_E4M3FN},
        {"DT_FLOAT8_E8M0", DT_FLOAT8_E8M0},
        {"DT_FLOAT4_E2M1", DT_FLOAT4_E2M1},
    };
    const auto dtypeStr = Trim(value);
    const auto iter = kDtypeMap.find(dtypeStr);
    return iter == kDtypeMap.end() ? defaultValue : iter->second;
}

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

static GraphPtr BuildGraph(const QuantBatchMatmulV3TransposeFusionPassParam& param)
{
    auto graphBuilder = ge::es::EsGraphBuilder(param.caseName.c_str());
    auto* graph = graphBuilder.GetCGraphBuilder()->GetGraph();

    auto x1Desc = MakeTensorDesc(param.x1Shape, param.x1Dtype);
    auto x2Desc = MakeTensorDesc(param.x2Shape, param.x2Dtype);
    auto scaleDesc = MakeTensorDesc(param.scaleShape, param.scaleDtype);
    auto outDesc = MakeTensorDesc(param.outShape, param.outDtype);

    auto dataX1 = graphBuilder.CreateInput(0, "dataX1", param.x1Dtype, FORMAT_ND, param.x1Shape);
    auto dataX2 = graphBuilder.CreateInput(1, "dataX2", param.x2Dtype, FORMAT_ND, param.x2Shape);
    auto dataScale = graphBuilder.CreateInput(2, "dataScale", param.scaleDtype, FORMAT_ND, param.scaleShape);
    dataX1.GetProducer()->UpdateOutputDesc(0, x1Desc);
    dataX2.GetProducer()->UpdateOutputDesc(0, x2Desc);
    dataScale.GetProducer()->UpdateOutputDesc(0, scaleDesc);

    ge::es::EsTensorHolder x1Input = dataX1;
    TensorDesc x1InputDesc = x1Desc;
    if (param.transposeX1) {
        auto transposeDesc = MakeTensorDesc(TransposeLastTwoDims(param.x1Shape), param.x1Dtype);
        auto transposeNode = ge::es::CompliantNodeBuilder(graph)
                                 .OpType("Transpose")
                                 .Name("transpose_x1")
                                 .IrDefInputs({{"x", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                                 .IrDefOutputs({{"y", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                                 .InstanceOutputDataType("y", param.x1Dtype)
                                 .InstanceOutputShape("y", TransposeLastTwoDims(param.x1Shape))
                                 .InstanceOutputFormat("y", FORMAT_ND)
                                 .Build();
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *x1Input.GetProducer(), x1Input.GetProducerOutIndex(),
            transposeNode, 0);
        transposeNode.UpdateInputDesc(0, x1InputDesc);
        transposeNode.UpdateOutputDesc(0, transposeDesc);
        x1Input = ge::es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(transposeNode, 0));
        x1InputDesc = transposeDesc;
    }
    if (param.bitcastX1) {
        auto bitcastDesc = x1InputDesc;
        bitcastDesc.SetDataType(DT_HIFLOAT8);
        auto bitcastNode = ge::es::CompliantNodeBuilder(graph)
                               .OpType("Bitcast")
                               .Name("bitcast_x1")
                               .IrDefInputs({{"x", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                               .IrDefOutputs({{"y", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                               .InstanceOutputDataType("y", DT_HIFLOAT8)
                               .InstanceOutputShape("y", x1InputDesc.GetShape().GetDims())
                               .InstanceOutputFormat("y", FORMAT_ND)
                               .Build();
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *x1Input.GetProducer(), x1Input.GetProducerOutIndex(), bitcastNode, 0);
        bitcastNode.UpdateInputDesc(0, x1InputDesc);
        bitcastNode.UpdateOutputDesc(0, bitcastDesc);
        DataType bitcastType = DT_HIFLOAT8;
        bitcastNode.SetAttr("type", bitcastType);
        x1Input = ge::es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(bitcastNode, 0));
        x1InputDesc = bitcastDesc;
    }

    ge::es::EsTensorHolder x2Input = dataX2;
    TensorDesc x2InputDesc = x2Desc;
    if (param.transposeX2) {
        auto transposeDesc = MakeTensorDesc(TransposeLastTwoDims(param.x2Shape), param.x2Dtype);
        auto transposeNode = ge::es::CompliantNodeBuilder(graph)
                                 .OpType("Transpose")
                                 .Name("transpose_x2")
                                 .IrDefInputs({{"x", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                                 .IrDefOutputs({{"y", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                                 .InstanceOutputDataType("y", param.x2Dtype)
                                 .InstanceOutputShape("y", TransposeLastTwoDims(param.x2Shape))
                                 .InstanceOutputFormat("y", FORMAT_ND)
                                 .Build();
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *x2Input.GetProducer(), x2Input.GetProducerOutIndex(),
            transposeNode, 0);
        transposeNode.UpdateInputDesc(0, x2InputDesc);
        transposeNode.UpdateOutputDesc(0, transposeDesc);
        x2Input = ge::es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(transposeNode, 0));
        x2InputDesc = transposeDesc;
    }
    if (param.bitcastX2) {
        auto bitcastDesc = x2InputDesc;
        bitcastDesc.SetDataType(DT_HIFLOAT8);
        auto bitcastNode = ge::es::CompliantNodeBuilder(graph)
                               .OpType("Bitcast")
                               .Name("bitcast_x2")
                               .IrDefInputs({{"x", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                               .IrDefOutputs({{"y", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                               .InstanceOutputDataType("y", DT_HIFLOAT8)
                               .InstanceOutputShape("y", x2InputDesc.GetShape().GetDims())
                               .InstanceOutputFormat("y", FORMAT_ND)
                               .Build();
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *x2Input.GetProducer(), x2Input.GetProducerOutIndex(), bitcastNode, 0);
        bitcastNode.UpdateInputDesc(0, x2InputDesc);
        bitcastNode.UpdateOutputDesc(0, bitcastDesc);
        DataType bitcastType = DT_HIFLOAT8;
        bitcastNode.SetAttr("type", bitcastType);
        x2Input = ge::es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(bitcastNode, 0));
        x2InputDesc = bitcastDesc;
    }

    ge::es::EsTensorHolder scaleInput = dataScale;
    TensorDesc scaleInputDesc = scaleDesc;
    if (param.reshapeScale) {
        const bool reshapeFromX2 = param.reshapeScaleFrom == "x2";
        const auto& reshapeInput = reshapeFromX2 ? dataX2 : dataScale;
        const auto& reshapeInputDesc = reshapeFromX2 ? x2Desc : scaleDesc;
        auto reshapeOutputDesc = MakeTensorDesc(param.reshapeScaleShape, reshapeInputDesc.GetDataType());
        auto reshapeNode = ge::es::CompliantNodeBuilder(graph)
                               .OpType("Reshape")
                               .Name("reshape_scale")
                               .IrDefInputs({{"x", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                               .IrDefOutputs({{"y", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                               .InstanceOutputDataType("y", reshapeInputDesc.GetDataType())
                               .InstanceOutputShape("y", param.reshapeScaleShape)
                               .InstanceOutputFormat("y", FORMAT_ND)
                               .Build();
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *reshapeInput.GetProducer(), reshapeInput.GetProducerOutIndex(),
            reshapeNode, 0);
        reshapeNode.UpdateInputDesc(0, reshapeInputDesc);
        reshapeNode.UpdateOutputDesc(0, reshapeOutputDesc);
        scaleInput = ge::es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(reshapeNode, 0));
        scaleInputDesc = reshapeOutputDesc;
    }

    const bool hasX1Scale = !param.x1ScaleShape.empty();
    ge::es::EsTensorHolder x1ScaleInput;
    TensorDesc x1ScaleDesc;
    if (hasX1Scale) {
        x1ScaleDesc = MakeTensorDesc(param.x1ScaleShape, param.x1ScaleDtype);
        x1ScaleInput = graphBuilder.CreateInput(3, "dataX1Scale", param.x1ScaleDtype, FORMAT_ND, param.x1ScaleShape);
        x1ScaleInput.GetProducer()->UpdateOutputDesc(0, x1ScaleDesc);
    }

    auto quantBmmV3 = ge::es::CompliantNodeBuilder(graph)
                          .OpType("QuantBatchMatmulV3")
                          .Name("QuantBatchMatmulV3")
                          .IrDefInputs({
                              {"x1", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                              {"x2", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                              {"scale", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                              {"offset", ge::es::CompliantNodeBuilder::kEsIrInputOptional, ""},
                              {"bias", ge::es::CompliantNodeBuilder::kEsIrInputOptional, ""},
                              {"pertoken_scale", ge::es::CompliantNodeBuilder::kEsIrInputOptional, ""},
                          })
                          .IrDefOutputs({{"y", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                          .InstanceOutputDataType("y", param.outDtype)
                          .InstanceOutputShape("y", param.outShape)
                          .InstanceOutputFormat("y", FORMAT_ND)
                          .Build();
    ge::es::AddEdgeAndUpdatePeerDesc(*graph, *x1Input.GetProducer(), x1Input.GetProducerOutIndex(), quantBmmV3,
        X1_INDEX);
    ge::es::AddEdgeAndUpdatePeerDesc(*graph, *x2Input.GetProducer(), x2Input.GetProducerOutIndex(), quantBmmV3,
        X2_INDEX);
    ge::es::AddEdgeAndUpdatePeerDesc(*graph, *scaleInput.GetProducer(), scaleInput.GetProducerOutIndex(), quantBmmV3,
        SCALE_INDEX);
    if (hasX1Scale) {
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *x1ScaleInput.GetProducer(), x1ScaleInput.GetProducerOutIndex(),
            quantBmmV3, PERTOKEN_SCALE_INDEX);
    }
    quantBmmV3.UpdateInputDesc(X1_INDEX, x1InputDesc);
    quantBmmV3.UpdateInputDesc(X2_INDEX, x2InputDesc);
    quantBmmV3.UpdateInputDesc(SCALE_INDEX, scaleInputDesc);
    if (hasX1Scale) {
        quantBmmV3.UpdateInputDesc(PERTOKEN_SCALE_INDEX, x1ScaleDesc);
    }
    quantBmmV3.UpdateOutputDesc(0, outDesc);
    int32_t dtypeAttr = static_cast<int32_t>(param.dtypeAttr);
    quantBmmV3.SetAttr("dtype", dtypeAttr);
    bool transposeX1 = false;
    bool transposeX2 = false;
    quantBmmV3.SetAttr("transpose_x1", transposeX1);
    quantBmmV3.SetAttr("transpose_x2", transposeX2);
    if (param.groupSize >= 0) {
        int64_t groupSize = param.groupSize;
        quantBmmV3.SetAttr("group_size", groupSize);
    }

    auto output = ge::es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(quantBmmV3, 0));
    return graphBuilder.BuildAndReset({output});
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
