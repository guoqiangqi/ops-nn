/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "securec.h"
#include "common/inc/error_util.h"
#include "confusion_softmax_grad_fusion_pass.h"
#include "es_nn_ops.h"
#include "ge/compliant_node_builder.h"
#include "ge/fusion/infer_shape_util.h"
#include "graph/utils/type_utils.h"
#include "platform/platform_info.h"
#include "version/cann_version.h"

using namespace ge;
using namespace fe;
using namespace fusion;

namespace ops {
namespace {
const std::string kPassName = "ZConfusionSoftmaxGradFusionPass";

const int64_t kCaptureSumIdx = 0;
const int64_t kSubgraphInputGrad = 0;
const int64_t kSubgraphInputX = 1;
const int32_t kReduceSumAxesInputIdx = 1;
const size_t kMinSubgraphInputCount = 2;

const int64_t kUnknownShapeDim = -1;
const int64_t kReduceLastAxis = -1;
const int64_t kAxesShapeDim = 1;
const int32_t kBinaryInputX1Idx = 0;
const int32_t kBinaryInputX2Idx = 1;
const int32_t kReduceSumInputXIdx = 0;
const int32_t kNodeOutputIdx = 0;
const std::string kTargetSocVersion = "Ascend950";
// 与 canndev 源 pass 一致：输入最后一维超过 30000 时，kernel 需要使用 workspace 且无法开启多核，不融合
constexpr int64_t kMaxLength = 30000;

bool IsUnknownShape(const std::vector<int64_t>& dims)
{
    for (auto dim : dims) {
        if (dim == kUnknownShapeDim) {
            return true;
        }
    }
    return false;
}

bool IsTargetPlatform()
{
    PlatformInfo platform_info;
    OptionalInfo optional_info;
    OP_LOGE_IF(
        PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platform_info, optional_info) != SUCCESS,
        false, kPassName.c_str(), "Get platform_info failed.");
    const std::string soc = platform_info.str_info.short_soc_version;
    OPS_LOG_D(kPassName.c_str(), "Platform short soc: %s", soc.c_str());
    if (soc != kTargetSocVersion) {
        OPS_LOG_D(kPassName.c_str(), "Platform is not support, only support %s.", kTargetSocVersion.c_str());
        return false;
    }
    return true;
}

bool CheckInputsShapeValid(const std::unique_ptr<MatchResult>& match_result)
{
    std::vector<SubgraphInput> subgraph_inputs;
    match_result->ToSubgraphBoundary()->GetAllInputs(subgraph_inputs);
    for (const auto& subgraph_input : subgraph_inputs) {
        const auto all_inputs = subgraph_input.GetAllInputs();
        if (all_inputs.empty()) {
            return false;
        }
        auto match_node = all_inputs.at(0);
        TensorDesc tensor_desc;
        if (match_node.node.GetInputDesc(match_node.index, tensor_desc) != GRAPH_SUCCESS) {
            return false;
        }
        if (IsUnknownShape(tensor_desc.GetShape().GetDims())) {
            OPS_LOG_D(kPassName.c_str(), "Input has unknown shape, skip fusion.");
            return false;
        }
    }
    return true;
}

bool GetCapturedSumNode(const std::unique_ptr<MatchResult>& match_result, GNode& sum_node)
{
    NodeIo node_io;
    OP_LOGE_IF(match_result->GetCapturedTensor(kCaptureSumIdx, node_io) != SUCCESS, false, kPassName.c_str(),
               "Failed to get captured sum node.");
    sum_node = node_io.node;
    return true;
}

// ReduceSum 在新 IR 中 `axes` 为第 1 个 const 输入，`keep_dims` 为属性。
bool GetAxisFromReduceSum(const GNode& sum_node, int64_t& axis_value, bool& keep_dims)
{
    Tensor axes_tensor;
    if (sum_node.GetInputConstData(kReduceSumAxesInputIdx, axes_tensor) != GRAPH_SUCCESS) {
        OPS_LOG_D(kPassName.c_str(), "Failed to get axes const input from ReduceSum.");
        return false;
    }
    const DataType dtype = axes_tensor.GetDataType();
    const int32_t elem_size = GetSizeByDataType(dtype);
    if (elem_size <= 0 || axes_tensor.GetSize() != static_cast<size_t>(elem_size)) {
        OPS_LOG_D(kPassName.c_str(), "ReduceSum axes must be a single int, but size is %zu.", axes_tensor.GetSize());
        return false;
    }
    const auto* data = axes_tensor.GetData();
    if (data == nullptr) {
        OPS_LOG_D(kPassName.c_str(), "ReduceSum axes const data is nullptr.");
        return false;
    }
    if (dtype == DT_INT64) {
        int64_t tmp = 0;
        auto memRet = memcpy_s(&tmp, sizeof(int64_t), data, sizeof(int64_t));
        OP_LOGE_IF(memRet != EOK, false, kPassName.c_str(), "memcpy_s for int64 axes failed, ret=%d.", memRet);
        axis_value = tmp;
    } else if (dtype == DT_INT32) {
        int32_t tmp = 0;
        auto memRet = memcpy_s(&tmp, sizeof(int32_t), data, sizeof(int32_t));
        OP_LOGE_IF(memRet != EOK, false, kPassName.c_str(), "memcpy_s for int32 axes failed, ret=%d.", memRet);
        axis_value = tmp;
    } else {
        OPS_LOG_D(kPassName.c_str(), "ReduceSum axes dtype %d is not supported.", static_cast<int32_t>(dtype));
        return false;
    }

    if (sum_node.GetAttr(AscendString("keep_dims"), keep_dims) != GRAPH_SUCCESS) {
        OPS_LOG_D(kPassName.c_str(), "Failed to get keep_dims attr from ReduceSum.");
        return false;
    }
    OPS_LOG_D(kPassName.c_str(), "ReduceSum axis=%lld, keep_dims=%d.", axis_value, static_cast<int32_t>(keep_dims));
    return true;
}

// Mul 输出（即 ReduceSum 输入 0）的 dtype 守卫：仅支持 fp16/fp32/bf16。
bool IsLegalDtype(const GNode& sum_node)
{
    TensorDesc mul_out_desc;
    if (sum_node.GetInputDesc(kReduceSumInputXIdx, mul_out_desc) != GRAPH_SUCCESS) {
        OPS_LOG_D(kPassName.c_str(), "Failed to get input desc of ReduceSum.");
        return false;
    }
    const DataType mul_dtype = mul_out_desc.GetDataType();
    if (mul_dtype != DT_FLOAT16 && mul_dtype != DT_FLOAT && mul_dtype != DT_BF16) {
        OPS_LOG_D(kPassName.c_str(), "Dtype of mul output only support fp16, fp32, bf16, but got [%s].",
                  TypeUtils::DataTypeToAscendString(mul_dtype).GetString());
        return false;
    }
    return true;
}

// ConfusionSoftmaxGrad 要求 grad 与 x 的 shape 一致。
bool IsSubgraphInputsShapeEqual(const std::vector<SubgraphInput>& subgraph_inputs)
{
    if (subgraph_inputs.size() < kMinSubgraphInputCount) {
        OPS_LOG_D(kPassName.c_str(), "Subgraph inputs size %zu is less than %zu.", subgraph_inputs.size(),
                  kMinSubgraphInputCount);
        return false;
    }
    TensorDesc grad_desc;
    TensorDesc x_desc;
    const auto grad_inputs = subgraph_inputs[kSubgraphInputGrad].GetAllInputs();
    const auto x_inputs = subgraph_inputs[kSubgraphInputX].GetAllInputs();
    if (grad_inputs.empty() || x_inputs.empty()) {
        return false;
    }
    if (grad_inputs.at(0).node.GetInputDesc(grad_inputs.at(0).index, grad_desc) != GRAPH_SUCCESS ||
        x_inputs.at(0).node.GetInputDesc(x_inputs.at(0).index, x_desc) != GRAPH_SUCCESS) {
        return false;
    }
    if (grad_desc.GetShape().GetDims() != x_desc.GetShape().GetDims()) {
        OPS_LOG_D(kPassName.c_str(), "The input0 shape and input1 shape are not equal, can't be fused.");
        return false;
    }
    return true;
}

// 守卫：axis 为最后一维（兼容 -1 与 dimNum-1 等写法）、输入非标量、最后一维不超过 30000。
bool CheckAxisAndLength(const GNode& sum_node, int64_t axis_value)
{
    TensorDesc reduce_sum_input_desc;
    if (sum_node.GetInputDesc(kReduceSumInputXIdx, reduce_sum_input_desc) != GRAPH_SUCCESS) {
        OPS_LOG_D(kPassName.c_str(), "Failed to get input desc of ReduceSum.");
        return false;
    }
    const std::vector<int64_t> reduce_sum_dims = reduce_sum_input_desc.GetShape().GetDims();
    const int64_t dim_num = static_cast<int64_t>(reduce_sum_dims.size());
    const int64_t axis = axis_value < 0 ? axis_value + dim_num : axis_value;

    // 输入为标量，不融合
    if (dim_num == 0) {
        OPS_LOG_D(kPassName.c_str(), "ReduceSum input dim num is 0.");
        return false;
    }

    // axis 不是最后一维，不融合
    if ((axis % dim_num) != (dim_num - 1)) {
        OPS_LOG_D(kPassName.c_str(), "ReduceSum axis %lld is not the last dim, dim num is %lld.", axis_value, dim_num);
        return false;
    }

    // 最后一维超过 30000，不融合
    if (reduce_sum_dims[dim_num - 1] > kMaxLength) {
        OPS_LOG_D(kPassName.c_str(), "Last dim %lld is more than %lld.", reduce_sum_dims[dim_num - 1], kMaxLength);
        return false;
    }
    return true;
}

std::vector<es::EsTensorHolder> CreateReplacementInputs(es::EsGraphBuilder& graph_builder,
                                                        const std::vector<SubgraphInput>& subgraph_inputs)
{
    std::vector<es::EsTensorHolder> inputs;
    for (size_t i = 0; i < subgraph_inputs.size(); ++i) {
        const auto all_inputs = subgraph_inputs[i].GetAllInputs();
        if (all_inputs.empty()) {
            OPS_LOG_E(kPassName.c_str(), "Subgraph input %zu is empty.", i);
            return {};
        }
        TensorDesc tensor_desc;
        const auto match_node = all_inputs.at(0);
        if (match_node.node.GetInputDesc(match_node.index, tensor_desc) != GRAPH_SUCCESS) {
            OPS_LOG_E(kPassName.c_str(), "Get subgraph input %zu desc failed.", i);
            return {};
        }
        auto data = graph_builder.CreateInput(
            static_cast<int64_t>(i), ("replacement_input_" + std::to_string(i)).c_str(), tensor_desc.GetDataType(),
            tensor_desc.GetFormat(), tensor_desc.GetShape().GetDims());
        inputs.emplace_back(data);
    }
    return inputs;
}

// V2 IR definition APIs (IrDefInputsV2/IrDefOutputsV2/IrDefAttrsV2) use pimpl (IrInputDefV2)
// with strings constructed inside the GE library, avoiding ABI mismatch issues that V1 APIs
// (IrDefInputs/IrDefOutputs/IrDefAttrs) have due to std::string layout differences across
// _GLIBCXX_USE_CXX11_ABI settings.
#if defined(CANN_MAJOR) && defined(CANN_MINOR)
#define NN_HAS_V2_IR_API ((CANN_MAJOR > 9) || (CANN_MAJOR == 9 && CANN_MINOR >= 1))
#else
#define NN_HAS_V2_IR_API 0
#endif

// Build a two-input one-output element-wise node (Mul/Sub) with CompliantNodeBuilder.
es::EsTensorHolder BuildBinaryNode(es::EsGraphBuilder& graph_builder, const es::EsTensorHolder& input0,
                                   const es::EsTensorHolder& input1, const char* op_type)
{
    auto* c_builder = graph_builder.GetCGraphBuilder();
    auto* graph = c_builder->GetGraph();
#if NN_HAS_V2_IR_API
    GNode node = es::CompliantNodeBuilder(graph)
                     .OpType(op_type)
                     .Name(c_builder->GenerateNodeName(op_type).GetString())
                     .IrDefInputsV2({{"x1", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                                     {"x2", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                     .IrDefOutputsV2({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                     .Build();
#else
    GNode node = es::CompliantNodeBuilder(graph)
                     .OpType(op_type)
                     .Name(c_builder->GenerateNodeName(op_type).GetString())
                     .IrDefInputs({{"x1", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                                   {"x2", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                     .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                     .Build();
#endif
    ES_ASSERT_GRAPH_SUCCESS(es::AddEdgeAndUpdatePeerDesc(*graph, *input0.GetProducer(), input0.GetProducerOutIndex(),
                                                         node, kBinaryInputX1Idx));
    ES_ASSERT_GRAPH_SUCCESS(es::AddEdgeAndUpdatePeerDesc(*graph, *input1.GetProducer(), input1.GetProducerOutIndex(),
                                                         node, kBinaryInputX2Idx));
    return es::EsTensorHolder(c_builder->GetTensorHolderFromNode(node, kNodeOutputIdx));
}

// Build a ReduceSum node used inside a pattern. axes is an internal Const node (CreateConst).
es::EsTensorHolder BuildPatternReduceSum(es::EsGraphBuilder& graph_builder, const es::EsTensorHolder& input)
{
    auto axes = graph_builder.CreateConst(std::vector<int64_t>{kReduceLastAxis}, std::vector<int64_t>{kAxesShapeDim});
    auto* c_builder = graph_builder.GetCGraphBuilder();
    auto* graph = c_builder->GetGraph();
#if NN_HAS_V2_IR_API
    GNode node = es::CompliantNodeBuilder(graph)
                     .OpType("ReduceSum")
                     .Name(c_builder->GenerateNodeName("ReduceSum").GetString())
                     .IrDefInputsV2({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                                     {"axes", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                     .IrDefOutputsV2({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                     .IrDefAttrsV2(
                         {{"keep_dims", es::CompliantNodeBuilder::kEsAttrOptional, "Bool", es::CreateFrom(true)},
                          {"noop_with_empty_axes", es::CompliantNodeBuilder::kEsAttrOptional, "Bool",
                           es::CreateFrom(true)}})
                     .Build();
#else
    GNode node = es::CompliantNodeBuilder(graph)
                     .OpType("ReduceSum")
                     .Name(c_builder->GenerateNodeName("ReduceSum").GetString())
                     .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                                   {"axes", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                     .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                     .IrDefAttrs(
                         {{"keep_dims", es::CompliantNodeBuilder::kEsAttrOptional, "Bool", es::CreateFrom(true)},
                          {"noop_with_empty_axes", es::CompliantNodeBuilder::kEsAttrOptional, "Bool",
                           es::CreateFrom(true)}})
                     .Build();
#endif
    ES_ASSERT_GRAPH_SUCCESS(es::AddEdgeAndUpdatePeerDesc(*graph, *input.GetProducer(), input.GetProducerOutIndex(),
                                                         node, kReduceSumInputXIdx));
    ES_ASSERT_GRAPH_SUCCESS(es::AddEdgeAndUpdatePeerDesc(*graph, *axes.GetProducer(), axes.GetProducerOutIndex(), node,
                                                         kReduceSumAxesInputIdx));
    return es::EsTensorHolder(c_builder->GetTensorHolderFromNode(node, kNodeOutputIdx));
}

// Pattern: input0 -> Mul(input0, input1) -> ReduceSum(axes, keep_dims) -> Sub(input0, sum) -> output
// input0 同时作为 Mul 与 Sub 的输入，表达“Sub 与 Mul 共享 input0”的约束。
PatternUniqPtr MakePatternConfusionSoftmaxGrad()
{
    auto graph_builder = es::EsGraphBuilder(kPassName.c_str());
    auto input0 = graph_builder.CreateInput(kSubgraphInputGrad, "grad");
    auto input1 = graph_builder.CreateInput(kSubgraphInputX, "x");

    auto mul = BuildBinaryNode(graph_builder, input0, input1, "Mul");
    auto sum = BuildPatternReduceSum(graph_builder, mul);
    auto sub = BuildBinaryNode(graph_builder, input0, sum, "Sub");

    auto graph = graph_builder.BuildAndReset({sub});
    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*sum.GetProducer(), kNodeOutputIdx});
    return pattern;
}

// 与 canndev 源 pass 一致：融合节点输出 desc 沿用原 Sub 节点（pattern 输出）的输出 desc。
bool CopySubOutputDesc(const std::unique_ptr<MatchResult>& match_result, GNode& fused_node)
{
    for (const auto& matched_node : match_result->GetMatchedNodes()) {
        AscendString node_type;
        if (matched_node.GetType(node_type) != GRAPH_SUCCESS || node_type != "Sub") {
            continue;
        }
        TensorDesc sub_out_desc;
        OP_LOGE_IF(matched_node.GetOutputDesc(kNodeOutputIdx, sub_out_desc) != GRAPH_SUCCESS, false, kPassName.c_str(),
                   "Get output desc of matched Sub node failed.");
        TensorDesc fused_out_desc;
        fused_node.GetOutputDesc(kNodeOutputIdx, fused_out_desc);
        fused_out_desc.SetDataType(sub_out_desc.GetDataType());
        fused_out_desc.SetFormat(sub_out_desc.GetFormat());
        fused_out_desc.SetShape(sub_out_desc.GetShape());
        fused_out_desc.SetOriginFormat(sub_out_desc.GetOriginFormat());
        fused_out_desc.SetOriginShape(sub_out_desc.GetOriginShape());
        OP_LOGE_IF(fused_node.UpdateOutputDesc(kNodeOutputIdx, fused_out_desc) != GRAPH_SUCCESS, false,
                   kPassName.c_str(), "Update output desc of fused node failed.");
        return true;
    }
    OPS_LOG_E(kPassName.c_str(), "Matched Sub node not found.");
    return false;
}
} // namespace

std::vector<PatternUniqPtr> ZConfusionSoftmaxGradFusionPass::Patterns()
{
    OPS_LOG_D(kPassName.c_str(), "Enter Patterns for ZConfusionSoftmaxGradFusionPass.");
    std::vector<PatternUniqPtr> patterns;
    patterns.emplace_back(MakePatternConfusionSoftmaxGrad());
    return patterns;
}

bool ZConfusionSoftmaxGradFusionPass::MeetRequirements(const std::unique_ptr<MatchResult>& match_result)
{
    OPS_LOG_D(kPassName.c_str(), "Enter MeetRequirements for ZConfusionSoftmaxGradFusionPass.");
    if (!IsTargetPlatform()) {
        return false;
    }
    if (!CheckInputsShapeValid(match_result)) {
        return false;
    }

    std::vector<SubgraphInput> subgraph_inputs;
    match_result->ToSubgraphBoundary()->GetAllInputs(subgraph_inputs);
    if (!IsSubgraphInputsShapeEqual(subgraph_inputs)) {
        return false;
    }

    GNode sum_node;
    OP_LOGE_IF(!GetCapturedSumNode(match_result, sum_node), false, kPassName.c_str(),
               "Get captured ReduceSum node failed.");

    if (!IsLegalDtype(sum_node)) {
        return false;
    }

    int64_t axis_value = 0;
    bool keep_dims = true;
    OP_LOGE_IF(!GetAxisFromReduceSum(sum_node, axis_value, keep_dims), false, kPassName.c_str(),
               "Failed to get axis/keep_dims from ReduceSum.");
    if (!keep_dims) {
        OPS_LOG_D(kPassName.c_str(), "keep_dims is false, skip fusion.");
        return false;
    }

    return CheckAxisAndLength(sum_node, axis_value);
}

GraphUniqPtr ZConfusionSoftmaxGradFusionPass::Replacement(const std::unique_ptr<MatchResult>& match_result)
{
    OPS_LOG_D(kPassName.c_str(), "Enter Replacement for ZConfusionSoftmaxGradFusionPass.");

    std::vector<SubgraphInput> subgraph_inputs;
    match_result->ToSubgraphBoundary()->GetAllInputs(subgraph_inputs);
    OP_LOGE_IF(subgraph_inputs.size() < kMinSubgraphInputCount, nullptr, kPassName.c_str(),
               "Subgraph inputs size %zu is less than %zu.", subgraph_inputs.size(), kMinSubgraphInputCount);

    auto graph_builder = es::EsGraphBuilder("replacement");
    auto replacement_inputs = CreateReplacementInputs(graph_builder, subgraph_inputs);
    OP_LOGE_IF(replacement_inputs.size() < kMinSubgraphInputCount, nullptr, kPassName.c_str(),
               "Create replacement inputs failed.");

    // ConfusionSoftmaxGrad(grad, x): grad=input0, x=input1，输出接管 Sub 的外部消费。
    auto confusion_softmax_grad = es::ConfusionSoftmaxGrad(replacement_inputs[kSubgraphInputGrad],
                                                           replacement_inputs[kSubgraphInputX]);

    GraphUniqPtr replace_graph = graph_builder.BuildAndReset({confusion_softmax_grad});
    OP_LOGE_IF(replace_graph == nullptr, nullptr, kPassName.c_str(), "BuildAndReset for replacement failed.");
    // 按子图边界同步输入 desc 并做全图 shape/dtype 推导。
    if (InferShapeUtil::InferShape(*replace_graph, *match_result) != SUCCESS) {
        OPS_LOG_E(kPassName.c_str(), "InferShape for replacement failed.");
        return nullptr;
    }
    OP_LOGE_IF(!CopySubOutputDesc(match_result, *confusion_softmax_grad.GetProducer()), nullptr, kPassName.c_str(),
               "Copy output desc from Sub node failed.");
    return replace_graph;
}

REG_FUSION_PASS(ZConfusionSoftmaxGradFusionPass).Stage(CustomPassStage::kAfterInferShape);

} // namespace ops
