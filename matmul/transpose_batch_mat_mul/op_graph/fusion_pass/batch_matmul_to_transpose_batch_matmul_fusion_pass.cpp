/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "batch_matmul_to_transpose_batch_matmul_fusion_pass.h"
#include "es_nn_ops.h"
#include "platform/platform_info.h"
#include "ge/ge_utils.h"
#include "common/inc/error_util.h"

#include <algorithm>
#include <set>
#include <vector>

using namespace ge;
using namespace fe;
using namespace fusion;

namespace ops {

namespace {
/* CANN 9 ge::Shape 无 IsUnknownShape；等价于原稿对未知/动态 shape 的排除语义 */
inline bool ShapeIsUnknownLike(const ge::Shape &shape)
{
    if (shape.GetDimNum() == 0UL && !shape.GetDims().empty()) {
        return true;
    }
    for (int64_t d : shape.GetDims()) {
        if (d < 0) {
            return true;
        }
    }
    return false;
}

/* 图插件上下文中无 ops::CeilAlign；与常用 CeilAlign 公式一致 */
inline uint64_t PassCeilAlign(uint64_t a, uint64_t b)
{
    if (b == 0UL) {
        return a;
    }
    return ((a + b - 1UL) / b) * b;
}

inline uint64_t PassCeilDiv(uint64_t a, uint64_t b)
{
    if (b == 0UL) {
        return 0UL;
    }
    return (a + b - 1UL) / b;
}

inline uint64_t PassFloorDiv(uint64_t a, uint64_t b)
{
    if (b == 0UL) {
        return 0UL;
    }
    return a / b;
}
} // namespace

static const std::string PASS_NAME = "BatchMatMul2TransposeBatchMatMulFusionPass";
static const std::vector<int64_t> PERM_012 = {0, 1, 2};
static const std::vector<int64_t> PERM_102 = {1, 0, 2};
static const std::vector<int64_t> PERM_021 [[maybe_unused]] = {0, 2, 1};
static const int32_t ALLOW_DIM = 3;
static const int32_t PATTERN2_ALLOW_DIM = 4;
static const uint64_t BLOCK_BYTE_SIZE = 32;
static const uint64_t BASIC_BLOCK_SIZE_16 = 16UL;
static const uint64_t BLOCK_SIZE_256 = 256UL;
static const uint64_t FLOAT32_SIZE = 4UL;
static const uint64_t FLOAT16_SIZE = 2UL;
static const uint64_t DIM_TWO = 2UL;

std::vector<PatternUniqPtr> BatchMatMul2TransposeBatchMatMulFusionPass::Patterns()
{
    OPS_LOG_D(PASS_NAME.c_str(), "Enter Patterns for BatchMatMul2TransposeBatchMatMulFusionPass");
    std::vector<PatternUniqPtr> patternGraphs;

    auto graphBuilder = es::EsGraphBuilder(PASS_NAME.c_str());
    auto x1 = graphBuilder.CreateInput(0);
    auto x2 = graphBuilder.CreateInput(1);
    /* ES 生成 API 为 BatchMatMulV3，与 BatchMatMul 默认 adj 行为一致 */
    auto bmm = es::BatchMatMulV3(x1, x2);
    auto graph = graphBuilder.BuildAndReset(std::vector<ge::es::EsTensorHolder>{bmm});
    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*x1.GetProducer(), 0});
    pattern->CaptureTensor({*x2.GetProducer(), 0});
    pattern->CaptureTensor({*bmm.GetProducer(), 0});
    patternGraphs.emplace_back(std::move(pattern));

    return patternGraphs;
}

bool BatchMatMul2TransposeBatchMatMulFusionPass::IsPattern2(const std::unique_ptr<MatchResult> &match_result) const
{
    NodeIo bmm_io;
    if (match_result->GetCapturedTensor(2, bmm_io) != SUCCESS) {
        return false;
    }

    TensorDesc input_desc_x1;
    TensorDesc input_desc_x2;
    bmm_io.node.GetInputDesc(0, input_desc_x1);
    bmm_io.node.GetInputDesc(1, input_desc_x2);

    if (input_desc_x1.GetShape().GetDims().size() != PATTERN2_ALLOW_DIM ||
        input_desc_x2.GetShape().GetDims().size() != PATTERN2_ALLOW_DIM) {
        return false;
    }

    std::vector<int64_t> shape_x1 = input_desc_x1.GetShape().GetDims();
    std::vector<int64_t> shape_x2 = input_desc_x2.GetShape().GetDims();

    if (shape_x1[2] != 1 || shape_x2[0] != 1 || shape_x1[1] != shape_x2[1] ||
        (shape_x1[3] != shape_x2[2] && shape_x1[3] != shape_x2[3])) {
        return false;
    }

    if (input_desc_x1.GetDataType() != DT_FLOAT || input_desc_x1.GetDataType() != input_desc_x2.GetDataType()) {
        return false;
    }

    return true;
}

bool BatchMatMul2TransposeBatchMatMulFusionPass::CheckTransposeNode(const NodePtr &node,
                                                                    const std::vector<int64_t> &expected_perm) const
{
    if (node == nullptr) {
        return false;
    }

    AscendString node_type;
    node->GetType(node_type);
    if (node_type.GetString() != "Transpose" && node_type.GetString() != "TransposeD") {
        return false;
    }

    std::vector<int64_t> perm_list;
    if (!GetTransposePerm(node, perm_list)) {
        return false;
    }

    return perm_list == expected_perm;
}

bool BatchMatMul2TransposeBatchMatMulFusionPass::GetTransposePerm(const NodePtr &transpose_node,
                                                                  std::vector<int64_t> &perm_value) const
{
    perm_value.clear();
    TensorDesc perm_desc;
    transpose_node->GetInputDesc(1, perm_desc);
    std::vector<int64_t> perm_shape = perm_desc.GetShape().GetDims();
    if (perm_shape.size() != 1) {
        return false;
    }

    DataType perm_dtype = perm_desc.GetDataType();
    if (perm_dtype != DT_INT32 && perm_dtype != DT_INT64) {
        return false;
    }

    Tensor perm_const;
    if (transpose_node->GetInputConstData(1, perm_const) != GRAPH_SUCCESS) {
        return false;
    }
    const uint8_t *perm_data = perm_const.GetData();
    if (perm_data == nullptr) {
        return false;
    }

    size_t elem_cnt = 0U;
    if (perm_dtype == DT_INT32) {
        elem_cnt = perm_const.GetSize() / sizeof(int32_t);
        const int32_t *data = reinterpret_cast<const int32_t *>(perm_data);
        for (size_t i = 0U; i < elem_cnt; ++i) {
            perm_value.push_back(static_cast<int64_t>(data[i]));
        }
        return true;
    }
    elem_cnt = perm_const.GetSize() / sizeof(int64_t);
    const int64_t *data = reinterpret_cast<const int64_t *>(perm_data);
    for (size_t i = 0U; i < elem_cnt; ++i) {
        perm_value.push_back(data[i]);
    }

    return true;
}

bool BatchMatMul2TransposeBatchMatMulFusionPass::CheckShapeEqualToMul(const fe::PlatformInfo &platform_info,
                                                                      uint64_t dtype_size,
                                                                    const std::vector<int64_t> &shape_x1,
                                                                    const std::vector<int64_t> &shape_x2) const
{
    uint64_t input_m = shape_x1[1];
    uint64_t input_k = shape_x1[DIM_TWO];
    uint64_t input_n = shape_x2[DIM_TWO];
    uint64_t batch_num = shape_x1[0];
    constexpr static uint64_t minBatchSize = 128UL;

    if (batch_num < minBatchSize) {
        return false;
    }
    if (input_k != 1UL) {
        return false;
    }
    if (input_n > BLOCK_BYTE_SIZE / dtype_size && input_n <= BLOCK_SIZE_256 / dtype_size) {
        return false;
    }
    if (input_n == 1UL) {
        return false;
    }

    uint64_t alignNum = BLOCK_BYTE_SIZE / dtype_size;
    uint64_t alignM = PassCeilAlign(input_m, alignNum);
    uint64_t alignN = PassCeilAlign(input_n, alignNum);
    const uint64_t ub_need = (alignM + alignN + alignM * alignN) * dtype_size;
    if (ub_need > static_cast<uint64_t>(platform_info.ai_core_spec.ub_size)) {
        return false;
    }

    return input_n % (BLOCK_SIZE_256 / dtype_size) != 0UL;
}

bool BatchMatMul2TransposeBatchMatMulFusionPass::CheckIterBatchMatmul(const fe::PlatformInfo &platform_info,
                                                                      uint64_t dtype_size,
                                                                    const std::vector<int64_t> &shape_x1,
                                                                    const std::vector<int64_t> &shape_x2) const
{
    uint64_t input_m = shape_x1[1];
    uint64_t input_k = shape_x1[DIM_TWO];
    uint64_t input_n = shape_x2[DIM_TWO];
    uint64_t batch_num = shape_x1[0];
    uint64_t aic_num = platform_info.soc_info.ai_core_cnt;

    uint64_t align_m_value = PassCeilAlign(input_m, BASIC_BLOCK_SIZE_16);
    uint64_t align_k_value = PassCeilAlign(input_k, BASIC_BLOCK_SIZE_16);
    uint64_t align_n_value = PassCeilAlign(input_n, BASIC_BLOCK_SIZE_16);
    uint64_t inputSizeOneBatch = (align_m_value * align_k_value + align_k_value * align_n_value) * dtype_size;
    uint64_t iter_batch = PassFloorDiv(static_cast<uint64_t>(platform_info.ai_core_spec.l1_size), inputSizeOneBatch);
    if (iter_batch > 1UL) {
        uint64_t pre_core_batch = PassCeilDiv(batch_num, aic_num);
        if (iter_batch > pre_core_batch) {
            iter_batch = pre_core_batch;
        }
        if (iter_batch < 1UL) {
            iter_batch = 1UL;
        }
    }
    if (iter_batch <= 1UL) {
        return false;
    }

    const uint64_t iter_batch_l0_a = PassFloorDiv(
        static_cast<uint64_t>(platform_info.ai_core_spec.l0_a_size) / 2UL,
        align_m_value * align_k_value * dtype_size);
    const uint64_t iter_batch_l0_b = PassFloorDiv(
        static_cast<uint64_t>(platform_info.ai_core_spec.l0_b_size) / 2UL,
        align_k_value * align_n_value * dtype_size);
    const uint64_t iter_batch_l0_c = PassFloorDiv(
        static_cast<uint64_t>(platform_info.ai_core_spec.l0_c_size) / 2UL,
        align_m_value * align_n_value * FLOAT32_SIZE);
    const uint64_t iter_batch_l1 = PassFloorDiv(
        static_cast<uint64_t>(platform_info.ai_core_spec.l1_size) / 2UL,
        (align_m_value * align_k_value + align_k_value * align_n_value) * dtype_size);
    constexpr double kDefaultBalance = 0.8;
    if (std::min({iter_batch_l0_a, iter_batch_l0_b, iter_batch_l0_c}) < 1UL) {
        const double avg_iter_batch = static_cast<double>(batch_num) / static_cast<double>(aic_num);
        const uint64_t split_batch = PassCeilDiv(batch_num, (iter_batch_l1 == 0UL ? 1UL : iter_batch_l1));
        const double actual_max_iter_batch =
            static_cast<double>(PassCeilDiv(split_batch, aic_num) * (iter_batch_l1 == 0UL ? 1UL : iter_batch_l1));
        const double balance_rate = avg_iter_batch / actual_max_iter_batch;
        if (balance_rate < kDefaultBalance) {
            return false;
        }
    }
    return true;
}

bool BatchMatMul2TransposeBatchMatMulFusionPass::CheckOptimizedBatch(
                                                                   const std::vector<int64_t> &shape_x1,
                                                                   const std::vector<int64_t> &shape_x2,
                                                                   DataType dtype) const
{
    PlatformInfo platform_info;
    OptionalInfo optional_info;
    if (PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platform_info, optional_info) != SUCCESS) {
        return false;
    }
    uint64_t dtype_size = dtype == DT_FLOAT ? FLOAT32_SIZE : FLOAT16_SIZE;
    return CheckShapeEqualToMul(platform_info, dtype_size, shape_x1, shape_x2) ||
           CheckIterBatchMatmul(platform_info, dtype_size, shape_x1, shape_x2);
}

bool BatchMatMul2TransposeBatchMatMulFusionPass::CheckPattern1Conditions(
    const std::unique_ptr<MatchResult> &match_result, const std::string &soc_version) const
{
    NodeIo bmm_io;
    if (match_result->GetCapturedTensor(2, bmm_io) != SUCCESS) {
        return false;
    }

    TensorDesc input_desc_x1;
    TensorDesc input_desc_x2;
    TensorDesc output_desc;
    bmm_io.node.GetInputDesc(0, input_desc_x1);
    bmm_io.node.GetInputDesc(1, input_desc_x2);
    bmm_io.node.GetOutputDesc(0, output_desc);

    if (input_desc_x1.GetShape().GetDims().size() != ALLOW_DIM ||
        input_desc_x2.GetShape().GetDims().size() != ALLOW_DIM) {
        return false;
    }

    if (ShapeIsUnknownLike(input_desc_x1.GetShape()) || ShapeIsUnknownLike(input_desc_x2.GetShape()) ||
        ShapeIsUnknownLike(output_desc.GetShape())) {
        return false;
    }

    DataType dtype = input_desc_x1.GetDataType();
    if (dtype != DT_FLOAT && dtype != DT_FLOAT16 && dtype != DT_BF16) {
        return false;
    }
    if (dtype != input_desc_x2.GetDataType() || dtype != output_desc.GetDataType()) {
        return false;
    }

    std::vector<int64_t> shape_x1 = input_desc_x1.GetShape().GetDims();
    std::vector<int64_t> shape_x2 = input_desc_x2.GetShape().GetDims();

    if (soc_version == "Ascend950") {
        return CheckOptimizedBatch(shape_x1, shape_x2, dtype);
    }

    int64_t input_k = shape_x2[1];
    int64_t input_n = shape_x2[2];
    int64_t batch = shape_x2[0];

    bool support_k_n = input_k % 128 == 0 && input_n % 128 == 0 && batch < 65536;
    bool support_trans_node1 = support_k_n && batch * input_k < 65536 && batch < 65536;

    return support_trans_node1;
}

bool BatchMatMul2TransposeBatchMatMulFusionPass::CheckPattern2Conditions(
    const std::unique_ptr<MatchResult> &match_result, const std::string &soc_version) const
{
    NodeIo bmm_io;
    if (match_result->GetCapturedTensor(2, bmm_io) != SUCCESS) {
        return false;
    }

    TensorDesc input_desc_x1;
    TensorDesc input_desc_x2;
    TensorDesc output_desc;
    bmm_io.node.GetInputDesc(0, input_desc_x1);
    bmm_io.node.GetInputDesc(1, input_desc_x2);
    bmm_io.node.GetOutputDesc(0, output_desc);

    if (ShapeIsUnknownLike(input_desc_x1.GetShape()) || ShapeIsUnknownLike(input_desc_x2.GetShape()) ||
        ShapeIsUnknownLike(output_desc.GetShape())) {
        return false;
    }

    if (input_desc_x1.GetDataType() != DT_FLOAT || input_desc_x1.GetDataType() != input_desc_x2.GetDataType() ||
        input_desc_x1.GetDataType() != output_desc.GetDataType()) {
        return false;
    }

    if (input_desc_x1.GetShape().GetDims().size() != PATTERN2_ALLOW_DIM ||
        input_desc_x2.GetShape().GetDims().size() != PATTERN2_ALLOW_DIM) {
        return false;
    }

    std::vector<int64_t> shape_x1 = input_desc_x1.GetShape().GetDims();
    std::vector<int64_t> shape_x2 = input_desc_x2.GetShape().GetDims();

    if (shape_x1[2] != 1 || shape_x2[0] != 1 || shape_x1[1] != shape_x2[1] ||
        (shape_x1[3] != shape_x2[2] && shape_x1[3] != shape_x2[3])) {
        return false;
    }

    bool support_inner_axis = (soc_version == "Ascend950" || shape_x1[1] * shape_x1[3] < 65536);
    return support_inner_axis;
}

bool BatchMatMul2TransposeBatchMatMulFusionPass::MeetRequirements(const std::unique_ptr<MatchResult> &match_result)
{
    OPS_LOG_D(PASS_NAME.c_str(), "Enter MeetRequirements for BatchMatMul2TransposeBatchMatMulFusionPass");

    PlatformInfo platform_info;
    OptionalInfo optional_info;
    OP_LOGE_IF(PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platform_info, optional_info) != SUCCESS,
               false, PASS_NAME.c_str(), "Get platform_info failed.");

    const std::string soc_version = platform_info.str_info.short_soc_version;
    OPS_LOG_D(PASS_NAME.c_str(), "Platform short soc: %s", soc_version.c_str());

    static const std::set<std::string> support_plat_list = {"Ascend910B", "Ascend910_93", "Ascend950"};
    if (support_plat_list.count(soc_version) == 0) {
        OPS_LOG_D(PASS_NAME.c_str(), "Platform %s is not supported.", soc_version.c_str());
        return false;
    }

    NodeIo bmm_io;
    OP_LOGE_IF(match_result->GetCapturedTensor(2, bmm_io) != SUCCESS, false, PASS_NAME.c_str(),
               "Failed to get captured tensor for bmm");

    bool is_pattern2 = IsPattern2(match_result);
    if (is_pattern2) {
        return CheckPattern2Conditions(match_result, soc_version);
    }
    return CheckPattern1Conditions(match_result, soc_version);
}

GraphUniqPtr BatchMatMul2TransposeBatchMatMulFusionPass::Replacement(const std::unique_ptr<MatchResult> &match_result)
{
    OPS_LOG_D(PASS_NAME.c_str(), "Enter Replacement for BatchMatMul2TransposeBatchMatMulFusionPass");

    std::vector<SubgraphInput> subgraph_inputs;
    match_result->ToSubgraphBoundary()->GetAllInputs(subgraph_inputs);

    std::vector<Shape> input_shapes;
    std::vector<DataType> input_dtypes;
    std::vector<Format> input_formats;
    GetInputsInfo(subgraph_inputs, input_shapes, input_dtypes, input_formats);

    bool is_pattern2 = IsPattern2(match_result);

    auto replace_graph_builder = es::EsGraphBuilder("replacement");
    auto r_x1 = replace_graph_builder.CreateInput(0, "x1", input_dtypes[0], input_formats[0], input_shapes[0].GetDims());
    auto r_x2 = replace_graph_builder.CreateInput(1, "x2", input_dtypes[1], input_formats[1], input_shapes[1].GetDims());

    ge::es::EsTensorHolder graph_output;
    if (is_pattern2) {
        auto tbmm = es::TransposeBatchMatMul(r_x1, r_x2, nullptr, nullptr, PERM_102, PERM_012, PERM_102, false,
                                               static_cast<int64_t>(1));
        graph_output = tbmm;
    } else {
        auto tbmm = es::TransposeBatchMatMul(r_x1, r_x2, nullptr, nullptr, PERM_012, PERM_012, PERM_102, false,
                                               static_cast<int64_t>(1));
        graph_output = tbmm;
    }

    GraphUniqPtr replace_graph =
        replace_graph_builder.BuildAndReset(std::vector<ge::es::EsTensorHolder>{graph_output});

    if (InferShape(replace_graph, subgraph_inputs) != SUCCESS) {
        OPS_LOG_E(PASS_NAME.c_str(), "Infershape for replacement failed.");
        return nullptr;
    }

    return replace_graph;
}

static void GetInputsInfo(const std::vector<SubgraphInput> &subgraph_inputs, std::vector<Shape> &input_shapes,
                          std::vector<DataType> &input_dtypes, std::vector<Format> &input_formats)
{
    for (const auto &subgraph_input : subgraph_inputs) {
        auto match_node = subgraph_input.GetAllInputs().at(0);
        TensorDesc tensor_desc;
        match_node.node.GetInputDesc(match_node.index, tensor_desc);
        input_shapes.emplace_back(tensor_desc.GetShape());
        input_dtypes.emplace_back(tensor_desc.GetDataType());
        input_formats.emplace_back(tensor_desc.GetFormat());
    }
}

static Status InferShape(const GraphUniqPtr &replace_graph, const std::vector<SubgraphInput> &subgraph_inputs)
{
    OPS_LOG_D(PASS_NAME.c_str(), "Begin infershape for replacements.");
    std::vector<Shape> input_shapes;
    for (const auto &subgraph_input : subgraph_inputs) {
        auto match_node = subgraph_input.GetAllInputs().at(0);
        TensorDesc tensor_desc;
        match_node.node.GetInputDesc(match_node.index, tensor_desc);
        input_shapes.emplace_back(tensor_desc.GetShape());
    }
    return GeUtils::InferShape(*replace_graph, input_shapes);
}

REG_FUSION_PASS(BatchMatMul2TransposeBatchMatMulFusionPass).Stage(CustomPassStage::kAfterInferShape);
} // namespace ops
