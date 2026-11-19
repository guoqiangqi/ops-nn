/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file gru_tiling.cpp
 * \brief
 */
#include <string>
#include <vector>

#include "gru_tiling.h"
#include "../op_kernel/gru_tiling_key.h"

using namespace AscendC;
namespace optiling {

namespace {
// 合法输入下 tiling 内部失败统一上报正式码 EZ1008，携带 opName 与 reason。
ge::graphStatus ReportTilingFailure(const char* opName, const std::string& reason)
{
    const std::vector<const char*> keys = {"opName", "reason"};
    const std::vector<const char*> values = {opName, reason.c_str()};
    REPORT_PREDEFINED_ERR_MSG("EZ1008", keys, values);
    OP_LOGE_WITHOUT_REPORT(opName, "%s", reason.c_str());
    return ge::GRAPH_FAILED;
}

// 工作区与轴乘积的安全上界（元素数）：超过该上界视为非法输入并受控拒绝，
// 防止 int64 连乘回绕为负（有符号溢出 UB）后继续参与分块与 workspace 推导。
constexpr int64_t MAX_TOTAL_ELEMENTS = int64_t(1) << 44;
} // namespace

GruTilingOp::GruTilingOp(gert::TilingContext* context) : context_(context) {}

ge::graphStatus GruTilingOp::GetOpInfo()
{
    // get x shape
    auto xTensor = context_->GetInputShape(0);
    OP_CHECK_IF(xTensor == nullptr, OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "x"), return ge::GRAPH_FAILED);
    auto xShape = xTensor->GetStorageShape();

    int32_t xDimNum = xShape.GetDimNum();

    // get bi shape
    auto biasTensor = context_->GetOptionalInputShape(3);
    auto biasHiddenTensor = context_->GetOptionalInputShape(4);
    gruParams_.isBias = (biasTensor != nullptr && biasHiddenTensor != nullptr) ? 1 : 0;

    auto whTensor = context_->GetInputShape(2);
    OP_CHECK_IF(whTensor == nullptr, OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "wh"),
                return ge::GRAPH_FAILED);
    auto whShape = whTensor->GetStorageShape();
    // wh 必须为 2 维 [3H, H]：先校验 rank 再取 dim，避免越界；
    // 第 2 维必须是 3 的正倍数（负值含 -1/-2 动态维、0 维一并拒绝），
    // 否则 hiddenSize = dim1/3 发生静默截断。
    OP_CHECK_IF(whShape.GetDimNum() != DEFAULT_WSHAPE_SIZE,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context_->GetNodeName(), "wh",
                                                          std::to_string(whShape.GetDimNum()).c_str(),
                                                          "wh must be a 2D tensor [3*hiddenSize, hiddenSize]."),
                return ge::GRAPH_FAILED);
    auto whDim1 = static_cast<int64_t>(whShape.GetDim(1));
    OP_CHECK_IF(whDim1 <= 0 || whDim1 % GRU_GATE_NUM != 0,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                    context_->GetNodeName(), "wh", std::to_string(whDim1).c_str(),
                    "wh dim(1) should be a positive multiple of 3."),
                return ge::GRAPH_FAILED);
    gruParams_.hiddenSize = whDim1 / GRU_GATE_NUM;

    // wi 必须为 2 维 [3H, I]：与 wh.dim0 一致，负值维度（-1/-2 动态维）拒绝。
    auto wiTensor = context_->GetInputShape(1);
    OP_CHECK_IF(wiTensor == nullptr, OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "wi"),
                return ge::GRAPH_FAILED);
    auto wiShape = wiTensor->GetStorageShape();
    OP_CHECK_IF(wiShape.GetDimNum() != DEFAULT_WSHAPE_SIZE,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context_->GetNodeName(), "wi",
                                                          std::to_string(wiShape.GetDimNum()).c_str(),
                                                          "wi must be a 2D tensor [3*hiddenSize, inputSize]."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(static_cast<int64_t>(wiShape.GetDim(1)) != static_cast<int64_t>(whShape.GetDim(1)) ||
                    static_cast<int64_t>(wiShape.GetDim(1)) <= 0,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                    context_->GetNodeName(), "wi", std::to_string(wiShape.GetDim(0)).c_str(),
                    "wi dim(1) should equal wh dim(1) (3*hiddenSize) and be positive."),
                return ge::GRAPH_FAILED);

    // 偏置（可选）必须为 1 维 [3H]。
    if (gruParams_.isBias == 1) {
        auto biasShape = biasTensor->GetStorageShape();
        auto biasHiddenShape = biasHiddenTensor->GetStorageShape();
        OP_CHECK_IF(biasShape.GetDimNum() != BIAS_DIMS_CHECK || biasHiddenShape.GetDimNum() != BIAS_DIMS_CHECK,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        context_->GetNodeName(), "bi/bh", std::to_string(biasShape.GetDimNum()).c_str(),
                        "bi and bh must be 1D tensors [3*hiddenSize]."),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(static_cast<int64_t>(biasShape.GetDim(0)) != static_cast<int64_t>(whShape.GetDim(1)) ||
                        static_cast<int64_t>(biasHiddenShape.GetDim(0)) !=
                            static_cast<int64_t>(whShape.GetDim(1)),
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        context_->GetNodeName(), "bi/bh", std::to_string(biasShape.GetDim(0)).c_str(),
                        "bi and bh dim(0) should equal wh dim(1) (3*hiddenSize)."),
                    return ge::GRAPH_FAILED);
    }

    // get seq_length, init_h
    auto inithShape = context_->GetOptionalInputShape(6);
    gruParams_.isInith = (inithShape != nullptr) ? 1 : 0;

    if (xDimNum == DEFAULT_XSHAPE_SIZE) {
        //  定长: (T, B, I)
        auto xDim0 = static_cast<int64_t>(xShape.GetDim(0));
        auto xDim1 = static_cast<int64_t>(xShape.GetDim(1));
        auto xDim2 = static_cast<int64_t>(xShape.GetDim(2));
        // 负维（-1/-2 动态标记在运行期未被解析）与非法序列长度统一受控拒绝。
        OP_CHECK_IF(xDim0 < 0 || xDim1 < 0 || xDim2 < 0,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        context_->GetNodeName(), "x", std::to_string(xDim0).c_str(),
                        "x dims should be non-negative at runtime tiling (dynamic markers -1/-2 are rejected)."),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(xDim0 <= 0,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context_->GetNodeName(), "x",
                                                              std::to_string(xDim0).c_str(),
                                                              "The sequence length (timeStep) of x should be "
                                                              "greater than 0."),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(xDim2 <= 0,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        context_->GetNodeName(), "x", std::to_string(xDim2).c_str(),
                        "The inputSize of x should be greater than 0."),
                    return ge::GRAPH_FAILED);
        // B=0 的空输入语义由 aclnn 层（回填 0 返回成功）承载；直接经图路径
        // 进入 tiling 的零 batch 无法切分（realBatch=0 使 CeilDiv(0,0) 除零），
        // 在此受控拒绝。
        OP_CHECK_IF(xDim1 <= 0,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        context_->GetNodeName(), "x", std::to_string(xDim1).c_str(),
                        "The batch size of x should be greater than 0."),
                    return ge::GRAPH_FAILED);
        gruParams_.isSeqLength = 0;
        gruParams_.timeStep = xDim0;
        gruParams_.batch = xDim1;
        gruParams_.inputSize = xDim2;
        gruParams_.totalSteps = gruParams_.timeStep * gruParams_.batch; // T*B
        OP_CHECK_IF(gruParams_.totalSteps <= 0 || gruParams_.totalSteps > MAX_TOTAL_ELEMENTS,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        context_->GetNodeName(), "x", std::to_string(gruParams_.totalSteps).c_str(),
                        "timeStep * batch should be positive and within the supported bound."),
                    return ge::GRAPH_FAILED);
    } else if (xDimNum == DYNAMIC_XSHAPE_SIZE) {
        //  不定长：(total_step, I)
        auto xDim0 = static_cast<int64_t>(xShape.GetDim(0));
        auto xDim1 = static_cast<int64_t>(xShape.GetDim(1));
        OP_CHECK_IF(xDim0 < 0 || xDim1 < 0,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        context_->GetNodeName(), "x", std::to_string(xDim0).c_str(),
                        "x dims should be non-negative at runtime tiling (dynamic markers -1/-2 are rejected)."),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(xDim0 <= 0 || xDim1 <= 0,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        context_->GetNodeName(), "x", std::to_string(xDim0).c_str(),
                        "Packed input dims (sum(batch_size), inputSize) should both be positive."),
                    return ge::GRAPH_FAILED);
        gruParams_.isSeqLength = 1;
        gruParams_.inputSize = xDim1;
        //  读取batch_size
        gruParams_.totalSteps = xDim0; // sum(batch_size)
        auto batchSizeTensor = context_->GetOptionalInputShape(INPUT_LENGTHS_IDX);
        OP_CHECK_IF(batchSizeTensor == nullptr,
                    OP_LOGE(context_->GetNodeName(), "2D packed input requires batch_sizes."), return ge::GRAPH_FAILED);
        auto batchSizeShape = batchSizeTensor->GetStorageShape();
        gruParams_.timeStep = batchSizeShape.GetDim(0);
        OP_CHECK_IF(gruParams_.timeStep <= 0,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        context_->GetNodeName(), "batch_sizes", std::to_string(gruParams_.timeStep).c_str(),
                        "batch_sizes should contain at least one time step."),
                    return ge::GRAPH_FAILED);

        auto outputHTensor = context_->GetOutputShape(1);
        OP_CHECK_IF(outputHTensor == nullptr,
                    OP_LOGE(context_->GetNodeName(), "failed to get output_h shape of packed input."),
                    return ge::GRAPH_FAILED);
        auto outputHShape = outputHTensor->GetStorageShape(); //  [B,H]
        gruParams_.batch = outputHShape.GetDim(0);
        OP_CHECK_IF(gruParams_.batch <= 0,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        context_->GetNodeName(), "output_h", std::to_string(gruParams_.batch).c_str(),
                        "The batch size of output_h should be greater than 0."),
                    return ge::GRAPH_FAILED);
    } else {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context_->GetNodeName(), "x", std::to_string(xDimNum).c_str(),
                                                 "input_x only support 2D or 3D");
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GruTilingOp::GetAttr()
{
    auto attrs = context_->GetAttrs();
    OPS_CHECK_NULL_WITH_CONTEXT(context_, attrs);

    //  get direction
    const char* direction = attrs->GetAttrPointer<char>(0);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, direction);
    if (strcmp(direction, "UNIDIRECTIONAL") == 0) {
        gruParams_.direction = 0;
    } else {
        gruParams_.direction = 1;
    }

    //  get is_training
    const bool* isTraining = attrs->GetAttrPointer<bool>(1);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, isTraining);
    gruParams_.isTraining = *isTraining;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GruTilingOp::GetVectorTiling()
{
    // usedCoreNum 与 SetBlockDim 一致（见 GetMMTiling/DoTiling），向量网格
    // mCnt*nCnt 必须落在已启动 block 数内：kernel 将每个 block 映射到唯一
    // (vecMIndx, vecNIndx) 且无跨 block 步进循环，网格超出启动数时超出的
    // 分块输出将不被任何核计算。这里用向下取整保证 mCnt*nCnt <= usedCore。
    auto usedCore = gruParams_.usedCoreNum;

    //  不定长
    int64_t realBatch = gruParams_.batch;

    // cut M
    gruParams_.singleCoreM = Ops::Base::CeilDiv(realBatch, usedCore);
    gruParams_.mCnt = Ops::Base::CeilDiv(realBatch, gruParams_.singleCoreM);
    gruParams_.singleCoreMTail = realBatch - (gruParams_.mCnt - 1) * gruParams_.singleCoreM;
    // realBatch < usedCore 时用整除（而非向上取整）切 N：
    // CeilDiv(usedCore, mCnt) * mCnt 可能大于 usedCore（如 usedCore=32、mCnt=3
    // 得 nCnt=11、网格 33>32），超出部分永不计算。
    gruParams_.nCnt = realBatch < usedCore ? usedCore / gruParams_.mCnt : 1;
    // cut N
    gruParams_.singleCoreN = Ops::Base::CeilDiv(gruParams_.hiddenSize, gruParams_.nCnt);
    gruParams_.nCnt = Ops::Base::CeilDiv(gruParams_.hiddenSize, gruParams_.singleCoreN);
    gruParams_.singleCoreNTail = gruParams_.hiddenSize - (gruParams_.nCnt - 1) * gruParams_.singleCoreN;

    // 激活函数UB预留
    uint32_t sigmoidMinSize = 0;
    uint32_t tanhMinSize = 0;
    std::vector<int64_t> dims = {MIN_BASE_SHAPE};
    GetSigmoidMaxMinTmpSize(ge::Shape(dims), FP16_BYTES, false, sigmoidMinSize, sigmoidMinSize);
    GetTanhMaxMinTmpSize(ge::Shape(dims), FP16_BYTES, false, tanhMinSize, tanhMinSize);

    uint32_t act_need = std::max(sigmoidMinSize, tanhMinSize);
    uint32_t multiple = (act_need + MIN_BASE_BUFFER - 1) / MIN_BASE_BUFFER;

    auto ubSplit = (gruParams_.dataType == 2 ? 6 : 5) + multiple;
    auto BLOCK_SIZE = 32;
    // partUb 显式 int64_t：ubSize 为 uint64_t，与有符号维度的比较会触发 -Wsign-compare。
    int64_t partUb = static_cast<int64_t>((((gruParams_.ubSize / ubSplit) + BLOCK_SIZE - 1) /
                                          BLOCK_SIZE * BLOCK_SIZE) / 4);
    auto calBlockSize = BLOCK_SIZE / gruParams_.dataType;
    partUb = partUb / calBlockSize * calBlockSize;
    auto singleCoreNAlign = Ops::Base::CeilDiv(gruParams_.singleCoreN, calBlockSize) * calBlockSize;
    gruParams_.baseN = singleCoreNAlign < partUb ? singleCoreNAlign : partUb;
    gruParams_.baseM = partUb / gruParams_.baseN < gruParams_.singleCoreM ? partUb / gruParams_.baseN :
                                                                            gruParams_.singleCoreM;
    // DAV_3510 2D strided DataCopyPad 的 blockCount 存在约 29-32 行隐式上限，
    // 超限行静默丢零（设计文档 P0 风险项）：A5 UB 增大（248KB）使 fp16 大 H
    // 场景 baseM 可触限，按既定钳制方案限制每行搬运块数不超过 32。
    constexpr int64_t MAX_BASE_M_BLOCK_COUNT = 32;
    if (gruParams_.baseM > MAX_BASE_M_BLOCK_COUNT) {
        gruParams_.baseM = MAX_BASE_M_BLOCK_COUNT;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GruTilingOp::GetMMTiling(GruTilingData& tilingData, matmul_tiling::DataType dataType)
{
    int32_t hiddenBlock = 3;
    matmul_tiling::MultiCoreMatmulTiling gruMatmul1;
    // MM 分块必须落在实际启动的 block 数内：kernel 以 GetBlockIdx() 线性映射
    // (mCoreIndx, nCoreIndx) 且以 usedCoreNum 为准入，SetDim 大于 SetBlockDim
    // 时超出部分的分块（本轮实测最高 64 分块 vs 32 启动）将不被任何核计算。
    // usedCoreNum 已在 Init 中固化为 AiCore 核数（与 SetBlockDim 相同）。
    auto ret = gruMatmul1.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, dataType);
    OP_TILING_CHECK(ret == -1, ReportTilingFailure(context_->GetNodeName(), "mm1 SetAType fail."),
                    return ge::GRAPH_FAILED);
    ret = gruMatmul1.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, dataType);
    OP_TILING_CHECK(ret == -1, ReportTilingFailure(context_->GetNodeName(), "mm1 SetBType fail."),
                    return ge::GRAPH_FAILED);
    ret = gruMatmul1.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                              matmul_tiling::DataType::DT_FLOAT);
    OP_TILING_CHECK(ret == -1, ReportTilingFailure(context_->GetNodeName(), "mm1 SetCType fail."),
                    return ge::GRAPH_FAILED);

    if (gruParams_.isBias) {
        gruMatmul1.SetBiasType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, dataType);
        ret = gruMatmul1.SetBias(true);
        OP_TILING_CHECK(ret == -1, ReportTilingFailure(context_->GetNodeName(), "mm1 SetBias fail."),
                        return ge::GRAPH_FAILED);
    }

    ret = gruMatmul1.SetDim(gruParams_.usedCoreNum);
    OP_TILING_CHECK(ret == -1, ReportTilingFailure(context_->GetNodeName(), "mm1 SetDim fail."),
                    return ge::GRAPH_FAILED);
    ret = gruMatmul1.SetOrgShape(gruParams_.totalSteps, gruParams_.hiddenSize * hiddenBlock, gruParams_.inputSize);
    OP_TILING_CHECK(ret == -1, ReportTilingFailure(context_->GetNodeName(), "mm1 SetOrgShape fail."),
                    return ge::GRAPH_FAILED);
    ret = gruMatmul1.SetShape(gruParams_.totalSteps, gruParams_.hiddenSize * hiddenBlock, gruParams_.inputSize);
    OP_TILING_CHECK(ret == -1, ReportTilingFailure(context_->GetNodeName(), "mm1 Set single shape fail."),
                    return ge::GRAPH_FAILED);
    ret = gruMatmul1.SetBufferSpace(-1, -1, -1);
    OP_TILING_CHECK(ret == -1, ReportTilingFailure(context_->GetNodeName(), "mm1 SetBufferShape fail."),
                    return ge::GRAPH_FAILED);

    ret = gruMatmul1.GetTiling(tilingData.inputMMParam);
    OP_TILING_CHECK(ret == -1, ReportTilingFailure(context_->GetNodeName(), "mm1 GetTiling fail."),
                    return ge::GRAPH_FAILED);

    matmul_tiling::MultiCoreMatmulTiling gruMatmul2;
    // A5 fp16 高保真状态链：hiddenMM A/B/Bias 全 fp32（状态 fp32 化 + 权重/
    // 偏置预转），C 保持 fp32；fp32 输入与非 A5 soc 走原 dataType 路径。
    const matmul_tiling::DataType hiddenDType =
        gruParams_.a5Fp16HiPath ? matmul_tiling::DataType::DT_FLOAT : dataType;
    ret = gruMatmul2.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, hiddenDType);
    OP_TILING_CHECK(ret == -1, ReportTilingFailure(context_->GetNodeName(), "mm2 SetAType fail."),
                    return ge::GRAPH_FAILED);
    ret = gruMatmul2.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, hiddenDType);
    OP_TILING_CHECK(ret == -1, ReportTilingFailure(context_->GetNodeName(), "mm2 SetBType fail."),
                    return ge::GRAPH_FAILED);
    ret = gruMatmul2.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                              matmul_tiling::DataType::DT_FLOAT);
    OP_TILING_CHECK(ret == -1, ReportTilingFailure(context_->GetNodeName(), "mm2 SetCType fail."),
                    return ge::GRAPH_FAILED);

    if (gruParams_.isBias) {
        gruMatmul2.SetBiasType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, hiddenDType);
        ret = gruMatmul2.SetBias(true);
        OP_TILING_CHECK(ret == -1, ReportTilingFailure(context_->GetNodeName(), "mm2 SetBias fail."),
                        return ge::GRAPH_FAILED);
    }

    ret = gruMatmul2.SetDim(gruParams_.usedCoreNum);
    OP_TILING_CHECK(ret == -1, ReportTilingFailure(context_->GetNodeName(), "mm2 SetDim fail."),
                    return ge::GRAPH_FAILED);
    ret = gruMatmul2.SetOrgShape(gruParams_.batch, gruParams_.hiddenSize * hiddenBlock, gruParams_.hiddenSize);
    OP_TILING_CHECK(ret == -1, ReportTilingFailure(context_->GetNodeName(), "mm2 SetOrgShape fail."),
                    return ge::GRAPH_FAILED);
    ret = gruMatmul2.SetShape(gruParams_.batch, gruParams_.hiddenSize * hiddenBlock, gruParams_.hiddenSize);
    OP_TILING_CHECK(ret == -1, ReportTilingFailure(context_->GetNodeName(), "mm2 Set single shape fail."),
                    return ge::GRAPH_FAILED);
    ret = gruMatmul2.SetBufferSpace(-1, -1, -1);
    OP_TILING_CHECK(ret == -1, ReportTilingFailure(context_->GetNodeName(), "mm2 SetBufferSpace fail."),
                    return ge::GRAPH_FAILED);

    ret = gruMatmul2.GetTiling(tilingData.hiddenMMParam);
    OP_TILING_CHECK(ret == -1, ReportTilingFailure(context_->GetNodeName(), "mm2 GetTiling fail."),
                    return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GruTilingOp::CalcTilingKey()
{
    //  判断是否需要切分L0c输出，分次搬入UB
    int64_t tilingKey = 0;
    if (gruParams_.dataType == FP16_BYTES) {
        tilingKey = GET_TPL_TILING_KEY(GRU_TPL_MM_FP16_SPLIT);
    } else if (gruParams_.dataType == FP32_BYTES) {
        tilingKey = GET_TPL_TILING_KEY(GRU_TPL_MM_FP32_SPLIT);
    }
    gruParams_.tilingKey = tilingKey;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GruTilingOp::SetTilingData(GruTilingData& tilingData)
{
    tilingData.tilingKey = gruParams_.tilingKey;
    tilingData.usedCoreNum = gruParams_.usedCoreNum;
    tilingData.a5HiPath = gruParams_.a5Fp16HiPath ? 1 : 0;
    tilingData.timeStep = gruParams_.timeStep;
    tilingData.batch = gruParams_.batch;
    tilingData.inputSize = gruParams_.inputSize;
    tilingData.hiddenSize = gruParams_.hiddenSize;
    tilingData.isBias = gruParams_.isBias;
    tilingData.isInith = gruParams_.isInith;
    tilingData.isSeqLength = gruParams_.isSeqLength;
    tilingData.direction = gruParams_.direction;
    tilingData.isTraining = gruParams_.isTraining;
    tilingData.totalSteps = gruParams_.totalSteps;

    //  vector data
    tilingData.singleCoreM = gruParams_.singleCoreM;
    tilingData.singleCoreMTail = gruParams_.singleCoreMTail;
    tilingData.singleCoreN = gruParams_.singleCoreN;
    tilingData.singleCoreNTail = gruParams_.singleCoreNTail;
    tilingData.mCnt = gruParams_.mCnt;
    tilingData.nCnt = gruParams_.nCnt;
    tilingData.baseM = gruParams_.baseM;
    tilingData.baseN = gruParams_.baseN;

    return ge::GRAPH_SUCCESS;
}

void GruTilingOp::PrintTilingData()
{
    OP_LOGD(context_->GetNodeName(), "Start PrintTilingData");
    OP_LOGD(context_->GetNodeName(), "tilingKey is %ld.", gruParams_.tilingKey);
    OP_LOGD(context_->GetNodeName(), "ubSize is %ld.", gruParams_.ubSize);
    OP_LOGD(context_->GetNodeName(), "timeStep is %ld.", gruParams_.timeStep);
    OP_LOGD(context_->GetNodeName(), "batch is %ld.", gruParams_.batch);
    OP_LOGD(context_->GetNodeName(), "usedCoreNum is %ld.", gruParams_.usedCoreNum);
    OP_LOGD(context_->GetNodeName(), "inputSize is %ld.", gruParams_.inputSize);
    OP_LOGD(context_->GetNodeName(), "hiddenSize is %ld.", gruParams_.hiddenSize);
    OP_LOGD(context_->GetNodeName(), "isBias is %ld.", gruParams_.isBias);
    OP_LOGD(context_->GetNodeName(), "isInith is %ld.", gruParams_.isInith);
    OP_LOGD(context_->GetNodeName(), "direction is %ld.", gruParams_.direction);
    OP_LOGD(context_->GetNodeName(), "isTraining is %ld.", gruParams_.isTraining ? 1 : 0);
    OP_LOGD(context_->GetNodeName(), "isSeqLength is %ld.", gruParams_.isSeqLength ? 1 : 0);
    OP_LOGD(context_->GetNodeName(), "singleCoreM is %ld.", gruParams_.singleCoreM);
    OP_LOGD(context_->GetNodeName(), "singleCoreMTail is %ld.", gruParams_.singleCoreMTail);
    OP_LOGD(context_->GetNodeName(), "singleCoreN is %ld.", gruParams_.singleCoreN);
    OP_LOGD(context_->GetNodeName(), "singleCoreNTail is %ld.", gruParams_.singleCoreNTail);
    OP_LOGD(context_->GetNodeName(), "baseN is %ld.", gruParams_.baseN);
    OP_LOGD(context_->GetNodeName(), "baseM is %ld.", gruParams_.baseM);
    OP_LOGD(context_->GetNodeName(), "mCnt is %ld.", gruParams_.mCnt);
    OP_LOGD(context_->GetNodeName(), "nCnt is %ld.", gruParams_.nCnt);
    OP_LOGD(context_->GetNodeName(), "totalSteps is %ld.", gruParams_.totalSteps);
    OP_LOGD(context_->GetNodeName(), "End PrintTilingData.");
}

ge::graphStatus GruTilingOp::Init()
{
    // set sync op batchmode
    context_->SetScheduleMode(SCHEDULE_MODE);

    auto inputDesc = context_->GetInputDesc(0);
    OP_CHECK_IF(inputDesc == nullptr, OP_LOGE(context_->GetNodeName(), "failed to get the input descriptor of x."),
                return ge::GRAPH_FAILED);
    auto dataType = inputDesc->GetDataType();
    // x 只支持 FLOAT/FLOAT16；其余类型（含整型、布尔）必须显式拒绝，
    // 不能默认按 FP16 分流。
    OP_CHECK_IF(dataType != ge::DT_FLOAT && dataType != ge::DT_FLOAT16,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                    context_->GetNodeName(), "x", std::to_string(static_cast<int32_t>(dataType)).c_str(),
                    "x only supports DT_FLOAT or DT_FLOAT16."),
                return ge::GRAPH_FAILED);
    gruParams_.dataType = dataType == ge::DT_FLOAT ? FP32_BYTES : FP16_BYTES;

    // A5 soc 隔离：仅 Ascend950 系且 fp16 输入启用高保真状态链。判定用
    // PlatformAscendC::GetSocVersion() 枚举（可靠），结果经 tilingData.a5HiPath
    // 下发 kernel——kernel 侧一律以该标志门控，杜绝 host/kernel 判定漂移。
    {
        auto ascendcPlat = platform_ascendc::PlatformAscendC(context_->GetPlatformInfo());
        auto socEnum = ascendcPlat.GetSocVersion();
        OP_LOGI(context_->GetNodeName(), "GRU a5HiPath probe: socEnum=%d, dataTypeBytes=%ld.",
                static_cast<int32_t>(socEnum), gruParams_.dataType);
        // 安全门：fp32 状态链在设备验证中引发递推污染（见 GRU 源码调试记录），
        // 默认关闭；算子侧定位修复后置 true 启用
        gruParams_.a5Fp16HiPath = false && (gruParams_.dataType == FP16_BYTES) &&
                                  (socEnum == platform_ascendc::SocVersion::ASCEND950);
    }

    // get op info
    OP_CHECK_IF(GetOpInfo() != ge::GRAPH_SUCCESS,
                OP_LOGE(context_->GetNodeName(), "failed to get GRU input information."), return ge::GRAPH_FAILED);

    // get attr
    OP_CHECK_IF(GetAttr() != ge::GRAPH_SUCCESS, OP_LOGE(context_->GetNodeName(), "failed to get GRU attributes."),
                return ge::GRAPH_FAILED);

    // get UB L1 size
    auto platformInfo = context_->GetPlatformInfo();
    OP_CHECK_IF(platformInfo == nullptr, OP_LOGE(context_->GetNodeName(), "failed to get the platform info."),
                return ge::GRAPH_FAILED);

    gruParams_.sysAicCoreNum = platformInfo->GetCoreNumByType("AiCore");
    // AiCore 核数决定实际可启动的 block 数，0/负值平台参数会使分块除零，
    // 使用前必须拦截。
    OP_CHECK_IF(gruParams_.sysAicCoreNum <= 0,
                OP_LOGE(context_->GetNodeName(),
                        "the AiCore count reported by the platform should be positive, but %ld was obtained.",
                        gruParams_.sysAicCoreNum),
                return ge::GRAPH_FAILED);
    // MM 分块上限与 SetBlockDim 的启动 block 数统一为 AiCore 核数。
    gruParams_.usedCoreNum = gruParams_.sysAicCoreNum;
    platformInfo->GetLocalMemSize(fe::LocalMemType::UB, gruParams_.ubSize);
    platformInfo->GetLocalMemSize(fe::LocalMemType::L1, gruParams_.l1Size);
    OP_CHECK_IF(gruParams_.ubSize <= 0 || gruParams_.l1Size <= 0,
                OP_LOGE(context_->GetNodeName(),
                        "the UB/L1 memory size reported by the platform should be positive, but UB=%lu, L1=%lu "
                        "were obtained.",
                        gruParams_.ubSize, gruParams_.l1Size),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GruTilingOp::DoTiling()
{
    // 910B/C AscendC

    auto inputDesc = context_->GetInputDesc(0);
    OP_CHECK_IF(inputDesc == nullptr, OP_LOGE(context_->GetNodeName(), "failed to get the input descriptor of x."),
                return ge::GRAPH_FAILED);
    auto dataType = inputDesc->GetDataType();

    GruTilingData* tilingData = context_->GetTilingData<GruTilingData>();
    if (tilingData == nullptr) {
        return ReportTilingFailure(context_->GetNodeName(),
                                   "DoTiling: GetTilingData<GruTilingData>() returned nullptr. "
                                   "Check the GE TilingContext tiling-data buffer allocation.");
    }
    if (memset_s(tilingData, sizeof(GruTilingData), 0, sizeof(GruTilingData)) != EOK) {
        return ReportTilingFailure(context_->GetNodeName(),
                                   "DoTiling: failed to clear the GruTilingData buffer with memset_s.");
    }

    // MM 分块参数（TCubeTiling M/N/K 与 CalcGMOffset kSize）均为 int32：
    // 各轴值须落在 int32 正值域内，否则 static_cast 截断会产生负偏移/GM 越界。
    OP_CHECK_IF(gruParams_.timeStep > INT32_MAX || gruParams_.batch > INT32_MAX ||
                    gruParams_.inputSize > INT32_MAX || gruParams_.hiddenSize > INT32_MAX ||
                    gruParams_.totalSteps > INT32_MAX,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                    context_->GetNodeName(), "x",
                    std::to_string(gruParams_.totalSteps).c_str(),
                    "timeStep/batch/inputSize/hiddenSize/totalSteps must fit in int32 for matmul tiling."),
                return ge::GRAPH_FAILED);

    // MM tiling 失败必须阻断：GetMMTiling 内部对 SetAType/SetShape 等失败统一
    // 上报并返回 GRAPH_FAILED，忽略该返回值会让 inputMMParam/hiddenMMParam
    // 保持未定义状态继续执行两次 matmul。
    if (GetMMTiling(*tilingData, static_cast<matmul_tiling::DataType>(dataType)) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    if (GetVectorTiling() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    if (CalcTilingKey() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    if (SetTilingData(*tilingData) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // 向量网格必须完整落在启动 block 数内（kernel 对每个 block 只映射一个
    // (vecMIndx, vecNIndx)，无步进循环）。
    OP_CHECK_IF(gruParams_.mCnt * gruParams_.nCnt > gruParams_.usedCoreNum,
                OP_LOGE(context_->GetNodeName(),
                        "vector grid mCnt(%ld) * nCnt(%ld) exceeds the launched block count(%ld).",
                        gruParams_.mCnt, gruParams_.nCnt, gruParams_.usedCoreNum),
                return ge::GRAPH_FAILED);

    context_->SetBlockDim(gruParams_.usedCoreNum);
    context_->SetTilingKey(gruParams_.tilingKey);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context_->GetPlatformInfo());
    size_t sysWorkspaceByteSize = static_cast<size_t>(ascendcPlatform.GetLibApiWorkSpaceSize());
    // 两块MM的GM空间：workspace 与轴乘积成比例增长，乘积上界校验防止
    // 有符号溢出回绕为负后仍返回成功（异常维度元数据只做 shape 校验即可到达该路径）。
    OP_CHECK_IF(gruParams_.totalSteps > MAX_TOTAL_ELEMENTS / (3 * gruParams_.hiddenSize * 4) ||
                    gruParams_.timeStep > MAX_TOTAL_ELEMENTS / gruParams_.batch ||
                    gruParams_.timeStep > MAX_TOTAL_ELEMENTS / (3 * gruParams_.hiddenSize * 4),
                OP_LOGE(context_->GetNodeName(),
                        "workspace derived from timeStep(%ld) * batch(%ld) * hiddenSize(%ld) exceeds the supported "
                        "bound.",
                        gruParams_.timeStep, gruParams_.batch, gruParams_.hiddenSize),
                return ge::GRAPH_FAILED);
    int64_t inputMMWorkspaceSize = gruParams_.totalSteps * 3 * gruParams_.hiddenSize * 4;
    int64_t hiddenMMWorkspaceSize = gruParams_.timeStep * gruParams_.batch * 3 * gruParams_.hiddenSize *
                                    4; //  3是门数量 4是float字节
    int64_t workspaceSize = inputMMWorkspaceSize + hiddenMMWorkspaceSize;
    // A5 fp16 高保真状态链附加区（32B 对齐）：fp32 状态 [B,H] + 预转权重
    // [3H,H] + 预转偏置 [3H]，均 fp32。
    if (gruParams_.a5Fp16HiPath) {
        auto align32 = [](int64_t v) { return (v + 31) / 32 * 32; };
        int64_t hiState = align32(gruParams_.batch * gruParams_.hiddenSize * 4);
        int64_t hiWh = align32(3 * gruParams_.hiddenSize * gruParams_.hiddenSize * 4);
        int64_t hiBh = align32(3 * gruParams_.hiddenSize * 4);
        OP_CHECK_IF(hiWh > MAX_TOTAL_ELEMENTS,
                    OP_LOGE(context_->GetNodeName(),
                            "A5 fp16 hi-path wh precast size exceeds the supported bound."),
                    return ge::GRAPH_FAILED);
        workspaceSize += hiState + hiWh + hiBh;
    }
    OP_CHECK_IF(workspaceSize <= 0,
                OP_LOGE(context_->GetNodeName(), "derived workspace size should be positive, but %ld was obtained.",
                        workspaceSize),
                return ge::GRAPH_FAILED);

    size_t* workspace_size = context_->GetWorkspaceSizes(1);
    OP_CHECK_IF(workspace_size == nullptr,
                OP_LOGE(context_->GetNodeName(), "failed to get the workspace size buffer from the context."),
                return ge::GRAPH_FAILED);
    *workspace_size = static_cast<size_t>(workspaceSize) + sysWorkspaceByteSize;

    PrintTilingData();

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingForGru(gert::TilingContext* context)
{
    GruTilingOp tilingOp(context);
    OP_CHECK_IF(tilingOp.Init() != ge::GRAPH_SUCCESS,
                OP_LOGE(context->GetNodeName(), "failed to initialize GRU tiling."), return ge::GRAPH_FAILED);
    return tilingOp.DoTiling();
}

ge::graphStatus TilingPrepareForGru(gert::TilingParseContext* context)
{
    (void)context; // ä¿çæ¥å£å½¢åï¼é¿å -Wunused-parameter
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(Gru).Tiling(TilingForGru).TilingParse<GruCompileInfo>(TilingPrepareForGru);
} // namespace optiling
