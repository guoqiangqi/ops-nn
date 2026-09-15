/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quant_batch_matmul_v4_w8a8_tiling.cpp
 * \brief 310P W8A8 KG(pergroup) tiling 实现。
 *         契约（与 aclnn 层 CheckParamsA8W8Pergroup 一致）:
 *           x1 INT8 ND (m,k)  transposeX1=false
 *           x2 INT8 ND (n,k)  transposeX2=true
 *           x1Scale F32 ND (m,)   x2Scale F32 ND (k/gs, n)  gs ∈ {32,64,128,256}
 *           out F16 ND (m,n)   bias F32 (n,) 可选   其余量化参数 nullptr
 */

#include "quant_batch_matmul_v4_w8a8_tiling.h"
#include "log/log.h"
#include "graph/utils/type_utils.h"
#include "error_util.h"
#include "op_cache_tiling.h"
#include "op_host/tiling_key.h"
#include "../../op_kernel/quant_batch_matmul_v4_tiling_key.h"

namespace {
constexpr uint32_t W8A8_UB_CALSIZE = 32U * 256U;  // 与 MSD 一致的向量侧单块 buffer 大小
constexpr uint32_t W8A8_UB_RESTBYTES = 128U * 1024U;
constexpr uint32_t W8A8_VBASE_M = 32;
const std::vector<uint64_t> W8A8_BASEN = {64, 128};  // baseN 档位（128×128 为 UB 三缓冲上限：3×64KB）
constexpr uint64_t W8A8_MAX_BASE_M = 128;
constexpr uint64_t W8A8_USER_WORKSPACE_SIZE = 1U * 1024U * 1024U;  // 保证 GetUserWorkspace 非空
constexpr size_t W8A8_SUPPORT_DIM = 2;
const std::vector<uint64_t> W8A8_SUPPORT_GROUP_SIZE = {32, 64, 128, 256};
}  // namespace

namespace optiling {

ge::graphStatus QuantBatchMatmulV4W8A8Tiling::CheckContext()
{
    auto x1Shape = context_->GetInputShape(X1_IDX);
    auto x1Desc = context_->GetInputDesc(X1_IDX);
    auto x2Shape = context_->GetInputShape(X2_IDX);
    auto x2Desc = context_->GetInputDesc(X2_IDX);
    auto x1ScaleShape = context_->GetOptionalInputShape(X1_SCALE_IDX);
    auto x1ScaleDesc = context_->GetOptionalInputDesc(X1_SCALE_IDX);
    auto x2ScaleShape = context_->GetOptionalInputShape(X2_SCALE_IDX);
    auto x2ScaleDesc = context_->GetOptionalInputDesc(X2_SCALE_IDX);
    auto outputShape = context_->GetOutputShape(Y_OUTPUT_IDX);
    auto outputDesc = context_->GetOutputDesc(Y_OUTPUT_IDX);
    auto attrs = context_->GetAttrs();
    OP_TILING_CHECK(attrs == nullptr,
                    VECTOR_INNER_ERR_REPORT_TILIING(inputParams_.opName, "Function context_.GetAttrs() failed!"),
                    return ge::GRAPH_FAILED);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, x1Shape);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, x1Desc);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, x2Shape);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, x2Desc);
    // W8A8 KG: x1Scale/x2Scale 为必备输入
    if (x1ScaleShape == nullptr || x1ScaleDesc == nullptr) {
        OP_LOGI(inputParams_.opName, "W8A8 pergroup tiling: x1Scale absent, not this mode.");
        return ge::GRAPH_PARAM_INVALID;
    }
    if (x2ScaleShape == nullptr || x2ScaleDesc == nullptr) {
        OP_LOGI(inputParams_.opName, "W8A8 pergroup tiling: x2Scale absent, not this mode.");
        return ge::GRAPH_PARAM_INVALID;
    }
    OPS_CHECK_NULL_WITH_CONTEXT(context_, outputShape);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, outputDesc);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, context_->GetRawTilingData());
    OPS_CHECK_NULL_WITH_CONTEXT(context_, context_->GetRawTilingData()->GetData());
    return ge::GRAPH_SUCCESS;
}

bool QuantBatchMatmulV4W8A8Tiling::AnalyzeAttrs()
{
    auto attrs = context_->GetAttrs();
    const int64_t *groupSizePtr = attrs->GetAttrPointer<int64_t>(GROUP_SIZE_IDX);
    OP_TILING_CHECK(groupSizePtr == nullptr,
                    VECTOR_INNER_ERR_REPORT_TILIING(inputParams_.opName, "Group size can not be nullptr."),
                    return false);
    // 仅取低 16 位 groupSizeK（与 V5 groupSize 编码约定一致）；为 0 时由 x2Scale shape 推断
    inputParams_.groupSize = static_cast<uint64_t>(*groupSizePtr) & 0xFFFFUL;

    auto transposeX1 = attrs->GetAttrPointer<bool>(TRANSPOSE_X1_IDX);
    OP_TILING_CHECK(transposeX1 == nullptr,
                    VECTOR_INNER_ERR_REPORT_TILIING(inputParams_.opName, "TransposeX1 can not be nullptr."),
                    return false);
    OP_TILING_CHECK(*transposeX1 != false,
                    VECTOR_INNER_ERR_REPORT_TILIING(inputParams_.opName, "W8A8 pergroup only support transposeX1=false."),
                    return false);
    inputParams_.transA = false;

    auto transposeX2 = attrs->GetAttrPointer<bool>(TRANSPOSE_X2_IDX);
    OP_TILING_CHECK(transposeX2 == nullptr,
                    VECTOR_INNER_ERR_REPORT_TILIING(inputParams_.opName, "TransposeX2 can not be nullptr."),
                    return false);
    // W8A8 KG 契约: x2 为 (n,k) 行主序，transposeX2=true
    OP_TILING_CHECK(*transposeX2 != true,
                    VECTOR_INNER_ERR_REPORT_TILIING(inputParams_.opName,
                                                    "W8A8 pergroup only support transposeX2=true (x2 is (n,k) row-major)."),
                    return false);
    inputParams_.transB = true;
    return true;
}

bool QuantBatchMatmulV4W8A8Tiling::AnalyzeDtype()
{
    inputParams_.aDtype = context_->GetInputDesc(X1_IDX)->GetDataType();
    inputParams_.bDtype = context_->GetInputDesc(X2_IDX)->GetDataType();
    inputParams_.perTokenScaleDtype = context_->GetOptionalInputDesc(X1_SCALE_IDX)->GetDataType();
    inputParams_.scaleDtype = context_->GetOptionalInputDesc(X2_SCALE_IDX)->GetDataType();
    inputParams_.cDtype = context_->GetOutputDesc(Y_OUTPUT_IDX)->GetDataType();
    OP_TILING_CHECK(inputParams_.aDtype != ge::DT_INT8,
                    VECTOR_INNER_ERR_REPORT_TILIING(inputParams_.opName,
                                                    "W8A8 pergroup: dtype of x1 should be int8, actual dtype is %s",
                                                    ge::TypeUtils::DataTypeToSerialString(inputParams_.aDtype).c_str()),
                    return false);
    OP_TILING_CHECK(inputParams_.bDtype != ge::DT_INT8,
                    VECTOR_INNER_ERR_REPORT_TILIING(inputParams_.opName,
                                                    "W8A8 pergroup: dtype of x2 should be int8, actual dtype is %s",
                                                    ge::TypeUtils::DataTypeToSerialString(inputParams_.bDtype).c_str()),
                    return false);
    OP_TILING_CHECK(inputParams_.perTokenScaleDtype != ge::DT_FLOAT,
                    VECTOR_INNER_ERR_REPORT_TILIING(inputParams_.opName,
                                                    "W8A8 pergroup: dtype of x1Scale should be float32, actual dtype is %s",
                                                    ge::TypeUtils::DataTypeToSerialString(inputParams_.perTokenScaleDtype).c_str()),
                    return false);
    OP_TILING_CHECK(inputParams_.scaleDtype != ge::DT_FLOAT,
                    VECTOR_INNER_ERR_REPORT_TILIING(inputParams_.opName,
                                                    "W8A8 pergroup: dtype of x2Scale should be float32, actual dtype is %s",
                                                    ge::TypeUtils::DataTypeToSerialString(inputParams_.scaleDtype).c_str()),
                    return false);
    OP_TILING_CHECK(inputParams_.cDtype != ge::DT_FLOAT16,
                    VECTOR_INNER_ERR_REPORT_TILIING(inputParams_.opName,
                                                    "W8A8 pergroup: output dtype should be float16, actual dtype is %s",
                                                    ge::TypeUtils::DataTypeToSerialString(inputParams_.cDtype).c_str()),
                    return false);
    return true;
}

bool QuantBatchMatmulV4W8A8Tiling::AnalyzeInputs()
{
    inputParams_.aFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(context_->GetInputDesc(X1_IDX)->GetStorageFormat()));
    OP_TILING_CHECK(inputParams_.aFormat != ge::FORMAT_ND,
                    VECTOR_INNER_ERR_REPORT_TILIING(inputParams_.opName, "W8A8 pergroup: x1 only support ND format."),
                    return false);
    inputParams_.bFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(context_->GetInputDesc(X2_IDX)->GetStorageFormat()));
    OP_TILING_CHECK(inputParams_.bFormat != ge::FORMAT_ND,
                    VECTOR_INNER_ERR_REPORT_TILIING(inputParams_.opName, "W8A8 pergroup: x2 only support ND format."),
                    return false);

    auto x1Shape = GetShape(X1_IDX);
    OP_TILING_CHECK(x1Shape.GetDimNum() != W8A8_SUPPORT_DIM,
                    VECTOR_INNER_ERR_REPORT_TILIING(inputParams_.opName,
                                                    "W8A8 pergroup: x1 dimension should equal to 2, but x1 dimension: %zu.",
                                                    x1Shape.GetDimNum()),
                    return false);
    inputParams_.mSize = x1Shape.GetDim(0);
    inputParams_.kSize = x1Shape.GetDim(1);

    auto x2Shape = GetShape(X2_IDX);
    OP_TILING_CHECK(x2Shape.GetDimNum() != W8A8_SUPPORT_DIM,
                    VECTOR_INNER_ERR_REPORT_TILIING(inputParams_.opName,
                                                    "W8A8 pergroup: x2 dimension should equal to 2, but x2 dimension: %zu.",
                                                    x2Shape.GetDimNum()),
                    return false);
    // transposeX2=true: x2 = (n, k)
    OP_TILING_CHECK(inputParams_.kSize != static_cast<uint64_t>(x2Shape.GetDim(1)),
                    VECTOR_INNER_ERR_REPORT_TILIING(inputParams_.opName,
                                                    "W8A8 pergroup: k of x1[%lu] != k of x2[%ld].",
                                                    inputParams_.kSize, x2Shape.GetDim(1)),
                    return false);
    inputParams_.nSize = x2Shape.GetDim(0);

    auto outputShape = context_->GetOutputShape(Y_OUTPUT_IDX)->GetStorageShape();
    OP_TILING_CHECK(outputShape.GetDimNum() != W8A8_SUPPORT_DIM ||
                        outputShape.GetDim(0) != static_cast<int64_t>(inputParams_.mSize) ||
                        outputShape.GetDim(1) != static_cast<int64_t>(inputParams_.nSize),
                    VECTOR_INNER_ERR_REPORT_TILIING(inputParams_.opName,
                                                    "W8A8 pergroup: output shape should be (%lu, %lu).",
                                                    inputParams_.mSize, inputParams_.nSize),
                    return false);
    return AnalyzeScaleInputs();
}

bool QuantBatchMatmulV4W8A8Tiling::AnalyzeScaleInputs()
{
    auto x1ScaleShape = GetOptionShape(X1_SCALE_IDX);
    auto x2ScaleShape = GetOptionShape(X2_SCALE_IDX);
    OP_TILING_CHECK(x1ScaleShape.GetDimNum() != 1,
                    VECTOR_INNER_ERR_REPORT_TILIING(inputParams_.opName,
                                                    "W8A8 pergroup: x1Scale dimension should be 1 (m,), but is %zu.",
                                                    x1ScaleShape.GetDimNum()),
                    return false);
    OP_TILING_CHECK(x1ScaleShape.GetDim(0) != static_cast<int64_t>(inputParams_.mSize),
                    VECTOR_INNER_ERR_REPORT_TILIING(inputParams_.opName,
                                                    "W8A8 pergroup: x1Scale size should equal to m %lu, but is %ld.",
                                                    inputParams_.mSize, x1ScaleShape.GetDim(0)),
                    return false);
    OP_TILING_CHECK(x2ScaleShape.GetDimNum() != W8A8_SUPPORT_DIM,
                    VECTOR_INNER_ERR_REPORT_TILIING(inputParams_.opName,
                                                    "W8A8 pergroup: x2Scale dimension should be 2 (k/gs, n), but is %zu.",
                                                    x2ScaleShape.GetDimNum()),
                    return false);
    // groupSize 为 0 时由 x2Scale 推断
    if (inputParams_.groupSize == 0) {
        auto groupNum = x2ScaleShape.GetDim(0);
        OP_TILING_CHECK(groupNum <= 0 || inputParams_.kSize % static_cast<uint64_t>(groupNum) != 0,
                        VECTOR_INNER_ERR_REPORT_TILIING(inputParams_.opName,
                                                        "W8A8 pergroup: can not infer groupSize from x2Scale (k=%lu, groups=%ld).",
                                                        inputParams_.kSize, groupNum),
                        return false);
        inputParams_.groupSize = inputParams_.kSize / static_cast<uint64_t>(groupNum);
    }
    OP_TILING_CHECK(static_cast<uint64_t>(x2ScaleShape.GetDim(0)) != inputParams_.kSize / inputParams_.groupSize ||
                        static_cast<uint64_t>(x2ScaleShape.GetDim(1)) != inputParams_.nSize,
                    VECTOR_INNER_ERR_REPORT_TILIING(inputParams_.opName,
                                                    "W8A8 pergroup: x2Scale shape should be (%lu, %lu), but is (%ld, %ld).",
                                                    inputParams_.kSize / inputParams_.groupSize, inputParams_.nSize,
                                                    x2ScaleShape.GetDim(0), x2ScaleShape.GetDim(1)),
                    return false);
    // bias 可选: (n,)
    auto biasShape = context_->GetOptionalInputShape(BIAS_IDX);
    if (biasShape != nullptr && biasShape->GetStorageShape().GetDimNum() != 0) {
        OP_TILING_CHECK(biasShape->GetStorageShape().GetDimNum() != 1 ||
                            biasShape->GetStorageShape().GetDim(0) != static_cast<int64_t>(inputParams_.nSize),
                        VECTOR_INNER_ERR_REPORT_TILIING(inputParams_.opName,
                                                        "W8A8 pergroup: bias shape should be (%lu,), but is %ld.",
                                                        inputParams_.nSize, biasShape->GetStorageShape().GetDim(0)),
                        return false);
    }
    return true;
}

ge::graphStatus QuantBatchMatmulV4W8A8Tiling::GetShapeAttrsInfo()
{
    inputParams_.opName = context_->GetNodeName();
    /* bring-up 调试日志(+us 级 host 开销), 默认关闭 */
#ifndef QBMM_W8A8_TIL_DEBUG
#define QBMM_W8A8_TIL_DEBUG 0
#endif
#if QBMM_W8A8_TIL_DEBUG
    fprintf(stderr, "[W8A8TIL] GetShapeAttrsInfo: ENTER op=%s\n", inputParams_.opName);
#endif
    auto ret = CheckContext();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    // dtype/attr/shape 不匹配按"本类不支持"处理（GRAPH_PARAM_INVALID），交还注册表
    if (!AnalyzeAttrs() || !AnalyzeDtype() || !AnalyzeInputs()) {
        OP_LOGI(inputParams_.opName, "W8A8 pergroup tiling: inputs do not match this mode.");
        return ge::GRAPH_PARAM_INVALID;
    }
    OP_LOGD(inputParams_.opName, "W8A8 pergroup: M K N [%lu, %lu, %lu], gs [%lu]",
            inputParams_.mSize, inputParams_.kSize, inputParams_.nSize, inputParams_.groupSize);
    return ge::GRAPH_SUCCESS;
}

bool QuantBatchMatmulV4W8A8Tiling::IsCapable()
{
    bool validGroupSize = false;
    for (auto gs : W8A8_SUPPORT_GROUP_SIZE) {
        if (inputParams_.groupSize == gs) {
            validGroupSize = true;
            break;
        }
    }
    OP_TILING_CHECK(!validGroupSize,
                    VECTOR_INNER_ERR_REPORT_TILIING(inputParams_.opName,
                                                    "W8A8 pergroup: groupSize should be one of {32,64,128,256}, but is %lu.",
                                                    inputParams_.groupSize),
                    return false);
    OP_TILING_CHECK(inputParams_.kSize % inputParams_.groupSize != 0,
                    VECTOR_INNER_ERR_REPORT_TILIING(inputParams_.opName,
                                                    "W8A8 pergroup: k %lu should be divisible by groupSize %lu.",
                                                    inputParams_.kSize, inputParams_.groupSize),
                    return false);
    // n 需 16 对齐（L0B ZN 分形 n0=16；n 尾分形处理留待后续版本）
    OP_TILING_CHECK(inputParams_.nSize % 16UL != 0,
                    VECTOR_INNER_ERR_REPORT_TILIING(inputParams_.opName,
                                                    "W8A8 pergroup: n %lu should be aligned to 16.",
                                                    inputParams_.nSize),
                    return false);
    OP_TILING_CHECK(inputParams_.mSize == 0 || inputParams_.nSize == 0 || inputParams_.kSize == 0,
                    VECTOR_INNER_ERR_REPORT_TILIING(inputParams_.opName,
                                                    "W8A8 pergroup: m/n/k should be positive."),
                    return false);
    return true;
}

bool QuantBatchMatmulV4W8A8Tiling::SetW8A8Tiling()
{
    // baseM: m>=128 用 128；小 m 用 RoundUp16(m)（最小 16，Mmad/L1 布局要求）
    uint64_t baseM = inputParams_.mSize >= W8A8_MAX_BASE_M ? W8A8_MAX_BASE_M :
        ((inputParams_.mSize + 15UL) / 16UL) * 16UL;
    if (baseM < 16UL) {
        baseM = 16UL;
    }
    uint64_t mLoop = (inputParams_.mSize + baseM - 1UL) / baseM;
    // baseN: 先按核数均摊 n，再向上取档 {64,128,256}，最后不超过 RoundUp16(n)
    uint64_t coreNumAvail = compileInfo_.aicNum > 0 ? compileInfo_.aicNum : 1;
    uint64_t nPerCoreGroup = mLoop >= coreNumAvail ? 1 : (coreNumAvail - mLoop + 1);
    uint64_t baseN = (inputParams_.nSize + nPerCoreGroup - 1UL) / nPerCoreGroup;
    for (size_t i = 0; i < W8A8_BASEN.size(); ++i) {
        if (baseN <= W8A8_BASEN[i]) {
            baseN = W8A8_BASEN[i];
            break;
        }
        if (i == W8A8_BASEN.size() - 1) {
            baseN = W8A8_BASEN[i];
        }
    }
    uint64_t nRoundMax = ((inputParams_.nSize + 15UL) / 16UL) * 16UL;
    if (baseN > nRoundMax) {
        baseN = nRoundMax;
    }
    if (baseN < 16UL) {
        baseN = 16UL;
    }
    uint64_t nLoop = (inputParams_.nSize + baseN - 1UL) / baseN;
    uint64_t coreLoop = mLoop * nLoop;
    uint64_t usedCoreNum = coreLoop < coreNumAvail ? coreLoop : coreNumAvail;
    if (usedCoreNum == 0) {
        usedCoreNum = 1;
    }

    tilingData_->coreNum = static_cast<uint8_t>(usedCoreNum);
    tilingData_->mSize = inputParams_.mSize;
    tilingData_->kSize = inputParams_.kSize;
    tilingData_->nSize = inputParams_.nSize;
    tilingData_->groupSize = inputParams_.groupSize;
    tilingData_->ubCalSize = W8A8_UB_CALSIZE;
    tilingData_->vBaseM = W8A8_VBASE_M;
    tilingData_->ubRestBytes = W8A8_UB_RESTBYTES;
    tilingData_->parallNum = 1;
    auto &mm = tilingData_->matmulTiling;
    mm.M = inputParams_.mSize;
    mm.N = inputParams_.nSize;
    mm.Ka = inputParams_.kSize;
    mm.Kb = inputParams_.kSize;
    mm.usedCoreNum = usedCoreNum;
    mm.singleCoreM = baseM;
    mm.singleCoreN = baseN;
    mm.singleCoreK = inputParams_.groupSize;
    mm.baseM = baseM;
    mm.baseN = baseN;
    mm.baseK = inputParams_.groupSize;
    mm.depthA1 = 1;
    mm.depthB1 = 1;
    mm.stepM = 1;
    mm.stepN = 1;
    mm.stepKa = 1;
    mm.stepKb = 1;
    mm.iterateOrder = 0;
    mm.dbL0C = 1;  // 单缓冲（W4A8 V200 已验证形态）
    return true;
}

ge::graphStatus QuantBatchMatmulV4W8A8Tiling::DoOpTiling()
{
    InitCompileInfo();
    auto platformInfoPtr = context->GetPlatformInfo();
    OP_LOGE_IF(platformInfoPtr == nullptr, ge::GRAPH_FAILED, context->GetNodeName(), "The platformInfo Ptr is null!");
    if (tilingData_ == nullptr) {
        tilingDataManager_ = std::make_unique<QuantBatchMatmulV4MsdTilingData>();
        OP_TILING_CHECK(tilingDataManager_ == nullptr,
                        VECTOR_INNER_ERR_REPORT_TILIING(inputParams_.opName, "failed to instantiate tilingData_"),
                        return ge::GRAPH_FAILED);
        tilingData_ = tilingDataManager_.get();
    }
    OP_TILING_CHECK(!SetW8A8Tiling(),
                    VECTOR_INNER_ERR_REPORT_TILIING(inputParams_.opName, "failed to set W8A8 tiling."),
                    return ge::GRAPH_FAILED);
    workspaceSize_ = SYS_WORKSPACE_SIZE + W8A8_USER_WORKSPACE_SIZE;
    return ge::GRAPH_SUCCESS;
}

uint64_t QuantBatchMatmulV4W8A8Tiling::GetTilingKey() const
{
    // TRANS=B_TRANS(1), QUANT_TYPE=K_G(6), OPTION_ATTRS=NONE(0), WEIGHTNZ=NOT_NZ(0), BASIS=W8A8(3)
    return GET_TPL_TILING_KEY(static_cast<uint64_t>(1), static_cast<uint64_t>(QuantBatchMatmulV4QuantType::K_G),
                              static_cast<uint64_t>(0), static_cast<uint64_t>(0),
                              static_cast<uint64_t>(KernelTemplateType::W8A8_BASIS));
}

ge::graphStatus QuantBatchMatmulV4W8A8Tiling::DoLibApiTiling()
{
    size_t tilingDataSize = sizeof(QuantBatchMatmulV4MsdTilingData);
    context_->SetBlockDim(tilingData_->coreNum);
    context_->SetScheduleMode(1);  // 独占全核
    errno_t ret = memcpy_s(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity(),
                           static_cast<void *>(tilingData_), tilingDataSize);
    if (ret != EOK) {
        OP_LOGE(context_->GetNodeName(), "memcpy_s failed, ret=%d", ret);
        return ge::GRAPH_FAILED;
    }
    context_->GetRawTilingData()->SetDataSize(tilingDataSize);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QuantBatchMatmulV4W8A8Tiling::PostTiling()
{
    size_t *workspaces = context_->GetWorkspaceSizes(1);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = workspaceSize_;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QuantBatchMatmulV4W8A8Tiling::GetWorkspaceSize()
{
    return ge::GRAPH_SUCCESS;
}

const gert::Shape QuantBatchMatmulV4W8A8Tiling::GetShape(const size_t index) const
{
    return context_->GetInputShape(index)->GetStorageShape();
}

const gert::Shape QuantBatchMatmulV4W8A8Tiling::GetOptionShape(const size_t index) const
{
    return context_->GetOptionalInputShape(index)->GetStorageShape();
}
}  // namespace optiling
