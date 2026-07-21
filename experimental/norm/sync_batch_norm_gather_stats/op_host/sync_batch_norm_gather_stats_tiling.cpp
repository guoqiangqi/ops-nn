/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file sync_batch_norm_gather_stats_tiling.cpp
 * \brief
 */
#include <algorithm>
#include <cstdlib>
#include "sync_batch_norm_gather_stats_tiling.h"
#include "log/log.h"
#include "util/math_util.h"
#include "util/platform_util.h"
#include "platform/platform_info.h"
#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"
#include "op_host/tiling_templates_registry.h"

using namespace AscendC;
namespace optiling {
static constexpr int16_t INPUT_IDX_TOTAL_SUM = 0;
static constexpr int16_t INPUT_IDX_TOTAL_SQUARE_SUM = 1;
static constexpr int16_t INPUT_IDX_SAMPLE_COUNT = 2;
static constexpr int16_t INPUT_IDX_MEAN = 3;
static constexpr int16_t INPUT_IDX_VAR = 4;
static constexpr int16_t INDEX_MOMENTUM = 0;
static constexpr int16_t INDEX_EPS = 1;
constexpr float DEFAULT_MOMENTUM = 0.1;
constexpr float DEFAULT_EPS = 1e-5;
static constexpr int16_t TOTAL_SUMS_SHAPE_SIZE = 2;
static constexpr int16_t TOTAL_SQUARE_SUMS_SHAPE_SIZE = 2;
static constexpr int16_t SAMPLE_COUNT_SHAPE_SIZE = 1;
static constexpr int16_t MEAN_SHAPE_SIZE = 1;
static constexpr int16_t VAR_SHAPE_SIZE = 1;
static constexpr int16_t UBSIZE_RSV = 96;

static constexpr int16_t CACL_UBSIZE_SAMPLE_COUNT_TYPE32 = 3;
static constexpr int16_t CACL_UBSIZE_SAMPLE_COUNT_TYPE16 = 6;
static constexpr int16_t INPUT_SIZE_TYPE32 = 14;
static constexpr int16_t INPUT_SIZE_TYPE16 = 16;
static constexpr int16_t FLOAT_DTYPE_SIZE = 4;
static constexpr int16_t BIG_INPUT_SIZE_TYPE32 = 4;
static constexpr int16_t BIG_INPUT_SIZE_TYPE16 = 8;
static constexpr int16_t TILING_KEY_N_FULL_LOAD = 10001;
static constexpr int16_t TILING_KEY_N_NOT_FULL_LOAD = 20001;
static constexpr int16_t HALF_CORE_NUM = 2;
static constexpr int16_t UB_MIN_SIZE = 32;
// 每核分到的 C 下限。默认口径是「每核最少 64 字节」。
// ascend310p 走 op_kernel/arch20 的标量 kernel：它用 SetValue 写 GM，再用
// DataCacheCleanAndInvalid<ENTIRE_DATA_CACHE> 整条 cache line 回写。实测 GM data cache line = 64 字节。
// 每核输出切片不足一条 cache line 时（即没有任何核独占一条完整的 line），多核回写会互相覆盖，
// 输出出现精确的 0（fp16 C=64/33 曾复现 25/64 个元素为 0）。每核 >= 64 字节即安全：
// 已实测 64/96/128/160/192/224/256/288 字节每核均无丢失（注意每核字节数无需是 64 的整数倍）。
// 故 310P 恒用该口径，并由 CheckArch20CacheLineInvariant() 显式断言。
// 该下限与 arch20 kernel 里 32 字节的 flush 步长（flushStrideElems）**共同**保证正确性：
// 只放宽任意一边都会漏写，改动前务必读 op_kernel/arch20 里的对应注释。
// ascend910b 走默认 kernel，实测每核 32 字节功能正确。64 字节口径在 fp16 上等于 32 个元素/核，
// 使小 C 只能分到 1~3 个核；实测核数 <= 3 时耗时被钉在 ~5.5us（与 C 无关），核数 >= 4 时降到 ~2.5us。
// 因此仅当按 64 字节分核得到的核数不足 MIN_BLOCK_NUM 时，才放宽到 16 个元素/核换取并行度；
// 其余情况维持 64 字节口径——实测 fp16 C=256 上强行切到 16 核反而比 8 核慢 32%。
static constexpr int16_t PER_CORE_MIN_C_BYTE = 64;
static constexpr int16_t PER_CORE_MIN_C_ELEM = 16;
static constexpr int64_t MIN_BLOCK_NUM = 4;
static constexpr int64_t PER_CORE_MIN_UB_BYTE = 8 * 1024;
static constexpr uint64_t DEFAULT_WORKSPACE_SIZE = 16 * 1024 * 1024;
static const uint64_t ALIGN_DIM_LEN_LINE = 32;

static constexpr int16_t BLOCK_SIZE = 32;
static constexpr int16_t ALIGN_FACTOR_BASE_BYTE_LEN = 128;
static constexpr int16_t TILE_NUM_BASE_LEN_B32 = 512;
// 每个 C 元素在 UB 中占用的字节数，与 op_kernel 的 InitBuffers 逐项对应（见 TrySearchNTileNum 的注释）。
// 改 InitBuffers 的 buffer 构成时，这四个常量必须同步更新，否则 UB 会溢出或被浪费。
static constexpr int64_t UB_PER_C_NTILE_B32 = 8;  // sumQueue + squareSumQueue，各 nTileNum*4B
static constexpr int64_t UB_PER_C_CONST_B32 = 48; // 2*4(running in) + 4*4(outQueue) + 6*4(fp32 暂存)
static constexpr int64_t UB_PER_C_NTILE_B16 = 12; // 上面两个队列(各 2B) + 两个 fp32 cast buf(各 4B)
static constexpr int64_t UB_PER_C_CONST_B16 = 36; // 2*2(running in) + 4*2(outQueue) + 6*4(fp32 暂存)
static constexpr int64_t BLOCK_BYTE_SIZE = 32;
// 大 C 场景（每核 C 需多轮 UB 循环）的 N 切分粒度与启用门槛。fp16 沿用 RA 路径的真机扫参点；
// fp32 先试 16 行 micro-group；若会缩短每核 C block，DoNNotFullLoadTiling 回退到单行路径。
static constexpr int64_t BIG_C_N_TILE_NUM_B32 = 16;
static constexpr int64_t BIG_C_N_TILE_NUM_B16 = 32;
static constexpr int64_t SAMPLE_COUNT_TILE_NUM_B32 = 256;
// fp32 只要 C 需要多轮 UB 循环就受益；fp16 只有在轮数很多（C 真正大）时才受益，
// 否则原来的 nTileNum=64 更优（实测 fp16/C=16384 为 3 轮，取 64；C=131072 为 22 轮，取 8）。
static constexpr int64_t BIG_C_MIN_CLOOP_B32 = 2;
static constexpr int64_t BIG_C_MIN_CLOOP_B16 = 8;
static constexpr int16_t CONST_ZERO = 0;
static constexpr int16_t CONST_ONE = 1;
static constexpr int16_t CONST_TWO = 2;
static constexpr int16_t CONST_THREE = 3;
static constexpr int16_t CONST_FOUR = 4;
static constexpr int16_t CONST_SIXTY_THREE = 63;
static constexpr int16_t CONST_SIXTY_FOUR = 64;
static constexpr int16_t CONST_ONE_HUNDRED_TWENTY_EIGHT = 128;
static constexpr int16_t CONST_FIVE_HUNDRED_TWELVE = 512;

bool SyncBatchNormGatherStatsTiling::TotalSumShapeCheck()
{
    auto totalSumDesc = context_->GetInputDesc(INPUT_IDX_TOTAL_SUM);
    OP_CHECK_NULL_WITH_CONTEXT(context_, totalSumDesc);
    totalSumDType_ = totalSumDesc->GetDataType();
    OP_CHECK_IF(
        (totalSumDType_ != ge::DT_FLOAT16 && totalSumDType_ != ge::DT_FLOAT),
        OP_LOGE_FOR_INVALID_DTYPE(opName, "total_sum", ge::TypeUtils::DataTypeToSerialString(totalSumDType_).c_str(),
                                  "float16 and float"),
        return false);

    auto totalSumStorageShape = context_->GetInputShape(INPUT_IDX_TOTAL_SUM);
    OP_CHECK_NULL_WITH_CONTEXT(context_, totalSumStorageShape);
    totalSumShape_ = totalSumStorageShape->GetStorageShape();
    auto totalSumDims = totalSumShape_.GetDimNum();
    OP_CHECK_IF((static_cast<uint16_t>(totalSumDims) != TOTAL_SUMS_SHAPE_SIZE),
                OP_LOGE_FOR_INVALID_SHAPEDIM(opName, "total_sum", std::to_string(totalSumDims).c_str(),
                                             std::to_string(TOTAL_SUMS_SHAPE_SIZE).c_str()),
                return false);

    totalSumDim0_ = totalSumShape_.GetDim(0);
    totalSumDim1_ = totalSumShape_.GetDim(1);

    OP_CHECK_IF((totalSumDim0_ <= 0 || totalSumDim1_ <= 0),
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "total_sum", Ops::Base::ToString(totalSumShape_).c_str(),
                                                      "Input total_sum cannot be an empty tensor"),
                return false);

    return true;
}

bool SyncBatchNormGatherStatsTiling::TotalSquareSumShapeCheck()
{
    auto totalSquareSumDesc = context_->GetInputDesc(INPUT_IDX_TOTAL_SQUARE_SUM);
    OP_CHECK_NULL_WITH_CONTEXT(context_, totalSquareSumDesc);
    totalSquareSumDType_ = totalSquareSumDesc->GetDataType();
    OP_CHECK_IF((totalSquareSumDType_ != ge::DT_FLOAT16 && totalSquareSumDType_ != ge::DT_FLOAT),
                OP_LOGE_FOR_INVALID_DTYPE(opName, "total_square_sum",
                                          ge::TypeUtils::DataTypeToSerialString(totalSquareSumDType_).c_str(),
                                          "float16 and float"),
                return false);

    auto totalSquareSumStorageShape = context_->GetInputShape(INPUT_IDX_TOTAL_SQUARE_SUM);
    OP_CHECK_NULL_WITH_CONTEXT(context_, totalSquareSumStorageShape);
    totalSquareSumShape_ = totalSquareSumStorageShape->GetStorageShape();
    auto totalSquareSumDims = totalSquareSumShape_.GetDimNum();
    OP_CHECK_IF((static_cast<uint16_t>(totalSquareSumDims) != TOTAL_SQUARE_SUMS_SHAPE_SIZE),
                OP_LOGE_FOR_INVALID_SHAPEDIM(opName, "total_square_sum", std::to_string(totalSquareSumDims).c_str(),
                                             std::to_string(TOTAL_SQUARE_SUMS_SHAPE_SIZE).c_str()),
                return false);

    totalSquareSumDim0_ = totalSquareSumShape_.GetDim(0);
    totalSquareSumDim1_ = totalSquareSumShape_.GetDim(1);

    OP_CHECK_IF((totalSquareSumDim0_ <= 0 || totalSquareSumDim1_ <= 0),
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "total_square_sum",
                                                      Ops::Base::ToString(totalSquareSumShape_).c_str(),
                                                      "Input total_square_sum cannot be an empty tensor"),
                return false);

    return true;
}

bool SyncBatchNormGatherStatsTiling::SampleCountShapeCheck()
{
    auto sampleCountDesc = context_->GetInputDesc(INPUT_IDX_SAMPLE_COUNT);
    OP_CHECK_NULL_WITH_CONTEXT(context_, sampleCountDesc);
    sampleCountDType_ = sampleCountDesc->GetDataType();
    OP_CHECK_IF(
        (sampleCountDType_ != ge::DT_INT32 && sampleCountDType_ != ge::DT_FLOAT16 && sampleCountDType_ != ge::DT_FLOAT),
        OP_LOGE_FOR_INVALID_DTYPE(opName, "sample_count",
                                  ge::TypeUtils::DataTypeToSerialString(sampleCountDType_).c_str(),
                                  "int32, float16 and float"),
        return false);

    auto sampleCountStorageShape = context_->GetInputShape(INPUT_IDX_SAMPLE_COUNT);
    OP_CHECK_NULL_WITH_CONTEXT(context_, sampleCountStorageShape);
    sampleCountShape_ = sampleCountStorageShape->GetStorageShape();
    auto sampleCountDims = sampleCountShape_.GetDimNum();
    OP_CHECK_IF((static_cast<uint16_t>(sampleCountDims) != SAMPLE_COUNT_SHAPE_SIZE),
                OP_LOGE_FOR_INVALID_SHAPEDIM(opName, "sample_count", std::to_string(sampleCountDims).c_str(),
                                             std::to_string(SAMPLE_COUNT_SHAPE_SIZE).c_str()),
                return false);

    sampleCountDim0_ = sampleCountShape_.GetDim(0);

    OP_CHECK_IF(
        (sampleCountDim0_ <= 0),
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "sample_count", Ops::Base::ToString(sampleCountShape_).c_str(),
                                              "Input sample_count cannot be an empty tensor"),
        return false);

    return true;
}

bool SyncBatchNormGatherStatsTiling::MeanShapeCheck()
{
    auto meanDesc = context_->GetInputDesc(INPUT_IDX_MEAN);
    OP_CHECK_NULL_WITH_CONTEXT(context_, meanDesc);
    meanDType_ = meanDesc->GetDataType();
    OP_CHECK_IF((meanDType_ != ge::DT_FLOAT16 && meanDType_ != ge::DT_FLOAT),
                OP_LOGE_FOR_INVALID_DTYPE(opName, "mean", ge::TypeUtils::DataTypeToSerialString(meanDType_).c_str(),
                                          "float16 and float"),
                return false);

    auto meanStorageShape = context_->GetInputShape(INPUT_IDX_MEAN);
    OP_CHECK_NULL_WITH_CONTEXT(context_, meanStorageShape);
    meanShape_ = meanStorageShape->GetStorageShape();
    auto meanDims = meanShape_.GetDimNum();
    OP_CHECK_IF((static_cast<uint16_t>(meanDims) != MEAN_SHAPE_SIZE),
                OP_LOGE_FOR_INVALID_SHAPEDIM(opName, "mean", std::to_string(meanDims).c_str(),
                                             std::to_string(MEAN_SHAPE_SIZE).c_str()),
                return false);

    meanDim0_ = meanShape_.GetDim(0);

    OP_CHECK_IF((meanDim0_ <= 0),
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "mean", Ops::Base::ToString(meanShape_).c_str(),
                                                      "Input mean cannot be an empty tensor"),
                return false);

    return true;
}

bool SyncBatchNormGatherStatsTiling::VarShapeCheck()
{
    auto varDesc = context_->GetInputDesc(INPUT_IDX_VAR);
    OP_CHECK_NULL_WITH_CONTEXT(context_, varDesc);
    varDType_ = varDesc->GetDataType();
    OP_CHECK_IF((varDType_ != ge::DT_FLOAT16 && varDType_ != ge::DT_FLOAT),
                OP_LOGE_FOR_INVALID_DTYPE(opName, "variance", ge::TypeUtils::DataTypeToSerialString(varDType_).c_str(),
                                          "float16 and float"),
                return false);

    auto varStorageShape = context_->GetInputShape(INPUT_IDX_VAR);
    OP_CHECK_NULL_WITH_CONTEXT(context_, varStorageShape);
    varShape_ = varStorageShape->GetStorageShape();
    auto varDims = varShape_.GetDimNum();
    OP_CHECK_IF((static_cast<uint16_t>(varDims) != VAR_SHAPE_SIZE),
                OP_LOGE_FOR_INVALID_SHAPEDIM(opName, "variance", std::to_string(varDims).c_str(),
                                             std::to_string(VAR_SHAPE_SIZE).c_str()),
                return false);

    varDim0_ = varShape_.GetDim(0);

    OP_CHECK_IF((varDim0_ <= 0),
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "variance", Ops::Base::ToString(varShape_).c_str(),
                                                      "Input variance cannot be an empty tensor"),
                return false);

    return true;
}

bool SyncBatchNormGatherStatsTiling::BatchMeanCheck()
{
    auto batchMeanDesc = context_->GetOutputDesc(INPUT_IDX_TOTAL_SUM);
    OP_CHECK_NULL_WITH_CONTEXT(context_, batchMeanDesc);
    batchMeanDType_ = batchMeanDesc->GetDataType();
    OP_CHECK_IF(
        (batchMeanDType_ != ge::DT_FLOAT16 && batchMeanDType_ != ge::DT_FLOAT),
        OP_LOGE_FOR_INVALID_DTYPE(opName, "batch_mean", ge::TypeUtils::DataTypeToSerialString(batchMeanDType_).c_str(),
                                  "float16 and float"),
        return false);

    auto batchMeanStorageShape = context_->GetOutputShape(INPUT_IDX_TOTAL_SUM);
    OP_CHECK_NULL_WITH_CONTEXT(context_, batchMeanStorageShape);
    batchMeanShape_ = batchMeanStorageShape->GetStorageShape();
    auto batchMeanDims = batchMeanShape_.GetDimNum();
    OP_CHECK_IF((static_cast<uint16_t>(batchMeanDims) != MEAN_SHAPE_SIZE),
                OP_LOGE_FOR_INVALID_SHAPEDIM(opName, "batch_mean", std::to_string(batchMeanDims).c_str(),
                                             std::to_string(MEAN_SHAPE_SIZE).c_str()),
                return false);

    batchMeanDim0_ = batchMeanShape_.GetDim(0);

    OP_CHECK_IF(
        (batchMeanDim0_ <= 0),
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "batch_mean", Ops::Base::ToString(batchMeanShape_).c_str(),
                                              "Output batch_mean cannot be an empty tensor"),
        return false);

    return true;
}

bool SyncBatchNormGatherStatsTiling::BatchInvstdCheck()
{
    auto batchInvStdDesc = context_->GetOutputDesc(INPUT_IDX_TOTAL_SQUARE_SUM);
    OP_CHECK_NULL_WITH_CONTEXT(context_, batchInvStdDesc);
    batchInvStdDType_ = batchInvStdDesc->GetDataType();
    OP_CHECK_IF((batchInvStdDType_ != ge::DT_FLOAT16 && batchInvStdDType_ != ge::DT_FLOAT),
                OP_LOGE_FOR_INVALID_DTYPE(opName, "batch_invstd",
                                          ge::TypeUtils::DataTypeToSerialString(batchInvStdDType_).c_str(),
                                          "float16 and float"),
                return false);

    auto batchInvStdStorageShape = context_->GetOutputShape(INPUT_IDX_TOTAL_SQUARE_SUM);
    OP_CHECK_NULL_WITH_CONTEXT(context_, batchInvStdStorageShape);
    batchInvStdShape_ = batchInvStdStorageShape->GetStorageShape();
    auto batchInvStdDims = batchInvStdShape_.GetDimNum();
    OP_CHECK_IF((static_cast<uint16_t>(batchInvStdDims) != MEAN_SHAPE_SIZE),
                OP_LOGE_FOR_INVALID_SHAPEDIM(opName, "batch_invstd", std::to_string(batchInvStdDims).c_str(),
                                             std::to_string(MEAN_SHAPE_SIZE).c_str()),
                return false);

    batchInvStdDim0_ = batchInvStdShape_.GetDim(0);

    OP_CHECK_IF(
        (batchInvStdDim0_ <= 0),
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "batch_invstd", Ops::Base::ToString(batchInvStdShape_).c_str(),
                                              "Output batch_invstd cannot be an empty tensor"),
        return false);

    return true;
}

bool SyncBatchNormGatherStatsTiling::RunningMeanCheck()
{
    auto runningMeanDesc = context_->GetOutputDesc(INPUT_IDX_SAMPLE_COUNT);
    OP_CHECK_NULL_WITH_CONTEXT(context_, runningMeanDesc);
    runningMeanDType_ = runningMeanDesc->GetDataType();
    OP_CHECK_IF(
        (runningMeanDType_ != ge::DT_FLOAT16 && runningMeanDType_ != ge::DT_FLOAT),
        OP_LOGE_FOR_INVALID_DTYPE(opName, "mean", ge::TypeUtils::DataTypeToSerialString(runningMeanDType_).c_str(),
                                  "float16 and float"),
        return false);

    auto runningMeanStorageShape = context_->GetOutputShape(INPUT_IDX_SAMPLE_COUNT);
    OP_CHECK_NULL_WITH_CONTEXT(context_, runningMeanStorageShape);
    runningMeanShape_ = runningMeanStorageShape->GetStorageShape();
    auto runningMeanDims = runningMeanShape_.GetDimNum();
    OP_CHECK_IF((static_cast<uint16_t>(runningMeanDims) != MEAN_SHAPE_SIZE),
                OP_LOGE_FOR_INVALID_SHAPEDIM(opName, "mean", std::to_string(runningMeanDims).c_str(),
                                             std::to_string(MEAN_SHAPE_SIZE).c_str()),
                return false);

    runningMeanDim0_ = runningMeanShape_.GetDim(0);

    OP_CHECK_IF((runningMeanDim0_ <= 0),
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "mean", Ops::Base::ToString(runningMeanShape_).c_str(),
                                                      "Output mean cannot be an empty tensor"),
                return false);

    return true;
}

bool SyncBatchNormGatherStatsTiling::RunningVarCheck()
{
    auto runningVarDesc = context_->GetOutputDesc(INPUT_IDX_MEAN);
    OP_CHECK_NULL_WITH_CONTEXT(context_, runningVarDesc);
    runningVarDType_ = runningVarDesc->GetDataType();
    OP_CHECK_IF(
        (runningVarDType_ != ge::DT_FLOAT16 && runningVarDType_ != ge::DT_FLOAT),
        OP_LOGE_FOR_INVALID_DTYPE(opName, "variance", ge::TypeUtils::DataTypeToSerialString(runningVarDType_).c_str(),
                                  "float16 and float"),
        return false);

    auto runningVarStorageShape = context_->GetOutputShape(INPUT_IDX_MEAN);
    OP_CHECK_NULL_WITH_CONTEXT(context_, runningVarStorageShape);
    runningVarShape_ = runningVarStorageShape->GetStorageShape();
    auto runningVarDims = runningVarShape_.GetDimNum();
    OP_CHECK_IF((static_cast<uint16_t>(runningVarDims) != MEAN_SHAPE_SIZE),
                OP_LOGE_FOR_INVALID_SHAPEDIM(opName, "variance", std::to_string(runningVarDims).c_str(),
                                             std::to_string(MEAN_SHAPE_SIZE).c_str()),
                return false);

    runningVarDim0_ = runningVarShape_.GetDim(0);

    OP_CHECK_IF((runningVarDim0_ <= 0),
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "variance", Ops::Base::ToString(runningVarShape_).c_str(),
                                                      "Output variance cannot be an empty tensor"),
                return false);

    return true;
}

// Validate input tensor shapes
bool SyncBatchNormGatherStatsTiling::ValidateInputShapes()
{
    if (!TotalSumShapeCheck()) {
        return false;
    }
    if (!TotalSquareSumShapeCheck()) {
        return false;
    }
    if (!SampleCountShapeCheck()) {
        return false;
    }
    if (!MeanShapeCheck()) {
        return false;
    }
    if (!VarShapeCheck()) {
        return false;
    }
    return true;
}

// Validate output tensor shapes
bool SyncBatchNormGatherStatsTiling::ValidateOutputShapes()
{
    if (!BatchMeanCheck()) {
        return false;
    }
    if (!BatchInvstdCheck()) {
        return false;
    }
    if (!RunningMeanCheck()) {
        return false;
    }
    if (!RunningVarCheck()) {
        return false;
    }
    return true;
}

// Get attributes
ge::graphStatus SyncBatchNormGatherStatsTiling::GetAttrs()
{
    auto attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    const float* momentum = attrs->GetFloat(INDEX_MOMENTUM);
    momentum_ = (momentum == nullptr) ? DEFAULT_MOMENTUM : *momentum;

    const float* eps = attrs->GetFloat(INDEX_EPS);
    eps_ = (eps == nullptr) ? DEFAULT_EPS : *eps;
    return ge::GRAPH_SUCCESS;
}

// Validate input dtype consistency
bool SyncBatchNormGatherStatsTiling::ValidateInputDtypes()
{
    if ((totalSumDType_ != totalSquareSumDType_) || (totalSquareSumDType_ != meanDType_) || (meanDType_ != varDType_)) {
        std::string dtypeMsg = ge::TypeUtils::DataTypeToSerialString(totalSumDType_) + ", " +
                               ge::TypeUtils::DataTypeToSerialString(totalSquareSumDType_) + ", " +
                               ge::TypeUtils::DataTypeToSerialString(meanDType_) + " and " +
                               ge::TypeUtils::DataTypeToSerialString(varDType_);
        std::string reasonMsg = "The dtypes of input total_sum, total_square_sum, mean and variance must be the same";
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(opName, "total_sum, total_square_sum, mean and variance",
                                               dtypeMsg.c_str(), reasonMsg.c_str());
        return false;
    }
    return true;
}

// Validate output dtype consistency
bool SyncBatchNormGatherStatsTiling::ValidateOutputDtypes()
{
    if ((batchMeanDType_ != batchInvStdDType_) || (batchMeanDType_ != runningMeanDType_) ||
        (batchMeanDType_ != runningVarDType_) || (batchMeanDType_ != meanDType_)) {
        std::string dtypeMsg = ge::TypeUtils::DataTypeToSerialString(batchMeanDType_) + ", " +
                               ge::TypeUtils::DataTypeToSerialString(batchInvStdDType_) + ", " +
                               ge::TypeUtils::DataTypeToSerialString(runningMeanDType_) + " and " +
                               ge::TypeUtils::DataTypeToSerialString(runningVarDType_);
        std::string reasonMsg = "The dtypes of output batch_mean, batch_invstd, mean and variance must be the same";
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(opName, "batch_mean, batch_invstd, mean and variance", dtypeMsg.c_str(),
                                               reasonMsg.c_str());
        return false;
    }
    return true;
}

// Validate input dimension consistency
bool SyncBatchNormGatherStatsTiling::ValidateInputDimensions()
{
    if ((totalSumDim0_ != totalSquareSumDim0_) || (totalSumDim0_ != sampleCountDim0_) ||
        (totalSumDim1_ != totalSquareSumDim1_) || (totalSumDim1_ != meanDim0_) || (totalSumDim1_ != varDim0_)) {
        std::string shapeMsg = Ops::Base::ToString(totalSumShape_) + ", " + Ops::Base::ToString(totalSquareSumShape_) +
                               ", " + Ops::Base::ToString(sampleCountShape_) + ", " + Ops::Base::ToString(meanShape_) +
                               " and " + Ops::Base::ToString(varShape_);
        std::string
            reasonMsg = "The first dimension of total_sum, total_square_sum and sample_count must be the same, "
                        "and the second dimension of total_sum, total_square_sum, mean and variance must be the same";
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(opName, "total_sum, total_square_sum, sample_count, mean and variance",
                                               shapeMsg.c_str(), reasonMsg.c_str());
        return false;
    }
    return true;
}

// Validate output dimension consistency
bool SyncBatchNormGatherStatsTiling::ValidateOutputDimensions()
{
    if ((batchMeanDim0_ != batchInvStdDim0_) || (batchMeanDim0_ != runningMeanDim0_) ||
        (batchMeanDim0_ != runningVarDim0_) || (batchMeanDim0_ != meanDim0_)) {
        std::string shapeMsg = Ops::Base::ToString(batchMeanShape_) + ", " + Ops::Base::ToString(batchInvStdShape_) +
                               ", " + Ops::Base::ToString(runningMeanShape_) + " and " +
                               Ops::Base::ToString(runningVarShape_);
        std::string reasonMsg = "The first dimension of batch_mean, batch_invstd, mean and variance must be the same";
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(opName, "batch_mean, batch_invstd, mean and variance", shapeMsg.c_str(),
                                               reasonMsg.c_str());
        return false;
    }
    return true;
}

ge::graphStatus SyncBatchNormGatherStatsTiling::GetShapeAttrsInfo()
{
    // 1. Validate input shapes
    if (!ValidateInputShapes()) {
        return ge::GRAPH_FAILED;
    }

    // 2. Validate output shapes
    if (!ValidateOutputShapes()) {
        return ge::GRAPH_FAILED;
    }

    // 3. Get attributes
    if (GetAttrs() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // 4. Validate input dtype consistency
    if (!ValidateInputDtypes()) {
        return ge::GRAPH_FAILED;
    }

    // 5. Validate output dtype consistency
    if (!ValidateOutputDtypes()) {
        return ge::GRAPH_FAILED;
    }

    // 6. Validate input dimension consistency
    if (!ValidateInputDimensions()) {
        return ge::GRAPH_FAILED;
    }

    // 7. Validate output dimension consistency
    if (!ValidateOutputDimensions()) {
        return ge::GRAPH_FAILED;
    }

    // 8. Set output length
    nLen = totalSumDim0_;
    cLen = totalSumDim1_;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SyncBatchNormGatherStatsTiling::GetPlatformInfo()
{
    auto compileInfo = reinterpret_cast<const SyncBatchNormGatherStatsCompileInfo*>(context_->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(context_, compileInfo);
    coreNum_ = compileInfo->coreNum;
    socIs310P_ = compileInfo->socIs310P;
    ubSize_ = compileInfo->ubSize;
    blockSize_ = compileInfo->blockSize;

    return ge::GRAPH_SUCCESS;
}

bool SyncBatchNormGatherStatsTiling::IsCapable() { return true; }

int64_t SyncBatchNormGatherStatsTiling::FindNearestPower2(const int64_t value)
{
    if (value <= CONST_ONE) {
        return CONST_ZERO;
    } else if (value <= CONST_TWO) {
        return CONST_ONE;
    } else if (value <= CONST_FOUR) {
        return CONST_TWO;
    } else {
        const int64_t num = value - CONST_ONE;
        const int64_t pow = CONST_SIXTY_THREE - __builtin_clzl(num);
        return (CONST_ONE << pow);
    }
}

int64_t SyncBatchNormGatherStatsTiling::GetCacheID(const int64_t idx)
{
    return __builtin_popcountll(idx ^ (idx + CONST_ONE)) - CONST_ONE;
}

ge::graphStatus SyncBatchNormGatherStatsTiling::DoNNotFullLoadTiling()
{
    OP_LOGD(opName, "DoNNotFullLoadTiling");
    const uint32_t dTypeSize = ge::GetSizeByDataType(meanDType_);
    if (dTypeSize == 0) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context_->GetNodeName(), "mean",
                                              ge::TypeUtils::DataTypeToSerialString(meanDType_).c_str(),
                                              "The dtype size of input parameter mean must be not equal to 0");
        return ge::GRAPH_FAILED;
    }
    int64_t cBlockFactorBase = ALIGN_FACTOR_BASE_BYTE_LEN / dTypeSize;
    int64_t cBlockFactorAlignBase = ALIGN_FACTOR_BASE_BYTE_LEN / dTypeSize;
    int64_t cBlockFactor = Ops::Base::CeilDiv(cLen, coreNum_);
    cBlockFactor = Ops::Base::CeilDiv(cBlockFactor, cBlockFactorAlignBase) * cBlockFactorAlignBase;
    cBlockFactor = std::max(cBlockFactorBase, cBlockFactor);
    blockNum = Ops::Base::CeilDiv(cLen, cBlockFactor);
    int64_t cTileBlockFactor = cLen - (blockNum - 1) * cBlockFactor;
    if (CheckArch20CacheLineInvariant(dTypeSize, cBlockFactor) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    if (cLen <= ALIGN_FACTOR_BASE_BYTE_LEN) {
        ComputeSmallCNNotFullLoad(dTypeSize, cBlockFactor, cTileBlockFactor);
        FillNNotFullLoadTilingData();
        return ge::GRAPH_SUCCESS;
    }
    if (SearchNNotFullLoadTiling(dTypeSize, cBlockFactor, cTileBlockFactor) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    FillNNotFullLoadTilingData();
    return ge::GRAPH_SUCCESS;
}

void SyncBatchNormGatherStatsTiling::ComputeSmallCNNotFullLoad(uint32_t dTypeSize, int64_t cBlockFactor,
                                                               int64_t cTileBlockFactor)
{
    cTileNum_ = cBlockFactor;
    nTileNum_ = (dTypeSize == CONST_FOUR) ? CONST_FIVE_HUNDRED_TWELVE : CONST_ONE_HUNDRED_TWENTY_EIGHT;
    const int64_t nLoop = nLen / nTileNum_;
    const int64_t nTotalLoop = Ops::Base::CeilDiv(nLen, nTileNum_);
    basicBlockLoop_ = FindNearestPower2(nTotalLoop);
    mainFoldCount_ = nLoop - basicBlockLoop_;
    nTail_ = nLen - nLoop * nTileNum_;
    cacheBufferCount_ = CONST_ONE;
    resultCacheID_ = CONST_ZERO;
    if (basicBlockLoop_ != 0) {
        cacheBufferCount_ = CONST_SIXTY_FOUR - __builtin_clzl(basicBlockLoop_);
        resultCacheID_ = GetCacheID(basicBlockLoop_ - 1);
    }
    cLoopMain_ = CONST_ONE;
    cTailMain_ = cBlockFactor;
    cLoopTail_ = CONST_ONE;
    cTailTail_ = cTileBlockFactor;
}

ge::graphStatus SyncBatchNormGatherStatsTiling::SearchNNotFullLoadTiling(uint32_t dTypeSize, int64_t cBlockFactor,
                                                                         int64_t cTileBlockFactor)
{
    if (dTypeSize == 0) {
        return ge::GRAPH_FAILED;
    }
    // cFactor 的对齐粒度。DataCopyPad 只要求 blockLen(=cFactor*dsize) 按 32B 对齐，即 cFactor 是
    // (32/dsize) 的倍数即可。原先按 512B(fp32) / 128B(fp16) 对齐过于保守：C=131072/fp32/nTileNum=16
    // 下 UB 算得的 cFactor 是 1116，对齐到 128 后掉到 1024 —— 92 个元素、约 8% 的 UB 被白白丢掉
    // (实测 UB 利用率仅 91.8%)。按 32B 对齐后利用率回到 99% 以上。
    int64_t cTileNumBase = BLOCK_BYTE_SIZE / dTypeSize;
    if (cTileNumBase > cBlockFactor) {
        cTileNumBase = cBlockFactor;
    }

    std::vector<int64_t> nTileNumList = {64, 128, 256, 512};
    for (size_t idx = 0; idx < nTileNumList.size(); ++idx) {
        if (!TrySearchNTileNum(nTileNumList[idx], idx == 0, dTypeSize, cTileNumBase, cBlockFactor, cTileBlockFactor)) {
            break;
        }
    }

    OP_CHECK_IF((cTileNum_ <= 0), OP_LOGE(opName, "The axis of C can not be Tiled"), return ge::GRAPH_FAILED);

    // 大 C 带宽优化。
    //
    // kernel 的主搬运是 DataCopyPad(blockCount=currentN, blockLen=cFactor*dsize,
    // srcStride=(cLen-cFactor)*dsize)，每行只连续搬 blockLen 字节就要跳过一个 C 行距。
    // 上面的搜索按 nTileNum 递增取值，nTileNum 越大 UB 里留给 C 的空间越小：C=131072/fp32
    // 实测选到 nTileNum=64 / cFactor=128，即每行仅连续搬 512B 后跳过约 512KB。msprof 实测
    // 该形态下单核 GM->UB 带宽约 22 GB/s，而内置 TBE 在同 shape 下可达 26 GB/s（总带宽
    // 1255 GB/s vs 我方 694 GB/s），差距即源于连续段太短。
    //
    // ProcessOneCTile 的累加器常驻 UB，N 方向分多少批都不改变归约结果，因此可以反向用
    // nTileNum 换 cFactor：nTileNum 减小 -> UB 里 C 的份额变大 -> blockLen 变长。
    //
    // 仅在 cLoopMain_ > 1（每核的 C 需要多轮 UB 循环，即真正的大 C 场景）时启用。
    // cLoopMain_ == 1 时 C 一轮就装得下，blockLen 已等于整段 C，无可优化，tiling 保持不变——
    // 这正好把小 C / 大 N（我方相对 TBE 有 1.5-6.9 倍优势的区间）完全隔离在改动之外。
    // 大 C 带宽优化。
    //
    // 主搬运是 DataCopyPad(blockCount=currentN, blockLen=cFactor*dsize,
    // srcStride=(cLen-cFactor)*dsize)：每行只连续搬 blockLen 字节，就要跳过一整个 C 行距。
    // 上面的搜索按 nTileNum 递增取值并停在 64，此时 UB 留给 C 的份额很小（C=131072/fp32 实测
    // cFactor=128，即每行仅连续搬 512B 后跳过约 512KB）。msprof 实测该形态单核 GM->UB 带宽
    // 约 22 GB/s，而内置 TBE 同 shape 下可达 26 GB/s（总带宽 1255 vs 694 GB/s）。
    //
    // ProcessOneCTile 的累加器常驻 UB，N 分多少批都不改变归约结果，所以可以反向用 nTileNum
    // 换 cFactor。但 nTileNum 不是越小越好——它同时决定每次 DataCopyPad 搬多少行，压得太小会
    // 让单次搬运量塌陷、调用次数暴涨，固定开销反噬带宽收益（实测 fp16/C=16384 上 nTileNum=8
    // 比 64 慢 2.4 倍）。最优点必须实测，且 fp32 与 fp16 的最优点并不相同。
    //
    // 910B 真机扫参（耗时 us，粗体为各行最优）：
    //   fp32  nTileNum:        8       16       32    64(原)      128
    //     C=131072 N=128    184.9   *170.9*   173.4    181.4     176.4
    //     C=16384  N=1024   211.2   *145.9*   149.2    171.4     163.1
    //     C=131072 N=4096  3791.6   3798.5   4338.7   5709.2    5622.7
    //   fp16  nTileNum:        8       16       32    64(原)      128
    //     C=16384  N=256     71.8     41.8     34.2    *29.7*     33.3
    //     C=16384  N=2048   365.6    218.0   *205.9*   206.7     233.5
    //     C=131072 N=8192 *4409.2*  4862.8   5893.5   9619.7   13459.5
    //
    // ⚠️ 上表是在【UB 预算修正之前】扫的。修正 UB 高估（见 TrySearchNTileNum）后 cFactor 翻倍，
    // 权衡点随之移动，必须重扫（拿旧最优套新预算是错的）：
    //   修正后 nTileNum:      8       16       32       64
    //     fp32 C=131072 N=1024   860    *856*     903      981
    //     fp32 C=16384  N=1024   215     148    *122*     139
    //     fp16 C=131072 N=1024   559     551    *526*     601
    // => fp32 仍取 16；fp16 的最优点从 8 移到 32。
    //
    // 上述表只覆盖 nTileNum>=8 的通用 RA 路径。fp32 当前另走 nTileNum=1 专用分支：逐 N 行
    // 直接 Add，既去掉 RA 又扩大连续 C block。若 nTileNum=16 仍能完整容纳每核 C block，
    // 则改用 16 行 micro-group：一次 DataCopyPad 搬入 16 行，再按原 N 顺序逐行 Add；
    // 否则回退 nTileNum=1，保留最长连续 C block。fp16 仍按表中修正后最优点取 32。
    const int64_t bigCNTileNum = (dTypeSize == CONST_FOUR) ? BIG_C_N_TILE_NUM_B32 : BIG_C_N_TILE_NUM_B16;
    const int64_t minCLoopToApply = (dTypeSize == CONST_FOUR) ? BIG_C_MIN_CLOOP_B32 : BIG_C_MIN_CLOOP_B16;
    if (cLoopMain_ >= minCLoopToApply) {
        const int64_t baselineCTile = cTileNum_;
        const int64_t baselineNTile = nTileNum_;
        bool searchOk = false;
        if (dTypeSize == CONST_FOUR) {
            searchOk = TrySearchNTileNum(bigCNTileNum, true, dTypeSize, cTileNumBase, cBlockFactor, cTileBlockFactor);
            // 16 行 micro-group 只能用于 C block 完整驻留的 case；否则保留 nFactor=1 的长连续 C block。
            if (!searchOk || cTileNum_ < cBlockFactor) {
                searchOk = TrySearchNTileNum(CONST_ONE, true, dTypeSize, cTileNumBase, cBlockFactor, cTileBlockFactor);
            }
        } else {
            searchOk = TrySearchNTileNum(bigCNTileNum, true, dTypeSize, cTileNumBase, cBlockFactor, cTileBlockFactor);
        }
        if (!searchOk) {
            TrySearchNTileNum(baselineNTile, true, dTypeSize, cTileNumBase, cBlockFactor, cTileBlockFactor);
        }
        OP_LOGD(opName, "big-C bandwidth tiling: cFactor %ld -> %ld, nFactor %ld -> %ld, blockLen %ld -> %ld B",
                baselineCTile, cTileNum_, baselineNTile, nTileNum_, baselineCTile * dTypeSize, cTileNum_ * dTypeSize);
    }

    OP_CHECK_IF((cTileNum_ <= 0), OP_LOGE(opName, "The axis of C can not be Tiled"), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

bool SyncBatchNormGatherStatsTiling::TrySearchNTileNum(int64_t nTileNum, bool isFirst, uint32_t dTypeSize,
                                                       int64_t cTileNumBase, int64_t cBlockFactor,
                                                       int64_t cTileBlockFactor)
{
    if (dTypeSize == 0 || cTileNumBase == 0 || nTileNum == 0) {
        return false;
    }
    int64_t nLoop = nLen / nTileNum;
    int64_t nTotalLoop = Ops::Base::CeilDiv(nLen, nTileNum);
    int64_t nTail = nLen - nLoop * nTileNum;
    int64_t basicBlockLoop = FindNearestPower2(nTotalLoop);
    int64_t mainFoldCount = nLoop - basicBlockLoop;
    int64_t cacheBufferCount = CONST_ONE;
    int32_t resultCacheID = CONST_ZERO;
    if (basicBlockLoop != 0) {
        cacheBufferCount = CONST_SIXTY_FOUR - __builtin_clzl(basicBlockLoop);
        resultCacheID = GetCacheID(basicBlockLoop - 1);
    }

    int64_t cTileNum = 0;
    // UB 预算必须与 kernel 的 InitBuffers 逐项对应。此处原先沿用的是 arch35 那套实现的公式，
    // 与本 kernel 对不上：它按每个 C 元素 16*nTileNum 字节估算（fp32），并为 cacheBufferCount
    // 预留空间——而本 kernel 的 InitBuffers 里既没有任何 cache buffer，与 nTileNum 相关的也只有
    // sumQueue + squareSumQueue 两个（各 nTileNum*cAlign*sizeof(T)）。结果是 UB 需求被高估约
    // 1.8 倍（fp32），cFactor 被压小一半，blockLen 随之减半。
    //
    // 按 InitBuffers 逐项重算每个 C 元素占用的 UB 字节：
    //   共有（两种 dtype 都有）：
    //     runningMeanQueue + runningVarQueue        2 * sizeof(T)
    //     outQueue                                  OUT_QUEUE_DEPTH(4) * sizeof(T)
    //     sumAcc/squareAcc/runningMean/runningVar/tmp1/tmp2（均 fp32）  6 * 4 = 24
    //   fp32：sumQueue + squareSumQueue             2 * nTileNum * 4 = 8 * nTileNum
    //         => 8*nTileNum + 2*4 + 4*4 + 24 = 8*nTileNum + 48
    //   fp16：sumQueue + squareSumQueue             2 * nTileNum * 2 = 4 * nTileNum
    //         sumCastBuf + squareSumCastBuf（fp32） 2 * nTileNum * 4 = 8 * nTileNum
    //         => 12*nTileNum + 2*2 + 4*2 + 24 = 12*nTileNum + 36
    // 分子：ubSize 减去 UBSIZE_RSV 与 sampleCountQueue(4*nAlign)，再留一个 blockSize_ 的安全余量。
    // fp32 大 C 的 nFactor=1 只约束 sum/square 数据通路；sample count 仍按较大块搬运，
    // 避免 N=512 时退化为 512 次 4B DataCopyPad。kernel 的 InitBuffers/ReduceSampleCount
    // 使用同一规则，UB 预算必须按 countTileNum 而非 nTileNum 扣除。
    int64_t countTileNum = nTileNum;
    if (dTypeSize == CONST_FOUR && (nTileNum == CONST_ONE || nTileNum == BIG_C_N_TILE_NUM_B32)) {
        countTileNum = std::min(nLen, SAMPLE_COUNT_TILE_NUM_B32);
    }
    const int64_t nAlignCount = Ops::Base::CeilDiv(countTileNum, static_cast<int64_t>(BLOCK_BYTE_SIZE / CONST_FOUR)) *
                                (BLOCK_BYTE_SIZE / CONST_FOUR);
    const int64_t ubAvail = ubSize_ - UBSIZE_RSV - nAlignCount * CONST_FOUR - blockSize_;
    if (dTypeSize == CONST_FOUR) {
        cTileNum = ubAvail / (UB_PER_C_NTILE_B32 * nTileNum + UB_PER_C_CONST_B32);
    } else if (dTypeSize == CONST_TWO) {
        cTileNum = ubAvail / (UB_PER_C_NTILE_B16 * nTileNum + UB_PER_C_CONST_B16);
    }
    cTileNum = cTileNum / cTileNumBase * cTileNumBase;

    // cFactor 不得超过每核实际要处理的 C 长度：kernel 的 InitBuffers 按 cFactor 分配 UB，
    // 若 cFactor 远大于 cBlockFactor（微小 C 的 case 上 cBlockFactor 可能只有 1），就会为一个
    // 只有几个元素的 C 段分配上千元素的 buffer，白白付出分配与初始化开销。
    // 修正 UB 预算高估之前 cTileNum 一直偏小，这个缺陷未被暴露；预算改准后必须显式 clamp，
    // 否则 C=1..3 的 case 会慢 2-3 倍（实测 A02/A03/A16/A17 的 TBE/custom 从 1.3-1.8 掉到 0.49-0.70）。
    cTileNum = std::min(cTileNum, cBlockFactor);

    if ((cTileNum <= cBlockFactor && !isFirst) || cTileNum <= 0) {
        return false;
    }

    cTileNum_ = cTileNum;
    // nFactor 同样不得超过实际的 N：InitBuffers 按 nFactor 分配 sumQueue/squareSumQueue
    // （nFactor * cAlign 个元素），N=1 的 case 若拿到 nFactor=64 就会为一行数据分配 64 行的
    // buffer。C 侧的 clamp 见上面；这里是 N 侧的同一个问题（实测 A02(fp16,N=1,C=1) 的
    // TBE/custom 因此从 1.504 掉到 0.60）。
    nTileNum_ = std::min(nTileNum, nLen);
    basicBlockLoop_ = basicBlockLoop;
    mainFoldCount_ = mainFoldCount;
    nTail_ = nTail;
    cacheBufferCount_ = cacheBufferCount;
    resultCacheID_ = resultCacheID;
    cLoopMain_ = Ops::Base::CeilDiv(cBlockFactor, cTileNum);
    cTailMain_ = cBlockFactor - (cLoopMain_ - 1) * cTileNum;
    cLoopTail_ = Ops::Base::CeilDiv(cTileBlockFactor, cTileNum);
    cTailTail_ = cTileBlockFactor - (cLoopTail_ - 1) * cTileNum;
    return true;
}

void SyncBatchNormGatherStatsTiling::FillNNotFullLoadTilingData()
{
    auto* tilingData = context_->GetTilingData<SyncBatchNormGatherStatsNNotFullLoadTilingData>();
    tilingData->blockDim = blockNum;
    tilingData->cLen = cLen;
    tilingData->cFactor = cTileNum_;
    tilingData->cLoopMainBlock = cLoopMain_;
    tilingData->cTileMainBlock = cTailMain_;
    tilingData->cLoopTailBlock = cLoopTail_;
    tilingData->cTailTailBlock = cTailTail_;
    tilingData->nFactor = nTileNum_;
    tilingData->nLoop = basicBlockLoop_;
    tilingData->nMainFoldCount = mainFoldCount_;
    tilingData->nTail = nTail_;
    tilingData->cacheBufferCount = cacheBufferCount_;
    tilingData->resultCacheId = resultCacheID_;
    tilingData->momentum = momentum_;
    tilingData->eps = eps_;
}

ge::graphStatus SyncBatchNormGatherStatsTiling::DoOpTiling()
{
    OP_LOGI("SyncBatchNormGatherStatsTiling::DoOpTiling start");

    const uint32_t dTypeSize = ge::GetSizeByDataType(meanDType_);

    if (dTypeSize == 0) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context_->GetNodeName(), "mean",
                                              ge::TypeUtils::DataTypeToSerialString(meanDType_).c_str(),
                                              "The dtype size of input parameter mean must be not equal to 0");
        return ge::GRAPH_FAILED;
    }

    if (dTypeSize == FLOAT_DTYPE_SIZE) {
        cTileNum_ = ((ubSize_ - UBSIZE_RSV) / dTypeSize - CACL_UBSIZE_SAMPLE_COUNT_TYPE32 * nLen) /
                    (INPUT_SIZE_TYPE32 + BIG_INPUT_SIZE_TYPE32 * nLen);
    } else {
        cTileNum_ = ((ubSize_ - UBSIZE_RSV) / dTypeSize - CACL_UBSIZE_SAMPLE_COUNT_TYPE16 * nLen) /
                    (INPUT_SIZE_TYPE16 + BIG_INPUT_SIZE_TYPE16 * nLen);
    }
    cTileNum_ = cTileNum_ / (ALIGN_DIM_LEN_LINE / dTypeSize) * (ALIGN_DIM_LEN_LINE / dTypeSize);

    if (cTileNum_ <= 0 || cTileNum_ * dTypeSize < ALIGN_FACTOR_BASE_BYTE_LEN) {
        cTileNum_ = 0;
        return DoNNotFullLoadTiling();
    }

    ubOuter = (cLen + cTileNum_ - 1) / cTileNum_;
    ubTail = cLen % cTileNum_;
    ubTail = (ubTail == 0) ? cTileNum_ : ubTail;
    blockFormer = (ubOuter + coreNum_ - 1) / coreNum_;
    // On 910B, full-load is only useful while each core owns a single C tile. Once a core needs multiple tiles,
    // keeping the whole N dimension resident shortens every contiguous C burst and repeats the matrix reduction.
    // Reuse the fp32 C-first streaming path in that case: it trades N residency for one long C block per core,
    // uses nFactor=1 to bypass matrix RA, and leaves single-loop/small-C full-load cases unchanged.
    if (!socIs310P_ && dTypeSize == FLOAT_DTYPE_SIZE && blockFormer > 1) {
        return DoNNotFullLoadTiling();
    }
    blockTail = ubOuter % blockFormer;
    blockTail = (blockTail == 0) ? blockFormer : blockTail;
    blockNum = (ubOuter + blockFormer - 1) / blockFormer;
    RebalanceBlocksForHalfCore(dTypeSize);
    AlignPerCoreToCacheLine(dTypeSize);

    if (CheckArch20CacheLineInvariant(dTypeSize, cTileNum_) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    /* tilingData信息赋值 */
    SetTilingDataInfo();

    return ge::GRAPH_SUCCESS;
}

void SyncBatchNormGatherStatsTiling::SetTilingDataInfo()
{
    auto* tilingData = context_->GetTilingData<SyncBatchNormGatherStatsTilingData>();
    tilingData->blockDim = blockNum;
    tilingData->blockFormer = blockFormer;
    tilingData->blockTail = blockTail;
    tilingData->nLen = nLen;
    tilingData->cLen = cLen;
    tilingData->ubFormer = cTileNum_;
    tilingData->ubTail = ubTail;
    tilingData->momentum = momentum_;
    tilingData->eps = eps_;
}

// ascend310p 的 arch20 标量 kernel 要求：多核时每个核分到的 C 切片必须 >= 一条 GM data cache line(64B)，
// 否则多核回写会互相覆盖、输出出现 0。这里把该不变量显式断言出来，避免后人误调 PER_CORE_MIN_C_BYTE。
// 910B 走 DataCopyPad 向量路径，不经 data cache，不受此约束。
ge::graphStatus SyncBatchNormGatherStatsTiling::CheckArch20CacheLineInvariant(uint32_t dTypeSize,
                                                                              int64_t perCoreCNum) const
{
    if (!socIs310P_ || blockNum <= 1) {
        return ge::GRAPH_SUCCESS;
    }
    const int64_t perCoreBytes = perCoreCNum * static_cast<int64_t>(dTypeSize);
    OP_CHECK_IF(perCoreBytes < static_cast<int64_t>(PER_CORE_MIN_C_BYTE),
                OP_LOGE(context_->GetNodeName(),
                        "ascend310p requires at least %d bytes of C per core when blockDim > 1, but got %ld "
                        "bytes (blockDim=%u). The arch20 scalar kernel writes GM through the data cache and "
                        "flushes whole cache lines, so smaller slices lose stores.",
                        static_cast<int>(PER_CORE_MIN_C_BYTE), perCoreBytes, blockNum),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(perCoreBytes % static_cast<int64_t>(PER_CORE_MIN_C_BYTE) != 0,
                OP_LOGE(context_->GetNodeName(),
                        "ascend310p requires the per-core C slice to be a multiple of %d bytes (one GM data "
                        "cache line) when blockDim > 1, but got %ld bytes (blockDim=%u). Otherwise two cores "
                        "share a cache line and their whole-line write-backs overwrite each other.",
                        static_cast<int>(PER_CORE_MIN_C_BYTE), perCoreBytes, blockNum),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// ascend310p 结构性加固：把每核分到的 C 切片对齐成 PER_CORE_MIN_C_BYTE(64) 的整数倍。
//
// arch20 标量 kernel 用 SetValue 写 GM、再整条 cache line 回写(dcci)。核 k 的切片起址是 k*cTileNum_，
// 只要 cTileNum_*dTypeSize 不是 64 的整数倍，核 k 与核 k+1 就会共享一条 64B line，两边的整线回写互相覆盖。
// 已实测的判据：损坏 <=> (P % 64 != 0) && (P / 64 * 64 <= S)，其中 P=每核字节、S=kernel 的 flush 步长。
// 「每核 >= 64B」只是把 P=96 这类 shape 的裕度压到 32 字节工作量（靠时序侥幸），并非结构安全；
// 让 P % 64 == 0 才能彻底消灭共享 line，使正确性与 S 解耦。
//
// 向下取整：cTileNum_ 只会变小 => UB 占用不会超；clamp 已保证 >= 64B => 取整后仍 >= 64B。
// 代价是分核数变多；310P 无性能要求（任务书 L116-118 只对 Atlas 800T A2 提性能）。
void SyncBatchNormGatherStatsTiling::AlignPerCoreToCacheLine(uint32_t dTypeSize)
{
    if (!socIs310P_ || dTypeSize == 0 || cTileNum_ <= 0) {
        return;
    }
    const int64_t elemsPerLine = static_cast<int64_t>(PER_CORE_MIN_C_BYTE) / dTypeSize;
    if (elemsPerLine <= 0 || cTileNum_ % elemsPerLine == 0) {
        return;
    }
    const int64_t aligned = cTileNum_ / elemsPerLine * elemsPerLine;
    cTileNum_ = (aligned > 0) ? aligned : elemsPerLine;

    // 重算分核参数（与 RebalanceBlocksForHalfCore 末尾一致）
    ubOuter = (cLen + cTileNum_ - 1) / cTileNum_;
    ubTail = cLen % cTileNum_;
    ubTail = (ubTail == 0) ? cTileNum_ : ubTail;
    blockFormer = (ubOuter + coreNum_ - 1) / coreNum_;
    blockTail = ubOuter % blockFormer;
    blockTail = (blockTail == 0) ? blockFormer : blockTail;
    blockNum = (ubOuter + blockFormer - 1) / blockFormer;
}

void SyncBatchNormGatherStatsTiling::RebalanceBlocksForHalfCore(uint32_t dTypeSize)
{
    if (dTypeSize == 0) {
        return;
    }
    int64_t dimPerCore = 0;
    int64_t alignDimPerCore = 0;
    int64_t lowestcTileNum = 0;

    if (static_cast<int64_t>(blockNum) < (coreNum_ / HALF_CORE_NUM)) {
        // 1/2 的coreNum进行分配
        dimPerCore = (cLen + (coreNum_ / HALF_CORE_NUM) - 1) / (coreNum_ / HALF_CORE_NUM);
        // 向上对齐到32Byte，理论上不会超过原来计算的cTileNum_
        alignDimPerCore = ((((dimPerCore * dTypeSize) + ALIGN_DIM_LEN_LINE - 1) / ALIGN_DIM_LEN_LINE) *
                           ALIGN_DIM_LEN_LINE) /
                          dTypeSize;

        // 分到核数一半后每核不足下限元素数时，按下限取；alignDimPerCore 已按 32B 对齐，故下限在对齐上合法
        const int64_t byteLowest = static_cast<int64_t>(PER_CORE_MIN_C_BYTE) / dTypeSize;
        lowestcTileNum = byteLowest;
        if (!socIs310P_) {
            const int64_t tileByByte = std::max(alignDimPerCore, byteLowest);
            const int64_t blockByByte = (cLen + tileByByte - 1) / tileByByte;
            if (blockByByte < MIN_BLOCK_NUM) {
                lowestcTileNum = static_cast<int64_t>(PER_CORE_MIN_C_ELEM);
            }
        }
        if (alignDimPerCore < lowestcTileNum) {
            alignDimPerCore = lowestcTileNum;
        }
        if (alignDimPerCore < cTileNum_) {
            cTileNum_ = alignDimPerCore;
            // 重新计算分核参数
            ubOuter = (cLen + cTileNum_ - 1) / cTileNum_;
            ubTail = cLen % cTileNum_;
            ubTail = (ubTail == 0) ? cTileNum_ : ubTail;
            blockFormer = (ubOuter + coreNum_ - 1) / coreNum_;
            blockTail = ubOuter % blockFormer;
            blockTail = (blockTail == 0) ? blockFormer : blockTail;
            blockNum = (ubOuter + blockFormer - 1) / blockFormer;
        }
    }
}

ge::graphStatus SyncBatchNormGatherStatsTiling::DoLibApiTiling() { return ge::GRAPH_SUCCESS; }

ge::graphStatus SyncBatchNormGatherStatsTiling::GetWorkspaceSize()
{
    workspaceSize_ = DEFAULT_WORKSPACE_SIZE;
    return ge::GRAPH_SUCCESS;
}

void SyncBatchNormGatherStatsTiling::PrintTilingData()
{
    if (nTileNum_ == 0) {
        OP_LOGD(opName, "totalSumDim0_:%ld.\n", totalSumDim0_);
        OP_LOGD(opName, "totalSumDim1_:%ld.\n", totalSumDim1_);
        OP_LOGD(opName, "totalSquareSumDim0_:%ld.\n", totalSquareSumDim0_);
        OP_LOGD(opName, "totalSquareSumDim1_:%ld.\n", totalSquareSumDim1_);
        OP_LOGD(opName, "sampleCountDim0_:%ld.\n", sampleCountDim0_);
        OP_LOGD(opName, "meanDim0_:%ld.\n", meanDim0_);
        OP_LOGD(opName, "varDim0_:%ld.\n", varDim0_);
        OP_LOGD(opName, "momentum_:%f.\n", momentum_);
        OP_LOGD(opName, "eps_:%f.\n", eps_);
        OP_LOGD(opName, "nLen:%ld.\n", nLen);
        OP_LOGD(opName, "cLen:%ld.\n", cLen);
        OP_LOGD(opName, "coreNum_:%ld.\n", coreNum_);
        OP_LOGD(opName, "ubSize_:%ld.\n", ubSize_);
        OP_LOGD(opName, "blockFormer:%ld.\n", blockFormer);
        OP_LOGD(opName, "ubOuter:%ld.\n", ubOuter);
        OP_LOGD(opName, "ubTail:%ld.\n", ubTail);
        OP_LOGD(opName, "blockNum:%ld.\n", blockNum);
        OP_LOGD(opName, "blockTail:%ld.\n", blockTail);
        OP_LOGD(opName, "workspaceSize_:%ld.\n", workspaceSize_);
    }
}

ge::graphStatus SyncBatchNormGatherStatsTiling::PostTiling()
{
    auto workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = workspaceSize_;
    context_->SetTilingKey(GetTilingKey());
    context_->SetBlockDim(blockNum);

    PrintTilingData();
    return ge::GRAPH_SUCCESS;
}

uint64_t SyncBatchNormGatherStatsTiling::GetTilingKey() const
{
    if (nTileNum_ > 0) {
        return TILING_KEY_N_NOT_FULL_LOAD;
    } else {
        return TILING_KEY_N_FULL_LOAD;
    }
}

ge::graphStatus SyncBatchNormGatherStatsTiling::DoTiling()
{
    if (GetShapeAttrsInfo() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (GetPlatformInfo() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (!IsCapable()) {
        return ge::GRAPH_FAILED;
    }
    if (DoOpTiling() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (DoLibApiTiling() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (GetWorkspaceSize() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (PostTiling() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingSyncBatchNormGatherStats(gert::TilingContext* context)
{
    auto compileInfo = reinterpret_cast<const SyncBatchNormGatherStatsCompileInfo*>(context->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);

    SyncBatchNormGatherStatsTiling tilingObj(context);
    return tilingObj.DoTiling();
}

ge::graphStatus SyncBatchNormGatherStatsParse(gert::TilingParseContext* context)
{
    auto compileInfoPtr = context->GetCompiledInfo<SyncBatchNormGatherStatsCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfoPtr);

    OP_LOGD(context, "Enter SyncBatchNormGatherStatsTilingPrepareAscendC");
    auto platformInfo = context->GetPlatformInfo();
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfoPtr->coreNum = ascendcPlatform.GetCoreNumAiv();
    compileInfoPtr->socIs310P = (ascendcPlatform.GetSocVersion() == platform_ascendc::SocVersion::ASCEND310P);
    OP_CHECK_IF((compileInfoPtr->coreNum <= 0), OP_LOGE(context->GetNodeName(), "Get core num failed, coreNum <= 0"),
                return ge::GRAPH_FAILED);

    uint64_t ubSizePlatForm;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
    compileInfoPtr->ubSize = ubSizePlatForm;
    OP_CHECK_IF((compileInfoPtr->ubSize <= 0),
                OP_LOGE(context->GetNodeName(), "ubSize is less than or equal 0. please check"),
                return ge::GRAPH_FAILED);

    compileInfoPtr->blockSize = Ops::Base::GetUbBlockSize(context);
    OP_CHECK_IF((compileInfoPtr->blockSize <= 0),
                OP_LOGE(context->GetNodeName(), "ubBlockSize is less than or equal 0. please check"),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

// register tiling interface of SyncBatchNormGatherStats op.
IMPL_OP_OPTILING(SyncBatchNormGatherStats)
    .Tiling(TilingSyncBatchNormGatherStats)
    .TilingParse<SyncBatchNormGatherStatsCompileInfo>(SyncBatchNormGatherStatsParse);
} // namespace optiling
