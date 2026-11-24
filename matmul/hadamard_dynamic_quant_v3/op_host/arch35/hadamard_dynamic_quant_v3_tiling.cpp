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
 * \file hadamard_dynamic_quant_v3_tiling.cpp
 * \brief HadamardDynamicQuantV3算子arch35 tiling实现
 */
#include "hadamard_dynamic_quant_v3_tiling.h"
#include "error_util.h"
#include "log/log.h"
#include "util/math_util.h"
#include "matmul/common/op_host/op_tiling/debug_tiling.h"
#include "platform/platform_infos_def.h"
#include "platform/soc_spec.h"
#include "register/op_def_registry.h"
#include "op_host/tiling_key.h"
#include "op_host/tiling_templates_registry.h"

namespace {
constexpr uint32_t X_INDEX = 0;
constexpr uint32_t SIGN_H_INDEX = 1;
constexpr uint32_t Y_INDEX = 0;
constexpr uint32_t SCALE_INDEX = 1;
constexpr uint32_t DOUBLE_BUFFER = 2;
constexpr uint32_t MAX_X_DIM_NUM = 7;
constexpr uint32_t MIN_X_DIM_NUM = 1;
constexpr uint32_t MIN_SIGN_H_DIM_NUM = 2;
constexpr uint32_t MAX_SIGN_H_DIM_NUM = 3;
constexpr uint32_t NZ_SIGN_H_DIM_NUM = 5;
constexpr uint32_t NZ_INNER_DIM = 16;
constexpr uint32_t MIN_M = 16;
constexpr uint32_t INIT_ACCUMULATE_VALUE = 1;
constexpr uint32_t MIN_BASE_M = 1;
constexpr int64_t MX_SCALE_LAST_SIZE = 2;
constexpr int64_t MX_SCALE_CEIL_NUM = 64;
constexpr int64_t SYS_WORKSPACE_SIZE = 16UL * 1024UL * 1024UL;
constexpr uint64_t DEFAULT_TILING_KEY = 0;
constexpr uint32_t WORKSPACE_NUM = 1;

// attr顺序：block_size, dst_type, is_sign_h_nz
constexpr uint32_t BLOCK_SIZE_ATTR_INDEX = 0;
constexpr uint32_t DST_TYPE_ATTR_INDEX = 1;
constexpr uint32_t IS_SIGN_H_NZ_ATTR_INDEX = 2;

constexpr int64_t DEFAULT_BLOCK_SIZE = 128;
constexpr int64_t BLOCK_SIZE_32 = 32;
constexpr int64_t BLOCK_SIZE_64 = 64;
constexpr int64_t BLOCK_SIZE_128 = 128;

constexpr uint64_t ROT_TYPE_MULTI = 0;
constexpr uint64_t ROT_TYPE_SINGLE = 1;

constexpr uint32_t ELEMENT_BYTES_16BIT = 2;
constexpr uint32_t ELEMENT_BYTES_32BIT = 4;
constexpr uint32_t SINGLE_ROTATION_B_SIZE = 1;
constexpr uint32_t SCHEDULE_MODE_STATIC = 1;
constexpr int32_t TEMPLATE_PRIORITY = 0;

// 与op_kernel/epilogue保持一致：单个128x128 tile的UB使用量基准
constexpr uint32_t UB_MN_SIZE = 16 * 1024; // 128*128 bf16元素数
constexpr uint32_t UB_EMAX_SIZE = 512;
} // namespace

namespace Ops {
namespace NN {
namespace HadamardDynamicQuantV3 {

ge::graphStatus HadamardDynamicQuantV3AptTiling::GetPlatformInfo() { return ge::GRAPH_SUCCESS; }

bool HadamardDynamicQuantV3AptTiling::IsCapable()
{
    if (compileInfo_.aicNum == 0 || compileInfo_.aivNum != compileInfo_.aicNum * 2) {
        OP_LOGE(context_->GetNodeName(),
                "HadamardDynamicQuantV3 is only supported for aicNum:aivNum=1:2, aicNum=%lu, aivNum=%lu",
                compileInfo_.aicNum, compileInfo_.aivNum);
        return false;
    }
    return true;
}

void HadamardDynamicQuantV3AptTiling::InitCompileInfo()
{
    if (context_ == nullptr) {
        OP_LOGE("HadamardDynamicQuantV3Apt", "context_ is null");
        return;
    }
    auto platformInfoPtr = context_->GetPlatformInfo();
    if (platformInfoPtr == nullptr) {
        OP_LOGE(context_->GetNodeName(), "platformInfoPtr is null");
        return;
    }

    const auto& ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, compileInfo_.l1Size);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L2, compileInfo_.l2Size);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, compileInfo_.l0ASize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, compileInfo_.l0BSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, compileInfo_.l0CSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo_.ubSize);
    compileInfo_.aicNum = ascendcPlatform.GetCoreNumAic();
    compileInfo_.aivNum = ascendcPlatform.GetCoreNumAiv();

    if (compileInfo_.aicNum <= 0) {
        OP_LOGE(context_->GetNodeName(), "aicNum <= 0");
        return;
    }
    OP_LOGD(context_->GetNodeName(), "HadamardDynamicQuantV3Apt InitCompileInfo Success");
}

ge::graphStatus HadamardDynamicQuantV3AptTiling::GetShapeAttrsInfo()
{
    tilingDataSize_ = sizeof(HadamardDynamicQuantV3Opt::HadamardDynamicQuantV3TilingData);
    if (inputParams_.initFlag) {
        OP_LOGD(inputParams_.opName, "No need to get shape and attrs from tiling context again");
        return ge::GRAPH_SUCCESS;
    }

    inputParams_.opName = context_->GetNodeName();
    OP_LOGI(inputParams_.opName, "TilingContext: %s", Ops::NN::DebugTilingContext(context_).c_str());
    OP_TILING_CHECK(CheckContext() != ge::GRAPH_SUCCESS, OP_LOGE(inputParams_.opName, "Invalid context."),
                    return ge::GRAPH_FAILED);

    OP_TILING_CHECK(AnalyzeAttrs() != ge::GRAPH_SUCCESS, OP_LOGE(inputParams_.opName, "Invalid attrs."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(AnalyzeDtype() != ge::GRAPH_SUCCESS, OP_LOGE(inputParams_.opName, "Invalid dtypes."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(AnalyzeShapes() != ge::GRAPH_SUCCESS, OP_LOGE(inputParams_.opName, "Invalid shapes."),
                    return ge::GRAPH_FAILED);

    OP_LOGD(inputParams_.opName, "Input params: MNK[%ld, %ld, %ld], nKRatio[%ld].", inputParams_.M, inputParams_.N,
            inputParams_.K, inputParams_.nKRatio);

    inputParams_.initFlag = true;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus HadamardDynamicQuantV3AptTiling::CheckContext()
{
    OPS_CHECK_NULL_WITH_CONTEXT(context_, context_->GetRawTilingData());
    OPS_CHECK_NULL_WITH_CONTEXT(context_, context_->GetRawTilingData()->GetData());
    OPS_CHECK_NULL_WITH_CONTEXT(context_, context_->GetInputShape(X_INDEX));
    OPS_CHECK_NULL_WITH_CONTEXT(context_, context_->GetInputDesc(X_INDEX));
    OPS_CHECK_NULL_WITH_CONTEXT(context_, context_->GetInputShape(SIGN_H_INDEX));
    OPS_CHECK_NULL_WITH_CONTEXT(context_, context_->GetInputDesc(SIGN_H_INDEX));
    OPS_CHECK_NULL_WITH_CONTEXT(context_, context_->GetOutputShape(Y_INDEX));
    OPS_CHECK_NULL_WITH_CONTEXT(context_, context_->GetOutputDesc(Y_INDEX));
    OPS_CHECK_NULL_WITH_CONTEXT(context_, context_->GetOutputShape(SCALE_INDEX));
    OPS_CHECK_NULL_WITH_CONTEXT(context_, context_->GetOutputDesc(SCALE_INDEX));
    OP_TILING_CHECK(
        context_->GetRawTilingData()->GetCapacity() < tilingDataSize_,
        CUBE_INNER_ERR_REPORT(inputParams_.opName, "context tiling data capacity %zu < actual tiling data size %zu.",
                              context_->GetRawTilingData()->GetCapacity(), tilingDataSize_),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus HadamardDynamicQuantV3AptTiling::ParseAttrValues()
{
    const gert::RuntimeAttrs* attrs = context_->GetAttrs();
    OPS_CHECK_NULL_WITH_CONTEXT(context_, attrs);

    const int64_t* blockSizePtr = attrs->GetAttrPointer<int64_t>(BLOCK_SIZE_ATTR_INDEX);
    if (blockSizePtr != nullptr) {
        inputParams_.K = *blockSizePtr;
    }

    const int64_t* dstTypePtr = attrs->GetAttrPointer<int64_t>(DST_TYPE_ATTR_INDEX);
    if (dstTypePtr != nullptr) {
        inputParams_.dstType = static_cast<ge::DataType>(*dstTypePtr);
    }

    const bool* isSignHNzPtr = attrs->GetAttrPointer<bool>(IS_SIGN_H_NZ_ATTR_INDEX);
    if (isSignHNzPtr != nullptr) {
        inputParams_.isSignHNz = *isSignHNzPtr;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus HadamardDynamicQuantV3AptTiling::AnalyzeAttrs()
{
    const gert::RuntimeAttrs* attrs = context_->GetAttrs();
    if (attrs == nullptr) {
        OP_LOGD(inputParams_.opName, "No attrs provided, using default values");
        return ge::GRAPH_SUCCESS;
    }

    OP_TILING_CHECK(ParseAttrValues() != ge::GRAPH_SUCCESS, OP_LOGE(inputParams_.opName, "Failed to parse attrs."),
                    return ge::GRAPH_FAILED);

    OP_TILING_CHECK(
        inputParams_.K != BLOCK_SIZE_32 && inputParams_.K != BLOCK_SIZE_64 && inputParams_.K != BLOCK_SIZE_128,
        OP_LOGE(inputParams_.opName, "block_size must be in [%ld, %ld, %ld], got %ld.", BLOCK_SIZE_32, BLOCK_SIZE_64,
                BLOCK_SIZE_128, inputParams_.K),
        return ge::GRAPH_FAILED);

    OP_LOGD(inputParams_.opName, "Attrs: blockSize=%ld, dstType=%d, isSignHNz=%d", inputParams_.K,
            static_cast<int32_t>(inputParams_.dstType), static_cast<int32_t>(inputParams_.isSignHNz));

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus HadamardDynamicQuantV3AptTiling::AnalyzeDtype()
{
    inputParams_.dataType = context_->GetInputDesc(X_INDEX)->GetDataType();
    auto signHDtype = context_->GetInputDesc(SIGN_H_INDEX)->GetDataType();
    auto yDtype = context_->GetOutputDesc(Y_INDEX)->GetDataType();
    auto scaleDtype = context_->GetOutputDesc(SCALE_INDEX)->GetDataType();

    OP_TILING_CHECK(inputParams_.dataType != ge::DT_BF16,
                    OP_LOGE(inputParams_.opName, "x dtype should be bf16 for ascend950."), return ge::GRAPH_FAILED);

    OP_TILING_CHECK(inputParams_.dataType != signHDtype,
                    OP_LOGE(inputParams_.opName, "x and sign_h dtype should be same."), return ge::GRAPH_FAILED);

    OP_TILING_CHECK(yDtype != ge::DT_FLOAT4_E2M1 && yDtype != ge::DT_FLOAT8_E4M3FN,
                    OP_LOGE(inputParams_.opName, "y dtype should be in [FLOAT4_E2M1, FLOAT8_E4M3FN] for ascend950."),
                    return ge::GRAPH_FAILED);

    OP_TILING_CHECK(scaleDtype != ge::DT_FLOAT8_E8M0,
                    OP_LOGE(inputParams_.opName, "scale dtype should be FLOAT8_E8M0 for ascend950."),
                    return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus HadamardDynamicQuantV3AptTiling::ValidateSignHShape(const gert::Shape& signHShape)
{
    size_t dimNum = signHShape.GetDimNum();
    OP_TILING_CHECK(inputParams_.N % inputParams_.K != 0,
                    OP_LOGE(inputParams_.opName, "N(%ld) must be divisible by block_size(%ld).", inputParams_.N,
                            inputParams_.K),
                    return ge::GRAPH_FAILED);
    inputParams_.nKRatio = inputParams_.N / inputParams_.K;

    if (dimNum == MIN_SIGN_H_DIM_NUM) {
        inputParams_.rotType = ROT_TYPE_SINGLE;
        OP_TILING_CHECK(signHShape.GetDim(0) != inputParams_.K || signHShape.GetDim(1) != inputParams_.K,
                        OP_LOGE(inputParams_.opName, "Input sign_h shape should be (%ld, %ld), please check.",
                                inputParams_.K, inputParams_.K),
                        return ge::GRAPH_FAILED);
    } else if (dimNum == MAX_SIGN_H_DIM_NUM) {
        inputParams_.rotType = (inputParams_.nKRatio > 1) ? ROT_TYPE_MULTI : ROT_TYPE_SINGLE;
        OP_TILING_CHECK(signHShape.GetDim(0) != inputParams_.nKRatio || signHShape.GetDim(1) != inputParams_.K ||
                            signHShape.GetDim(2) != inputParams_.K,
                        OP_LOGE(inputParams_.opName, "Input sign_h shape should be (%ld, %ld, %ld), please check.",
                                inputParams_.nKRatio, inputParams_.K, inputParams_.K),
                        return ge::GRAPH_FAILED);
    } else if (inputParams_.isSignHNz && dimNum == NZ_SIGN_H_DIM_NUM) {
        inputParams_.rotType = (inputParams_.nKRatio > 1) ? ROT_TYPE_MULTI : ROT_TYPE_SINGLE;
        int64_t nzOuterDim = inputParams_.K / NZ_INNER_DIM;
        OP_TILING_CHECK(signHShape.GetDim(0) != inputParams_.nKRatio || signHShape.GetDim(1) != nzOuterDim ||
                            signHShape.GetDim(2) != nzOuterDim ||
                            signHShape.GetDim(3) != static_cast<int64_t>(NZ_INNER_DIM) ||
                            signHShape.GetDim(4) != static_cast<int64_t>(NZ_INNER_DIM),
                        OP_LOGE(inputParams_.opName,
                                "Input sign_h NZ shape should be (%ld, %ld, %ld, %d, %d), please check.",
                                inputParams_.nKRatio, nzOuterDim, nzOuterDim, NZ_INNER_DIM, NZ_INNER_DIM),
                        return ge::GRAPH_FAILED);
    } else {
        OP_LOGE(inputParams_.opName, "Input sign_h rank[%zu] is invalid, is_sign_h_nz=%d.", dimNum,
                static_cast<int32_t>(inputParams_.isSignHNz));
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus HadamardDynamicQuantV3AptTiling::ValidateScaleShape(const gert::Shape& mxscaleShape,
                                                                    const gert::Shape& scaleShape)
{
    // kernel按扁平偏移写scale输出，仅要求总元素数一致，允许调用方传入扁平等总量的view（如一维[M*CeilDiv(N,64)*2]）
    OP_CHECK_IF(
        mxscaleShape.GetShapeSize() != scaleShape.GetShapeSize(),
        OP_LOGE(inputParams_.opName,
                "The element size of output mxscale %s is %ld, expected element size is %ld (derived shape %s), "
                "please check.",
                Shape2String(scaleShape).c_str(), scaleShape.GetShapeSize(), mxscaleShape.GetShapeSize(),
                Shape2String(mxscaleShape).c_str()),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus HadamardDynamicQuantV3AptTiling::AnalyzeShapes()
{
    const auto& xShape = context_->GetInputShape(X_INDEX)->GetStorageShape();
    const auto& signHShape = context_->GetInputShape(SIGN_H_INDEX)->GetStorageShape();

    OP_TILING_CHECK(xShape.GetDimNum() < MIN_X_DIM_NUM || xShape.GetDimNum() > MAX_X_DIM_NUM,
                    OP_LOGE(inputParams_.opName, "Input x rank[%zu] should be in [%d, %d].", xShape.GetDimNum(),
                            MIN_X_DIM_NUM, MAX_X_DIM_NUM),
                    return ge::GRAPH_FAILED);

    inputParams_.M = INIT_ACCUMULATE_VALUE;
    for (size_t i = 0; i < xShape.GetDimNum() - 1; i++) {
        inputParams_.M *= xShape.GetDim(i);
    }
    inputParams_.N = xShape.GetDim(xShape.GetDimNum() - 1);

    OP_TILING_CHECK(inputParams_.M <= 0 || inputParams_.N <= 0,
                    OP_LOGE(inputParams_.opName, "M[%ld] and N[%ld] must be positive.", inputParams_.M, inputParams_.N),
                    return ge::GRAPH_FAILED);

    OP_TILING_CHECK(ValidateSignHShape(signHShape) != ge::GRAPH_SUCCESS,
                    OP_LOGE(inputParams_.opName, "Invalid sign_h shape."), return ge::GRAPH_FAILED);

    // 校验输出scale总元素数与推导结果一致（允许扁平等总量view）：M*CeilDiv(N,64)*2
    const auto& scaleShape = context_->GetOutputShape(SCALE_INDEX)->GetStorageShape();
    gert::Shape mxScaleShape = xShape;
    mxScaleShape.SetDim(mxScaleShape.GetDimNum() - 1, Ops::Base::CeilDiv(inputParams_.N, MX_SCALE_CEIL_NUM));
    mxScaleShape.AppendDim(MX_SCALE_LAST_SIZE);
    OP_TILING_CHECK(ValidateScaleShape(mxScaleShape, scaleShape) != ge::GRAPH_SUCCESS,
                    OP_LOGE(inputParams_.opName, "Invalid scale shape."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

void HadamardDynamicQuantV3AptTiling::PrintTilingData()
{
    auto& tiling = tilingData_;
    OP_LOGD(inputParams_.opName, "=== HadamardDynamicQuantV3Apt Tiling Data ===");
    OP_LOGD(inputParams_.opName, "M:            [%u]", tiling.M);
    OP_LOGD(inputParams_.opName, "N:            [%u]", tiling.N);
    OP_LOGD(inputParams_.opName, "K:            [%u]", tiling.K);
    OP_LOGD(inputParams_.opName, "nKRatio:      [%u]", tiling.nKRatio);
    OP_LOGD(inputParams_.opName, "mL1:          [%u]", tiling.mL1);
    OP_LOGD(inputParams_.opName, "tailML1:      [%u]", tiling.tailML1);
    OP_LOGD(inputParams_.opName, "nL1:          [%u]", tiling.nL1);
    OP_LOGD(inputParams_.opName, "kL1:          [%u]", tiling.kL1);
    OP_LOGD(inputParams_.opName, "baseM:        [%u]", tiling.baseM);
    OP_LOGD(inputParams_.opName, "baseN:        [%u]", tiling.baseN);
    OP_LOGD(inputParams_.opName, "baseK:        [%u]", tiling.baseK);
    OP_LOGD(inputParams_.opName, "nGroup:       [%u]", tiling.nGroup);
    OP_LOGD(inputParams_.opName, "isSignHNz:    [%u]", tiling.isSignHNz);
    OP_LOGD(inputParams_.opName, "=== End Tiling Data ===");
}

ge::graphStatus HadamardDynamicQuantV3AptTiling::CalcTilingData()
{
    tilingData_.M = static_cast<uint32_t>(inputParams_.M);
    tilingData_.N = static_cast<uint32_t>(inputParams_.N);
    tilingData_.K = static_cast<uint32_t>(inputParams_.K);
    tilingData_.B = (inputParams_.rotType == ROT_TYPE_MULTI) ? static_cast<uint32_t>(inputParams_.nKRatio) :
                                                               SINGLE_ROTATION_B_SIZE;
    tilingData_.nKRatio = static_cast<uint32_t>(inputParams_.nKRatio);
    tilingData_.hasAlpha = 0;
    tilingData_.isSignHNz = static_cast<uint8_t>(inputParams_.isSignHNz);
    return ge::GRAPH_SUCCESS;
}

bool HadamardDynamicQuantV3AptTiling::SetMatmulTiling()
{
    tilingData_.kL1 = tilingData_.K;
    tilingData_.nL1 = tilingData_.K;
    tilingData_.baseK = tilingData_.kL1;
    tilingData_.baseN = tilingData_.K;
    uint32_t baseML0A = compileInfo_.l0ASize / tilingData_.baseK / DOUBLE_BUFFER / ELEMENT_BYTES_16BIT;
    uint32_t baseML0C = compileInfo_.l0CSize / tilingData_.baseN / DOUBLE_BUFFER / ELEMENT_BYTES_32BIT;
    tilingData_.baseM = std::max(std::min(baseML0A, baseML0C), MIN_BASE_M);
    tilingData_.nGroup = 1;
    tilingData_.tailML1 = tilingData_.baseM;

    uint32_t totalCoreNum = static_cast<uint32_t>(compileInfo_.aicNum);
    if (tilingData_.B == SINGLE_ROTATION_B_SIZE) {
        uint32_t mL1Max = static_cast<uint32_t>(
            (compileInfo_.l1Size - tilingData_.kL1 * tilingData_.nL1 * ELEMENT_BYTES_16BIT) /
            (tilingData_.kL1 * ELEMENT_BYTES_16BIT));
        uint32_t mL1PerCore = Ops::Base::CeilDiv(tilingData_.M * tilingData_.nKRatio, totalCoreNum);
        mL1PerCore = Ops::Base::CeilAlign(mL1PerCore, MIN_M); // 16对齐
        tilingData_.mL1 = std::min({mL1Max, mL1PerCore, tilingData_.baseM});
        inputParams_.realCoreNum = std::min(Ops::Base::CeilDiv(tilingData_.M * tilingData_.nKRatio, tilingData_.mL1),
                                            totalCoreNum);
        uint32_t totalEffectiveM = tilingData_.M * tilingData_.nKRatio;
        uint32_t remainderM = totalEffectiveM % tilingData_.mL1;
        tilingData_.tailML1 = (remainderM == 0) ? tilingData_.mL1 : remainderM;
        return true;
    }

    // 多矩阵：尝试沿N方向合并 nGroup 个Hadamard块（nL1 = nGroup*K），
    // 以减少tile数量、加宽访存条带，并让Hadamard矩阵在L1中按核复用。
    tilingData_.mL1 = tilingData_.baseM;
    const uint32_t mL1LoopNum = Ops::Base::CeilDiv(tilingData_.M, tilingData_.mL1);
    uint32_t nGroup = 1;
    // nGroup=4 优先（A按1KB行宽读，各访存通路效率最高）；nGroup=2 可让Hadamard常驻L0B，
    // 但A行宽降到512B、tile数翻倍，实测整体更慢，故只作为回退。
    for (uint32_t cand : {4U, 2U}) {
        if (tilingData_.B % cand != 0U) {
            continue;
        }
        uint64_t nL1 = static_cast<uint64_t>(tilingData_.K) * cand;
        // L1: A双buffer + cand份Hadamard
        uint64_t l1Need = 2ULL * Ops::Base::CeilAlign(tilingData_.mL1, MIN_M) *
                              Ops::Base::CeilAlign(static_cast<uint32_t>(nL1), MIN_M) * ELEMENT_BYTES_16BIT +
                          static_cast<uint64_t>(cand) * tilingData_.K * tilingData_.K * ELEMENT_BYTES_16BIT;
        if (l1Need > compileInfo_.l1Size) {
            continue;
        }
        // UB: x(nGroup*MN_SIZE*2) + y(nGroup*MN_SIZE) + eMax/deQuant/scale/scaleBlock
        uint64_t ubNeed = static_cast<uint64_t>(cand) * (UB_MN_SIZE * 2ULL + UB_MN_SIZE) +
                          3ULL * cand * UB_EMAX_SIZE * 2ULL + static_cast<uint64_t>(tilingData_.baseM) * 32ULL;
        if (ubNeed > compileInfo_.ubSize) {
            continue;
        }
        uint32_t tiles = mL1LoopNum * (tilingData_.B / cand);
        uint32_t coreNum = std::min(tiles, totalCoreNum);
        // 保证每核的Hadamard块分组固定（blockNum为nGroup整数倍），从而B只需首轮装载
        if (coreNum < cand || coreNum % cand != 0U || tiles < totalCoreNum) {
            continue;
        }
        nGroup = cand;
        break;
    }
    tilingData_.nGroup = nGroup;
    tilingData_.nL1 = tilingData_.K * nGroup;
    uint32_t nGroups = tilingData_.B / nGroup;
    uint32_t remainderM = tilingData_.M % tilingData_.mL1;
    tilingData_.tailML1 = (remainderM == 0) ? tilingData_.mL1 : remainderM;
    inputParams_.realCoreNum = std::min(mL1LoopNum * nGroups, totalCoreNum);
    return true;
}

ge::graphStatus HadamardDynamicQuantV3AptTiling::DoOpTiling()
{
    OP_TILING_CHECK(CalcTilingData() != ge::GRAPH_SUCCESS, OP_LOGE(inputParams_.opName, "CalcTilingData failed."),
                    return ge::GRAPH_FAILED);

    OP_TILING_CHECK(!SetMatmulTiling(), OP_LOGE(inputParams_.opName, "SetMatmulTiling failed."),
                    return ge::GRAPH_FAILED);

    PrintTilingData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus HadamardDynamicQuantV3AptTiling::DoLibApiTiling() { return ge::GRAPH_SUCCESS; }

uint64_t HadamardDynamicQuantV3AptTiling::GetTilingKey() const { return DEFAULT_TILING_KEY; }

ge::graphStatus HadamardDynamicQuantV3AptTiling::GetWorkspaceSize()
{
    workspaceSize_ = SYS_WORKSPACE_SIZE;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus HadamardDynamicQuantV3AptTiling::PostTiling()
{
    context_->SetBlockDim(inputParams_.realCoreNum);
    context_->SetScheduleMode(SCHEDULE_MODE_STATIC);
    errno_t ret = memcpy_s(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity(),
                           reinterpret_cast<void*>(&tilingData_), tilingDataSize_);
    if (ret != EOK) {
        OP_LOGE(context_->GetNodeName(), "memcpy_s failed, ret=%d", ret);
        return ge::GRAPH_FAILED;
    }
    context_->GetRawTilingData()->SetDataSize(tilingDataSize_);
    size_t* workspaces = context_->GetWorkspaceSizes(WORKSPACE_NUM);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = workspaceSize_;
    return ge::GRAPH_SUCCESS;
}

// 注册tiling类（使用arch特定的注册宏）
REGISTER_TILING_TEMPLATE_WITH_ARCH(HadamardDynamicQuantV3, HadamardDynamicQuantV3AptTiling,
                                   static_cast<int32_t>(NpuArch::DAV_3510), TEMPLATE_PRIORITY);

static ge::graphStatus HadamardDynamicQuantV3AptTilingFunc(gert::TilingContext* context)
{
    OP_LOGE_IF(context == nullptr, ge::GRAPH_FAILED, "HadamardDynamicQuantV3", "TilingContext is null!");
    return Ops::NN::Optiling::TilingRegistryArch::GetInstance().DoTilingImpl(context);
}

static ge::graphStatus TilingParseForHadamardDynamicQuantV3Apt(gert::TilingParseContext* context)
{
    OP_LOGE_IF(context == nullptr, ge::GRAPH_FAILED, "HadamardDynamicQuantV3", "TilingParseContext is null!");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(HadamardDynamicQuantV3)
    .Tiling(HadamardDynamicQuantV3AptTilingFunc)
    .TilingParse<HadamardDynamicQuantV3AptCompileInfo>(TilingParseForHadamardDynamicQuantV3Apt);

} // namespace HadamardDynamicQuantV3
} // namespace NN
} // namespace Ops
