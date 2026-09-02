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
 * \file conv3d_backprop_input_v2_inner_product_w_tile_tiling.cpp
 * \brief Shared 1-D/P9 inner-product W-axis tiling template.
 */

#include <algorithm>
#include <array>
#include <cstdint>
#include <initializer_list>
#include <limits>

#include <graph/utils/type_utils.h>
#include <log/log.h>

#include "conv/common/op_host/op_tiling/conv_platform_util.h"
#include "conv3d_backprop_input_v2_inner_product_w_tile_tiling.h"

namespace {
constexpr uint8_t ENABLE_1D_W_TILE = 5;
constexpr uint8_t REVERSE_ONLY = 2;
constexpr uint8_t NO_SPLIT_KERNEL = 0;
constexpr uint64_t M0 = 16;
constexpr uint64_t N0 = 16;
constexpr uint64_t MAX_BASE_M = 256;
constexpr uint64_t MAX_BASE_N = 1024;
constexpr uint64_t A1_BUFFER_COUNT = 2;
constexpr uint64_t L1_SAFETY_BYTES = 16 * 1024;
constexpr uint64_t BLOCK_BYTES = 32;
constexpr uint64_t L0_AB_ALIGN_BYTES = 512;
constexpr uint64_t L0_C_ALIGN_BYTES = 1024;
constexpr uint64_t BIAS_L1_ALIGN_BYTES = 64;
constexpr uint64_t BT_BUFFER_BYTES = 4 * 1024;
constexpr uint64_t MMAD_FIELD_MAX = 4095;
constexpr uint64_t UINT16_MAX_VALUE = std::numeric_limits<uint16_t>::max();
constexpr uint64_t UINT8_MAX_VALUE = std::numeric_limits<uint8_t>::max();

uint64_t CeilDiv(uint64_t value, uint64_t divisor)
{
    return value / divisor + static_cast<uint64_t>(value % divisor != 0);
}

uint64_t AlignUp(uint64_t value, uint64_t alignment)
{
    return CeilDiv(value, alignment) * alignment;
}

uint64_t FloorAlign(uint64_t value, uint64_t alignment)
{
    return value / alignment * alignment;
}
} // namespace

namespace Ops {
namespace NN {
namespace Conv {

bool Conv3DDXV2InnerProductWTileTiling::HasSupportedOneDimContract() const
{
    const auto* xDesc = context_->GetInputDesc(TRANSPOSE_X_INDEX);
    const auto* filterDesc = context_->GetInputDesc(TRANSPOSE_FILTER_INDEX);
    const auto* yDesc = context_->GetOutputDesc(Y_INDEX);
    if (xDesc == nullptr || filterDesc == nullptr || yDesc == nullptr) {
        return false;
    }
    const ge::DataType xDtype = xDesc->GetDataType();
    const ge::DataType filterDtype = filterDesc->GetDataType();
    const ge::DataType yDtype = yDesc->GetDataType();
    const bool isFp32 = xDtype == ge::DT_FLOAT;
    const bool isFp16 = xDtype == ge::DT_FLOAT16;
    const bool isBf16 = xDtype == ge::DT_BF16;
    const bool isHiFloat8 = xDtype == ge::DT_HIFLOAT8;
    const bool isFloat8E4M3 = xDtype == ge::DT_FLOAT8_E4M3FN;
    if (xDtype != filterDtype || xDtype != yDtype ||
        !(isFp32 || isFp16 || isBf16 || isHiFloat8 || isFloat8E4M3)) {
        return false;
    }

    // 本模板没有切换 Cube HF32 模式，开启 HF32 的 FP32 用例继续交给通用模板处理。
    if (isFp32 && runInfo_.hf32_flag) {
        return false;
    }

    const bool isNcdhwIo = runInfo_.outBackpropFormat == ge::FORMAT_NCDHW && runInfo_.yFormat == ge::FORMAT_NCDHW;
    const bool isNdhwcIo = runInfo_.outBackpropFormat == ge::FORMAT_NDHWC && runInfo_.yFormat == ge::FORMAT_NDHWC;
    const bool isSupportedFilterFormat = runInfo_.filterFormat == ge::FORMAT_NCDHW ||
                                         runInfo_.filterFormat == ge::FORMAT_NDHWC ||
                                         runInfo_.filterFormat == ge::FORMAT_DHWCN;
    if ((!isNcdhwIo && !isNdhwcIo) || !isSupportedFilterFormat) {
        return false;
    }

    // 当前 Ascend 950 二进制只为 8 bit 浮点提供 NCDHW 组合，禁止选择未生成的格式实例。
    if ((isHiFloat8 || isFloat8E4M3) && (!isNcdhwIo || runInfo_.filterFormat != ge::FORMAT_NCDHW)) {
        return false;
    }
    if (isNdhwcIo && runInfo_.groups != 1) {
        return false;
    }
    if (hasScaleFlag_ || runInfo_.quantMode != static_cast<uint8_t>(QuantMode::NO_QUANT) || runInfo_.offsetX != 0) {
        return false;
    }
    return HasLegacyContract() || HasDenseFullKBiasContract();
}

bool Conv3DDXV2InnerProductWTileTiling::HasLegacyContract() const
{
    // 既有分支只处理 group/no-bias 小通道场景，其准入范围保持不变。
    if (hasBiasFlag_) {
        return false;
    }
    if (runInfo_.batch_n <= 0 || runInfo_.groups <= 0 || runInfo_.real_g != runInfo_.groups ||
        runInfo_.enlarge != 1 || groupConvMode_ != TILING_GROUP_MODE_ORIGIN) {
        return false;
    }
    if (runInfo_.dedx_d != 1 || runInfo_.dedx_h != 1 || runInfo_.dedy_d != 1 || runInfo_.dedy_h != 1 ||
        runInfo_.kernel_d != 1 || runInfo_.kernel_h != 1 || runInfo_.stride_d != 1 || runInfo_.stride_h != 1 ||
        runInfo_.dilation_d != 1 || runInfo_.dilation_h != 1 || runInfo_.pad_h != 0 || runInfo_.pad_t != 0 ||
        runInfo_.pad_u != 0 || runInfo_.pad_d != 0) {
        return false;
    }
    if (runInfo_.dedx_w <= 0 || runInfo_.dedy_w <= 0 || runInfo_.kernel_w <= 1 || runInfo_.stride_w <= 0 ||
        runInfo_.dilation_w <= 0 || runInfo_.dedx_cin_g <= 0 || runInfo_.dedy_cout_g <= 0 ||
        runInfo_.dedx_cin_g > static_cast<int32_t>(N0) || runInfo_.dedy_cout_g > blockSize_) {
        return false;
    }
    if (blockSize_ != 8 && blockSize_ != 16 && blockSize_ != 32) {
        return false;
    }
    if (runInfo_.kernel_w > static_cast<int32_t>(UINT8_MAX_VALUE) ||
        runInfo_.dilation_w > static_cast<int32_t>(UINT8_MAX_VALUE) ||
        runInfo_.stride_w > static_cast<int32_t>(UINT16_MAX_VALUE) ||
        runInfo_.dedy_w > static_cast<int32_t>(UINT16_MAX_VALUE)) {
        return false;
    }

    const int64_t effectiveW = static_cast<int64_t>(runInfo_.kernel_w - 1) * runInfo_.dilation_w + 1;
    const int64_t expectedWi = static_cast<int64_t>(runInfo_.dedy_w - 1) * runInfo_.stride_w + effectiveW -
                               runInfo_.pad_l - runInfo_.pad_r;
    return expectedWi == runInfo_.dedx_w;
}

bool Conv3DDXV2InnerProductWTileTiling::HasDenseFullKBiasContract() const
{
    // 新分支严格限定为 BF16、NCDHW、group=1、FP32 bias 的一维反卷积，其他组合回退原模板链。
    const auto* xDesc = context_->GetInputDesc(TRANSPOSE_X_INDEX);
    const auto* filterDesc = context_->GetInputDesc(TRANSPOSE_FILTER_INDEX);
    const auto* yDesc = context_->GetOutputDesc(Y_INDEX);
    const auto* biasDesc = context_->GetOptionalInputDesc(BAIS_INDEX);
    if (!hasBiasFlag_ || xDesc == nullptr || filterDesc == nullptr || yDesc == nullptr || biasDesc == nullptr ||
        xDesc->GetDataType() != ge::DT_BF16 || filterDesc->GetDataType() != ge::DT_BF16 ||
        yDesc->GetDataType() != ge::DT_BF16 || biasDesc->GetDataType() != ge::DT_FLOAT ||
        runInfo_.outBackpropFormat != ge::FORMAT_NCDHW || runInfo_.filterFormat != ge::FORMAT_NCDHW ||
        runInfo_.yFormat != ge::FORMAT_NCDHW) {
        return false;
    }
    if (runInfo_.batch_n <= 0 || runInfo_.groups != 1 || runInfo_.real_g != 1 || runInfo_.enlarge != 1 ||
        groupConvMode_ != TILING_GROUP_MODE_ORIGIN || runInfo_.dedx_cin_g != runInfo_.dedx_cin ||
        runInfo_.dedy_cout_g != runInfo_.dedy_cout) {
        return false;
    }
    if (runInfo_.dedx_d != 1 || runInfo_.dedx_h != 1 || runInfo_.dedy_d != 1 || runInfo_.dedy_h != 1 ||
        runInfo_.kernel_d != 1 || runInfo_.kernel_h != 1 || runInfo_.stride_d != 1 || runInfo_.stride_h != 1 ||
        runInfo_.dilation_d != 1 || runInfo_.dilation_h != 1 || runInfo_.dilation_w != 1 || runInfo_.pad_h != 0 ||
        runInfo_.pad_t != 0 || runInfo_.pad_u != 0 || runInfo_.pad_d != 0 || runInfo_.pad_l != 0 ||
        runInfo_.pad_r != 0) {
        return false;
    }
    if (runInfo_.dedx_w <= 0 || runInfo_.dedy_w <= 0 || runInfo_.kernel_w <= 1 ||
        runInfo_.kernel_w > static_cast<int32_t>(UINT8_MAX_VALUE) || runInfo_.stride_w <= 0 ||
        runInfo_.stride_w > static_cast<int32_t>(UINT16_MAX_VALUE) || runInfo_.dedx_cin <= 0 ||
        runInfo_.dedy_cout <= 0 || blockSize_ != 16) {
        return false;
    }

    const auto* biasShape = context_->GetOptionalInputShape(BAIS_INDEX);
    if (biasShape == nullptr || biasShape->GetStorageShape().GetShapeSize() != runInfo_.dedx_cin) {
        return false;
    }
    const int64_t expectedWi = static_cast<int64_t>(runInfo_.dedy_w - 1) * runInfo_.stride_w + runInfo_.kernel_w;
    return expectedWi == runInfo_.dedx_w;
}

bool Conv3DDXV2InnerProductWTileTiling::SolveDenseFullKPlan(OneDimWTileDenseFullKPlan& plan) const
{
    plan = {};
    const uint64_t cin = static_cast<uint64_t>(runInfo_.dedx_cin);
    const uint64_t cout = static_cast<uint64_t>(runInfo_.dedy_cout);
    const uint64_t outputW = static_cast<uint64_t>(runInfo_.dedx_w);
    const uint64_t kernelW = static_cast<uint64_t>(runInfo_.kernel_w);
    const uint64_t fullCout = AlignUp(cout, N0);
    // K 维由完整 Cout 与 Wk 展平得到；FullK 全程不再切分，避免 split-K workspace 和二次归并。
    const uint64_t fullK = fullCout * kernelW;
    if (fullK == 0 || fullK > MMAD_FIELD_MAX || fullCout / N0 > UINT8_MAX_VALUE) {
        return false;
    }

    const uint64_t maxM = std::min(MAX_BASE_M, AlignUp(outputW, M0));
    const uint64_t maxN = std::min(MAX_BASE_N, AlignUp(cin, N0));
    bool found = false;
    std::array<uint64_t, 7> bestScore{};
    // 在 L1/L0/BT 和 MMAD 字段约束内枚举 N、M、Wtile，优先减少波次和核间尾块浪费。
    for (uint64_t baseN = N0; baseN <= maxN; baseN += N0) {
        if (kernelW * baseN > UINT16_MAX_VALUE) {
            break;
        }
        const uint64_t nCnt = CeilDiv(cin, baseN);
        const uint64_t b1Bytes = AlignUp(fullK * baseN * dtypeByteL0b_, BLOCK_BYTES);
        const uint64_t l0bBytes = AlignUp(fullK * baseN * dtypeByteL0b_, L0_AB_ALIGN_BYTES);
        const uint64_t biasL1Bytes = AlignUp(baseN * sizeof(float), BIAS_L1_ALIGN_BYTES);
        if (l0bBytes > platformInfo_.l0_ab_size || biasL1Bytes > BT_BUFFER_BYTES) {
            continue;
        }
        for (uint64_t baseM = M0; baseM <= maxM; baseM += M0) {
            const uint64_t l0aBytes = AlignUp(baseM * fullK * dtypeByteL0a_, L0_AB_ALIGN_BYTES);
            const uint64_t l0cBankBytes = AlignUp(baseM * baseN * sizeof(float), L0_C_ALIGN_BYTES);
            if (baseM > MMAD_FIELD_MAX || baseN > MMAD_FIELD_MAX || l0aBytes > platformInfo_.l0_ab_size ||
                2 * l0cBankBytes > platformInfo_.l0_c_size) {
                continue;
            }
            const uint64_t maxW = AlignUp(outputW, baseM);
            for (uint64_t wL1Tile = baseM; wL1Tile <= maxW; wL1Tile += baseM) {
                const uint64_t localA1W = wL1Tile + kernelW - 1;
                if (localA1W > UINT16_MAX_VALUE) {
                    break;
                }
                const uint64_t wCnt = CeilDiv(outputW, wL1Tile);
                const uint64_t workItems = static_cast<uint64_t>(runInfo_.batch_n) * nCnt * wCnt;
                if (workItems == 0 || workItems > std::numeric_limits<uint32_t>::max()) {
                    continue;
                }
                const uint64_t a1Bytes = AlignUp(localA1W * fullCout * dtypeByteL0a_, BLOCK_BYTES);
                uint8_t a1Pbuffer = 1;
                const uint64_t singleBufferBiasOffset = AlignUp(a1Bytes + b1Bytes, BIAS_L1_ALIGN_BYTES);
                if (singleBufferBiasOffset + biasL1Bytes + L1_SAFETY_BYTES > platformInfo_.l1_size) {
                    continue;
                }
                // 只有任务数超过一波且 L1 容量允许时才启用双 A1，避免无收益的容量占用。
                if (workItems > static_cast<uint64_t>(coreNum_)) {
                    const uint64_t doubleBufferBiasOffset = AlignUp(2 * a1Bytes + b1Bytes, BIAS_L1_ALIGN_BYTES);
                    if (doubleBufferBiasOffset + biasL1Bytes + L1_SAFETY_BYTES <= platformInfo_.l1_size) {
                        a1Pbuffer = static_cast<uint8_t>(A1_BUFFER_COUNT);
                    }
                }

                const uint64_t usedCoreNum = std::min(workItems, static_cast<uint64_t>(coreNum_));
                const uint64_t waves = CeilDiv(workItems, static_cast<uint64_t>(coreNum_));
                const uint64_t tailWaste = waves * static_cast<uint64_t>(coreNum_) - workItems;
                const uint64_t innerCount = workItems * CeilDiv(wL1Tile, baseM);
                const uint64_t repeatedBytes = workItems * (a1Bytes + b1Bytes);
                const uint64_t volume = wL1Tile * baseN;
                const std::array<uint64_t, 7> score = {
                    waves, tailWaste, innerCount, repeatedBytes, static_cast<uint64_t>(2 - a1Pbuffer),
                    std::numeric_limits<uint64_t>::max() - volume, workItems};
                if (!found || score < bestScore) {
                    found = true;
                    bestScore = score;
                    plan.baseM = baseM;
                    plan.baseN = baseN;
                    plan.wL1Tile = wL1Tile;
                    plan.workItems = workItems;
                    plan.usedCoreNum = usedCoreNum;
                    plan.a1Bytes = a1Bytes;
                    plan.b1Bytes = b1Bytes;
                    plan.l0aBytes = l0aBytes;
                    plan.l0bBytes = l0bBytes;
                    plan.l0cBankBytes = l0cBankBytes;
                    plan.biasL1Bytes = biasL1Bytes;
                    plan.a1Pbuffer = a1Pbuffer;
                }
            }
        }
    }
    return found;
}

bool Conv3DDXV2InnerProductWTileTiling::IsOneDimCapable()
{
    if (context_->GetCompileInfo<Conv3DBackpropV2CompileInfo>()->npuArch != NpuArch::DAV_3510) {
        return false;
    }
    if (!HasSupportedOneDimContract()) {
        return false;
    }

    if (HasDenseFullKBiasContract()) {
        OneDimWTileDenseFullKPlan plan;
        return SolveDenseFullKPlan(plan);
    }

    // 完整 A1+B1 可同时驻留 L1 时继续使用已有 full-load/small-kernel 模板。
    const uint64_t alignedCin = AlignUp(static_cast<uint64_t>(runInfo_.dedx_cin_g), N0);
    const uint64_t alignedCout = AlignUp(static_cast<uint64_t>(runInfo_.dedy_cout_g), blockSize_);
    const uint64_t effectiveW = static_cast<uint64_t>(runInfo_.kernel_w - 1) * runInfo_.dilation_w + 1;
    const uint64_t wholeA1W = AlignUp(static_cast<uint64_t>(runInfo_.dedx_w), M0) + effectiveW - 1;
    const uint64_t wholeA1Bytes = wholeA1W * alignedCout * dtypeByteL0a_;
    const uint64_t fullB1Bytes = alignedCin * alignedCout * runInfo_.kernel_w * dtypeByteL0b_;

    if (wholeA1Bytes + fullB1Bytes + L1_SAFETY_BYTES <= platformInfo_.l1_size) {
        return false;
    }

    // 在模板选择阶段完成容量判定，避免 DoLibApiTiling 失败后阻断后续模板回退。
    const uint64_t fullK = alignedCout * static_cast<uint64_t>(runInfo_.kernel_w);
    const uint64_t l0bBytes = alignedCin * fullK * dtypeByteL0b_;
    if (fullK == 0 || fullK > UINT16_MAX_VALUE || l0bBytes > platformInfo_.l0_ab_size ||
        static_cast<uint64_t>(runInfo_.kernel_w) * alignedCin > UINT16_MAX_VALUE) {
        return false;
    }

    const uint64_t maxMByL0A = platformInfo_.l0_ab_size / (fullK * dtypeByteL0a_);
    const uint64_t maxMByL0C = platformInfo_.l0_c_size / (alignedCin * sizeof(float));
    const uint64_t baseM = FloorAlign(
        std::min({MAX_BASE_M, static_cast<uint64_t>(runInfo_.dedx_w), maxMByL0A, maxMByL0C, UINT16_MAX_VALUE}), M0);
    if (baseM < M0 || baseM * fullK * dtypeByteL0a_ > platformInfo_.l0_ab_size ||
        baseM * alignedCin * sizeof(float) > platformInfo_.l0_c_size) {
        return false;
    }

    const uint64_t spatialBytes = alignedCout * dtypeByteL0a_;
    if (platformInfo_.l1_size <= fullB1Bytes + L1_SAFETY_BYTES || spatialBytes == 0) {
        return false;
    }
    const uint64_t a1SpatialCapacity =
        (platformInfo_.l1_size - fullB1Bytes - L1_SAFETY_BYTES) / (A1_BUFFER_COUNT * spatialBytes);
    if (a1SpatialCapacity <= effectiveW - 1 || effectiveW > UINT16_MAX_VALUE) {
        return false;
    }
    const uint64_t maxWByA1Field = UINT16_MAX_VALUE - (effectiveW - 1);
    const uint64_t maxWTile =
        FloorAlign(std::min(a1SpatialCapacity - (effectiveW - 1), maxWByA1Field), baseM);
    return maxWTile >= baseM;
}

ge::graphStatus Conv3DDXV2InnerProductWTileTiling::DoOneDimLibApiTiling()
{
    if (HasDenseFullKBiasContract()) {
        OneDimWTileDenseFullKPlan plan;
        if (!SolveDenseFullKPlan(plan)) {
            return ge::GRAPH_FAILED;
        }
        return SetDenseFullKTiling(plan);
    }
    return SetLegacyTiling();
}

ge::graphStatus Conv3DDXV2InnerProductWTileTiling::SetLegacyTiling()
{
    const uint64_t alignedCin = AlignUp(static_cast<uint64_t>(runInfo_.dedx_cin_g), N0);
    const uint64_t alignedCout = AlignUp(static_cast<uint64_t>(runInfo_.dedy_cout_g), blockSize_);
    const uint64_t effectiveW = static_cast<uint64_t>(runInfo_.kernel_w - 1) * runInfo_.dilation_w + 1;
    const uint64_t fullK = alignedCout * static_cast<uint64_t>(runInfo_.kernel_w);
    const uint64_t l0bBytes = alignedCin * fullK * dtypeByteL0b_;
    if (fullK == 0 || fullK > UINT16_MAX_VALUE || l0bBytes > platformInfo_.l0_ab_size ||
        static_cast<uint64_t>(runInfo_.kernel_w) * alignedCin > UINT16_MAX_VALUE) {
        return ge::GRAPH_FAILED;
    }

    const uint64_t maxMByL0A = platformInfo_.l0_ab_size / (fullK * dtypeByteL0a_);
    const uint64_t maxMByL0C = platformInfo_.l0_c_size / (alignedCin * sizeof(float));
    const uint64_t baseM = FloorAlign(
        std::min({MAX_BASE_M, static_cast<uint64_t>(runInfo_.dedx_w), maxMByL0A, maxMByL0C, UINT16_MAX_VALUE}), M0);
    if (baseM < M0) {
        return ge::GRAPH_FAILED;
    }

    const uint64_t l0aBytes = baseM * fullK * dtypeByteL0a_;
    const uint64_t l0cBytes = baseM * alignedCin * sizeof(float);
    const uint64_t b1Bytes = alignedCin * fullK * dtypeByteL0b_;
    const uint64_t spatialBytes = alignedCout * dtypeByteL0a_;
    if (platformInfo_.l1_size <= b1Bytes + L1_SAFETY_BYTES || spatialBytes == 0) {
        return ge::GRAPH_FAILED;
    }

    const uint64_t a1SpatialCapacity =
        (platformInfo_.l1_size - b1Bytes - L1_SAFETY_BYTES) / (A1_BUFFER_COUNT * spatialBytes);
    if (a1SpatialCapacity <= effectiveW - 1) {
        return ge::GRAPH_FAILED;
    }
    if (effectiveW > UINT16_MAX_VALUE) {
        return ge::GRAPH_FAILED;
    }
    const uint64_t maxWByA1Field = UINT16_MAX_VALUE - (effectiveW - 1);
    const uint64_t maxWTile =
        FloorAlign(std::min(a1SpatialCapacity - (effectiveW - 1), maxWByA1Field), baseM);
    if (maxWTile < baseM) {
        return ge::GRAPH_FAILED;
    }

    const uint64_t minimumTileCount = CeilDiv(static_cast<uint64_t>(runInfo_.dedx_w), maxWTile);
    const uint64_t batchGroup = static_cast<uint64_t>(runInfo_.batch_n) * runInfo_.real_g;
    const uint64_t tileCountForCores = CeilDiv(static_cast<uint64_t>(coreNum_), batchGroup);
    const uint64_t maximumUsefulTileCount = CeilDiv(static_cast<uint64_t>(runInfo_.dedx_w), baseM);
    const uint64_t targetTileCount =
        std::min(maximumUsefulTileCount, std::max(minimumTileCount, tileCountForCores));
    const uint64_t balancedW = CeilDiv(static_cast<uint64_t>(runInfo_.dedx_w), targetTileCount);
    const uint64_t wL1Tile = AlignUp(balancedW, baseM);
    const uint64_t wTileCount = CeilDiv(static_cast<uint64_t>(runInfo_.dedx_w), wL1Tile);
    const uint64_t a1W = wL1Tile + effectiveW - 1;
    const uint64_t a1Bytes = a1W * alignedCout * dtypeByteL0a_;
    const uint64_t workItems = static_cast<uint64_t>(runInfo_.batch_n) * runInfo_.real_g * wTileCount;
    const uint64_t usedCoreNum = std::min(workItems, static_cast<uint64_t>(coreNum_));
    if (wL1Tile > UINT16_MAX_VALUE || a1W > UINT16_MAX_VALUE || usedCoreNum == 0 ||
        a1Bytes / BLOCK_BYTES > UINT16_MAX_VALUE || b1Bytes / BLOCK_BYTES > UINT16_MAX_VALUE ||
        A1_BUFFER_COUNT * a1Bytes + b1Bytes > platformInfo_.l1_size || l0aBytes > platformInfo_.l0_ab_size ||
        l0bBytes > platformInfo_.l0_ab_size || l0cBytes > platformInfo_.l0_c_size) {
        return ge::GRAPH_FAILED;
    }

    CoreTilingParams coreParams;
    coreParams.singleCoreDin = 1;
    coreParams.singleCoreM = wL1Tile;
    coreParams.singleCoreCout = static_cast<uint32_t>(runInfo_.dedy_cout_g);
    coreParams.singleCoreCin = alignedCin;

    L0TilingParams l0Params;
    l0Params.al0Pbuffer = DB_OFF;
    l0Params.bl0Pbuffer = DB_OFF;
    l0Params.cl0Pbuffer = DB_OFF;
    l0Params.baseM = static_cast<uint32_t>(baseM);
    l0Params.baseK = static_cast<uint32_t>(fullK);
    l0Params.baseN = static_cast<uint32_t>(alignedCin);
    l0Params.singleCoreCin = static_cast<uint32_t>(alignedCin);

    L1TilingParams l1Params;
    l1Params.al1Pbuffer = static_cast<uint8_t>(A1_BUFFER_COUNT);
    l1Params.bl1Pbuffer = DB_OFF;
    l1Params.stepKa = 1;
    l1Params.stepKb = 1;
    l1Params.iterateOrder = 0;
    l1Params.isBiasFullLoad = 0;

    runInfo_.initOutputFlag = 0;
    tilingRunInfo_.enableVecTransFlag = false;
    tilingRunInfo_.enableFullLoadTiling = false;
    tilingRunInfo_.enableSplitKernelFlag = false;
    tilingRunInfo_.enableSplitK = false;
    tilingRunInfo_.useUbAccumForSplitK = false;
    loadB1Condition_ = ENABLE_1D_W_TILE;
    loadB2Condition_ = REVERSE_ONLY;
    kernelSplitMode_ = NO_SPLIT_KERNEL;
    groupConvMode_ = TILING_GROUP_MODE_ORIGIN;

    Conv3DDXV2InnerProductTiling::SetTilingData(coreParams, l1Params, l0Params);
    tilingData_.set_initOutputFlag(0);
    if (tilingData_.get_coreNum() != usedCoreNum) {
        return ge::GRAPH_FAILED;
    }

    OP_LOGD(opName_,
            "Enable 1D W tile: Wtile=%lu, tileCount=%lu, halo=%lu, baseM=%lu, fullK=%lu, workItems=%lu, "
            "coreNum=%lu, round=%lu, tail=%lu, A1=%lu x %lu, B1=%lu, L0A=%lu, L0B=%lu, L0C=%lu",
            wL1Tile, wTileCount, effectiveW - 1, baseM, fullK, workItems, usedCoreNum, workItems / usedCoreNum,
            workItems % usedCoreNum, a1Bytes, A1_BUFFER_COUNT, b1Bytes, l0aBytes, l0bBytes, l0cBytes);
    PrintTilingSummary();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Conv3DDXV2InnerProductWTileTiling::SetDenseFullKTiling(const OneDimWTileDenseFullKPlan& plan)
{
    // 与既有 1D W-tile 共用 tiling key/ABI，通过 isBiasFullLoad 和资源字段区分 dense FullK 子分支。
    const uint64_t alignedCout = AlignUp(static_cast<uint64_t>(runInfo_.dedy_cout), N0);
    const uint64_t fullK = alignedCout * static_cast<uint64_t>(runInfo_.kernel_w);

    CoreTilingParams coreParams;
    coreParams.singleCoreDin = 1;
    coreParams.singleCoreM = plan.wL1Tile;
    coreParams.singleCoreCout = static_cast<uint32_t>(runInfo_.dedy_cout);
    coreParams.singleCoreCin = static_cast<uint32_t>(plan.baseN);

    L0TilingParams l0Params;
    l0Params.al0Pbuffer = DB_OFF;
    l0Params.bl0Pbuffer = DB_OFF;
    l0Params.cl0Pbuffer = DB_ON;
    l0Params.baseM = static_cast<uint32_t>(plan.baseM);
    l0Params.baseK = static_cast<uint32_t>(fullK);
    l0Params.baseN = static_cast<uint32_t>(plan.baseN);
    l0Params.singleCoreCin = static_cast<uint32_t>(plan.baseN);

    L1TilingParams l1Params;
    l1Params.al1Pbuffer = plan.a1Pbuffer;
    l1Params.bl1Pbuffer = DB_OFF;
    l1Params.stepKa = 1;
    l1Params.stepKb = 1;
    l1Params.iterateOrder = 0;
    l1Params.isBiasFullLoad = 1;

    runInfo_.initOutputFlag = 0;
    tilingRunInfo_.enableVecTransFlag = false;
    tilingRunInfo_.enableFullLoadTiling = false;
    tilingRunInfo_.enableSplitKernelFlag = false;
    tilingRunInfo_.enableSplitK = false;
    tilingRunInfo_.useUbAccumForSplitK = false;
    loadB1Condition_ = ENABLE_1D_W_TILE;
    loadB2Condition_ = REVERSE_ONLY;
    kernelSplitMode_ = NO_SPLIT_KERNEL;
    groupConvMode_ = TILING_GROUP_MODE_ORIGIN;

    Conv3DDXV2InnerProductTiling::SetTilingData(coreParams, l1Params, l0Params);
    tilingData_.set_initOutputFlag(0);
    tilingData_.set_isBiasFullLoad(1);
    if (tilingData_.get_coreNum() != plan.usedCoreNum) {
        return ge::GRAPH_FAILED;
    }

    OP_LOGD(opName_,
            "Enable dense FullK 1D W tile: Wtile=%lu, baseM=%lu, baseN=%lu, fullK=%lu, workItems=%lu, "
            "coreNum=%lu, A1=%lu x %u, B1=%lu, biasL1=%lu, L0A=%lu, L0B=%lu, L0C=%lu x 2",
            plan.wL1Tile, plan.baseM, plan.baseN, fullK, plan.workItems, plan.usedCoreNum, plan.a1Bytes,
            plan.a1Pbuffer, plan.b1Bytes, plan.biasL1Bytes, plan.l0aBytes, plan.l0bBytes, plan.l0cBankBytes);
    PrintTilingSummary();
    return ge::GRAPH_SUCCESS;
}

namespace PolyphaseDetail {

constexpr uint64_t kN0 = 16U;
constexpr uint64_t kL1Safety = 16U * 1024U;
constexpr uint64_t kBlock = 32U;
constexpr uint64_t kL0Align = 512U;
constexpr uint64_t kL0CAlign = 1024U;
constexpr uint64_t kBiasAlign = 64U;
constexpr uint64_t kMmadMax = 4095U;
constexpr uint64_t kVectorRegBytes = 256U;
constexpr uint64_t kConfiguredCoreLimit = 28U;
constexpr uint64_t kWorkspaceAlign = 512U;

struct PolyphasePlatformInfo {
    uint32_t aicoreNum = 0U;
    uint64_t l1Bytes = 0U;
    uint64_t l0ABytes = 0U;
    uint64_t l0BBytes = 0U;
    uint64_t l0CBytes = 0U;
    uint64_t ubBytes = 0U;
    uint64_t btBytes = 0U;
    uint64_t vectorRegBytes = 0U;
};

struct PolyphaseInput {
    uint32_t batch = 0U;
    uint32_t xChannels = 0U;
    uint32_t xD = 0U;
    uint32_t xH = 0U;
    uint32_t xW = 0U;
    uint32_t filterOutChannels = 0U;
    uint32_t filterInChannelsPerGroup = 0U;
    uint32_t kernelD = 0U;
    uint32_t kernelH = 0U;
    uint32_t kernelW = 0U;
    uint32_t yChannels = 0U;
    uint32_t yD = 0U;
    uint32_t yH = 0U;
    uint32_t yW = 0U;
    uint32_t groups = 0U;
    uint32_t strideD = 0U;
    uint32_t strideH = 0U;
    uint32_t strideW = 0U;
    uint32_t padFront = 0U;
    uint32_t padBack = 0U;
    uint32_t padUp = 0U;
    uint32_t padDown = 0U;
    uint32_t padLeft = 0U;
    uint32_t padRight = 0U;
    uint32_t dilationD = 0U;
    uint32_t dilationH = 0U;
    uint32_t dilationW = 0U;
    uint32_t outputPaddingD = 0U;
    uint32_t outputPaddingH = 0U;
    uint32_t outputPaddingW = 0U;
    uint32_t aicoreNum = 0U;
    bool hasBias = false;
    PolyphasePlatformInfo platform{};
};

struct PolyphasePlan {
    uint64_t baseM = 0U;
    uint64_t baseK = 0U;
    uint64_t singleCoreM = 0U;
    uint64_t nDim = 0U;
    uint64_t mDim = 0U;
    uint64_t workItems = 0U;
    uint64_t usedCoreNum = 0U;
    uint64_t kCompact = 0U;
    uint8_t residencyMode = 0U;
    bool depthwise = false;
};

constexpr uint8_t kPolyphaseAllPhaseB1 = Conv3DInnerProductWTileContract::kAllPhaseB1;
constexpr uint8_t kPolyphaseOnePhaseB1 = Conv3DInnerProductWTileContract::kOnePhaseB1;
constexpr uint8_t kPolyphaseAbiVersion = Conv3DInnerProductWTileContract::kAbiVersion;
constexpr uint8_t kPolyphaseBranchPreserve = Conv3DInnerProductWTileContract::kBranchS2Preserve;
constexpr uint8_t kPolyphaseBranchDenseNzIngress = Conv3DInnerProductWTileContract::kBranchDenseNzIngress;
constexpr uint8_t kPolyphasePostBias = Conv3DInnerProductWTileContract::kPostBias;
constexpr uint64_t kPolyphaseVectorBf16 = kVectorRegBytes / sizeof(uint16_t);

bool Add(uint64_t a, uint64_t b, uint64_t& out)
{
    if (a > std::numeric_limits<uint64_t>::max() - b) {
        return false;
    }
    out = a + b;
    return true;
}

bool Add(std::initializer_list<uint64_t> values, uint64_t& out)
{
    out = 0U;
    for (const uint64_t value : values) {
        if (!Add(out, value, out)) {
            return false;
        }
    }
    return true;
}

bool Mul(uint64_t a, uint64_t b, uint64_t& out)
{
    if (a != 0U && b > std::numeric_limits<uint64_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

bool Mul(std::initializer_list<uint64_t> values, uint64_t& out)
{
    out = 1U;
    for (const uint64_t value : values) {
        if (!Mul(out, value, out)) {
            return false;
        }
    }
    return true;
}

uint64_t CeilDiv(uint64_t value, uint64_t divisor)
{
    return divisor == 0U ? 0U : value / divisor + static_cast<uint64_t>(value % divisor != 0U);
}

bool Align(uint64_t value, uint64_t alignment, uint64_t& out)
{
    if (alignment == 0U) {
        return false;
    }
    const uint64_t remainder = value % alignment;
    if (remainder == 0U) {
        out = value;
        return true;
    }
    return Add(value, alignment - remainder, out);
}

uint64_t FloorAlign(uint64_t value, uint64_t alignment)
{
    return alignment == 0U ? 0U : value / alignment * alignment;
}

bool ToU32(uint64_t value, uint32_t& out)
{
    if (value > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    out = static_cast<uint32_t>(value);
    return true;
}

bool ValidatePlatformInfo(const PolyphasePlatformInfo& platform)
{
    return platform.aicoreNum > 0U && platform.aicoreNum <= kConfiguredCoreLimit &&
           platform.l1Bytes > kL1Safety && platform.l0ABytes >= kL0Align &&
           platform.l0BBytes >= kL0Align && platform.l0CBytes >= kL0CAlign &&
           platform.ubBytes >= kBlock && platform.btBytes >= kBiasAlign &&
           platform.vectorRegBytes == kVectorRegBytes;
}

bool CheckedOutputChannels(uint64_t filterInChannelsPerGroup, uint64_t groups, uint32_t& outputChannels)
{
    uint64_t product = 0U;
    outputChannels = 0U;
    return filterInChannelsPerGroup != 0U && groups != 0U &&
           Mul(filterInChannelsPerGroup, groups, product) && ToU32(product, outputChannels) &&
           outputChannels != 0U;
}

bool CheckedOutputWidth(uint64_t xWidth, uint64_t strideWidth, uint64_t kernelWidth,
                        uint32_t& outputWidth)
{
    uint64_t expanded = 0U;
    outputWidth = 0U;
    return xWidth != 0U && strideWidth != 0U && kernelWidth != 0U &&
           Mul(xWidth - 1U, strideWidth, expanded) && Add(expanded, kernelWidth, expanded) &&
           ToU32(expanded, outputWidth) && outputWidth != 0U;
}

bool ValidateInput(const PolyphaseInput& in)
{
    if (in.batch != 1U || in.xChannels == 0U || in.xD != 1U || in.xH != 1U || in.xW == 0U ||
        in.filterOutChannels == 0U || in.filterInChannelsPerGroup == 0U || in.kernelD != 1U ||
        in.kernelH != 1U || in.kernelW == 0U || in.kernelW > 255U || in.yChannels == 0U ||
        in.yD != 1U || in.yH != 1U || in.yW == 0U || in.groups == 0U || in.aicoreNum == 0U ||
        in.aicoreNum > kConfiguredCoreLimit || in.aicoreNum > in.platform.aicoreNum ||
        in.strideD != 1U || in.strideH != 1U || in.strideW == 0U || in.strideW > 63U ||
        in.padFront != 0U || in.padBack != 0U || in.padUp != 0U || in.padDown != 0U ||
        in.padLeft != 0U || in.padRight != 0U || in.dilationD != 1U || in.dilationH != 1U ||
        in.dilationW != 1U || in.outputPaddingD != 0U || in.outputPaddingH != 0U ||
        in.outputPaddingW != 0U || !ValidatePlatformInfo(in.platform)) {
        return false;
    }
    uint32_t channels = 0U;
    uint32_t width = 0U;
    return in.xChannels == in.filterOutChannels && in.xChannels % in.groups == 0U &&
           CheckedOutputChannels(in.filterInChannelsPerGroup, in.groups, channels) &&
           channels == in.yChannels &&
           CheckedOutputWidth(in.xW, in.strideW, in.kernelW, width) && width == in.yW;
}

bool IsPolyphaseContract(const PolyphaseInput& in)
{
    if (in.batch != 1U || in.kernelW <= 1U || in.strideW < 2U || in.strideW > 5U ||
        in.kernelW % in.strideW != 0U || in.groups == 0U || in.yChannels == 0U) {
        return false;
    }
    const bool denseBias = in.hasBias && in.groups == 1U;
    const bool depthwiseNoBias = !in.hasBias && in.groups == in.xChannels &&
                                 in.groups == in.yChannels;
    if (!denseBias && !depthwiseNoBias) {
        return false;
    }
    const uint64_t q = in.kernelW / in.strideW;
    uint64_t j = 0U;
    uint64_t expectedWidth = 0U;
    return q != 0U && Add(in.xW, q - 1U, j) && Mul(j, in.strideW, expectedWidth) &&
           expectedWidth == in.yW;
}

bool IsDenseNzIngressVfShape(const PolyphaseInput& in)
{
    const uint64_t q = in.strideW == 0U ? 0U : in.kernelW / in.strideW;
    return in.hasBias && in.groups == 1U && (in.strideW == 2U || in.strideW == 3U) && q == 2U &&
           in.xChannels % kN0 == 0U && in.xChannels <= 384U;
}

bool PolyphaseAiv0Bytes(uint64_t stride, uint64_t mAlign, bool postBias,
                        bool sharedBiasScratch, uint64_t ubBytes, uint64_t& bytes)
{
    bytes = 0U;
    uint64_t slotElements = 0U;
    uint64_t rowStride = 0U;
    uint64_t rowAlign = 0U;
    uint64_t indexElements = 0U;
    uint64_t bankElements = 0U;
    uint64_t byteCount = 0U;
    if (!Mul(kN0, mAlign, slotElements) || !Mul(stride, mAlign, rowStride)) {
        return false;
    }
    if (sharedBiasScratch && stride == 2U) {
        rowAlign = rowStride;
    } else if (!Align(rowStride, kPolyphaseVectorBf16, rowAlign)) {
        return false;
    }
    indexElements = stride == 2U ? 0U : rowAlign;
    if (postBias) {
        uint64_t sourceBytes = 0U;
        uint64_t castBytes = 0U;
        uint64_t transformBytes = 0U;
        uint64_t indexBytes = 0U;
        if (!Mul({stride, slotElements, sizeof(float)}, sourceBytes) ||
            !Mul({kN0, rowAlign, sizeof(uint16_t)}, transformBytes)) {
            return false;
        }
        if (!sharedBiasScratch) {
            uint64_t indexBothBytes = 0U;
            if (!Mul({stride, slotElements, sizeof(uint16_t)}, castBytes) ||
                !Mul(indexElements, sizeof(uint16_t), indexBytes) ||
                !Add({sourceBytes, castBytes, transformBytes}, bankElements) ||
                !Align(bankElements, kBlock, bankElements) || !Mul(bankElements, 2U, byteCount) ||
                !Mul(indexBytes, 2U, indexBothBytes) || !Add(byteCount, indexBothBytes, byteCount)) {
                return false;
            }
        } else {
            uint64_t scratchBytes = 0U;
            uint64_t indexScratchElements = 0U;
            if (!Align(rowAlign, 64U, indexScratchElements) ||
                !Mul(indexScratchElements, sizeof(uint32_t), indexBytes) ||
                !Add({sourceBytes, transformBytes}, bankElements) ||
                !Align(bankElements, kBlock, bankElements) || !Mul(bankElements, 2U, byteCount) ||
                !Add(kBiasAlign, indexBytes, scratchBytes) ||
                !Align(scratchBytes, kBlock, scratchBytes) || !Add(byteCount, scratchBytes, byteCount)) {
                return false;
            }
        }
    } else {
        if (!Mul(stride, slotElements, bankElements) || !Mul(kN0, rowAlign, rowStride) ||
            !Add({bankElements, rowStride, indexElements}, bankElements) ||
            !Mul({bankElements, sizeof(uint16_t), 2U}, byteCount)) {
            return false;
        }
    }
    if (byteCount > ubBytes) {
        return false;
    }
    bytes = byteCount;
    return true;
}

bool SolvePolyphasePlan(const PolyphaseInput& in, uint32_t cores, PolyphasePlan& plan)
{
    plan = {};
    const bool depthwise = !in.hasBias && in.groups == in.xChannels &&
                           in.groups == in.yChannels;
    const uint64_t stride = in.strideW;
    const uint64_t q = in.kernelW / stride;
    uint64_t j = 0U;
    uint64_t alignedCout = 0U;
    uint64_t kCompact = 0U;
    uint64_t phaseB1Bytes = 0U;
    uint64_t aiv1Bytes = 0U;
    uint64_t nDim = 0U;
    uint64_t biasRaw = 0U;
    uint64_t biasBytes = 0U;
    uint64_t qBlock = 0U;
    if (!Add(in.xW, q - 1U, j) || !Mul(q, kN0, qBlock) ||
        !Align(depthwise ? kN0 : in.xChannels, kN0, alignedCout) ||
        !Mul(alignedCout, q, kCompact) ||
        !Mul({kN0, kCompact, sizeof(uint16_t)}, phaseB1Bytes) ||
        !Add({phaseB1Bytes, phaseB1Bytes, kVectorRegBytes}, aiv1Bytes) ||
        !Mul(in.hasBias ? kN0 : 0U, sizeof(float), biasRaw) ||
        !Align(biasRaw, kBiasAlign, biasBytes) || q == 0U || qBlock == 0U || kCompact == 0U ||
        kCompact > kMmadMax || kCompact > std::numeric_limits<uint16_t>::max() ||
        alignedCout / kN0 > std::numeric_limits<uint8_t>::max() ||
        aiv1Bytes > in.platform.ubBytes || biasBytes > in.platform.btBytes) {
        return false;
    }
    nDim = CeilDiv(depthwise ? in.groups : in.yChannels, kN0);
    if (nDim == 0U) {
        return false;
    }

    bool found = false;
    std::array<uint64_t, 12> bestScore{};
    constexpr std::array<uint64_t, 4> kBaseMCandidates = {64U, 48U, 32U, 16U};
    constexpr std::array<uint8_t, 2> kModes = {kPolyphaseAllPhaseB1, kPolyphaseOnePhaseB1};
    for (const uint8_t mode : kModes) {
        uint64_t residentB1Bytes = 0U;
        const uint64_t b1Banks = mode == kPolyphaseAllPhaseB1 ? stride : 1U;
        if (!Mul({2U, phaseB1Bytes, b1Banks}, residentB1Bytes)) {
            continue;
        }
        for (const uint64_t baseM : kBaseMCandidates) {
            uint64_t denomA = 0U;
            uint64_t denomB = 0U;
            if (!Mul({2U, baseM, sizeof(uint16_t)}, denomA) ||
                !Mul({2U, kN0, sizeof(uint16_t)}, denomB) || denomA == 0U || denomB == 0U) {
                continue;
            }
            const uint64_t maxBaseKByA = FloorAlign(in.platform.l0ABytes / denomA, qBlock);
            const uint64_t maxBaseKByB = FloorAlign(in.platform.l0BBytes / denomB, qBlock);
            const uint64_t maxBaseK = std::min({kCompact, maxBaseKByA, maxBaseKByB, kMmadMax});
            if (maxBaseK < qBlock) {
                continue;
            }
            for (uint64_t baseK = qBlock; baseK <= maxBaseK; baseK += qBlock) {
                uint64_t l0aRaw = 0U;
                uint64_t l0bRaw = 0U;
                uint64_t l0aBytes = 0U;
                uint64_t l0bBytes = 0U;
                uint64_t l0cRaw = 0U;
                uint64_t l0cBytes = 0U;
                if (!Mul({baseM, baseK, sizeof(uint16_t)}, l0aRaw) ||
                    !Mul({kN0, baseK, sizeof(uint16_t)}, l0bRaw) ||
                    !Mul({baseM, kN0, sizeof(float)}, l0cRaw) ||
                    !Align(l0aRaw, kL0Align, l0aBytes) || !Align(l0bRaw, kL0Align, l0bBytes) ||
                    !Align(l0cRaw, kL0CAlign, l0cBytes) || !Mul(l0aBytes, 2U, l0aBytes) ||
                    !Mul(l0bBytes, 2U, l0bBytes) || l0aBytes > in.platform.l0ABytes ||
                    l0bBytes > in.platform.l0BBytes || l0cBytes > in.platform.l0CBytes) {
                    continue;
                }
                uint64_t maxStripe = 0U;
                if (!Align(j, baseM, maxStripe)) {
                    continue;
                }
                for (uint64_t stripe = baseM; stripe <= maxStripe; stripe += baseM) {
                    uint64_t stripeAlign = 0U;
                    uint64_t a1W = 0U;
                    uint64_t a1Raw = 0U;
                    uint64_t a1Bytes = 0U;
                    uint64_t l1Bytes = 0U;
                    uint64_t outputM = 0U;
                    uint64_t aiv0Bytes = 0U;
                    if (!Align(stripe, kN0, stripeAlign) || !Add(stripeAlign, q - 1U, a1W) ||
                        !Mul({alignedCout, a1W, sizeof(uint16_t)}, a1Raw) ||
                        !Align(a1Raw, kBlock, a1Bytes) ||
                        !Add({a1Bytes, residentB1Bytes, biasBytes, kL1Safety}, l1Bytes) ||
                        !Mul(1U, mode == kPolyphaseAllPhaseB1 ? baseM : stripeAlign, outputM) ||
                        !PolyphaseAiv0Bytes(stride, outputM, in.hasBias,
                                             IsDenseNzIngressVfShape(in), in.platform.ubBytes, aiv0Bytes) ||
                        a1W > std::numeric_limits<uint16_t>::max() || l1Bytes > in.platform.l1Bytes) {
                        continue;
                    }
                    uint64_t rowAlign = 0U;
                    uint64_t rowStride = 0U;
                    uint64_t maxGatherIndex = 0U;
                    if (!Mul(stride, outputM, rowStride) ||
                        !Align(rowStride, kPolyphaseVectorBf16, rowAlign) ||
                        !Mul(stride, kN0, maxGatherIndex) || !Mul(maxGatherIndex, outputM, maxGatherIndex) ||
                        (!IsDenseNzIngressVfShape(in) &&
                         (rowAlign > std::numeric_limits<uint16_t>::max() ||
                          maxGatherIndex > std::numeric_limits<uint16_t>::max())) ||
                        (IsDenseNzIngressVfShape(in) &&
                         maxGatherIndex > std::numeric_limits<uint32_t>::max())) {
                        continue;
                    }
                    const uint64_t mDim = CeilDiv(j, stripe);
                    uint64_t workItems = 0U;
                    if (!Mul(nDim, mDim, workItems) || workItems == 0U ||
                        workItems > std::numeric_limits<uint32_t>::max()) {
                        continue;
                    }
                    const uint64_t usedCoreNum = std::min<uint64_t>(workItems, cores);
                    if (usedCoreNum == 0U) {
                        continue;
                    }
                    const uint64_t waves = CeilDiv(workItems, cores);
                    uint64_t waveSlots = 0U;
                    uint64_t underfill = 0U;
                    if (!Mul(waves, cores, waveSlots) || waveSlots < workItems) {
                        continue;
                    }
                    underfill = waveSlots - workItems;
                    uint64_t filterFactor = 0U;
                    uint64_t filterTransformBytes = 0U;
                    if (!Mul(depthwise ? kN0 : in.xChannels, q, filterFactor) ||
                        !Mul({workItems, stride, filterFactor, sizeof(uint16_t)}, filterTransformBytes)) {
                        continue;
                    }
                    uint64_t aBytes = 0U;
                    uint64_t overlapBytes = 0U;
                    if (!Mul({workItems, alignedCout, stripe + q - 1U, sizeof(uint16_t)}, aBytes) ||
                        !Mul({workItems, alignedCout, q - 1U, sizeof(uint16_t)}, overlapBytes)) {
                        continue;
                    }
                    const uint64_t nTail = nDim * kN0 - (depthwise ? in.groups : in.yChannels);
                    const uint64_t jTail = mDim * stripe - j;
                    const uint64_t kSteps = CeilDiv(kCompact, baseK);
                    uint64_t innerTiles = 0U;
                    uint64_t innerOps = 0U;
                    uint64_t trafficOps = 0U;
                    if (!Mul(workItems, CeilDiv(stripe, baseM), innerTiles) ||
                        !Mul({innerTiles, stride, kSteps}, innerOps) ||
                        !Mul(innerTiles, stride, trafficOps)) {
                        continue;
                    }
                    const std::array<uint64_t, 12> score = depthwise
                        ? std::array<uint64_t, 12>{
                              waves, underfill, innerOps, trafficOps, filterTransformBytes,
                              aBytes, overlapBytes, nTail, jTail,
                              static_cast<uint64_t>(mode == kPolyphaseOnePhaseB1),
                              std::numeric_limits<uint64_t>::max() - baseK,
                              std::numeric_limits<uint64_t>::max() - baseM}
                        : std::array<uint64_t, 12>{
                              waves, underfill, filterTransformBytes, aBytes, overlapBytes,
                              nTail, jTail, innerOps, trafficOps,
                              static_cast<uint64_t>(mode == kPolyphaseOnePhaseB1),
                              std::numeric_limits<uint64_t>::max() - baseK,
                              std::numeric_limits<uint64_t>::max() - baseM};
                    if (!found || score < bestScore) {
                        found = true;
                        bestScore = score;
                        plan.baseM = baseM;
                        plan.baseK = baseK;
                        plan.singleCoreM = stripe;
                        plan.nDim = nDim;
                        plan.mDim = mDim;
                        plan.workItems = workItems;
                        plan.usedCoreNum = usedCoreNum;
                        plan.kCompact = kCompact;
                        plan.residencyMode = mode;
                        plan.depthwise = depthwise;
                    }
                }
            }
        }
    }
    return found;
}

bool BuildInput(const Ops::NN::Conv::Conv3dBpInputV2RunInfo& runInfo, bool hasBias,
                const PolyphasePlatformInfo& platform, PolyphaseInput& in)
{
    in = {};
    if (runInfo.batch_n <= 0 || runInfo.groups <= 0 || runInfo.dedx_cin <= 0 ||
        runInfo.dedy_cout <= 0 || runInfo.dedx_cin % runInfo.groups != 0 ||
        runInfo.dedy_cout % runInfo.groups != 0 || runInfo.dedx_d <= 0 || runInfo.dedx_h <= 0 ||
        runInfo.dedx_w <= 0 || runInfo.dedy_d <= 0 || runInfo.dedy_h <= 0 || runInfo.dedy_w <= 0 ||
        runInfo.kernel_d <= 0 || runInfo.kernel_h <= 0 || runInfo.kernel_w <= 0 ||
        runInfo.stride_d <= 0 || runInfo.stride_h <= 0 || runInfo.stride_w <= 0 ||
        runInfo.dilation_d <= 0 || runInfo.dilation_h <= 0 || runInfo.dilation_w <= 0 ||
        runInfo.pad_h != 0 || runInfo.pad_t != 0) {
        return false;
    }
    in.batch = static_cast<uint32_t>(runInfo.batch_n);
    // SetRunInfoToV2 names transpose's input tensor dedy and output tensor
    // dedx.  The direct Round6 input uses x=dedy and y=dedx.
    in.xChannels = static_cast<uint32_t>(runInfo.dedy_cout);
    in.xD = static_cast<uint32_t>(runInfo.dedy_d);
    in.xH = static_cast<uint32_t>(runInfo.dedy_h);
    in.xW = static_cast<uint32_t>(runInfo.dedy_w);
    in.filterOutChannels = in.xChannels;
    in.filterInChannelsPerGroup = static_cast<uint32_t>(runInfo.dedx_cin / runInfo.groups);
    in.kernelD = static_cast<uint32_t>(runInfo.kernel_d);
    in.kernelH = static_cast<uint32_t>(runInfo.kernel_h);
    in.kernelW = static_cast<uint32_t>(runInfo.kernel_w);
    in.yChannels = static_cast<uint32_t>(runInfo.dedx_cin);
    in.yD = static_cast<uint32_t>(runInfo.dedx_d);
    in.yH = static_cast<uint32_t>(runInfo.dedx_h);
    in.yW = static_cast<uint32_t>(runInfo.dedx_w);
    in.groups = static_cast<uint32_t>(runInfo.groups);
    in.strideD = static_cast<uint32_t>(runInfo.stride_d);
    in.strideH = static_cast<uint32_t>(runInfo.stride_h);
    in.strideW = static_cast<uint32_t>(runInfo.stride_w);
    in.padFront = 0U;
    in.padBack = 0U;
    in.padUp = static_cast<uint32_t>(runInfo.pad_u);
    in.padDown = static_cast<uint32_t>(runInfo.pad_d);
    in.padLeft = static_cast<uint32_t>(runInfo.pad_l);
    in.padRight = static_cast<uint32_t>(runInfo.pad_r);
    in.dilationD = static_cast<uint32_t>(runInfo.dilation_d);
    in.dilationH = static_cast<uint32_t>(runInfo.dilation_h);
    in.dilationW = static_cast<uint32_t>(runInfo.dilation_w);
    in.aicoreNum = platform.aicoreNum;
    in.hasBias = hasBias;
    in.platform = platform;
    return true;
}

bool BuildPlatform(const Ops::NN::Conv::Conv3DBackpropV2CompileInfo* compileInfo,
                   const Ops::NN::Conv::PlatformInfo& native, int32_t coreNum,
                   PolyphasePlatformInfo& platform)
{
    platform = {};
    if (compileInfo == nullptr || coreNum <= 0) {
        return false;
    }
    platform.aicoreNum = static_cast<uint32_t>(std::min<int32_t>(coreNum, static_cast<int32_t>(kConfiguredCoreLimit)));
    platform.l1Bytes = native.l1_size;
    platform.l0ABytes = native.l0_ab_size;
    platform.l0BBytes = native.l0_ab_size;
    platform.l0CBytes = native.l0_c_size;
    platform.ubBytes = native.ub_size;
    platform.btBytes = compileInfo->bt_size;
    platform.vectorRegBytes = kVectorRegBytes;
    return ValidatePlatformInfo(platform);
}

bool ApplyPolyphase(const PolyphaseInput& in, const PolyphasePlan& plan,
                    optiling::Conv3DBackpropInputArch35TilingData& dxt)
{
    uint32_t used = 0U;
    uint32_t mDim = 0U;
    uint32_t nDim = 0U;
    uint32_t baseM = 0U;
    uint32_t baseK = 0U;
    if (!ToU32(plan.usedCoreNum, used) || !ToU32(plan.mDim, mDim) ||
        !ToU32(plan.nDim, nDim) || !ToU32(plan.baseM, baseM) || !ToU32(plan.baseK, baseK) ||
        used == 0U || mDim == 0U || nDim == 0U || baseM == 0U || baseK == 0U) {
        return false;
    }
    const uint32_t q = static_cast<uint32_t>(in.kernelW / in.strideW);
    const uint32_t cinG = in.yChannels / in.groups;
    const uint32_t coutG = in.xChannels / in.groups;
    const uint64_t kSegment = CeilDiv(plan.kCompact, plan.baseK);
    const uint64_t kSegmentTail = plan.kCompact - (kSegment - 1U) * plan.baseK;
    if (kSegment == 0U || kSegmentTail == 0U || plan.kCompact == 0U) {
        return false;
    }

    dxt.set_batchDim(1U);
    dxt.set_groupDim(1U);
    dxt.set_mDim(mDim);
    dxt.set_kDim(1U);
    dxt.set_nDim(nDim);
    dxt.set_dDim(1U);
    dxt.set_coreNum(used);
    dxt.set_al0Pbuffer(2U);
    dxt.set_bl0Pbuffer(2U);
    dxt.set_cl0Pbuffer(1U);
    dxt.set_al1Pbuffer(1U);
    dxt.set_bl1Pbuffer(2U);
    dxt.set_iterateOrder(1U);
    dxt.set_c0(16U);
    dxt.set_c0BitsA(4U);
    dxt.set_c0BitsB(4U);
    dxt.set_enlarge(plan.depthwise ? 16U : 1U);
    dxt.set_hf32Flag(0U);
    dxt.set_initOutputFlag(0U);
    dxt.set_isBiasFullLoad(in.hasBias ? 1U : 0U);
    dxt.set_enableVecTrans(1U);
    dxt.set_enableFullLoad(plan.residencyMode);
    dxt.set_quantMode(0U);
    dxt.set_batch(in.batch);
    dxt.set_cin(in.yChannels);
    dxt.set_cout(in.xChannels);
    dxt.set_cinG(cinG);
    dxt.set_coutG(coutG);
    dxt.set_cin1(static_cast<uint32_t>(CeilDiv(in.yChannels, kN0)));
    dxt.set_cout1(static_cast<uint32_t>(CeilDiv(in.xChannels, kN0)));
    dxt.set_cin1G(static_cast<uint32_t>(CeilDiv(cinG, kN0)));
    dxt.set_cout1G(static_cast<uint32_t>(CeilDiv(coutG, kN0)));
    dxt.set_dout(1U);
    dxt.set_ho(1U);
    dxt.set_wo(in.xW);
    dxt.set_di(1U);
    dxt.set_hi(1U);
    dxt.set_wi(in.yW);
    dxt.set_dk(1U);
    dxt.set_hk(1U);
    dxt.set_wk(in.kernelW);
    dxt.set_group(in.groups);
    dxt.set_oriGroup(in.groups);
    dxt.set_strideD(1U);
    dxt.set_strideH(1U);
    dxt.set_strideW(in.strideW);
    dxt.set_padFront(0U);
    dxt.set_padBack(0U);
    dxt.set_padUp(0U);
    dxt.set_padDown(0U);
    dxt.set_padLeft(0U);
    dxt.set_padRight(0U);
    dxt.set_backpropPadTail(0);
    dxt.set_backpropPadUp(0);
    dxt.set_backpropPadDown(0);
    // The native backprop-padding ABI carries the effective kernel halo, not
    // the compact phase count.  Keep this at Kw-1 to match the frozen
    // Populate() prefix; kwDilation below is the separate compact-q field.
    dxt.set_backpropPadLeft(static_cast<int32_t>(in.kernelW - 1U));
    dxt.set_backpropPadRight(static_cast<int32_t>(in.kernelW - 1U));
    dxt.set_dilationD(1U);
    dxt.set_dilationH(1U);
    dxt.set_dilationW(1U);
    dxt.set_singleCoreGroup(plan.depthwise ? 16U : 1U);
    dxt.set_singleCoreCout(plan.depthwise ? 16U : in.xChannels);
    dxt.set_singleCoreCin(16U);
    dxt.set_singleCoreDin(1U);
    dxt.set_baseM(baseM);
    dxt.set_baseK(baseK);
    dxt.set_baseN(16U);
    dxt.set_stepKa(q);
    dxt.set_stepKb(in.strideW);
    dxt.set_singleIterateDk(1U);
    dxt.set_singleCoreBatch(1U);
    dxt.set_singleCoreM(plan.singleCoreM);
    dxt.set_enRelu(0U);
    dxt.set_kSegment(kSegment);
    dxt.set_kSegmentTail(kSegmentTail);
    dxt.set_kValueSegment(plan.kCompact);
    dxt.set_enableSplitK(false);
    dxt.set_useUbAccumForSplitK(false);
    dxt.set_offsetX(0);
    dxt.set_kSCoutFullLoad(0U);
    dxt.set_kSUseWorkSpace(0U);
    dxt.set_khDilation(1U);
    dxt.set_kwDilation(q);
    dxt.set_hoExpand(1U);
    dxt.set_woExpand(in.xW);
    dxt.set_dkHkWk(q);
    dxt.set_hkWk(q);
    dxt.set_fixedShiftVal(0U);

    uint8_t reserved[8] = {};
    reserved[0] = kPolyphaseAbiVersion;
    reserved[1] = IsDenseNzIngressVfShape(in) ? kPolyphaseBranchDenseNzIngress : kPolyphaseBranchPreserve;
    reserved[2] = 2U;
    reserved[3] = in.hasBias ? kPolyphasePostBias : 0U;
    dxt.set_reserved(reserved);
    return true;
}

bool BuildPlannerInput(const Ops::NN::Conv::Conv3dBpInputV2RunInfo& runInfo,
                       bool hasBias, const PolyphasePlatformInfo& platform,
                       PolyphaseInput& input)
{
    return BuildInput(runInfo, hasBias, platform, input) && ValidateInput(input) &&
           IsPolyphaseContract(input);
}

} // namespace PolyphaseDetail

using namespace PolyphaseDetail;

bool Conv3DDXV2InnerProductWTileTiling::IsPolyphaseCapable()
{
    if (opType_ != optiling::OpTypeV2::kConv3DTransposeV2) {
        return false;
    }
    const auto* compileInfo = context_->GetCompileInfo<Conv3DBackpropV2CompileInfo>();
    if (compileInfo == nullptr || compileInfo->npuArch != NpuArch::DAV_3510) {
        return false;
    }
    const auto* xDesc = context_->GetInputDesc(TRANSPOSE_X_INDEX);
    const auto* filterDesc = context_->GetInputDesc(TRANSPOSE_FILTER_INDEX);
    const auto* yDesc = context_->GetOutputDesc(Y_INDEX);
    if (xDesc == nullptr || filterDesc == nullptr || yDesc == nullptr ||
        xDesc->GetDataType() != ge::DT_BF16 || filterDesc->GetDataType() != ge::DT_BF16 ||
        yDesc->GetDataType() != ge::DT_BF16 || runInfo_.outBackpropFormat != ge::FORMAT_NCDHW ||
        runInfo_.filterFormat != ge::FORMAT_NCDHW || runInfo_.yFormat != ge::FORMAT_NCDHW ||
        hasScaleFlag_ || runInfo_.quantMode != static_cast<uint8_t>(QuantMode::NO_QUANT) ||
        runInfo_.offsetX != 0 || runInfo_.enRelu != 0) {
        return false;
    }
    const auto* biasDesc = context_->GetOptionalInputDesc(BAIS_INDEX);
    if (hasBiasFlag_ && (biasDesc == nullptr || biasDesc->GetDataType() != ge::DT_FLOAT)) {
        return false;
    }
    PolyphasePlatformInfo platform{};
    if (!BuildPlatform(compileInfo, platformInfo_, coreNum_, platform)) {
        return false;
    }
    PolyphaseInput input{};
    PolyphasePlan plan{};
    return BuildPlannerInput(runInfo_, hasBiasFlag_, platform, input) &&
           SolvePolyphasePlan(input, platform.aicoreNum, plan);
}

ge::graphStatus Conv3DDXV2InnerProductWTileTiling::DoPolyphaseLibApiTiling()
{
    const auto* compileInfo = context_->GetCompileInfo<Conv3DBackpropV2CompileInfo>();
    PolyphasePlatformInfo platform{};
    PolyphaseInput input{};
    PolyphasePlan plan{};
    if (!BuildPlatform(compileInfo, platformInfo_, coreNum_, platform) ||
        !BuildPlannerInput(runInfo_, hasBiasFlag_, platform, input) ||
        !SolvePolyphasePlan(input, platform.aicoreNum, plan) ||
        !ApplyPolyphase(input, plan, tilingData_)) {
        return ge::GRAPH_PARAM_INVALID;
    }
    loadB2Condition_ = Conv3DInnerProductWTileContract::kLoadB2;
    kernelSplitMode_ = Conv3DInnerProductWTileContract::kKernelSplit;
    groupConvMode_ = Conv3DInnerProductWTileContract::kGroupMode;
    loadB1Condition_ = Conv3DInnerProductWTileContract::kLoadB1;
    tilingRunInfo_.enableVecTransFlag = true;
    tilingRunInfo_.enableFullLoadTiling = plan.residencyMode == kPolyphaseAllPhaseB1;
    tilingRunInfo_.enableSplitKernelFlag = false;
    tilingRunInfo_.enableSplitK = false;
    tilingRunInfo_.useUbAccumForSplitK = false;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Conv3DDXV2InnerProductWTileTiling::GetPolyphaseWorkspaceSize()
{
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    if (workspaces == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspaces[0] = static_cast<size_t>(kWorkspaceAlign);
    return ge::GRAPH_SUCCESS;
}

uint64_t Conv3DDXV2InnerProductWTileTiling::GetPolyphaseTilingKey() const
{
    return Conv3DInnerProductWTileContract::kRawTilingKey;
}

bool Conv3DDXV2InnerProductWTileTiling::IsCapable()
{
    if (IsPolyphaseCapable()) {
        selectedMode_ = SelectedMode::POLYPHASE_P9;
        return true;
    }
    if (IsOneDimCapable()) {
        selectedMode_ = SelectedMode::ONE_DIM_W_TILE;
        return true;
    }
    selectedMode_ = SelectedMode::NONE;
    return false;
}

ge::graphStatus Conv3DDXV2InnerProductWTileTiling::DoLibApiTiling()
{
    if (selectedMode_ == SelectedMode::POLYPHASE_P9) {
        return DoPolyphaseLibApiTiling();
    }
    if (selectedMode_ == SelectedMode::ONE_DIM_W_TILE) {
        return DoOneDimLibApiTiling();
    }
    return ge::GRAPH_FAILED;
}

ge::graphStatus Conv3DDXV2InnerProductWTileTiling::GetWorkspaceSize()
{
    if (selectedMode_ == SelectedMode::POLYPHASE_P9) {
        return GetPolyphaseWorkspaceSize();
    }
    return Conv3DDXV2InnerProductTiling::GetWorkspaceSize();
}

uint64_t Conv3DDXV2InnerProductWTileTiling::GetTilingKey() const
{
    if (selectedMode_ == SelectedMode::POLYPHASE_P9) {
        return GetPolyphaseTilingKey();
    }
    return Conv3DInnerProductWTileContract::kOneDimRawTilingKey;
}

} // namespace Conv
} // namespace NN
} // namespace Ops
