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
 * \file conv3d_backprop_input_v2_1d_w_tile_tiling.cpp
 * \brief 1D grouped convolution W-axis L1 tiling template.
 */

#include <algorithm>
#include <cstdint>
#include <limits>

#include <graph/utils/type_utils.h>
#include <log/log.h>

#include "conv/common/op_host/op_tiling/conv_platform_util.h"
#include "conv3d_backprop_input_v2_1d_w_tile_tiling.h"

namespace {
constexpr uint8_t ENABLE_1D_W_TILE = 5;
constexpr uint8_t REVERSE_ONLY = 2;
constexpr uint8_t NO_SPLIT_KERNEL = 0;
constexpr uint64_t M0 = 16;
constexpr uint64_t N0 = 16;
constexpr uint64_t MAX_BASE_M = 256;
constexpr uint64_t A1_BUFFER_COUNT = 2;
constexpr uint64_t L1_SAFETY_BYTES = 16 * 1024;
constexpr uint64_t BLOCK_BYTES = 32;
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

bool Conv3DDXV2OneDimWTileTiling::HasSupportedContract() const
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
    // The generic Conv3D backprop kernel toggles Cube HF32 mode in Init/End.  This dedicated kernel currently
    // implements the standard FP32 path only, so preserve enable_hf32 semantics by falling back to that kernel.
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
    // The actual Ascend 950 op definition and binary configurations only provide NCDHW for HiFloat8/Float8.
    // The public Conv3DTransposeV2 contract permits NDHWC only for groups == 1.  Group convolution uses NCDHW.
    if ((isHiFloat8 || isFloat8E4M3) && (!isNcdhwIo || runInfo_.filterFormat != ge::FORMAT_NCDHW)) {
        return false;
    }
    if (isNdhwcIo && runInfo_.groups != 1) {
        return false;
    }
    if (hasBiasFlag_ || hasScaleFlag_ || runInfo_.quantMode != static_cast<uint8_t>(QuantMode::NO_QUANT) ||
        runInfo_.offsetX != 0) {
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

bool Conv3DDXV2OneDimWTileTiling::IsCapable()
{
    if (context_->GetCompileInfo<Conv3DBackpropV2CompileInfo>()->npuArch != NpuArch::DAV_3510) {
        return false;
    }
    if (!HasSupportedContract()) {
        return false;
    }

    const uint64_t alignedCin = AlignUp(static_cast<uint64_t>(runInfo_.dedx_cin_g), N0);
    const uint64_t alignedCout = AlignUp(static_cast<uint64_t>(runInfo_.dedy_cout_g), blockSize_);
    const uint64_t effectiveW = static_cast<uint64_t>(runInfo_.kernel_w - 1) * runInfo_.dilation_w + 1;
    const uint64_t wholeA1W = AlignUp(static_cast<uint64_t>(runInfo_.dedx_w), M0) + effectiveW - 1;
    const uint64_t wholeA1Bytes = wholeA1W * alignedCout * dtypeByteL0a_;
    const uint64_t fullB1Bytes = alignedCin * alignedCout * runInfo_.kernel_w * dtypeByteL0b_;

    // Keep short-W and Wk=1 cases on the existing full-load/small-kernel templates. This template is only for
    // shapes whose complete 1D A1 window cannot coexist with the full B1 in L1.
    if (wholeA1Bytes + fullB1Bytes + L1_SAFETY_BYTES <= platformInfo_.l1_size) {
        return false;
    }

    // Reject resource-infeasible shapes during template selection. Returning GRAPH_FAILED later from
    // DoLibApiTiling stops the template chain instead of falling back to the existing kernel-split templates.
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

ge::graphStatus Conv3DDXV2OneDimWTileTiling::DoLibApiTiling()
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

} // namespace Conv
} // namespace NN
} // namespace Ops
