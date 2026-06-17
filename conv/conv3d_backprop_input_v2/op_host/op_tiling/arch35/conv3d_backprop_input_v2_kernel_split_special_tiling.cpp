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
 * \file conv3d_backprop_input_v2_kernel_split_special_tiling.cpp
 * \brief Special kernel split tiling for D=1, group=1, NCDHW I/O, NDHWC filter, B L1 full load.
 */

#include "conv3d_backprop_input_v2_kernel_split_special_tiling.h"
#include <log/log.h>
#include "error_util.h"
#include <util/math_util.h>
#include <register/op_impl_registry.h>
#include <graph/utils/type_utils.h>
#include "op_host/tiling_templates_registry.h"
#include "op_host/tiling_key.h"
#include "conv/common/op_host/op_tiling/conv_platform_util.h"
#include "conv/conv3d_backprop_input_v2/op_kernel/conv3d_backprop_input_v2_arch35_tiling_key.h"

namespace {
constexpr uint32_t SPECIAL_KERNEL_SPLIT_H = 2;
constexpr uint32_t L0A_SIZE = 65536;
constexpr uint32_t L0B_SIZE = 65536;
} // namespace

namespace Ops {
namespace NN {
namespace Conv {

bool Conv3DDXV2KernelSplitSpecialTiling::CheckSpecialKernelConstraints() const
{
    // D=1: no depth loop
    if (runInfo_.kernel_d != 1 || runInfo_.dedx_d != 1 || runInfo_.dedy_d != 1) {
        return false;
    }

    // group=1: no group convolution
    if (runInfo_.groups != 1) {
        return false;
    }

    // Format: I/O NCDHW, Filter NDHWC
    if (runInfo_.outBackpropFormat != ge::FORMAT_NCDHW ||
        runInfo_.yFormat != ge::FORMAT_NCDHW ||
        runInfo_.filterFormat != ge::FORMAT_NDHWC) {
        return false;
    }

    // Dilation must be 1
    if (runInfo_.dilation_h != 1 || runInfo_.dilation_w != 1) {
        return false;
    }

    // Pad must be symmetric
    if (runInfo_.pad_u != runInfo_.pad_d || runInfo_.pad_l != runInfo_.pad_r) {
        return false;
    }

    // No offsetX in this special path.
    if (runInfo_.offsetX != 0) {
        return false;
    }

    if (runInfo_.backprop_pad_u < 0 || runInfo_.backprop_pad_l < 0 || runInfo_.backprop_pad_r < 0) {
        return false;
    }

    // Special kernel only handles H-direction kernel split.
    if (runInfo_.stride_h < 2 || runInfo_.kernel_h < 2 || runInfo_.stride_h > runInfo_.kernel_h) {
        return false;
    }

    // kernel_h within range
    if (runInfo_.kernel_h > BLOCK_CUBE) {
        return false;
    }

    // cin and cout >= BLOCK_CUBE
    if (runInfo_.dedx_cin_g < BLOCK_CUBE || runInfo_.dedy_cout_g < BLOCK_CUBE) {
        return false;
    }

    if (hasBiasFlag_ || hasScaleFlag_) {
        return false;
    }

    return true;
}

bool Conv3DDXV2KernelSplitSpecialTiling::TryInitKernelSplitParam()
{
    // Kernel split H mode only
    kernelSplitPara_.curWi = runInfo_.dedx_w;
    kernelSplitPara_.curStrideW = runInfo_.stride_w;
    kernelSplitPara_.strideHW = runInfo_.stride_h;
    kernelSplitPara_.maxSplitKw = runInfo_.kernel_w;
    kernelSplitPara_.maxSplitKh = Ops::Base::CeilDiv(runInfo_.kernel_h, runInfo_.stride_h);
    kernelSplitPara_.splitHiWi =
        static_cast<uint64_t>(Ops::Base::CeilDiv(runInfo_.dedx_h, runInfo_.stride_h)) * runInfo_.dedx_w;
    kernelSplitPara_.subSplitHkWkC0 =
        static_cast<uint64_t>(kernelSplitPara_.maxSplitKh) * runInfo_.kernel_w * blockSize_;
    kernelSplitPara_.splitHkWkC0 =
        static_cast<uint64_t>(kernelSplitPara_.maxSplitKh) * kernelSplitPara_.maxSplitKw * blockSize_;
    kernelSplitPara_.isKernelSplitOnlyH = true;
    kernelSplitPara_.isA16W8 = false;
    kernelSplitPara_.isA16W8GroupNoEnlarge = false;

    return true;
}

bool Conv3DDXV2KernelSplitSpecialTiling::CheckBMatrixL1FullLoad() const
{
    uint64_t nValue = Ops::Base::CeilAlign(
        static_cast<uint64_t>(runInfo_.dedx_cin_g), static_cast<uint64_t>(BLOCK_CUBE));
    // B matrix full load: entire Cout*HkWk slice fits in L1
    uint64_t bMatrixSize = static_cast<uint64_t>(dtypeByteL0b_) *
                           kernelSplitPara_.subSplitHkWkC0 * runInfo_.dedy_cout1_g * nValue;
    // Must fit with at least one A buffer
    uint64_t minA1Size = static_cast<uint64_t>(dtypeByteL0a_) * BLOCK_CUBE *
                         runInfo_.dedy_w * runInfo_.stride_w * BLOCK_CUBE;
    return (bMatrixSize + minA1Size) <= platformInfo_.l1_size;
}

bool Conv3DDXV2KernelSplitSpecialTiling::CheckSpecialL1Size() const
{
    const conv_bp_v2_kernel::TConv3DInputV2Tiling& dxt = tilingData_.conv3DDxTiling;
    uint64_t a1Bytes = static_cast<uint64_t>(dxt.a1ElemCount) * dtypeByteL0a_;
    uint64_t b1Bytes = static_cast<uint64_t>(dxt.b1ElemCount) * dtypeByteL0b_;
    return a1Bytes + b1Bytes <= platformInfo_.l1_size;
}

bool Conv3DDXV2KernelSplitSpecialTiling::IsCapable()
{
    if (context_->GetCompileInfo<Conv3DBackpropV2CompileInfo>()->npuArch !=
        NpuArch::DAV_3510 && !IsSocVersionFuse(context_)) {
        return false;
    }

    if (Conv3DDXV2KernelSplitSpecialTiling::GetTilingFromRepo()) {
        isGetTilingFromRepo = true;
    }

    if (!tilingRunInfo_.enableSplitKernelFlag) {
        return false;
    }

    return true;
}

ge::graphStatus Conv3DDXV2KernelSplitSpecialTiling::GetShapeAttrsInfo()
{
    if (context_->GetCompileInfo<Conv3DBackpropV2CompileInfo>()->npuArch !=
        NpuArch::DAV_3510 && !IsSocVersionFuse(context_)) {
        return ge::GRAPH_SUCCESS;
    }

    if (Conv3DDXV2InnerProductTiling::GetPublicShapeAttrsInfo() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    if (!CheckSpecialKernelConstraints()) {
        tilingRunInfo_.enableSplitKernelFlag = false;
        return ge::GRAPH_SUCCESS;
    }

    if (!TryInitKernelSplitParam()) {
        tilingRunInfo_.enableSplitKernelFlag = false;
        return ge::GRAPH_SUCCESS;
    }

    if (!CheckBMatrixL1FullLoad()) {
        tilingRunInfo_.enableSplitKernelFlag = false;
        return ge::GRAPH_SUCCESS;
    }

    tilingRunInfo_.enableSplitKernelFlag = true;
    kernelSplitMode_ = SPECIAL_KERNEL_SPLIT_H;

    // Set tiling run info
    tilingRunInfo_.m0 = BLOCK_CUBE;
    tilingRunInfo_.n0 = BLOCK_CUBE;
    tilingRunInfo_.k0 = static_cast<uint32_t>(blockSize_);
    tilingRunInfo_.mValue = Ops::Base::CeilAlign(kernelSplitPara_.splitHiWi,
                                                  static_cast<uint64_t>(tilingRunInfo_.m0));
    tilingRunInfo_.nValue =
        Ops::Base::CeilAlign(static_cast<uint64_t>(runInfo_.dedx_cin_g),
                             static_cast<uint64_t>(tilingRunInfo_.n0));
    tilingRunInfo_.kValue = kernelSplitPara_.splitHkWkC0 * runInfo_.dedy_cout1_g;
    tilingRunInfo_.lenHkWkC0 =
        static_cast<uint64_t>(kernelSplitPara_.maxSplitKh) * kernelSplitPara_.maxSplitKw * tilingRunInfo_.k0;

    // Vec transpose not needed for NDHWC filter
    tilingRunInfo_.enableVecTransFlag = false;

    // B matrix full load, not cout full load
    kSCoutFullLoad_ = false;
    loadB1Condition_ = TPL_KERNEL_SPLIT_SPECIAL;

    return ge::GRAPH_SUCCESS;
}

uint64_t Conv3DDXV2KernelSplitSpecialTiling::GetTilingKey() const
{
    const uint64_t tilingKey = GET_TPL_TILING_KEY(
        loadB2Condition_, kernelSplitMode_, TPL_GROUP_MODE_ORIGIN, true, TPL_KERNEL_SPLIT_SPECIAL);
    OP_LOGD(context_->GetNodeName(),
        "KernelSplitSpecial tiling key params: loadB2Condition=%u, loadB1Condition=%u, kernelSplitMode=%u",
        loadB2Condition_, TPL_KERNEL_SPLIT_SPECIAL, kernelSplitMode_);
    return tilingKey;
}

void Conv3DDXV2KernelSplitSpecialTiling::InitBaseMNK(L0TilingParams& l0Params)
{
    l0Params.al0Pbuffer = DB_ON;
    l0Params.bl0Pbuffer = DB_ON;
    l0Params.cl0Pbuffer = DB_OFF;

    // Kernel split H with B full load optimization
    uint32_t bestBaseM = BASIC_BLOCK_SIZE_512;
    uint32_t bestBaseN = BASIC_BLOCK_SIZE_128;
    uint32_t bestBaseK = BASIC_BLOCK_SIZE_64 / dtypeByteL0b_;

    l0Params.baseM = bestBaseM;
    l0Params.baseN = bestBaseN;
    l0Params.baseK = bestBaseK;

    if (IsSocVersionFuse(context_)) {
        CloseL0PingPong(l0Params);
    }

    AdjustBaseMNK(l0Params, tilingRunInfo_);
}

void Conv3DDXV2KernelSplitSpecialTiling::CalStepK(L1TilingParams& l1Params, const L0TilingParams& l0Params)
{
    // B matrix full load
    l1Params.al1Pbuffer = DB_ON;
    l1Params.bl1Pbuffer = DB_OFF;
    l1Params.stepKa = ONE_U32;
    l1Params.stepKb = ONE_U32;

    Conv3DDXV2InnerProductTiling::LadderMatchStepKWithFullLoad(l1Params, l0Params);
}

void Conv3DDXV2KernelSplitSpecialTiling::SetTilingCondition(
    const CoreTilingParams& coreParams, const L1TilingParams& l1Params,
    [[maybe_unused]] const L0TilingParams& l0Params)
{
    a1DbFlag_ = l1Params.al1Pbuffer == DB_ON;
    b1DbFlag_ = l1Params.bl1Pbuffer == DB_ON;
    // NDHWC filter: only reverse needed
    loadB2Condition_ = B2_REVERSE_ONLY;
}

ge::graphStatus Conv3DDXV2KernelSplitSpecialTiling::DoLibApiTiling()
{
    OP_LOGD(opName_, "Enable kernel split special tiling (D=1, group=1, NCDHW/NDHWC, B full load)");
    if (isGetTilingFromRepo) {
        OP_LOGD(context_->GetNodeName(),
                "Conv3DBackpropInputV2: KernelSplitSpecial get tiling from repo success.");
        SetSpecialKernelScalarTiling();
        if (!CheckSpecialL1Size()) {
            CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "kernel split special params exceed max L1 limit size.");
            return ge::GRAPH_FAILED;
        }
        PrintSpecialTilingSummary();
        return ge::GRAPH_SUCCESS;
    }

    // Initialize L0 base block
    L0TilingParams l0Params;
    InitBaseMNK(l0Params);

    // Initialize L1 params
    L1TilingParams l1Params;
    Conv3DDXV2KernelSplitTiling::InitL1Params(l1Params, l0Params);

    // Set single core info
    CoreTilingParams coreParams;
    Conv3DDXV2KernelSplitTiling::SetSingleCoreInfo(coreParams, l0Params);

    // Calculate K step (B full load)
    CalStepK(l1Params, l0Params);

    // Validate L1 params
    if (!Conv3DDXV2KernelSplitTiling::IsL1ParamsValid(l1Params, l0Params)) {
        Conv3DDXV2KernelSplitTiling::LegalProtection(l1Params, l0Params);
        if (Conv3DDXV2KernelSplitTiling::IsL1ParamsValid(l1Params, l0Params)) {
            Conv3DDXV2KernelSplitTiling::SetSingleCoreInfo(coreParams, l0Params);
        } else {
            CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "params exceed max L1 limit size.");
            return ge::GRAPH_FAILED;
        }
    }

    // Adjust baseK for kernel split alignment
    if (tilingRunInfo_.lenHkWkC0 != kernelSplitPara_.subSplitHkWkC0 &&
        l0Params.baseK != tilingRunInfo_.k0) {
        uint32_t cout1A1 = l1Params.stepKa * l0Params.baseK / tilingRunInfo_.lenHkWkC0;
        uint32_t cout1B1 = l1Params.stepKb * l0Params.baseK / tilingRunInfo_.lenHkWkC0;
        ShrinkBaseKForKernelSplit(l1Params, l0Params, cout1A1, cout1B1);
    }

    // Set tiling data
    Conv3DDXV2KernelSplitTiling::SetTilingData(coreParams, l1Params, l0Params);
    SetSpecialKernelScalarTiling();
    if (!CheckSpecialL1Size()) {
        CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "kernel split special params exceed max L1 limit size.");
        return ge::GRAPH_FAILED;
    }
    PrintSpecialTilingSummary();
    return ge::GRAPH_SUCCESS;
}

void Conv3DDXV2KernelSplitSpecialTiling::SetSpecialKernelScalarTiling()
{
    conv_bp_v2_kernel::TConv3DInputV2Tiling& dxt = tilingData_.conv3DDxTiling;
    dxt.al0Pbuffer = DB_ON;
    dxt.bl0Pbuffer = DB_ON;
    dxt.hiWi = static_cast<uint64_t>(dxt.hi) * dxt.wi;
    dxt.diHiWi = static_cast<uint64_t>(dxt.di) * dxt.hiWi;
    uint64_t hoWo = static_cast<uint64_t>(dxt.ho) * dxt.wo;
    dxt.doHoWo = static_cast<uint64_t>(dxt.dout) * hoWo;
    dxt.hoExpand = (static_cast<uint64_t>(dxt.ho) - 1) * dxt.strideH + 1;
    dxt.woExpand = (static_cast<uint64_t>(dxt.wo) - 1) * dxt.strideW + 1;
    dxt.hkWk = static_cast<uint64_t>(dxt.hk) * dxt.wk;
    dxt.coutAlign = static_cast<uint32_t>(
        Ops::Base::CeilAlign(static_cast<uint64_t>(dxt.cout), static_cast<uint64_t>(tilingRunInfo_.k0)));
    uint32_t cinAlign = static_cast<uint32_t>(
        Ops::Base::CeilAlign(static_cast<uint64_t>(dxt.singleCoreCin), static_cast<uint64_t>(tilingRunInfo_.n0)));
    uint32_t splitHk = Ops::Base::CeilDiv(dxt.hk, dxt.strideH);
    dxt.kTotal = static_cast<uint32_t>(static_cast<uint64_t>(dxt.coutAlign) * splitHk * dxt.wk);
    dxt.kIter = static_cast<uint32_t>(static_cast<uint64_t>(dxt.kTotal), dxt.baseK);
    uint64_t splitHiWi = Ops::Base::CeilDiv(static_cast<uint64_t>(dxt.hi), static_cast<uint64_t>(dxt.strideH)) * dxt.wi;
    dxt.mCnt = Ops::Base::CeilDiv(splitHiWi, dxt.singleCoreM);
    dxt.nCnt = Ops::Base::CeilDiv(static_cast<uint64_t>(dxt.cin), static_cast<uint64_t>(dxt.singleCoreCin));
    uint64_t specialTotalCnt = static_cast<uint64_t>(dxt.strideH) * dxt.batch * dxt.mCnt * dxt.nCnt;
    dxt.usedCoreNum = std::min(specialTotalCnt, static_cast<uint64_t>(coreNum_));
    dxt.calRound = dxt.usedCoreNum == 0 ? 0 : specialTotalCnt / dxt.usedCoreNum;
    dxt.tailCnt = dxt.usedCoreNum == 0 ? 0 : specialTotalCnt - dxt.calRound * dxt.usedCoreNum;
    uint32_t maxSplitHk = Ops::Base::CeilDiv(dxt.hk, dxt.strideH);
    uint32_t maxA1Ho = static_cast<uint32_t>(
        Ops::Base::CeilDiv(static_cast<uint64_t>(dxt.singleCoreM + dxt.wi - 1), static_cast<uint64_t>(dxt.wi)) +
        maxSplitHk - 1);
    maxA1Ho = std::min(maxA1Ho, dxt.ho);
    dxt.a1ElemCount = static_cast<uint32_t>(static_cast<uint64_t>(maxA1Ho) * dxt.woExpand * dxt.coutAlign);
    dxt.b1OffBytes = dxt.a1ElemCount * dtypeByteL0a_;
    dxt.b1ElemCount = static_cast<uint32_t>(static_cast<uint64_t>(splitHk) * dxt.wk * dxt.coutAlign * cinAlign);
    dxt.al0BufBytes = L0A_SIZE / dxt.al0Pbuffer;
    dxt.bl0BufBytes = L0B_SIZE / dxt.bl0Pbuffer;
    dxt.l0Pbuffer = std::min(dxt.al0Pbuffer, dxt.bl0Pbuffer);
    dxt.reserved = 0;
    tilingData_.params.coreNum = dxt.usedCoreNum;
}

void Conv3DDXV2KernelSplitSpecialTiling::PrintSpecialTilingSummary()
{
    OP_LOGD(opName_, "KernelSplitSpecial: D=%d, group=%d, inFmt=NCDHW, filterFmt=NDHWC, "
            "splitMode=H, B_fullLoad=true, baseM=%u, baseN=%u, baseK=%u, "
            "stepKa=%u, stepKb=%u",
            runInfo_.kernel_d, runInfo_.groups,
            tilingData_.conv3DDxTiling.baseM, tilingData_.conv3DDxTiling.baseN,
            tilingData_.conv3DDxTiling.baseK, tilingData_.conv3DDxTiling.stepKa,
            tilingData_.conv3DDxTiling.stepKb);
}

REGISTER_TILING_TEMPLATE("Conv3DBackpropInputV2", Conv3DDXV2KernelSplitSpecialTiling, 96);

} // namespace Conv
} // namespace NN
} // namespace Ops
