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
 * \brief Special kernel split tiling for D=1, group=1, NCDHW I/O, NDHWC filter, split-H only.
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
        static_cast<uint64_t>(runInfo_.kernel_h / runInfo_.stride_h) * runInfo_.kernel_w * blockSize_;
    kernelSplitPara_.splitHkWkC0 =
        static_cast<uint64_t>(kernelSplitPara_.maxSplitKh) * kernelSplitPara_.maxSplitKw * blockSize_;
    kernelSplitPara_.isKernelSplitOnlyH = true;
    kernelSplitPara_.isA16W8 = false;
    kernelSplitPara_.isA16W8GroupNoEnlarge = false;

    return true;
}

bool Conv3DDXV2KernelSplitSpecialTiling::IsCapable()
{
    if (context_->GetCompileInfo<Conv3DBackpropV2CompileInfo>()->npuArch !=
        NpuArch::DAV_3510 && !IsSocVersionFuse(context_)) {
        return false;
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

    if (!CheckDtypeCompatibility() || !CheckBasicConstraints() || !CheckShapeValue() ||
        !CheckSpecialKernelConstraints()) {
        tilingRunInfo_.enableSplitKernelFlag = false;
        return ge::GRAPH_SUCCESS;
    }

    if (!TryInitKernelSplitParam()) {
        tilingRunInfo_.enableSplitKernelFlag = false;
        return ge::GRAPH_SUCCESS;
    }

    constexpr uint32_t bestBaseMN = 256;
    if (!CheckKernelSplitHEnable(bestBaseMN)) {
        tilingRunInfo_.enableSplitKernelFlag = false;
        return ge::GRAPH_SUCCESS;
    }

    tilingRunInfo_.enableSplitKernelFlag = true;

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

ge::graphStatus Conv3DDXV2KernelSplitSpecialTiling::DoLibApiTiling()
{
    OP_LOGD(opName_, "Enable kernel split special tiling (D=1, group=1, NCDHW/NDHWC, split-H)");
    ge::graphStatus ret = Conv3DDXV2KernelSplitTiling::DoLibApiTiling();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    PrintSpecialTilingSummary();
    return ge::GRAPH_SUCCESS;
}

void Conv3DDXV2KernelSplitSpecialTiling::PrintSpecialTilingSummary()
{
    OP_LOGD(opName_, "KernelSplitSpecial: D=%d, group=%d, inFmt=NCDHW, filterFmt=NDHWC, "
            "splitMode=H, baseM=%u, baseN=%u, baseK=%u, "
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
