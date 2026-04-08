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
 * \file conv3d_backprop_input_v2_inner_product_split_k_tiling.cpp
 * \brief
 */

#include "conv3d_backprop_input_v2_inner_product_split_k_tiling.h"
#include <map>
#include <numeric>
#include <log/log.h>
#include <util/math_util.h>
#include <graph/utils/type_utils.h>
#include <register/op_impl_registry.h>
#include "op_host/tiling_templates_registry.h"
#include "op_host/tiling_key.h"
#include "conv/common/op_host/op_tiling/platform_util.h"
#include "conv/conv3d_backprop_input_v2/op_kernel/conv3d_backprop_input_v2_arch35_tiling_key.h"

using Ops::NN::Optiling::RecursiveSum;

namespace {
constexpr uint64_t MAX_K_VALUE_SPLIT_K = 65536;
constexpr uint8_t NO_TILING_HWK = 0;
constexpr uint8_t TILING_HK = 1;
constexpr uint8_t TILING_HK_WK = 2;
}

namespace Ops {
namespace NN {
namespace Conv {

bool Conv3DDXV2InnerProductSplitKTiling::IsCapable()
{
    if (context_->GetCompileInfo<Conv3DBackpropV2CompileInfo>()->npuArch !=
        NpuArch::DAV_3510 &&
        !IsSocVersionFuse(context_)) {
        return false;
    }

    // K轴大小: Cout * H * W * k0，当K轴大于65536时启用SplitK切分策略
    uint64_t kValue = static_cast<uint64_t>(runInfo_.dedy_cout_g) *
                      runInfo_.kernel_h * runInfo_.kernel_w * blockSize_;

    return kValue > MAX_K_VALUE_SPLIT_K;
}

void Conv3DDXV2InnerProductSplitKTiling::CalcKSegment()
{
    // HkWkK0 = H * W * k0，表示每个Cout元素对应的K维度大小
    uint64_t hkWkK0 = static_cast<uint64_t>(runInfo_.kernel_h) * runInfo_.kernel_w * blockSize_;

    // CoutThreshold: 每个K段能容纳的Cout数量
    // 计算公式: CoutThreshold = 65536 / HkWkK0
    // 当HkWkK0 >= 65536时，CoutThreshold = dedy_cout（不分段，按照原始的策略）
    uint32_t coutThreshold = (hkWkK0 >= MAX_K_VALUE_SPLIT_K) ? runInfo_.dedy_cout_g : Ops::Base::CeilDiv(MAX_K_VALUE_SPLIT_K, hkWkK0);

    // CoutSegmentCount: Cout方向的分段数量
    // 计算公式: CoutSegmentCount = ceil(Cout / CoutThreshold)
    uint32_t coutSegmentCount = Ops::Base::CeilDiv(static_cast<uint32_t>(runInfo_.dedy_cout_g), coutThreshold);

    // kSegment: 每个段的 Cout 数量
    tilingRunInfo_.kSegment = static_cast<uint64_t>(coutThreshold);

    // kSegmentTail：循环尾块
    tilingRunInfo_.kSegmentTail = runInfo_.dedy_cout_g - (coutSegmentCount - 1) * tilingRunInfo_.kSegment;

    // kValueSegment: 每次循环计算的 K 大小 = kSegment * HkWkK0
    tilingRunInfo_.kValueSegment = tilingRunInfo_.kSegment * hkWkK0;

    // splitKMode = 0: 不分段（当CoutSegmentCount <= 1时）
    // splitKMode = 1: 分段（当CoutSegmentCount > 1时）
    splitKMode_ = (coutSegmentCount > 1) ? 1 : 0;
    tilingRunInfo_.enableSplitK = splitKMode_;

    OP_LOGD(opName_, "Enable inner product split K tiling: kValue=%lu, kSegment=%lu, kValueSegment=%lu, kSegmentTail=%lu,"
            "splitKMode_=%u, hkWkK0=%lu, coutThreshold=%u, coutSegmentCount=%u, dedy_cout_g=%d",
            tilingRunInfo_.kValue, tilingRunInfo_.kSegment, tilingRunInfo_.kValueSegment, tilingRunInfo_.kSegmentTail, splitKMode_,
            hkWkK0, coutThreshold, coutSegmentCount, runInfo_.dedy_cout_g);
}

ge::graphStatus Conv3DDXV2InnerProductSplitKTiling::GetShapeAttrsInfo()
{
    if (context_->GetCompileInfo<Conv3DBackpropV2CompileInfo>()->npuArch !=
        NpuArch::DAV_3510 && !IsSocVersionFuse(context_)) {
        return ge::GRAPH_SUCCESS;
    }

    if (Conv3DDXV2InnerProductTiling::GetPublicShapeAttrsInfo() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    tilingRunInfo_.m0 = BLOCK_CUBE;
    tilingRunInfo_.n0 = BLOCK_CUBE;
    tilingRunInfo_.k0 = static_cast<uint32_t>(blockSize_);
    tilingRunInfo_.mValue = Ops::Base::CeilAlign(
        static_cast<uint64_t>(runInfo_.dedx_h) * runInfo_.dedx_w, static_cast<uint64_t>(tilingRunInfo_.m0));
    tilingRunInfo_.nValue =
        Ops::Base::CeilAlign(static_cast<uint64_t>(runInfo_.dedx_cin_g), static_cast<uint64_t>(tilingRunInfo_.n0));
    tilingRunInfo_.kValue = static_cast<uint64_t>(runInfo_.kernel_h) * runInfo_.kernel_w * runInfo_.dedy_cout1_g *
                            tilingRunInfo_.k0;
    tilingRunInfo_.lenHkWkC0 = runInfo_.kernel_h * runInfo_.kernel_w * tilingRunInfo_.k0;

    int64_t bpPadRight = runInfo_.dedx_w - (static_cast<int64_t>(runInfo_.dedy_w - 1) * runInfo_.stride_w + 1) +
        (runInfo_.kernel_w - 1) * runInfo_.dilation_w - runInfo_.backprop_pad_l;
    uint32_t minBaseN = BLOCK_CUBE;
    uint32_t minBaseM = MAX_BASE_MN;
    int32_t curHo = Conv3DDXV2InnerProductTiling::CalFmapH(minBaseM);
    uint64_t minA1Size = static_cast<uint64_t>(dtypeByteL0a_) * curHo *
        runInfo_.dedy_w * runInfo_.stride_w * blockSize_;
    uint64_t minB1Size = static_cast<uint64_t>(dtypeByteL0b_) * tilingRunInfo_.lenHkWkC0 * minBaseN;
    if ((minA1Size + minB1Size) <= platformInfo_.l1_size &&
        runInfo_.backprop_pad_l <= PAD_DIM_UP && bpPadRight <= PAD_DIM_UP &&
        runInfo_.backprop_pad_u <= PAD_DIM_UP && runInfo_.backprop_pad_d <= PAD_DIM_UP &&
        runInfo_.dilation_h <= PAD_DIM_UP && runInfo_.dilation_w <= PAD_DIM_UP) {
        tilingRunInfo_.tilingHkWkMode = NO_TILING_HWK;
    } else {
        runInfo_.initOutputFlag = 1;
        minB1Size /= runInfo_.kernel_h;
        curHo = Conv3DDXV2InnerProductTiling::CalFmapH(minBaseM, true);
        minA1Size = static_cast<uint64_t>(dtypeByteL0a_) * curHo *
            runInfo_.dedy_w * runInfo_.stride_w * blockSize_;
        if ((minA1Size + minB1Size) <= platformInfo_.l1_size && runInfo_.dilation_w <= PAD_DIM_UP &&
            runInfo_.backprop_pad_l <= PAD_DIM_UP && bpPadRight <= PAD_DIM_UP) {
            tilingRunInfo_.tilingHkWkMode = TILING_HK;
            tilingRunInfo_.lenHkWkC0 = runInfo_.kernel_w * tilingRunInfo_.k0;
            tilingRunInfo_.kValue = runInfo_.kernel_w * runInfo_.dedy_cout1_g * tilingRunInfo_.k0;
        } else {
            tilingRunInfo_.tilingHkWkMode = TILING_HK_WK;
            tilingRunInfo_.lenHkWkC0 = tilingRunInfo_.k0;
            tilingRunInfo_.kValue = runInfo_.dedy_cout1_g * tilingRunInfo_.k0;
        }
    }
    SetGroupConvMode(tilingData_.conv3DDxTiling);

    if (runInfo_.outBackpropFormat != ge::FORMAT_NCDHW || runInfo_.filterFormat != ge::FORMAT_NCDHW ||
        runInfo_.yFormat != ge::FORMAT_NCDHW || tilingRunInfo_.tilingHkWkMode != NO_TILING_HWK ||
        static_cast<int32_t>(dtypeByteL0b_) != ge::GetSizeByDataType(ge::DT_BF16) ||
        static_cast<uint32_t>(runInfo_.dedy_cout) > C04_COUT_SIZE ||
        (runInfo_.kernel_h == 1 && runInfo_.kernel_w == 1) || runInfo_.stride_h != 1 ||
        runInfo_.stride_w != 1 || runInfo_.dilation_h != 1 || runInfo_.dilation_w != 1 ||
        (runInfo_.dedy_h == 1 && runInfo_.dedy_w == 1) || groupConvMode_ == TILING_GROUP_MODE_ENLARGE) {
        tilingRunInfo_.enableC04Flag = false;
    } else {
        int64_t c04HalfUbSize = (platformInfo_.ub_size - VECTOR_REG_WIDTH - (VECTOR_REG_WIDTH >> 3) - ONE_BLOCK_SIZE) >> 1;
        int64_t minNdUbSize = static_cast<int64_t>(C04_COUT_SIZE) * BLOCK_CUBE * runInfo_.kernel_d *
                              runInfo_.kernel_h *
                              runInfo_.kernel_w * dtypeByteL0b_;
        int64_t minNzUbSize = Ops::Base::CeilAlign(
                                  static_cast<int64_t>(runInfo_.kernel_h) * runInfo_.kernel_w * C04_COUT_SIZE,
                                  static_cast<int64_t>(blockSize_)) *
                              BLOCK_CUBE * dtypeByteL0b_;
        if (minNdUbSize > c04HalfUbSize || minNzUbSize > c04HalfUbSize) {
            tilingRunInfo_.enableC04Flag = false;
        } else {
            tilingRunInfo_.enableC04Flag = true;
        }
    }

    if (tilingRunInfo_.enableC04Flag) {
        tilingRunInfo_.kValue = Ops::Base::CeilAlign(
            static_cast<uint64_t>(runInfo_.kernel_h) * runInfo_.kernel_w * C04_COUT_SIZE,
            static_cast<uint64_t>(tilingRunInfo_.k0));
        tilingRunInfo_.lenHkWkC0 = tilingRunInfo_.kValue;
    }

    CalcKSegment();

    return ge::GRAPH_SUCCESS;
}

void Conv3DDXV2InnerProductSplitKTiling::AdjustBaseMNK(
    L0TilingParams& l0Params, const TilingRunInfo tilingRunInfo)
{
    // 先调用父类逻辑，计算baseM/baseN/baseK的基本值
    Conv3DDXV2InnerProductTiling::AdjustBaseMNK(l0Params, tilingRunInfo);

    // 如果未启用SplitK，则直接返回
    if (!tilingRunInfo_.enableSplitK) {
        return;
    }

    // SplitK核心约束: baseK不能超过kValueSegment
    // kValueSegment = kSegment * HkWkK0，是每次循环计算的 K 大小
    // 必须使用 uint64_t，避免截断风险
    uint64_t kValueSegment = tilingRunInfo_.kValueSegment;
    uint32_t hkWkK0 = static_cast<uint32_t>(runInfo_.kernel_h) * runInfo_.kernel_w * blockSize_;
    OP_LOGD(opName_, "Split K AdjustBaseMNK: before baseM=%u, baseN=%u, baseK=%u, "
            "kValueSegment=%lu, kSegment=%lu, k0=%u",
            l0Params.baseM, l0Params.baseN, l0Params.baseK,
            kValueSegment, tilingRunInfo_.kSegment, tilingRunInfo_.k0);

    if (l0Params.baseK > kValueSegment) {
        // kValueSegment是k0对齐的
        l0Params.baseK = kValueSegment;
    } else if (l0Params.baseK > hkWkK0 && l0Params.baseK % hkWkK0 != 0) {
        // todo 临时使用 对于只切Cout需要baseK是hkWkK0的倍数，直接对齐到最近的大小
        l0Params.baseK = Ops::Base::CeilAlign(l0Params.baseK, hkWkK0);
    }

    // 重新检查L0约束，确保baseM/baseN仍然合法
    uint32_t l0abMaxNum = platformInfo_.l0_ab_size / l0Params.al0Pbuffer / dtypeByteL0a_;
    uint32_t maxL0ABaseM = l0abMaxNum / std::max(l0Params.baseN, tilingRunInfo_.m0);
    uint32_t maxL0ABaseN = l0abMaxNum / std::max(l0Params.baseM, tilingRunInfo_.m0);

    l0Params.baseM = std::min(l0Params.baseM, maxL0ABaseM);
    l0Params.baseN = std::min(l0Params.baseN, maxL0ABaseN);

    // 确保baseK不小于k0（最小单位）
    l0Params.baseK = std::max(l0Params.baseK, tilingRunInfo_.k0);

    OP_LOGD(opName_, "Split K AdjustBaseMNK: after baseM=%u, baseN=%u, baseK=%u",
            l0Params.baseM, l0Params.baseN, l0Params.baseK);
}

uint64_t Conv3DDXV2InnerProductSplitKTiling::GetTilingKey() const
{
    // TilingKey用于区分不同的tiling策略组合
    // splitKMode: 0-不分段，1-分段
    // 不同的splitKMode会对应不同的kernel实现逻辑
    const uint64_t tilingKey = GET_TPL_TILING_KEY(
        loadB2Condition_,
        0,
        groupConvMode_,
        true,
        loadB1Condition_,
        splitKMode_);
    OP_LOGD(context_->GetNodeName(), "loadB2Condition_, loadB1Condition_, splitKMode_ is: [%u, %u, %u]", loadB2Condition_, loadB1Condition_, splitKMode_);
    return tilingKey;
}

ge::graphStatus Conv3DDXV2InnerProductSplitKTiling::GetWorkspaceSize()
{
    ge::graphStatus ret = Conv3DDXV2InnerProductTiling::GetWorkspaceSize();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    if (!tilingRunInfo_.enableSplitK) {
        return ge::GRAPH_SUCCESS;
    }

    auto yDtype = context_->GetOutputDesc(Y_INDEX)->GetDataType();
    bool supportFp32Accum = (runInfo_.yFormat == ge::FORMAT_NCDHW) &&
        (yDtype == ge::DT_FLOAT16 || yDtype == ge::DT_BF16);
    if (!supportFp32Accum) {
        return ge::GRAPH_SUCCESS;
    }

    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);

    uint64_t singleCoreUsrSpaceSize =
        Ops::Base::CeilAlign(tilingData_.conv3DDxTiling.singleCoreM,
            static_cast<uint64_t>(tilingData_.conv3DDxTiling.baseM)) *
        Ops::Base::CeilAlign(tilingData_.conv3DDxTiling.singleCoreCin,
            static_cast<uint64_t>(tilingData_.conv3DDxTiling.baseN)) *
        tilingData_.conv3DDxTiling.singleCoreDin * sizeof(float);
    uint64_t usrSpaceSizeForSplitCout = tilingData_.params.coreNum * singleCoreUsrSpaceSize;
    workspaces[0] += usrSpaceSizeForSplitCout;
    OP_LOGD(opName_, "Enable split Cout fp32 accumulation, usrSpaceSize = %lu", usrSpaceSizeForSplitCout);
    return ge::GRAPH_SUCCESS;
}

REGISTER_TILING_TEMPLATE("Conv3DBackpropInputV2", Conv3DDXV2InnerProductSplitKTiling, 96);

} // namespace Conv
} // namespace NN
} // namespace Ops
