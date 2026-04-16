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
constexpr uint8_t NO_TILING_HWK = 0;
} // namespace

namespace Ops {
namespace NN {
namespace Conv {

bool Conv3DDXV2InnerProductSplitKTiling::IsCapable()
{
    if (context_->GetCompileInfo<Conv3DBackpropV2CompileInfo>()->npuArch != NpuArch::DAV_3510 &&
        !IsSocVersionFuse(context_)) {
        return false;
    }

    // 当前仅支持fp32累加
    if (static_cast<int32_t>(dtypeByteL0b_) != ge::GetSizeByDataType(ge::DT_FLOAT)
        && static_cast<int32_t>(dtypeByteL0a_) != ge::GetSizeByDataType(ge::DT_FLOAT)) {
        return false;
    }

    // 拦截c04和超大kernel
    if (tilingRunInfo_.tilingHkWkMode != NO_TILING_HWK || tilingRunInfo_.enableC04Flag) {
        splitKMode_ = 0;
        tilingRunInfo_.enableSplitK = splitKMode_;
        return false;
    }

    uint64_t kValue = static_cast<uint64_t>(runInfo_.dedy_cout1_g) * runInfo_.kernel_h * runInfo_.kernel_w * blockSize_;
    return kValue > MAX_K_VALUE_SPLIT_K;
}

void Conv3DDXV2InnerProductSplitKTiling::CalcKSegment()
{
    uint32_t hkWk = static_cast<uint32_t>(runInfo_.kernel_h) * runInfo_.kernel_w;

    // CoutThreshold: 每个K段能容纳的Cout数量
    // 计算公式: CoutThreshold = FloorAlign(65536 / HkWk, k0)
    uint32_t coutThreshold =
        (hkWk >= MAX_K_VALUE_SPLIT_K) ?
            runInfo_.dedy_cout_g :
            std::max(Ops::Base::FloorDiv(MAX_K_VALUE_SPLIT_K, hkWk), ONE_U32);
    coutThreshold = Ops::Base::FloorAlign(coutThreshold, tilingRunInfo_.k0);

    // CoutSegmentCount: Cout方向的分段数量
    // 计算公式: CoutSegmentCount = ceil(Cout / CoutThreshold)
    uint32_t coutSegmentCount =
        std::max(Ops::Base::CeilDiv(static_cast<uint32_t>(runInfo_.dedy_cout_g), coutThreshold), ONE_U32);

    tilingRunInfo_.kSegment = static_cast<uint64_t>(coutThreshold);
    tilingRunInfo_.kSegmentTail = runInfo_.dedy_cout_g - (coutSegmentCount - 1) * tilingRunInfo_.kSegment;

    // kValueSegment: 每次循环计算的 K 大小 = kSegment * HkWk，对齐到k0
    tilingRunInfo_.kValueSegment = Ops::Base::CeilAlign(tilingRunInfo_.kSegment * hkWk, static_cast<uint64_t>(tilingRunInfo_.k0));

    splitKMode_ = (coutSegmentCount > 1) ? 1 : 0;
    tilingRunInfo_.enableSplitK = splitKMode_;

    OP_LOGD(
        opName_,
        "Enable inner product split K tiling: kValue=%lu, kSegment=%lu, kValueSegment=%lu, kSegmentTail=%lu,"
        "splitKMode_=%u, hkWk=%lu, coutThreshold=%u, coutSegmentCount=%u, dedy_cout_g=%d",
        tilingRunInfo_.kValue, tilingRunInfo_.kSegment, tilingRunInfo_.kValueSegment, tilingRunInfo_.kSegmentTail,
        splitKMode_, hkWk, coutThreshold, coutSegmentCount, runInfo_.dedy_cout_g);
}

ge::graphStatus Conv3DDXV2InnerProductSplitKTiling::GetShapeAttrsInfo()
{
    if (Conv3DDXV2InnerProductTiling::GetShapeAttrsInfo() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    CalcKSegment();

    return ge::GRAPH_SUCCESS;
}

void Conv3DDXV2InnerProductSplitKTiling::AdjustBaseMNK(L0TilingParams& l0Params, const TilingRunInfo tilingRunInfo)
{
    // 调用父类逻辑，计算baseM/baseN/baseK的基本值
    Conv3DDXV2InnerProductTiling::AdjustBaseMNK(l0Params, tilingRunInfo);

    // 如果未启用SplitK，则直接返回
    if (!tilingRunInfo_.enableSplitK) {
        return;
    }

    if (l0Params.baseK > tilingRunInfo_.kValueSegment) {
        // kValueSegment是k0对齐的
        l0Params.baseK = tilingRunInfo_.kValueSegment;
    } else if (l0Params.baseK > tilingRunInfo_.lenHkWkC0 && l0Params.baseK % tilingRunInfo_.lenHkWkC0 != 0) {
        // 对于只切Cout需要baseK是hkWkK0的倍数，直接对齐到最近的大小
        l0Params.baseK = Ops::Base::CeilAlign(l0Params.baseK, static_cast<uint32_t>(tilingRunInfo_.lenHkWkC0));
    }

    // 重新检查L0约束，确保baseM/baseN仍然合法
    uint32_t l0abMaxNum = platformInfo_.l0_ab_size / l0Params.al0Pbuffer / dtypeByteL0a_;
    uint32_t maxL0ABaseM = l0abMaxNum / std::max(l0Params.baseN, tilingRunInfo_.m0);
    uint32_t maxL0ABaseN = l0abMaxNum / std::max(l0Params.baseM, tilingRunInfo_.m0);

    l0Params.baseM = std::min(l0Params.baseM, maxL0ABaseM);
    l0Params.baseN = std::min(l0Params.baseN, maxL0ABaseN);

    // 确保baseK不小于k0（最小单位）
    l0Params.baseK = std::max(l0Params.baseK, tilingRunInfo_.k0);

    OP_LOGD(
        opName_, "Split K AdjustBaseMNK: after baseM=%u, baseN=%u, baseK=%u", l0Params.baseM, l0Params.baseN,
        l0Params.baseK);
}

uint64_t Conv3DDXV2InnerProductSplitKTiling::GetTilingKey() const
{
    const uint64_t tilingKey =
        GET_TPL_TILING_KEY(loadB2Condition_, 0, groupConvMode_, true, loadB1Condition_, splitKMode_);
    OP_LOGD(
        context_->GetNodeName(), "loadB2Condition_, loadB1Condition_, splitKMode_ is: [%u, %u, %u]", loadB2Condition_,
        loadB1Condition_, splitKMode_);
    return tilingKey;
}

REGISTER_TILING_TEMPLATE("Conv3DBackpropInputV2", Conv3DDXV2InnerProductSplitKTiling, 101);

} // namespace Conv
} // namespace NN
} // namespace Ops