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
 * \file conv3d_backprop_input_v2_small_kernel_tiling.cpp
 * \brief small kernel tiling template: N-axis full load, M-axis split, maximize core utilization
 */

#include <map>
#include <numeric>
#include <log/log.h>
#include "error_util.h"
#include <util/math_util.h>
#include <graph/utils/type_utils.h>
#include <register/op_impl_registry.h>
#include "op_host/tiling_templates_registry.h"
#include "conv/common/op_host/op_tiling/conv_platform_util.h"
#include "conv/conv3d_backprop_input_v2/op_kernel/conv3d_backprop_input_v2_arch35_tiling_key.h"
#include "conv3d_backprop_input_v2_small_kernel_tiling.h"

namespace Ops {
namespace NN {
namespace Conv {

bool Conv3DDXV2SmallKernelTiling::IsCapable()
{
    if (!Conv3DDXV2InnerProductTiling::CheckSmallKernelEnable()) {
        return false;
    }

    uint64_t cinAlign = Ops::Base::CeilAlign(
        static_cast<uint64_t>(runInfo_.dedx_cin_g), static_cast<uint64_t>(tilingRunInfo_.n0));
    if (cinAlign > MAX_BASE_MN) {
        return false;
    }

    if (Conv3DDXV2InnerProductTiling::GetTilingFromRepo()) {
        isGetTilingFromRepo = true;
    }
    return true;
}

ge::graphStatus Conv3DDXV2SmallKernelTiling::DoLibApiTiling()
{
    OP_LOGD(opName_, "Enable small kernel tiling");
    tilingRunInfo_.enableSmallKernel = true;

    if (isGetTilingFromRepo) {
        OP_LOGD(context_->GetNodeName(),
                "Conv3DBackpropInputV2 AscendC: SmallKernel get tiling from knowledge_tiling success.");
        PrintTilingSummary();
        return ge::GRAPH_SUCCESS;
    }

    CoreTilingParams coreParams;
    L0TilingParams l0Params;
    SetSmallKernelCoreInfo(coreParams, l0Params);

    InitBaseMNK(l0Params);

    L1TilingParams l1Params;
    Conv3DDXV2InnerProductTiling::InitL1Params(l1Params, l0Params);

    CalStepK(l1Params, l0Params);

    if (!IsSmallKernelL1Valid(coreParams, l0Params)) {
        CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "small kernel params exceed max L1 limit size.");
        return ge::GRAPH_FAILED;
    }
    SetTilingCondition(coreParams, l1Params, l0Params);
    Conv3DDXV2InnerProductTiling::SetTilingData(coreParams, l1Params, l0Params);
    Conv3DDXV2InnerProductTiling::PrintTilingSummary();
    return ge::GRAPH_SUCCESS;
}

void Conv3DDXV2SmallKernelTiling::InitBaseMNK(L0TilingParams& l0Params)
{
    l0Params.al0Pbuffer = DB_OFF;
    l0Params.bl0Pbuffer = DB_OFF;
    l0Params.cl0Pbuffer = DB_OFF;

    uint64_t coutAlign = Ops::Base::CeilAlign(
        static_cast<uint64_t>(runInfo_.dedy_cout_g), static_cast<uint64_t>(tilingRunInfo_.k0));
    uint64_t kTotal = coutAlign * runInfo_.kernel_h * runInfo_.kernel_w;

    auto calcMaxBaseK = [this, &l0Params, kTotal]() -> uint32_t {
        uint32_t maxBaseKByL0a = static_cast<uint32_t>(
            platformInfo_.l0_ab_size / l0Params.al0Pbuffer / dtypeByteL0a_ / l0Params.baseM);
        uint32_t maxBaseKByL0b = static_cast<uint32_t>(
            platformInfo_.l0_ab_size / l0Params.bl0Pbuffer / dtypeByteL0b_ / l0Params.baseN);
        uint32_t maxBaseK = std::min({maxBaseKByL0a, maxBaseKByL0b, static_cast<uint32_t>(kTotal)});
        maxBaseK = std::max(maxBaseK / tilingRunInfo_.k0, ONE_U32) * tilingRunInfo_.k0;
        maxBaseK = std::min(maxBaseK, static_cast<uint32_t>(kTotal));
        return maxBaseK == 0 ? tilingRunInfo_.k0 : maxBaseK;
    };

    l0Params.baseK = calcMaxBaseK();

    uint32_t kIter = static_cast<uint32_t>(Ops::Base::CeilDiv(kTotal, static_cast<uint64_t>(l0Params.baseK)));
    if (kIter >= TWO_U32) {
        l0Params.al0Pbuffer = DB_ON;
        l0Params.bl0Pbuffer = DB_ON;
        l0Params.baseK = calcMaxBaseK();
    }
}

void Conv3DDXV2SmallKernelTiling::SetSmallKernelCoreInfo(CoreTilingParams& coreParams, L0TilingParams& l0Params)
{
    coreParams.singleCoreDin = ONE_U32;
    coreParams.singleCoreCout = static_cast<uint32_t>(runInfo_.dedy_cout_g);

    uint64_t cinAlign = Ops::Base::CeilAlign(
        static_cast<uint64_t>(runInfo_.dedx_cin_g), static_cast<uint64_t>(tilingRunInfo_.n0));
    coreParams.singleCoreCin = cinAlign;
    l0Params.baseN = static_cast<uint32_t>(cinAlign);

    uint64_t hwI = static_cast<uint64_t>(runInfo_.dedx_h) * runInfo_.dedx_w;
    uint64_t batchDepth = static_cast<uint64_t>(runInfo_.batch_n) * runInfo_.dedx_d;
    uint64_t coreNum = static_cast<uint64_t>(coreNum_);
    uint64_t m0 = static_cast<uint64_t>(tilingRunInfo_.m0);

    auto calcSingleCoreM = [&](uint64_t mCnt) -> uint64_t {
        uint64_t s = Ops::Base::CeilDiv(hwI, mCnt);
        s = Ops::Base::CeilAlign(s, m0);
        s = std::min(s, hwI);
        s = std::min(s, static_cast<uint64_t>(MAX_BASE_MN));
        uint64_t alignedWi = std::max(s / runInfo_.dedx_w, ONE_U64) * runInfo_.dedx_w;
        if (Ops::Base::CeilDiv(hwI, alignedWi) == Ops::Base::CeilDiv(hwI, s)) {
            s = alignedWi;
        }
        return std::min(s, static_cast<uint64_t>(MAX_BASE_MN));
    };

    auto evalScore = [&](uint64_t singleCoreM) -> uint64_t {
        uint64_t actualMCnt = Ops::Base::CeilDiv(hwI, singleCoreM);
        uint64_t totalCnt = batchDepth * actualMCnt;
        uint64_t usedCoreNum = std::min(totalCnt, coreNum);
        if (usedCoreNum == 0) {
            return UINT64_MAX;
        }
        uint64_t calRound = totalCnt / usedCoreNum;
        uint64_t tailCnt = totalCnt - calRound * usedCoreNum;
        uint64_t unusedCores = coreNum - usedCoreNum;
        return tailCnt * 1000 + unusedCores * 10 + calRound;
    };

    uint64_t idealMCnt = std::max(coreNum / batchDepth, ONE_U64);
    uint64_t maxMCnt = Ops::Base::CeilDiv(hwI, static_cast<uint64_t>(BASIC_BLOCK_SIZE_64));
    uint64_t minMCnt = std::max(idealMCnt / 2, ONE_U64);
    maxMCnt = std::min(maxMCnt, idealMCnt * 2);

    uint64_t bestSingleCoreM = calcSingleCoreM(idealMCnt);
    uint64_t bestScore = evalScore(bestSingleCoreM);
    for (uint64_t mCnt = minMCnt; mCnt <= maxMCnt; ++mCnt) {
        uint64_t singleCoreM = calcSingleCoreM(mCnt);
        if (singleCoreM < BASIC_BLOCK_SIZE_64) {
            break;
        }
        uint64_t score = evalScore(singleCoreM);
        if (score < bestScore) {
            bestScore = score;
            bestSingleCoreM = singleCoreM;
        }
    }

    coreParams.singleCoreM = bestSingleCoreM;
    l0Params.baseM = static_cast<uint32_t>(Ops::Base::CeilAlign(bestSingleCoreM, m0));
}

void Conv3DDXV2SmallKernelTiling::CalStepK(L1TilingParams& l1Params, const L0TilingParams& l0Params)
{
    l1Params.al1Pbuffer = DB_OFF;
    l1Params.bl1Pbuffer = DB_OFF;
    l1Params.stepKa = ONE_U32;
    l1Params.stepKb = ONE_U32;
    Conv3DDXV2InnerProductTiling::LadderMatchStepKWithFullLoad(l1Params, l0Params);
}

void Conv3DDXV2SmallKernelTiling::SetTilingCondition(const CoreTilingParams& coreParams,
                                                     const L1TilingParams& l1Params,
                                                     const L0TilingParams& l0Params)
{
    loadB1Condition_ = TPL_SMALL_KERNEL;
    loadB2Condition_ = TPL_REVERSE_ONLY;
    kernelSplitMode_ = TPL_NO_SPLIT_KERNEL;
    groupConvMode_ = TILING_GROUP_MODE_ORIGIN;
    tilingRunInfo_.enableVecTransFlag = false;
}

bool Conv3DDXV2SmallKernelTiling::IsSmallKernelL1Valid(const CoreTilingParams& coreParams,
                                                       const L0TilingParams& l0Params)
{
    uint64_t hoExpand = (static_cast<uint64_t>(runInfo_.dedy_h) - 1) * runInfo_.stride_h + 1;
    uint64_t woExpand = (static_cast<uint64_t>(runInfo_.dedy_w) - 1) * runInfo_.stride_w + 1;
    uint64_t coutAlign = Ops::Base::CeilAlign(static_cast<uint64_t>(runInfo_.dedy_cout_g),
                                              static_cast<uint64_t>(tilingRunInfo_.k0));
    uint64_t cinAlign = Ops::Base::CeilAlign(coreParams.singleCoreCin, static_cast<uint64_t>(tilingRunInfo_.n0));
    uint64_t localHoExpand = CalSmallKernelLocalHo(l0Params.baseM, runInfo_.dedx_w, runInfo_.kernel_h,
                                                   runInfo_.dilation_h, hoExpand);
    uint64_t a1Size = localHoExpand * woExpand * coutAlign * dtypeByteL0a_;
    uint64_t b1Size = static_cast<uint64_t>(runInfo_.kernel_h) * runInfo_.kernel_w * coutAlign * cinAlign *
                      dtypeByteL0b_;
    uint64_t l1UsedSize = a1Size + b1Size;

    if (hasBiasFlag_) {
        uint64_t dtypeByteBtBuffer = (runInfo_.a_dtype_bytes == ge::GetSizeByDataType(ge::DT_INT8)) ?
                                         ge::GetSizeByDataType(ge::DT_INT32) :
                                         ge::GetSizeByDataType(ge::DT_FLOAT16);
        l1UsedSize = Ops::Base::CeilAlign(l1UsedSize, static_cast<uint64_t>(BYTE_BLOCK)) +
                     cinAlign * dtypeByteBtBuffer;
    }
    if (hasScaleFlag_ && runInfo_.quantMode == static_cast<uint8_t>(QuantMode::VECTOR_QUANT)) {
        l1UsedSize = Ops::Base::CeilAlign(l1UsedSize, static_cast<uint64_t>(BYTE_BLOCK)) +
                     cinAlign * ge::GetSizeByDataType(ge::DT_INT64);
    }

    OP_LOGD(context_->GetNodeName(), "Small kernel L1 estimate: a1=%lu, b1=%lu, total=%lu, l1=%lu", a1Size, b1Size,
            l1UsedSize, platformInfo_.l1_size);
    return l1UsedSize < platformInfo_.l1_size;
}

REGISTER_TILING_TEMPLATE("Conv3DBackpropInputV2", Conv3DDXV2SmallKernelTiling, 96);

} // namespace Conv
} // namespace NN
} // namespace Ops
