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
 * \file conv3d_backprop_input_v2_small_shape_tiling.cpp
 * \brief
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
#include "conv3d_backprop_input_v2_small_shape_tiling.h"

namespace Ops {
namespace NN {
namespace Conv {

bool Conv3DDXV2SmallShapeTiling::IsCapable()
{
    if (context_->GetCompileInfo<Conv3DBackpropV2CompileInfo>()->npuArch !=
        NpuArch::DAV_3510 &&
        !IsSocVersionFuse(context_)) {
        return false;
    }

    if (Conv3DDXV2InnerProductTiling::GetTilingFromRepo()) {
        isGetTilingFromRepo = true;
    }

    // 不支持超大kernel
    if (tilingRunInfo_.tilingHkWkMode != 0) {
        return false;
    }

    // 不支持超大累加轴
    uint64_t kValue = static_cast<uint64_t>(runInfo_.dedy_cout1_g) * runInfo_.kernel_h * runInfo_.kernel_w * blockSize_;
    if (kValue > MAX_K_VALUE_SPLIT_K) {
        return false;
    }

    // 8bit时只在filter_format=NDHWC放开基本块tiling，否则理论建模对8bit容易失效。
    auto filter_index = FILTER_INDEX;
    if (IsSocVersionFuse(context_)) {
        filter_index = OUTPUT_BP_INDEX;
    }
    auto filter_desc = context_->GetInputDesc(filter_index);
    auto filter_format = static_cast<ge::Format>(ge::GetPrimaryFormat(filter_desc->GetStorageFormat()));
    bool is8bit = static_cast<int32_t>(dtypeByteL0b_) == ge::GetSizeByDataType(ge::DT_HIFLOAT8);
    if (is8bit && filter_format != ge::FORMAT_NDHWC) {
        return false;
    }
    uint64_t expectedMaxCnt = Ops::Base::CeilDiv(
                                  tilingRunInfo_.nValue * tilingRunInfo_.mValue * ge::GetSizeByDataType(ge::DT_FLOAT),
                                  static_cast<uint64_t>(platformInfo_.l0_c_size)) *
                              runInfo_.batch_n * runInfo_.dedx_d;
    if (expectedMaxCnt < (static_cast<uint64_t>(coreNum_) * 5U / 2U) &&
        expectedMaxCnt % static_cast<uint64_t>(coreNum_) != 0U) {
        CheckFullLoadCapable();
        return true;
    }
    return false;
}

bool Conv3DDXV2SmallShapeTiling::CheckFullLoadCapable()
{
    uint32_t bestBaseN = runInfo_.kernel_h * runInfo_.kernel_w > 1 ? BASIC_BLOCK_SIZE_128 : BASIC_BLOCK_SIZE_256;
    bestBaseN = std::min(bestBaseN, static_cast<uint32_t>(tilingRunInfo_.nValue));
    if (tilingRunInfo_.kValue * static_cast<uint64_t>(bestBaseN) * dtypeByteL0b_ * TWO <= platformInfo_.l1_size) {
        tilingRunInfo_.enableFullLoadTiling = true;
        OP_LOGD(opName_, "SmallShape enable full load tiling, bestBaseN=%u, kValue=%lu", bestBaseN, tilingRunInfo_.kValue);
    }
    return tilingRunInfo_.enableFullLoadTiling;
}

ge::graphStatus Conv3DDXV2SmallShapeTiling::DoLibApiTiling()
{
    OP_LOGD(opName_, "Enable small shape tiling");
    if (isGetTilingFromRepo) {
        OP_LOGD(context_->GetNodeName(), "Conv3DBackpropInputV2 AscendC: SmallShape get tiling from knowledge_tiling success.");
        PrintTilingSummary();
        return ge::GRAPH_SUCCESS;
    }

    L0TilingParams l0Params;
    InitBaseMNK(l0Params);

    L1TilingParams l1Params;
    InitL1Params(l1Params, l0Params);

    CoreTilingParams coreParams;
    AdjustSingleCoreAndL0Info(coreParams, l0Params);

    CalStepK(l1Params, l0Params);

    if (!IsL1ParamsValid(l1Params, l0Params)) {
        LegalProtection(l1Params, l0Params);
        if (IsL1ParamsValid(l1Params, l0Params)) {
            Conv3DDXV2InnerProductTiling::SetSingleCoreInfo(
                coreParams, l0Params);
        } else {
            CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "params exceed max L1 limit size.");
            return ge::GRAPH_FAILED;
        }
    }
    SetTilingCondition(coreParams, l1Params, l0Params);
    SetTilingData(coreParams, l1Params, l0Params);
    PrintTilingSummary();
    return ge::GRAPH_SUCCESS;
}

void Conv3DDXV2SmallShapeTiling::AdjustSingleCoreAndL0Info(CoreTilingParams& coreParams, L0TilingParams& l0Params)
{
    // 内积模板不切K，stepM和stepN固定为1
    coreParams.singleCoreCout = static_cast<uint32_t>(runInfo_.dedy_cout_g);
    coreParams.singleCoreM = l0Params.baseM;
    uint64_t batchDepth = static_cast<uint64_t>(runInfo_.batch_n) * runInfo_.dedx_d;
    uint64_t hwI = static_cast<uint64_t>(runInfo_.dedx_h) * runInfo_.dedx_w;
    uint64_t kernelHW = static_cast<uint64_t>(runInfo_.kernel_h) * runInfo_.kernel_w;
    // 分核不均时，总耗时等效于最慢的核乘以核数
    uint64_t minTotalCnt = batchDepth * Ops::Base::CeilDiv(hwI, static_cast<uint64_t>(l0Params.baseM)) *
                           Ops::Base::CeilDiv(tilingRunInfo_.nValue, static_cast<uint64_t>(l0Params.baseN));
    uint64_t maxTotalCnt = Ops::Base::CeilAlign(minTotalCnt, static_cast<uint64_t>(coreNum_));
    uint64_t minL1LoadSize = dtypeByteL0b_ * (l0Params.baseN * kernelHW * runInfo_.dedy_cout) + dtypeByteL0a_ *
                                            (static_cast<uint64_t>(CalFmapH(l0Params.baseM)) * runInfo_.dedy_w *
                                                runInfo_.stride_w * runInfo_.dedy_cout);
    if (tilingRunInfo_.enableFullLoadTiling) {
        minL1LoadSize = dtypeByteL0b_ * (tilingRunInfo_.kValue * l0Params.baseN) + dtypeByteL0a_ *
                                            (static_cast<uint64_t>(CalFmapH(l0Params.baseM)) * runInfo_.dedy_w *
                                                runInfo_.stride_w * runInfo_.dedy_cout);
    }
    uint32_t maxBaseM =
        tilingRunInfo_.nValue <= static_cast<uint64_t>(tilingRunInfo_.n0) ? BASIC_BLOCK_SIZE_512 : MAX_BASE_MN;
    uint32_t maxBaseN =
        tilingRunInfo_.mValue <= static_cast<uint64_t>(tilingRunInfo_.m0) ? BASIC_BLOCK_SIZE_512 : MAX_BASE_MN;
    if (tilingRunInfo_.enableFullLoadTiling) {
        uint64_t fullLoadMaxBaseN = platformInfo_.l1_size / (tilingRunInfo_.kValue * dtypeByteL0b_);
        maxBaseN = std::min(static_cast<uint64_t>(maxBaseN), fullLoadMaxBaseN);
    }
    uint64_t minMCnt = Ops::Base::CeilDiv(hwI, static_cast<uint64_t>(maxBaseM));
    uint64_t maxMCnt = Ops::Base::CeilDiv(hwI, static_cast<uint64_t>(BASIC_BLOCK_SIZE_64));
    uint64_t minNCnt = Ops::Base::CeilDiv(tilingRunInfo_.nValue, static_cast<uint64_t>(maxBaseN));
    uint64_t maxNCnt = Ops::Base::CeilDiv(tilingRunInfo_.nValue, static_cast<uint64_t>(BASIC_BLOCK_SIZE_64));
    for (uint64_t i = minMCnt; i <= maxMCnt; ++i) {
        for (uint64_t j = minNCnt; j <= maxNCnt; ++j) {
            uint64_t tmpBaseM =
                Ops::Base::CeilAlign(Ops::Base::CeilDiv(hwI, i), static_cast<uint64_t>(tilingRunInfo_.m0));
            uint64_t tmpSingleCoreM = tmpBaseM;
            uint64_t alignedWiAl1 = std::max(tmpBaseM / runInfo_.dedx_w, ONE_U64) * runInfo_.dedx_w;
            if (Ops::Base::CeilDiv(hwI, alignedWiAl1) == Ops::Base::CeilDiv(hwI, tmpBaseM)) {
                tmpSingleCoreM = alignedWiAl1;
                tmpBaseM = Ops::Base::CeilAlign(alignedWiAl1, static_cast<uint64_t>(tilingRunInfo_.m0));
            }
            uint64_t tmpBaseN = Ops::Base::CeilAlign(
                Ops::Base::CeilDiv(tilingRunInfo_.nValue, j), static_cast<uint64_t>(tilingRunInfo_.n0));
            if (tmpBaseM * tmpBaseN * ge::GetSizeByDataType(ge::DT_FLOAT) > platformInfo_.l0_c_size) {
                continue;
            }
            if (tilingRunInfo_.enableFullLoadTiling) {
                uint64_t fullLoadB1Size = tilingRunInfo_.kValue * tmpBaseN * dtypeByteL0b_;
                uint64_t fullLoadA1Size = dtypeByteL0a_ * static_cast<uint64_t>(CalFmapH(tmpSingleCoreM)) *
                                          runInfo_.dedy_w * runInfo_.stride_w * runInfo_.dedy_cout;
                if (fullLoadB1Size + fullLoadA1Size > platformInfo_.l1_size) {
                    continue;
                }
            }
            uint64_t tmpTotalCnt = batchDepth * Ops::Base::CeilDiv(hwI, tmpSingleCoreM) *
                                   Ops::Base::CeilDiv(tilingRunInfo_.nValue, tmpBaseN);
            uint64_t tmpMaxTotalCnt = Ops::Base::CeilAlign(tmpTotalCnt, static_cast<uint64_t>(coreNum_));
            if (tmpMaxTotalCnt > maxTotalCnt) {
                continue;
            }
// 1.少计算一轮为更好策略
            // 2.同样计算轮次的，载入量更均衡的为更好策略
            uint64_t tmpL1LoadSize = dtypeByteL0b_ * (tmpBaseN * kernelHW * runInfo_.dedy_cout) + dtypeByteL0a_ *
                                                    (static_cast<uint64_t>(CalFmapH(tmpSingleCoreM)) * runInfo_.dedy_w *
                                                        runInfo_.stride_w * runInfo_.dedy_cout);
            if (tilingRunInfo_.enableFullLoadTiling) {
                tmpL1LoadSize = dtypeByteL0b_ * (tilingRunInfo_.kValue * tmpBaseN) + dtypeByteL0a_ *
                                                (static_cast<uint64_t>(CalFmapH(tmpSingleCoreM)) * runInfo_.dedy_w *
                                                    runInfo_.stride_w * runInfo_.dedy_cout);
            }
            if (tmpMaxTotalCnt < maxTotalCnt || (tmpTotalCnt >= minTotalCnt && tmpL1LoadSize <= minL1LoadSize)) {
                maxTotalCnt = tmpMaxTotalCnt;
                minTotalCnt = tmpTotalCnt;
                minL1LoadSize = tmpL1LoadSize;
                l0Params.baseM = tmpBaseM;
                l0Params.baseN = tmpBaseN;
                coreParams.singleCoreM = tmpSingleCoreM;
            }
        }
    }
    AdjustBaseMNK(l0Params, tilingRunInfo_);
    coreParams.singleCoreCin = l0Params.baseN;
    coreParams.singleCoreDin = ONE_U32;
}

void Conv3DDXV2SmallShapeTiling::InitBaseMNK(L0TilingParams& l0Params)
{
    if (!tilingRunInfo_.enableFullLoadTiling) {
        Conv3DDXV2InnerProductTiling::InitBaseMNK(l0Params);
        return;
    }

    l0Params.al0Pbuffer = DB_ON;
    l0Params.bl0Pbuffer = DB_ON;
    l0Params.cl0Pbuffer = DB_OFF;

    uint32_t bestBaseM = BASIC_BLOCK_SIZE_256;
    uint32_t bestBaseN = BASIC_BLOCK_SIZE_256;
    uint32_t bestBaseK = BASIC_BLOCK_SIZE_128 / dtypeByteL0b_;
    if (IsSocVersionFuse(context_)) {
        CloseL0PingPong(l0Params);
    }

    if (tilingRunInfo_.kValue > MAX_BASE_MN) {
        bestBaseN = (BASIC_BLOCK_SIZE_64 * TWO_U32) / dtypeByteL0b_;
    } else if (tilingRunInfo_.kValue > BASIC_BLOCK_SIZE_512) {
        bestBaseN = (BASIC_BLOCK_SIZE_128 * TWO_U32) / dtypeByteL0b_;
    } else if (tilingRunInfo_.kValue > BASIC_BLOCK_SIZE_256) {
        bestBaseN = (BASIC_BLOCK_SIZE_256 * TWO_U32) / dtypeByteL0b_;
    } else if (tilingRunInfo_.kValue > BASIC_BLOCK_SIZE_128) {
        bestBaseN = (BASIC_BLOCK_SIZE_512 * TWO_U32) / dtypeByteL0b_;
    } else {
        if (tilingRunInfo_.nValue >= tilingRunInfo_.kValue * TWO ||
            tilingRunInfo_.nValue >= static_cast<uint64_t>(BASIC_BLOCK_SIZE_128)) {
            l0Params.cl0Pbuffer = DB_ON;
        }
        bestBaseN = (BASIC_BLOCK_SIZE_512 * TWO_U32) / dtypeByteL0b_;
    }

    uint64_t fullLoadMaxBaseN = platformInfo_.l1_size / (tilingRunInfo_.kValue * dtypeByteL0b_);
    bestBaseN = std::min(static_cast<uint64_t>(bestBaseN), fullLoadMaxBaseN);
    bestBaseN = Ops::Base::CeilAlign(static_cast<uint64_t>(bestBaseN), static_cast<uint64_t>(tilingRunInfo_.n0));

    bestBaseM = platformInfo_.l0_c_size / (bestBaseN * FOUR_U32 * l0Params.cl0Pbuffer);
    uint32_t maxL0ABaseM = platformInfo_.l0_ab_size / (tilingRunInfo_.k0 * l0Params.al0Pbuffer * dtypeByteL0a_);
    bestBaseM = std::min(bestBaseM, maxL0ABaseM);
    bestBaseK = platformInfo_.l0_ab_size / (bestBaseN * dtypeByteL0b_ * l0Params.bl0Pbuffer);

    l0Params.baseM = bestBaseM;
    l0Params.baseN = bestBaseN;
    l0Params.baseK = bestBaseK;

    AdjustBaseMNK(l0Params, tilingRunInfo_);
}

void Conv3DDXV2SmallShapeTiling::CalStepK(L1TilingParams& l1Params, const L0TilingParams& l0Params)
{
    if (!tilingRunInfo_.enableFullLoadTiling) {
        Conv3DDXV2InnerProductTiling::CalStepK(l1Params, l0Params);
        return;
    }

    l1Params.al1Pbuffer = DB_ON;
    l1Params.bl1Pbuffer = DB_OFF;
    l1Params.stepKa = ONE_U32;
    l1Params.stepKb = ONE_U32;
    LadderMatchStepKWithFullLoad(l1Params, l0Params);
}

REGISTER_TILING_TEMPLATE("Conv3DBackpropInputV2", Conv3DDXV2SmallShapeTiling, 99);

} // namespace Conv
} // namespace NN
} // namespace Ops
