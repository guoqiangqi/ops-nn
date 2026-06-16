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

namespace {
constexpr uint32_t L0A_SIZE = 65536;
constexpr uint32_t L0B_SIZE = 65536;
} // namespace

uint64_t Conv3DDXV2SmallShapeTiling::CalcSmallA1ElemCount(uint64_t mSize, uint64_t coutAlign) const
{
    mSize = Ops::Base::CeilAlign(mSize, static_cast<uint64_t>(tilingRunInfo_.m0));
    uint64_t hiCal = 0;
    uint64_t wi = static_cast<uint64_t>(runInfo_.dedx_w);
    if (mSize % wi == 0 || wi % mSize == 0) {
        hiCal = Ops::Base::CeilDiv(mSize, wi);
    } else if (mSize > wi) {
        hiCal = mSize / wi + FMAP_H_NUM;
    } else {
        hiCal = FMAP_H_NUM;
    }
    uint64_t khDilation = (static_cast<uint64_t>(runInfo_.kernel_h) - 1) * runInfo_.dilation_h + 1;
    uint64_t hoExpand = (static_cast<uint64_t>(runInfo_.dedy_h) - 1) * runInfo_.stride_h + 1;
    uint64_t hoCal = std::min(hiCal + khDilation - 1, hoExpand);
    uint64_t woExpand = (static_cast<uint64_t>(runInfo_.dedy_w) - 1) * runInfo_.stride_w + 1;
    return hoCal * woExpand * coutAlign;
}

uint64_t Conv3DDXV2SmallShapeTiling::CalcSmallExtraL1Bytes(uint64_t cinAlign) const
{
    uint64_t extraSize = 0;
    if (hasBiasFlag_) {
        uint64_t dtypeByteBtBuffer = (runInfo_.a_dtype_bytes == ge::GetSizeByDataType(ge::DT_INT8)) ?
            ge::GetSizeByDataType(ge::DT_INT32) : ge::GetSizeByDataType(ge::DT_FLOAT16);
        extraSize += Ops::Base::CeilAlign(cinAlign * dtypeByteBtBuffer, static_cast<uint64_t>(BYTE_BLOCK));
    }
    if (hasScaleFlag_ && runInfo_.quantMode == static_cast<uint8_t>(QuantMode::VECTOR_QUANT)) {
        extraSize += Ops::Base::CeilAlign(cinAlign * ge::GetSizeByDataType(ge::DT_INT64),
            static_cast<uint64_t>(BYTE_BLOCK));
    }
    return extraSize;
}

bool Conv3DDXV2SmallShapeTiling::IsSmallKernelBlockL1Valid(
    uint64_t mSize, uint64_t cinAlign, uint64_t coutAlign) const
{
    uint64_t a1Size = CalcSmallA1ElemCount(mSize, coutAlign) * dtypeByteL0a_;
    a1Size = Ops::Base::CeilAlign(a1Size, static_cast<uint64_t>(BYTE_BLOCK));
    uint64_t b1Size = static_cast<uint64_t>(runInfo_.kernel_h) * runInfo_.kernel_w * coutAlign * cinAlign *
                      dtypeByteL0b_;
    uint64_t extraSize = CalcSmallExtraL1Bytes(cinAlign);
    return a1Size + b1Size + extraSize <= platformInfo_.l1_size;
}

bool Conv3DDXV2SmallShapeTiling::IsSmallKernelL1Valid() const
{
    if (runInfo_.kernel_d != 1 || runInfo_.dedx_d != 1 || runInfo_.dedy_d != 1) {
        return false;
    }

    uint64_t coutAlign = Ops::Base::CeilAlign(
        static_cast<uint64_t>(runInfo_.dedy_cout_g), static_cast<uint64_t>(tilingRunInfo_.k0));
    uint64_t cinAlign = Ops::Base::CeilAlign(
        tilingRunInfo_.nValue, static_cast<uint64_t>(tilingRunInfo_.n0));
    uint64_t singleCoreM = 0;
    uint64_t baseM = 0;
    uint64_t baseN = 0;
    bool valid = FindSmallKernelBlock(coutAlign, singleCoreM, baseM, baseN);
    OP_LOGD(opName_, "small kernel L1 valid: valid=%d, singleCoreM=%lu, baseM=%lu, baseN=%lu, "
        "cinAlign=%lu, coutAlign=%lu, l1=%lu", static_cast<int32_t>(valid), singleCoreM, baseM, baseN,
        cinAlign, coutAlign, platformInfo_.l1_size);
    return valid;
}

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

    if (!IsSmallKernelL1Valid()) {
        return false;
    }

    uint64_t coutAlign = Ops::Base::CeilAlign(
        static_cast<uint64_t>(runInfo_.dedy_cout_g), static_cast<uint64_t>(tilingRunInfo_.k0));
    uint64_t cinAlign = Ops::Base::CeilAlign(tilingRunInfo_.nValue, static_cast<uint64_t>(tilingRunInfo_.n0));
    uint64_t hwI = static_cast<uint64_t>(runInfo_.dedx_h) * runInfo_.dedx_w;
    uint64_t fullBaseM = Ops::Base::CeilAlign(hwI, static_cast<uint64_t>(tilingRunInfo_.m0));
    bool isFullBlockL0Valid =
        fullBaseM * cinAlign * ge::GetSizeByDataType(ge::DT_FLOAT) <= platformInfo_.l0_c_size;
    bool isFullBlockL1Valid = IsSmallKernelBlockL1Valid(hwI, cinAlign, coutAlign);
    if (!isFullBlockL0Valid || !isFullBlockL1Valid) {
        return true;
    }

    // 小shape的情况下, 负载均衡的矛盾占主导，优先保证分核的均匀性
    uint64_t expectedMaxCnt = Ops::Base::CeilDiv(
                                  tilingRunInfo_.nValue * tilingRunInfo_.mValue * ge::GetSizeByDataType(ge::DT_FLOAT),
                                  static_cast<uint64_t>(platformInfo_.l0_c_size)) *
                              runInfo_.batch_n * runInfo_.dedx_d;
    if (expectedMaxCnt < (static_cast<uint64_t>(coreNum_) * 5U / 2U) &&
        expectedMaxCnt % static_cast<uint64_t>(coreNum_) != 0U) {
        return true; // 经验值，平均任务伦次小于2.5且不能均分时负载均衡矛盾占主导
    }
    return false;
}

ge::graphStatus Conv3DDXV2SmallShapeTiling::DoLibApiTiling()
{
    OP_LOGD(opName_, "Enable small shape tiling");
    if (isGetTilingFromRepo) {
        OP_LOGD(context_->GetNodeName(), "Conv3DBackpropInputV2 AscendC: SmallShape get tiling from knowledge_tiling success.");
        if (!SetSmallKernelScalarTiling()) {
            CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "small kernel params exceed max L1 limit size.");
            return ge::GRAPH_FAILED;
        }
        PrintTilingSummary();
        return ge::GRAPH_SUCCESS;
    }

    // 更新并设置L0基本块
    L0TilingParams l0Params;
    InitBaseMNK(l0Params);

    // 核间默认不切K，只设置MN方向分核
    L1TilingParams l1Params;
    InitL1Params(l1Params, l0Params);

    // 设置MN和循环轴的核间切分策略, 允许重写BaseMNK
    CoreTilingParams coreParams;
    AdjustSingleCoreAndL0Info(coreParams, l0Params);

    // 更新并设置K方向的L1载入策略
    CalStepK(l1Params, l0Params);

    if (!IsL1ParamsValid(l1Params, l0Params)) {
        LegalProtection(l1Params, l0Params); // L1合法性兜底, 兜底也不行就报错
        if (IsL1ParamsValid(l1Params, l0Params)) {
            AdjustSingleCoreAndL0Info(coreParams, l0Params); // 重新设置核间切分数据，只允许M轴切分
        } else {
            CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "params exceed max L1 limit size.");
            return ge::GRAPH_FAILED;
        }
    }
    Conv3DDXV2InnerProductTiling::SetTilingCondition(coreParams, l1Params, l0Params);
    Conv3DDXV2InnerProductTiling::SetTilingData(coreParams, l1Params, l0Params);
    if (!SetSmallKernelScalarTiling()) {
        CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "small kernel params exceed max L1 limit size.");
        return ge::GRAPH_FAILED;
    }
    Conv3DDXV2InnerProductTiling::PrintTilingSummary();
    return ge::GRAPH_SUCCESS;
}

bool Conv3DDXV2SmallShapeTiling::SetSmallKernelScalarTiling()
{
    conv_bp_v2_kernel::TConv3DInputV2Tiling& dxt = tilingData_.conv3DDxTiling;
    dxt.al0Pbuffer = 1;
    dxt.bl0Pbuffer = 1;
    dxt.hiWi = static_cast<uint64_t>(dxt.hi) * dxt.wi;
    dxt.diHiWi = static_cast<uint64_t>(dxt.di) * dxt.hiWi;
    uint64_t hoWo = static_cast<uint64_t>(dxt.ho) * dxt.wo;
    dxt.doHoWo = static_cast<uint64_t>(dxt.dout) * hoWo;
    dxt.hoExpand = (static_cast<uint64_t>(dxt.ho) - 1) * dxt.strideH + 1;
    dxt.woExpand = (static_cast<uint64_t>(dxt.wo) - 1) * dxt.strideW + 1;
    dxt.hkWk = static_cast<uint64_t>(dxt.hk) * dxt.wk;
    dxt.coutAlign = static_cast<uint32_t>(
        Ops::Base::CeilAlign(static_cast<uint64_t>(dxt.cout), static_cast<uint64_t>(tilingRunInfo_.k0)));
    uint32_t smallCinAlign = static_cast<uint32_t>(
        Ops::Base::CeilAlign(static_cast<uint64_t>(dxt.singleCoreCin), static_cast<uint64_t>(tilingRunInfo_.n0)));
    dxt.kTotal = static_cast<uint32_t>(static_cast<uint64_t>(dxt.coutAlign) * dxt.hk * dxt.wk);
    dxt.kIter = static_cast<uint32_t>(Ops::Base::CeilDiv(dxt.kTotal, dxt.baseK));
    dxt.mCnt = Ops::Base::CeilDiv(dxt.hiWi, dxt.singleCoreM);
    dxt.nCnt = Ops::Base::CeilDiv(static_cast<uint64_t>(dxt.cin), static_cast<uint64_t>(dxt.singleCoreCin));
    uint64_t smallTotalCnt = static_cast<uint64_t>(dxt.batch) * dxt.mCnt * dxt.nCnt;
    dxt.usedCoreNum = std::min(smallTotalCnt, static_cast<uint64_t>(coreNum_));
    dxt.calRound = dxt.usedCoreNum == 0 ? 0 : smallTotalCnt / dxt.usedCoreNum;
    dxt.tailCnt = dxt.usedCoreNum == 0 ? 0 : smallTotalCnt - dxt.calRound * dxt.usedCoreNum;
    dxt.b1ElemCount = static_cast<uint32_t>(dxt.hkWk * dxt.coutAlign * smallCinAlign);
    if (!IsSmallKernelBlockL1Valid(dxt.singleCoreM, smallCinAlign, dxt.coutAlign)) {
        OP_LOGD(opName_, "small kernel block exceeds L1: singleCoreM=%lu, singleCoreCin=%u, l1=%lu",
            dxt.singleCoreM, dxt.singleCoreCin, platformInfo_.l1_size);
        return false;
    }
    dxt.a1ElemCount = static_cast<uint32_t>(CalcSmallA1ElemCount(dxt.singleCoreM, dxt.coutAlign));
    dxt.b1OffBytes = static_cast<uint32_t>(
        Ops::Base::CeilAlign(static_cast<uint64_t>(dxt.a1ElemCount) * dtypeByteL0a_,
            static_cast<uint64_t>(BYTE_BLOCK)));
    dxt.al0BufBytes = L0A_SIZE / dxt.al0Pbuffer;
    dxt.bl0BufBytes = L0B_SIZE / dxt.bl0Pbuffer;
    dxt.l0Pbuffer = std::min(dxt.al0Pbuffer, dxt.bl0Pbuffer);
    dxt.reserved = 0;
    OP_LOGD(opName_, "small kernel block: singleCoreM=%lu, singleCoreCin=%u, a1Elem=%u, b1Off=%u, b1Elem=%u",
        dxt.singleCoreM, dxt.singleCoreCin, dxt.a1ElemCount, dxt.b1OffBytes, dxt.b1ElemCount);
    tilingData_.params.coreNum = dxt.usedCoreNum;
    return true;
}

uint32_t Conv3DDXV2SmallShapeTiling::CalcSmallBaseK(uint64_t baseM, uint64_t baseN) const
{
    uint64_t maxBaseKByA = baseM == 0 ? 0 : platformInfo_.l0_ab_size / (baseM * dtypeByteL0a_);
    uint64_t maxBaseKByB = baseN == 0 ? 0 : platformInfo_.l0_ab_size / (baseN * dtypeByteL0b_);
    uint64_t maxBaseK = std::min(maxBaseKByA, maxBaseKByB);
    maxBaseK = std::min(maxBaseK, tilingRunInfo_.kValue);
    maxBaseK = maxBaseK / tilingRunInfo_.k0 * tilingRunInfo_.k0;
    uint64_t hkwkC0 = static_cast<uint64_t>(runInfo_.kernel_h) * runInfo_.kernel_w * tilingRunInfo_.k0;
    while (maxBaseK >= hkwkC0) {
        if (maxBaseK % hkwkC0 == 0U) {
            return static_cast<uint32_t>(maxBaseK);
        }
        maxBaseK -= tilingRunInfo_.k0;
    }
    return 0U;
}

bool Conv3DDXV2SmallShapeTiling::FindSmallKernelBlock(uint64_t coutAlign, uint64_t& singleCoreM,
    uint64_t& baseM, uint64_t& baseN) const
{
    uint64_t batchDepth = static_cast<uint64_t>(runInfo_.batch_n) * runInfo_.dedx_d;
    uint64_t hwI = static_cast<uint64_t>(runInfo_.dedx_h) * runInfo_.dedx_w;
    uint64_t maxMCnt = Ops::Base::CeilDiv(hwI, static_cast<uint64_t>(tilingRunInfo_.m0));
    uint64_t maxNCnt = Ops::Base::CeilDiv(tilingRunInfo_.nValue, static_cast<uint64_t>(tilingRunInfo_.n0));

    for (uint64_t nCntCandidate = 1; nCntCandidate <= maxNCnt; ++nCntCandidate) {
        uint64_t tmpBaseN = Ops::Base::CeilAlign(Ops::Base::CeilDiv(tilingRunInfo_.nValue, nCntCandidate),
            static_cast<uint64_t>(tilingRunInfo_.n0));
        uint64_t realNCnt = Ops::Base::CeilDiv(tilingRunInfo_.nValue, tmpBaseN);
        uint64_t bestRoundCnt = static_cast<uint64_t>(-1);
        uint64_t bestTotalCnt = static_cast<uint64_t>(-1);
        uint64_t bestL1LoadSize = static_cast<uint64_t>(-1);
        bool foundCurNBlock = false;

        for (uint64_t mCntCandidate = 1; mCntCandidate <= maxMCnt; ++mCntCandidate) {
            uint64_t tmpBaseM = Ops::Base::CeilAlign(Ops::Base::CeilDiv(hwI, mCntCandidate),
                static_cast<uint64_t>(tilingRunInfo_.m0));
            uint64_t tmpSingleCoreM = tmpBaseM;
            uint64_t alignedWiAl1 = std::max(tmpBaseM / runInfo_.dedx_w, ONE_U64) * runInfo_.dedx_w;
            if (Ops::Base::CeilDiv(hwI, alignedWiAl1) == Ops::Base::CeilDiv(hwI, tmpBaseM)) {
                tmpSingleCoreM = alignedWiAl1;
                tmpBaseM = Ops::Base::CeilAlign(alignedWiAl1, static_cast<uint64_t>(tilingRunInfo_.m0));
            }
            if (tmpBaseM * tmpBaseN * ge::GetSizeByDataType(ge::DT_FLOAT) > platformInfo_.l0_c_size) {
                continue;
            }
            if (!IsSmallKernelBlockL1Valid(tmpSingleCoreM, tmpBaseN, coutAlign) ||
                CalcSmallBaseK(tmpBaseM, tmpBaseN) == 0U) {
                continue;
            }

            uint64_t realMCnt = Ops::Base::CeilDiv(hwI, tmpSingleCoreM);
            uint64_t tmpTotalCnt = batchDepth * realMCnt * realNCnt;
            uint64_t tmpRoundCnt = Ops::Base::CeilAlign(tmpTotalCnt, static_cast<uint64_t>(coreNum_));
            uint64_t tmpL1LoadSize = CalcSmallA1ElemCount(tmpSingleCoreM, coutAlign) * dtypeByteL0a_ +
                static_cast<uint64_t>(runInfo_.kernel_h) * runInfo_.kernel_w * coutAlign * tmpBaseN * dtypeByteL0b_;

            bool better = !foundCurNBlock || tmpRoundCnt < bestRoundCnt;
            better = better || (tmpRoundCnt == bestRoundCnt && tmpTotalCnt > bestTotalCnt);
            better = better || (tmpRoundCnt == bestRoundCnt && tmpTotalCnt == bestTotalCnt &&
                tmpL1LoadSize < bestL1LoadSize);
            if (better) {
                foundCurNBlock = true;
                bestRoundCnt = tmpRoundCnt;
                bestTotalCnt = tmpTotalCnt;
                bestL1LoadSize = tmpL1LoadSize;
                singleCoreM = tmpSingleCoreM;
                baseM = tmpBaseM;
                baseN = tmpBaseN;
            }
        }
        if (foundCurNBlock) {
            return true;
        }
    }
    return false;
}

void Conv3DDXV2SmallShapeTiling::AdjustSingleCoreAndL0Info(CoreTilingParams& coreParams, L0TilingParams& l0Params)
{
    // 内积模板不切K，stepM和stepN固定为1
    coreParams.singleCoreCout = static_cast<uint32_t>(runInfo_.dedy_cout_g);
    uint64_t coutAlign = Ops::Base::CeilAlign(
        static_cast<uint64_t>(runInfo_.dedy_cout_g), static_cast<uint64_t>(tilingRunInfo_.k0));
    uint64_t baseM = 0;
    uint64_t baseN = 0;
    bool foundValidBlock = FindSmallKernelBlock(coutAlign, coreParams.singleCoreM, baseM, baseN);
    l0Params.baseN = static_cast<uint32_t>(baseN);
    coreParams.singleCoreCin = static_cast<uint32_t>(baseN);
    if (!foundValidBlock) {
        coreParams.singleCoreM = BASIC_BLOCK_SIZE_64;
        l0Params.baseM = BASIC_BLOCK_SIZE_64;
    } else {
        l0Params.baseM = static_cast<uint32_t>(baseM);
    }
    AdjustBaseMNK(l0Params, tilingRunInfo_);
    l0Params.baseN = static_cast<uint32_t>(baseN);
    l0Params.baseK = CalcSmallBaseK(l0Params.baseM, l0Params.baseN);
    UpdateL0CBufferMode(l0Params);
    coreParams.singleCoreDin = ONE_U32;
}

REGISTER_TILING_TEMPLATE("Conv3DBackpropInputV2", Conv3DDXV2SmallShapeTiling, 99);

} // namespace Conv
} // namespace NN
} // namespace Ops
