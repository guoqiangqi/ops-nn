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
        SetSmallKernelScalarTiling();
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
            Conv3DDXV2InnerProductTiling::SetSingleCoreInfo(
                coreParams, l0Params); // 重新设置核间切分数据，只允许调小baseMN
        } else {
            CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "params exceed max L1 limit size.");
            return ge::GRAPH_FAILED;
        }
    }
    Conv3DDXV2InnerProductTiling::SetTilingCondition(coreParams, l1Params, l0Params);
    Conv3DDXV2InnerProductTiling::SetTilingData(coreParams, l1Params, l0Params);
    SetSmallKernelScalarTiling();
    Conv3DDXV2InnerProductTiling::PrintTilingSummary();
    return ge::GRAPH_SUCCESS;
}

uint64_t Conv3DDXV2SmallShapeTiling::GetTilingKey() const
{
    const uint64_t tilingKey =
        GET_TPL_TILING_KEY(TPL_REVERSE_ONLY, TPL_NO_SPLIT_KERNEL, TPL_GROUP_MODE_ORIGIN, true, TPL_SMALL_KERNEL);
    OP_LOGD(context_->GetNodeName(), "small kernel tiling key: %lu", tilingKey);
    return tilingKey;
}

void Conv3DDXV2SmallShapeTiling::SetSmallKernelScalarTiling()
{
    conv_bp_v2_kernel::TConv3DInputV2Tiling& dxt = tilingData_.conv3DDxTiling;
    dxt.al0Pbuffer = 1;
    dxt.bl0Pbuffer = 1;
    dxt.smallHiWi = static_cast<uint64_t>(dxt.hi) * dxt.wi;
    dxt.smallDiHiWi = static_cast<uint64_t>(dxt.di) * dxt.smallHiWi;
    dxt.smallHoWo = static_cast<uint64_t>(dxt.ho) * dxt.wo;
    dxt.smallDoHoWo = static_cast<uint64_t>(dxt.dout) * dxt.smallHoWo;
    dxt.smallHkWk = static_cast<uint64_t>(dxt.hk) * dxt.wk;
    dxt.smallCoutAlign = static_cast<uint32_t>(
        Ops::Base::CeilAlign(static_cast<uint64_t>(dxt.cout), static_cast<uint64_t>(tilingRunInfo_.k0)));
    uint32_t smallCinAlign = static_cast<uint32_t>(
        Ops::Base::CeilAlign(static_cast<uint64_t>(dxt.singleCoreCin), static_cast<uint64_t>(tilingRunInfo_.n0)));
    dxt.smallKTotal = static_cast<uint32_t>(
        static_cast<uint64_t>(dxt.smallCoutAlign) * dxt.hk * dxt.wk);
    dxt.smallKIter = static_cast<uint32_t>(Ops::Base::CeilDiv(dxt.smallKTotal, dxt.baseK));
    dxt.smallMCnt = Ops::Base::CeilDiv(dxt.smallHiWi, dxt.singleCoreM);
    dxt.smallNCnt = Ops::Base::CeilDiv(static_cast<uint64_t>(dxt.cin), static_cast<uint64_t>(dxt.singleCoreCin));
    uint64_t smallTotalCnt = static_cast<uint64_t>(dxt.batch) * dxt.smallMCnt * dxt.smallNCnt;
    dxt.smallUsedCoreNum = std::min(smallTotalCnt, static_cast<uint64_t>(coreNum_));
    dxt.smallCalRound = dxt.smallUsedCoreNum == 0 ? 0 : smallTotalCnt / dxt.smallUsedCoreNum;
    dxt.smallTailCnt = dxt.smallUsedCoreNum == 0 ? 0 : smallTotalCnt - dxt.smallCalRound * dxt.smallUsedCoreNum;
    uint64_t smallHoExpand = (static_cast<uint64_t>(dxt.ho) - 1) * dxt.strideH + 1;
    uint64_t smallWoExpand = (static_cast<uint64_t>(dxt.wo) - 1) * dxt.strideW + 1;
    dxt.smallA1ElemCount = static_cast<uint32_t>(smallHoExpand * smallWoExpand * dxt.smallCoutAlign);
    dxt.smallB1OffBytes = dxt.smallA1ElemCount * dtypeByteL0a_;
    dxt.smallB1ElemCount = static_cast<uint32_t>(dxt.smallHkWk * dxt.smallCoutAlign * smallCinAlign);
    tilingData_.params.coreNum = dxt.smallUsedCoreNum;
    SetSmallKernelTilingData();
}

void Conv3DDXV2SmallShapeTiling::SetSmallKernelTilingData()
{
    const conv_bp_v2_kernel::TConv3DInputV2Tiling& dxt = tilingData_.conv3DDxTiling;
    smallTilingData_.set_hiWi(dxt.smallHiWi);
    smallTilingData_.set_diHiWi(dxt.smallDiHiWi);
    smallTilingData_.set_doHoWo(dxt.smallDoHoWo);
    smallTilingData_.set_hoExpand((static_cast<uint64_t>(dxt.ho) - 1) * dxt.strideH + 1);
    smallTilingData_.set_woExpand((static_cast<uint64_t>(dxt.wo) - 1) * dxt.strideW + 1);
    smallTilingData_.set_hkWk(dxt.smallHkWk);
    smallTilingData_.set_mCnt(dxt.smallMCnt);
    smallTilingData_.set_nCnt(dxt.smallNCnt);
    smallTilingData_.set_usedCoreNum(dxt.smallUsedCoreNum);
    smallTilingData_.set_calRound(dxt.smallCalRound);
    smallTilingData_.set_tailCnt(dxt.smallTailCnt);
    smallTilingData_.set_coutAlign(dxt.smallCoutAlign);
    smallTilingData_.set_kTotal(dxt.smallKTotal);
    smallTilingData_.set_kIter(dxt.smallKIter);
    smallTilingData_.set_a1ElemCount(dxt.smallA1ElemCount);
    smallTilingData_.set_b1OffBytes(dxt.smallB1OffBytes);
    smallTilingData_.set_b1ElemCount(dxt.smallB1ElemCount);
    smallTilingData_.set_al0BufBytes(L0A_SIZE / dxt.al0Pbuffer);
    smallTilingData_.set_bl0BufBytes(L0B_SIZE / dxt.bl0Pbuffer);
    smallTilingData_.set_l0Pbuffer(std::min(dxt.al0Pbuffer, dxt.bl0Pbuffer));
    smallTilingData_.set_singleCoreM(static_cast<uint32_t>(dxt.singleCoreM));
    smallTilingData_.set_singleCoreCin(dxt.singleCoreCin);
    smallTilingData_.set_cin(dxt.cin);
    smallTilingData_.set_cout(dxt.cout);
    smallTilingData_.set_ho(dxt.ho);
    smallTilingData_.set_wo(dxt.wo);
    smallTilingData_.set_wk(dxt.wk);
    smallTilingData_.set_hk(dxt.hk);
    smallTilingData_.set_dilationW(dxt.dilationW);
    smallTilingData_.set_dilationH(dxt.dilationH);
    smallTilingData_.set_strideW(dxt.strideW);
    smallTilingData_.set_strideH(dxt.strideH);
    smallTilingData_.set_c0(dxt.c0);
    smallTilingData_.set_c0BitsA(dxt.c0BitsA);
    smallTilingData_.set_c0BitsB(dxt.c0BitsB);
    smallTilingData_.set_baseK(dxt.baseK);
    smallTilingData_.set_quantMode(dxt.quantMode);
    smallTilingData_.set_backpropPadLeft(dxt.backpropPadLeft);
    smallTilingData_.set_backpropPadRight(dxt.backpropPadRight);
    smallTilingData_.set_backpropPadUp(dxt.backpropPadUp);
    smallTilingData_.set_reserved(0);
}

ge::graphStatus Conv3DDXV2SmallShapeTiling::PostTiling()
{
    OP_LOGD(opName_, "final small tiling data size: %zu", smallTilingData_.GetDataSize());

    OP_TILING_CHECK(
        smallTilingData_.GetDataSize() % sizeof(uint64_t) != 0,
        CUBE_INNER_ERR_REPORT(opName_, "small tiling data size[%zu] not aligned to 8", smallTilingData_.GetDataSize()),
        return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        smallTilingData_.GetDataSize() > context_->GetRawTilingData()->GetCapacity(),
        CUBE_INNER_ERR_REPORT(opName_, "small tiling data size[%zu] exceeds capacity[%zu]",
            smallTilingData_.GetDataSize(), context_->GetRawTilingData()->GetCapacity()),
        return ge::GRAPH_FAILED);

    context_->SetBlockDim(smallTilingData_.get_usedCoreNum());
    smallTilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(smallTilingData_.GetDataSize());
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
    // 基本块小于64进入MTE1和scalar bound的区间，暂不从这个区间寻找负载均衡收益
    uint32_t maxBaseM =
        tilingRunInfo_.nValue <= static_cast<uint64_t>(tilingRunInfo_.n0) ? BASIC_BLOCK_SIZE_512 : MAX_BASE_MN;
    uint32_t maxBaseN =
        tilingRunInfo_.mValue <= static_cast<uint64_t>(tilingRunInfo_.m0) ? BASIC_BLOCK_SIZE_512 : MAX_BASE_MN;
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
            uint64_t tmpTotalCnt = batchDepth * Ops::Base::CeilDiv(hwI, tmpSingleCoreM) *
                                   Ops::Base::CeilDiv(tilingRunInfo_.nValue, tmpBaseN);
            uint64_t tmpMaxTotalCnt = Ops::Base::CeilAlign(tmpTotalCnt, static_cast<uint64_t>(coreNum_));
            if (tmpMaxTotalCnt > maxTotalCnt) {
                continue;
            }
            // 1.少计算一轮为更好策略
            // 1.同样计算轮次的，载入量更均衡的为更好策略
            uint64_t tmpL1LoadSize = dtypeByteL0b_ * (tmpBaseN * kernelHW * runInfo_.dedy_cout) + dtypeByteL0a_ *
                                                   (static_cast<uint64_t>(CalFmapH(tmpSingleCoreM)) * runInfo_.dedy_w *
                                                       runInfo_.stride_w * runInfo_.dedy_cout);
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

REGISTER_TILING_TEMPLATE("Conv3DBackpropInputV2", Conv3DDXV2SmallShapeTiling, 99);

} // namespace Conv
} // namespace NN
} // namespace Ops
