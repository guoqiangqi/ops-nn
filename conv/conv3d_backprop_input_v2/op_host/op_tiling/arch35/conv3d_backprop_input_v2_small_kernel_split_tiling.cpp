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
 * \file conv3d_backprop_input_v2_small_kernel_split_tiling.cpp
 * \brief cls2 small-kernel split tiling template
 */

#include <algorithm>
#include <log/log.h>
#include "error_util.h"
#include <util/math_util.h>
#include <register/op_impl_registry.h>
#include "op_host/tiling_templates_registry.h"
#include "conv3d_backprop_input_v2_small_kernel_split_tiling.h"

namespace {
constexpr uint8_t ENABLE_SMALL_KERNEL_CLS2 = 5;
}

namespace Ops {
namespace NN {
namespace Conv {

ge::graphStatus Conv3DDXV2SmallKernelSplitTiling::GetShapeAttrsInfo()
{
    const ge::graphStatus status = Conv3DDXV2SmallKernelTiling::GetShapeAttrsInfo();
    // priority 94 is an optional specialization.  Some non-CLS2 layouts are rejected while the
    // shared parser is preparing runInfo_, before IsCapable() gets a chance to decline the case.
    // Let priority 96 (and the remaining generic templates) retain ownership of those layouts.
    return status == ge::GRAPH_SUCCESS ? ge::GRAPH_SUCCESS : ge::GRAPH_PARAM_INVALID;
}

bool Conv3DDXV2SmallKernelSplitTiling::IsCapable()
{
    // The complete CLS2 predicate is evaluated after the shared small-kernel tiling has populated
    // SetTilingCondition state, matching its original evaluation point in the combined template.
    return Conv3DDXV2SmallKernelTiling::IsCapable();
}

ge::graphStatus Conv3DDXV2SmallKernelSplitTiling::DoLibApiTiling()
{
    const ge::graphStatus status = Conv3DDXV2SmallKernelTiling::DoLibApiTiling();
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }

    const char* reason = "predicate";
    Cls2TilingCandidate candidate;
    if (!CheckSmallKernelClassSplit2Enable() || !BuildCls2TilingCandidate(candidate, reason) ||
        !CheckCls2PostTilingContract(candidate, reason)) {
        OP_LOGD(opName_, "cls2 post-tiling contract rejected: reason=%s", reason);
        return ge::GRAPH_PARAM_INVALID;
    }

    ApplyCls2TilingCandidate(candidate);
    SetSmallKernelClassSplit2Flag(true);
    loadB1Condition_ = ENABLE_SMALL_KERNEL_CLS2;
    OP_LOGD(opName_, "cls2 post-tiling contract accepted: rows=%lu scm=%lu baseM=%u baseN=%u core=%lu",
            static_cast<unsigned long>(tilingData_.get_singleCoreM() / tilingData_.get_wo()),
            static_cast<unsigned long>(tilingData_.get_singleCoreM()), tilingData_.get_baseM(), tilingData_.get_baseN(),
            static_cast<unsigned long>(tilingData_.get_coreNum()));
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Conv3DDXV2SmallKernelSplitTiling::GetWorkspaceSize()
{
    const ge::graphStatus status = Conv3DDXV2SmallKernelTiling::GetWorkspaceSize();
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    size_t cls2Bytes = 0;
    if (!CalcCls2WorkspaceBytes(cls2Bytes)) {
        OP_LOGW(opName_, "cls2 workspace arithmetic rejected; continue with another template");
        return ge::GRAPH_PARAM_INVALID;
    }
    workspaces[0] += cls2Bytes;
    OP_LOGD(opName_, "cls2 interleave workspace = %zu", cls2Bytes);
    return ge::GRAPH_SUCCESS;
}

// ==================== CLS2 ====================
void Conv3DDXV2SmallKernelSplitTiling::SetSmallKernelClassSplit2Flag(bool enabled)
{
    // smallKernelFlags 的 bit2 描述 cls2（small-kernel-split）模式：
    // s==k==2、pad 全 0、group=1、D 维为 1、非量化、wo 16 对齐时 AIC 走 4 相位并行
    // slot 路径直写 workspace，AIV interleave(+bias) 组装 y。workspace 契约见 GetWorkspaceSize。
    uint8_t flags = tilingData_.get_smallKernelFlags();
    flags = enabled ? static_cast<uint8_t>(flags | 0x4U) : static_cast<uint8_t>(flags & ~0x4U);
    tilingData_.set_smallKernelFlags(flags);
}

bool Conv3DDXV2SmallKernelSplitTiling::CheckSmallKernelClassSplit2Enable() const
{
    const bool isConv3DBackpropInputV2 = opType_ == optiling::OpTypeV2::kConv3DBackpropInputV2;
    const bool isConv3DTransposeV2 = opType_ == optiling::OpTypeV2::kConv3DTransposeV2;
    const bool isExtendConvTranspose = opType_ == optiling::OpTypeV2::kExtendConvTranspose;
    if ((!isConv3DBackpropInputV2 && !isConv3DTransposeV2 && !isExtendConvTranspose) || context_ == nullptr) {
        return false;
    }
    const size_t xIndex = isConv3DBackpropInputV2 ? OUTPUT_BP_INDEX : TRANSPOSE_X_INDEX;
    const size_t filterIndex = isConv3DBackpropInputV2 ? FILTER_INDEX : TRANSPOSE_FILTER_INDEX;
    const auto xDesc = context_->GetInputDesc(xIndex);
    const auto filterDesc = context_->GetInputDesc(filterIndex);
    const auto yDesc = context_->GetOutputDesc(Y_INDEX);
    if (xDesc == nullptr || filterDesc == nullptr || yDesc == nullptr || xDesc->GetDataType() != ge::DT_FLOAT16 ||
        filterDesc->GetDataType() != ge::DT_FLOAT16 || yDesc->GetDataType() != ge::DT_FLOAT16) {
        return false;
    }
    if (hasBiasFlag_) {
        const auto biasDesc = context_->GetOptionalInputDesc(BAIS_INDEX);
        if (biasDesc == nullptr || biasDesc->GetDataType() != ge::DT_FLOAT) {
            return false;
        }
    }
    const auto attrs = context_->GetAttrs();
    if (attrs == nullptr) {
        return false;
    }
    if (!isExtendConvTranspose) {
        const size_t enableHf32Index = isConv3DBackpropInputV2 ? ENABLE_HF32_INDEX : TRANSPOSE_ENABLE_HF32_INDEX;
        const auto enableHf32 = attrs->GetAttrPointer<bool>(enableHf32Index);
        if (enableHf32 == nullptr || *enableHf32) {
            return false;
        }
    } else {
        const auto fusionMode = attrs->GetAttrPointer<int64_t>(K_FUSION_MODE_CONV3D_TRANSPOSE_IDX);
        if (fusionMode == nullptr || *fusionMode != 0) {
            return false;
        }
    }

    return runInfo_.groups == 1 && runInfo_.dedx_d == 1 && runInfo_.dedy_d == 1 && runInfo_.kernel_d == 1 &&
           runInfo_.stride_d == 1 && runInfo_.stride_h == 2 && runInfo_.stride_w == 2 && runInfo_.kernel_h == 2 &&
           runInfo_.kernel_w == 2 && runInfo_.dilation_d == 1 && runInfo_.dilation_h == 1 && runInfo_.dilation_w == 1 &&
           runInfo_.pad_h == 0 && runInfo_.pad_t == 0 && runInfo_.pad_u == 0 && runInfo_.pad_d == 0 &&
           runInfo_.pad_l == 0 && runInfo_.pad_r == 0 && runInfo_.dedx_h == runInfo_.dedy_h * 2 &&
           runInfo_.dedx_w == runInfo_.dedy_w * 2 && runInfo_.dedy_w > 0 && (runInfo_.dedy_w % 16 == 0) &&
           runInfo_.outBackpropFormat == ge::FORMAT_NCDHW && runInfo_.filterFormat == ge::FORMAT_NDHWC &&
           runInfo_.yFormat == ge::FORMAT_NCDHW && !tilingRunInfo_.enableVecTransFlag && runInfo_.hf32_flag == 0 &&
           runInfo_.quantMode0 == static_cast<uint8_t>(QuantMode::NO_QUANT) &&
           runInfo_.quantMode1 == static_cast<uint8_t>(QuantMode::NO_QUANT) && CheckCls2OutputPadding();
}

bool Conv3DDXV2SmallKernelSplitTiling::CheckCls2OutputPadding() const
{
    if (opType_ == optiling::OpTypeV2::kConv3DBackpropInputV2) {
        return true;
    }
    const auto attrs = context_ == nullptr ? nullptr : context_->GetAttrs();
    if (attrs == nullptr) {
        return false;
    }
    const auto outputPadding = attrs->GetAttrPointer<gert::ContinuousVector>(OUTPUT_PADDING_INDEX);
    if (outputPadding == nullptr || outputPadding->GetData() == nullptr || outputPadding->GetSize() != 5) {
        return false;
    }
    const auto values = static_cast<const int64_t*>(outputPadding->GetData());
    for (size_t index = 0; index < outputPadding->GetSize(); ++index) {
        if (values[index] != 0) {
            return false;
        }
    }
    return true;
}

bool Conv3DDXV2SmallKernelSplitTiling::CalcCls2WorkspaceBytesForShape(uint64_t batch, uint64_t cin, uint64_t ho,
                                                                      uint64_t wo, uint64_t c0, size_t& workspaceBytes)
{
    workspaceBytes = 0;
    if (batch == 0 || cin == 0 || ho == 0 || wo == 0 || c0 == 0) {
        return false;
    }
    // ws[slot][n][m'']：4 相位 × batch × cinAlign × (ho*wo) 个 fp16，头部留 128 元素 guard，尾对齐 32B。
    const uint64_t mTotal = ho * wo;
    const uint64_t cinAlign = (cin + c0 - 1) / c0 * c0;
    const uint64_t logicalBytes = (128 + 4 * batch * cinAlign * mTotal) * sizeof(uint16_t);
    workspaceBytes = static_cast<size_t>((logicalBytes + 31) / 32 * 32);
    return true;
}

bool Conv3DDXV2SmallKernelSplitTiling::CalcCls2L0cSlotLayout(uint64_t baseM, uint64_t baseN, uint64_t l0cBytes,
                                                             uint32_t& slotElems, uint32_t& slotBytes)
{
    slotElems = 0;
    slotBytes = 0;
    if (baseM == 0 || baseN == 0 || l0cBytes == 0) {
        return false;
    }
    const uint64_t slotElems64 = baseM * baseN;
    const uint64_t slotBytes64 = slotElems64 * sizeof(float);
    if (4 * slotBytes64 > l0cBytes) {
        return false;
    }
    slotElems = static_cast<uint32_t>(slotElems64);
    slotBytes = static_cast<uint32_t>(slotBytes64);
    return true;
}

bool Conv3DDXV2SmallKernelSplitTiling::CalcCls2WorkspaceBytes(size_t& workspaceBytes)
{
    if (runInfo_.batch_n <= 0 || runInfo_.dedx_cin <= 0 || runInfo_.dedy_h <= 0 || runInfo_.dedy_w <= 0) {
        workspaceBytes = 0;
        return false;
    }
    return CalcCls2WorkspaceBytesForShape(
        static_cast<uint64_t>(runInfo_.batch_n), static_cast<uint64_t>(runInfo_.dedx_cin),
        static_cast<uint64_t>(runInfo_.dedy_h), static_cast<uint64_t>(runInfo_.dedy_w),
        static_cast<uint64_t>(tilingRunInfo_.n0), workspaceBytes);
}

bool Conv3DDXV2SmallKernelSplitTiling::BuildCls2TilingCandidate(Cls2TilingCandidate& candidate, const char*& reason)
{
    candidate = {};
    const uint64_t c0 = tilingData_.get_c0();
    const uint64_t wo = runInfo_.dedy_w > 0 ? static_cast<uint64_t>(runInfo_.dedy_w) : 0;
    if (c0 != 16 || wo == 0 || tilingData_.get_coreNum() == 0 || tilingData_.get_baseM() == 0) {
        reason = "cls2_candidate_shape";
        return false;
    }
    const uint64_t mTotal = static_cast<uint64_t>(runInfo_.dedy_h) * wo;
    const uint64_t cinAlign = (static_cast<uint64_t>(runInfo_.dedx_cin) + c0 - 1) / c0 * c0;
    const uint64_t coutAlign = (static_cast<uint64_t>(runInfo_.dedy_cout) + c0 - 1) / c0 * c0;
    if (mTotal == 0 || cinAlign == 0 || coutAlign == 0) {
        reason = "cls2_candidate_shape";
        return false;
    }
    // N/M 域上限：B0 每 N 占 4 相位×16(K)×2B；C2/BT 容量；LoadData/Mmad 单块对齐上限 4080。
    const uint64_t l0BankBytes = platformInfo_.l0_ab_size / 2;
    const uint64_t maxNByB0 = l0BankBytes / (4 * 16 * sizeof(uint16_t)) / 16 * 16;
    const uint64_t maxNByC2 = BT_BUFFER_SIZE / sizeof(float) / 16 * 16;
    const uint64_t maxBaseN = std::min({cinAlign, maxNByB0, maxNByC2, 4080UL}) / 16 * 16;
    const uint64_t maxMByA0 = l0BankBytes / (16 * sizeof(uint16_t)) / 16 * 16;
    uint64_t bestScore = UINT64_MAX;
    uint64_t bestBaseM = 0;
    uint64_t bestBaseN = 0;
    for (uint64_t baseN = 16; baseN <= maxBaseN; baseN += 16) {
        const uint64_t l0cDenominator = 4 * sizeof(float) * baseN;
        const uint64_t maxMByL0C = platformInfo_.l0_c_size / l0cDenominator / 16 * 16;
        // baseM 上限 256：L0A 单 bank 的 A0 canvas 物理上限。
        const uint64_t baseM = std::min({static_cast<uint64_t>(tilingData_.get_baseM()), 256UL, maxMByL0C, maxMByA0,
                                         4080UL}) /
                               16 * 16;
        if (baseM < 16) {
            continue;
        }
        const uint64_t score = Ops::Base::CeilDiv(mTotal, baseM) * Ops::Base::CeilDiv(cinAlign, baseN);
        if (score < bestScore || (score == bestScore && baseM > bestBaseM) ||
            (score == bestScore && baseM == bestBaseM && baseN < bestBaseN)) {
            bestScore = score;
            bestBaseM = baseM;
            bestBaseN = baseN;
        }
    }
    if (bestBaseM == 0 || bestBaseN == 0) {
        reason = "cls2_candidate_mn";
        return false;
    }

    uint64_t rows = Ops::Base::CeilDiv(Ops::Base::CeilDiv(mTotal, tilingData_.get_coreNum()), wo);
    {
        const uint64_t nCntCls2 = Ops::Base::CeilDiv(cinAlign, bestBaseN);
        const uint64_t rowsMax = Ops::Base::CeilDiv(mTotal, wo);
        for (uint64_t r = rowsMax; r > rows; --r) {
            const uint64_t tasks = static_cast<uint64_t>(runInfo_.batch_n) * Ops::Base::CeilDiv(mTotal, r * wo) *
                                   nCntCls2;
            if (tasks >= static_cast<uint64_t>(tilingData_.get_coreNum())) {
                rows = r;
                break;
            }
        }
    }
    // DN2NZ srcStride 上限 16384、LoadData3D 单块 M 上限 4095。
    rows = std::min(rows, 16384 / wo);
    rows = std::min(rows, 4095UL);
    const uint64_t b1Bytes = 4 * coutAlign * bestBaseN * sizeof(uint16_t);
    uint64_t biasBytes = 0;
    if (hasBiasFlag_) {
        biasBytes = (bestBaseN * sizeof(float) + BYTE_64 - 1) / BYTE_64 * BYTE_64;
    }
    while (rows > 0) {
        const uint64_t a1Bytes = rows * wo * coutAlign * sizeof(uint16_t);
        if (a1Bytes + b1Bytes + biasBytes <= platformInfo_.l1_size) {
            break;
        }
        --rows;
    }
    if (rows == 0) {
        reason = "cls2_candidate_l1";
        return false;
    }

    const uint64_t singleCoreM = rows * wo;
    const uint64_t taskCount = static_cast<uint64_t>(runInfo_.batch_n) * Ops::Base::CeilDiv(mTotal, singleCoreM) *
                               Ops::Base::CeilDiv(cinAlign, bestBaseN);
    if (taskCount == 0) {
        reason = "cls2_candidate_tasks";
        return false;
    }

    // AIV interleave UB 预算扣留一个向量寄存器（256B）。
    const uint64_t ubAvailable = platformInfo_.ub_size > VECTOR_REG_WIDTH ? platformInfo_.ub_size - VECTOR_REG_WIDTH :
                                                                            0;
    const uint64_t vfLen = VECTOR_REG_WIDTH / sizeof(uint16_t);
    const uint64_t maxPaddedElems = ubAvailable / (4 * sizeof(uint16_t)) / vfLen * vfLen;
    const uint64_t vecRows = std::min(rows, maxPaddedElems / wo);
    size_t workspaceBytes = 0;
    if (vecRows == 0 || !CalcCls2WorkspaceBytes(workspaceBytes)) {
        reason = vecRows == 0 ? "cls2_candidate_ub" : "cls2_candidate_workspace";
        return false;
    }

    candidate.rows = rows;
    candidate.singleCoreM = singleCoreM;
    candidate.coreNum = std::min(static_cast<uint64_t>(tilingData_.get_coreNum()), taskCount);
    candidate.workspaceBytes = static_cast<uint64_t>(workspaceBytes);
    candidate.baseM = static_cast<uint32_t>(bestBaseM);
    candidate.baseN = static_cast<uint32_t>(bestBaseN);
    candidate.singleCoreCin = static_cast<uint32_t>(bestBaseN);
    candidate.vecRows = static_cast<uint32_t>(vecRows);
    const uint64_t maxRounds = Ops::Base::CeilDiv(taskCount, candidate.coreNum);
    if (maxRounds > 1 &&
        2 * (rows * wo * coutAlign * sizeof(uint16_t) + b1Bytes) + biasBytes <= platformInfo_.l1_size) {
        candidate.al1Pbuffer = DB_ON;
        candidate.bl1Pbuffer = DB_ON;
    }
    const uint64_t phaseBankBytes = 4 * bestBaseM * bestBaseN * sizeof(float);
    candidate.cl0Pbuffer = SelectSmallKernelC0Pbuffer(maxRounds, Ops::Base::CeilDiv(singleCoreM, bestBaseM),
                                                      phaseBankBytes, platformInfo_.l0_c_size);
    return true;
}

bool Conv3DDXV2SmallKernelSplitTiling::CheckCls2PostTilingContract(const Cls2TilingCandidate& candidate,
                                                                   const char*& reason)
{
    const uint64_t c0 = tilingData_.get_c0();
    const uint64_t wo = static_cast<uint64_t>(runInfo_.dedy_w);
    const uint64_t mTotal = static_cast<uint64_t>(runInfo_.dedy_h) * wo;
    const uint64_t cinAlign = (static_cast<uint64_t>(runInfo_.dedx_cin) + c0 - 1) / c0 * c0;
    const uint64_t coutAlign = (static_cast<uint64_t>(runInfo_.dedy_cout) + c0 - 1) / c0 * c0;
    const uint64_t doHoWo = static_cast<uint64_t>(runInfo_.dedy_d) * mTotal;
    const uint64_t rowsWo = candidate.rows * wo;
    // kernel 侧 cs2MTotal_/cs2Scm_ 等标量按 uint32 镜像下发，超界必须回退 key4。
    if (candidate.rows == 0 || wo == 0 || coutAlign == 0 || doHoWo == 0 || mTotal > UINT32_MAX ||
        candidate.singleCoreM != rowsWo || candidate.singleCoreM > UINT32_MAX || candidate.coreNum == 0 ||
        candidate.coreNum > tilingData_.get_coreNum()) {
        reason = "cls2_contract_dn2nz";
        return false;
    }

    // baseM/baseN 已 16 对齐，A/B bank、B tap 与 C slot 的 512B/1024B 边界随之自动满足。
    if (candidate.baseM < 16 || candidate.baseN < 16 || candidate.singleCoreCin != candidate.baseN ||
        candidate.baseM % 16 != 0 || candidate.baseN % 16 != 0 || c0 != 16 || candidate.vecRows == 0 ||
        candidate.vecRows > candidate.rows) {
        reason = "cls2_contract_cube_fields";
        return false;
    }
    const uint64_t nCnt = Ops::Base::CeilDiv(cinAlign, static_cast<uint64_t>(candidate.baseN));
    const uint64_t lastNStart = (nCnt - 1) * candidate.baseN;
    if (nCnt == 0 || lastNStart % 16 != 0 || lastNStart >= cinAlign) {
        reason = "cls2_contract_n_start";
        return false;
    }
    const uint64_t lastCurN = std::min(static_cast<uint64_t>(candidate.baseN),
                                       static_cast<uint64_t>(runInfo_.dedx_cin) > lastNStart ?
                                           static_cast<uint64_t>(runInfo_.dedx_cin) - lastNStart :
                                           0);
    const uint64_t lastComputeN = (lastCurN + 15) / 16 * 16;
    if (lastCurN == 0 || lastComputeN > candidate.baseN || lastNStart + lastComputeN > cinAlign) {
        reason = "cls2_contract_n_tail";
        return false;
    }

    // 片上内存容量复验（candidate 构造已按同一容量枚举，此处验证 Apply 后的组合）。
    const uint64_t a1Bytes = rowsWo * coutAlign * sizeof(uint16_t);
    const uint64_t b1Bytes = 4 * coutAlign * candidate.baseN * sizeof(uint16_t);
    const uint64_t a0Bytes = candidate.baseM * c0 * sizeof(uint16_t);
    const uint64_t b0BankBytes = 4 * c0 * candidate.baseN * sizeof(uint16_t);
    uint32_t cSlotElems = 0;
    uint32_t cSlotBytes = 0;
    const uint64_t l0BankBytes = platformInfo_.l0_ab_size / 2;
    if (!CalcCls2L0cSlotLayout(candidate.baseM, candidate.baseN, platformInfo_.l0_c_size, cSlotElems, cSlotBytes)) {
        reason = "cls2_contract_buffer_overflow";
        return false;
    }
    uint64_t biasBytes = 0;
    if (hasBiasFlag_) {
        biasBytes = (candidate.baseN * sizeof(float) + BYTE_64 - 1) / BYTE_64 * BYTE_64;
    }
    if (candidate.al1Pbuffer * a1Bytes + candidate.bl1Pbuffer * b1Bytes + biasBytes > platformInfo_.l1_size ||
        a0Bytes > l0BankBytes || b0BankBytes > l0BankBytes ||
        candidate.cl0Pbuffer * 4 * static_cast<uint64_t>(cSlotBytes) > platformInfo_.l0_c_size ||
        biasBytes > BT_BUFFER_SIZE) {
        reason = "cls2_contract_buffers";
        return false;
    }

    // AIV interleave UB 预算：输入/输出两相位流共 4×paddedL 个 fp16，扣留一个向量寄存器。
    const uint64_t vfLen = VECTOR_REG_WIDTH / sizeof(uint16_t);
    const uint64_t ubAvailable = platformInfo_.ub_size > VECTOR_REG_WIDTH ? platformInfo_.ub_size - VECTOR_REG_WIDTH :
                                                                            0;
    const uint64_t paddedElems = (candidate.vecRows * wo + vfLen - 1) / vfLen * vfLen;
    if (4 * sizeof(uint16_t) * paddedElems > ubAvailable) {
        reason = "cls2_contract_ub";
        return false;
    }

    // Workspace 与 GetWorkspaceSize 同口径复算；slot/batch/channel 跨步需 32B 对齐（wo%16==0 已保证）。
    size_t workspaceBytes = 0;
    const uint64_t payloadElems = 4 * static_cast<uint64_t>(runInfo_.batch_n) * cinAlign * mTotal;
    const uint64_t mStrideBytes = mTotal * sizeof(uint16_t);
    const uint64_t channelStrideBytes = cinAlign * mTotal * sizeof(uint16_t);
    if (!CalcCls2WorkspaceBytes(workspaceBytes) || candidate.workspaceBytes != workspaceBytes ||
        128 + payloadElems > candidate.workspaceBytes / sizeof(uint16_t) || mStrideBytes % 32 != 0 ||
        channelStrideBytes % 32 != 0) {
        reason = "cls2_contract_workspace";
        return false;
    }
    reason = "none";
    return true;
}

void Conv3DDXV2SmallKernelSplitTiling::ApplyCls2TilingCandidate(const Cls2TilingCandidate& candidate)
{
    tilingData_.set_coreNum(candidate.coreNum);
    tilingData_.set_singleCoreM(candidate.singleCoreM);
    tilingData_.set_baseM(candidate.baseM);
    tilingData_.set_baseN(candidate.baseN);
    tilingData_.set_singleCoreCin(candidate.singleCoreCin);
    tilingData_.set_al0Pbuffer(DB_ON);
    tilingData_.set_bl0Pbuffer(DB_ON);
    tilingData_.set_cl0Pbuffer(candidate.cl0Pbuffer);
    tilingData_.set_al1Pbuffer(candidate.al1Pbuffer);
    tilingData_.set_bl1Pbuffer(candidate.bl1Pbuffer);
}

REGISTER_TILING_TEMPLATE("Conv3DBackpropInputV2", Conv3DDXV2SmallKernelSplitTiling, 94);

} // namespace Conv
} // namespace NN
} // namespace Ops
