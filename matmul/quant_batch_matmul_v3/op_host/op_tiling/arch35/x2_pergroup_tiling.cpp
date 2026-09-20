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
 * \file x2_pergroup_tiling.cpp
 * \brief A8W8/A8W4 X2 Per-Group tiling strategy for 1952 (DAV_RESV).
 */

#include "x2_pergroup_tiling.h"

#include "error_util.h"
#include "common/op_host/op_tiling/tiling_type_mm.h"
#include "log/log.h"
#include "op_host/tiling_templates_registry.h"
#include "base_block_calculator.h"
#include "l1_tiling_data_calculator.h"
#include "quant_batch_matmul_v3_tiling_strategy.h"
using namespace QuantBatchMatmulV3Arch35TilingKey;


namespace {
// NOTE: registered for DAV_RESV only. DAV_RESV is the value the framework maps from supportMmadS8S4;
//       the runtime decision is made in IsCapable(), never compare it against GetCurNpuArch().
const std::vector<int32_t> supportedNpuArch = {static_cast<int32_t>(NpuArch::DAV_RESV)};
constexpr int32_t TILING_PRIORITY = optiling::strategy::X2_PERGROUP;

} // namespace

namespace optiling {

X2PerGroupTiling::X2PerGroupTiling(gert::TilingContext* context)
    : QuantBatchMatmulV3TilingBase(context, false), tilingData_(tilingDataSelf_)
{
    resetFailed_ = !Reset();
}

bool X2PerGroupTiling::Reset()
{
    mCnt_ = 1UL;
    nCnt_ = 1UL;
    basicTiling_ = BasicRunInfoTiling();
    if (!isTilingOut_) {
        tilingData_ = DequantBmm::QuantBatchMatmulV3BasicAPITilingData();
        if (context_ != nullptr && context_->GetRawTilingData() != nullptr &&
            context_->GetRawTilingData()->GetData() != nullptr) {
            errno_t ret = memset_s(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity(),
                                   0, context_->GetRawTilingData()->GetCapacity());
            if (ret != EOK) {
                OP_LOGE("QuantBatchMatmulV3", "X2PerGroup reset raw tiling data failed, ret=%d.", ret);
                return false;
            }
        }
    }
    return true;
}

// ===================== 1. Shape and attribute parsing (first step of DoTiling) =====================

ge::graphStatus X2PerGroupTiling::GetShapeAttrsInfo()
{
    inputParams_.Reset();
    tilingDataSize_ = sizeof(DequantBmm::QuantBatchMatmulV3BasicAPITilingData);
    return QuantBatchMatmulV3TilingBase::GetShapeAttrsInfo();
}

// dtype / shape checks go through the arch dispatch in the util: on 1952 (DAV_RESV) they land in
// QuantBatchMatmulV3Checker4MmadS8S4 (quant_batch_matmul_v3_tiling_util.cpp:163-196).
// Do not instantiate a checker by hand here.
bool X2PerGroupTiling::CheckDtype() const
{
    return QuantBatchMatMulV3TilingUtil::CheckDtype(context_, inputParams_, compileInfo_);
}

bool X2PerGroupTiling::CheckShape(const std::vector<gert::Shape*>& mandatoryShape,
                                  const gert::StorageShape* biasShape, const gert::StorageShape* pertokenShape,
                                  const std::vector<int64_t>& dimValueOfMKN) const
{
    return QuantBatchMatMulV3TilingUtil::CheckShape(context_, inputParams_, compileInfo_, mandatoryShape, biasShape,
                                                    pertokenShape, dimValueOfMKN);
}

// ===================== 2. Platform information =====================

// Written the same way as the two strategies on the same route: QBMMV3StreamKTiling::GetPlatformInfo()
// (qbmm_streamk_tiling.cpp:857) and QuantBatchMatmulV3IterbatchTiling::GetPlatformInfo() (:205).
// Note: SetPlatformInfoForTiling() has already been called by the base class in the previous step,
// GetShapeAttrsInfo() (quant_batch_matmul_v3_tiling_base.cpp:125), so calling it here is a redundant
// safeguard. It is guarded by compileInfoInit_ (:896): the second call only refreshes aicoreParams_
// and never re-reads compileInfo.
ge::graphStatus X2PerGroupTiling::GetPlatformInfo()
{
    OP_LOGE_IF(!SetPlatformInfoForTiling(), ge::GRAPH_FAILED, inputParams_.opName, "SetPlatformInfo failed.");
    OP_TILING_CHECK(
        aicoreParams_.aicNum == 0UL || aicoreParams_.l1Size == 0UL || aicoreParams_.l0cSize == 0UL ||
            aicoreParams_.ubSize == 0UL,
        CUBE_INNER_ERR_REPORT(inputParams_.opName,
                              "CoreNum/L1Size/L0cSize/UbSize should not be 0. CoreNum: %lu, L1Size: %lu, "
                              "L0cSize: %lu, UbSize: %lu.",
                              aicoreParams_.aicNum, aicoreParams_.l1Size, aicoreParams_.l0cSize, aicoreParams_.ubSize),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// ===================== 3. Capability gate =====================

bool X2PerGroupTiling::IsCapable()
{
    // NOTE: test compileInfo_.supportMmadS8S4, not GetCurNpuArch() != NpuArch::DAV_RESV.
    //       DAV_RESV is the value the framework maps from supportMmadS8S4
    //       (quant_batch_matmul_v3_tiling.cpp:1567); GetCurNpuArch() never returns it on a normal path,
    //       so that form of the gate would always be false and the strategy would never be selected.
    if (!compileInfo_.supportMmadS8S4) {
        return false;
    }
    // Mode detection is done by SetX2QuantMode in tiling_base; this is only the strategy-level gate:
    // the mode flag plus the weight layout this strategy handles (ND weights are left to others).
    // NOTE: the core-number check does NOT belong here. Returning false from IsCapable() means
    //       "try the next strategy" and must stay silent, whereas a wrong core ratio is an environment
    //       error that must fail hard with a log, hence it is done at the top of DoOpTiling() (see below).
    return inputParams_.isX2PerGroup && inputParams_.aFormat == ge::FORMAT_ND &&
           inputParams_.bFormat == ge::FORMAT_FRACTAL_NZ;
}

bool X2PerGroupTiling::CheckCoreNum() const
{
    // NOTE: 1952 uses AIC:AIV = 1:1, unlike the 1:2 of the perblock template.
    //       The core counts come from compileInfo, never hard-code 16.
    OP_TILING_CHECK(compileInfo_.aivNum != compileInfo_.aicNum,
                    CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                          "For X2 Per-Group template, aicNum:aivNum should be 1:1, "
                                          "actual aicNum: %u, aivNum: %u.",
                                          compileInfo_.aicNum, compileInfo_.aivNum),
                    return false);
    return true;
}

// ===================== 4. Tiling computation =====================

bool X2PerGroupTiling::CalcBaseBlock()
{
    BaseBlockCalculator calculator(inputParams_, compileInfo_, inputParams_.batchC);
    if (!calculator.Compute(BaseBlockMode::X2_PERGROUP)) {
        return false;
    }
    const BaseBlockRes& res = calculator.GetOutput();
    basicTiling_.baseM = static_cast<uint32_t>(res.baseM);
    basicTiling_.baseN = static_cast<uint32_t>(res.baseN);
    basicTiling_.baseK = static_cast<uint32_t>(res.baseK);
    mCnt_ = res.mCnt;
    nCnt_ = res.nCnt;
    return true;
}

// Core split: 2D tiling over M/N multiplied by batch. The kernel maps blockIdx back to
// (batchIdx, mIdx, nIdx). Tail-block balancing is not performed here: that belongs to
// AdaptiveSlidingWindow, which this strategy deliberately does not inherit.
void X2PerGroupTiling::CalcCoreSplit()
{
    // Plan P22: blockDim is fixed to aicNum, matching the MIX convention in this repository
    // (qbmm_streamk_tiling.cpp:1072). Blocks whose index exceeds the actual tile count are inactive
    // cores; the kernel exits them in pairs per the three-segment sync contract (design doc 7.5).
    basicTiling_.usedCoreNum = static_cast<uint32_t>(aicoreParams_.aicNum);
    basicTiling_.singleCoreM = static_cast<uint32_t>(std::min(inputParams_.mSize,
                                                              static_cast<uint64_t>(basicTiling_.baseM)));
    basicTiling_.singleCoreN = static_cast<uint32_t>(std::min(inputParams_.nSize,
                                                              static_cast<uint64_t>(basicTiling_.baseN)));
    basicTiling_.singleCoreK = static_cast<uint32_t>(inputParams_.kSize);
}

uint64_t X2PerGroupTiling::GetGroupCntInL1(uint32_t stepK) const
{
    const uint64_t kL1 = static_cast<uint64_t>(stepK) * basicTiling_.baseK;
    return ops::CeilDiv(kL1, inputParams_.groupSizeK);
}

void X2PerGroupTiling::AlignL1StepToGroup()
{
    // Design doc 6.4 / plan P8 v1: kAL1 / kBL1 must be a factor of G. An L1 tile spanning several
    // groups (kL1 = a multiple of G) is deliberately excluded until the kernel implements the
    // K-direction multi-group addressing; until then it would mismatch scale/weight addresses.
    // baseK <= G and G % baseK == 0 are already guaranteed by the base-block calculator, so it is
    // enough to clamp stepK to stepKPerGroup and floor it to a factor.
    const uint64_t stepKPerGroup = inputParams_.groupSizeK / basicTiling_.baseK; // >= 1 and divides evenly
    auto alignStep = [stepKPerGroup](uint32_t& stepK) {
        if (stepK == 0U) {
            stepK = 1U;
            return;
        }
        stepK = static_cast<uint32_t>(std::min<uint64_t>(stepK, stepKPerGroup));
        while (stepK > 1U && stepKPerGroup % stepK != 0UL) { // floor to a factor of stepKPerGroup
            --stepK;
        }
    };
    alignStep(basicTiling_.stepKa);
    alignStep(basicTiling_.stepKb);
}

bool X2PerGroupTiling::RecheckL1Budget() const
{
    // L1TilingDataCalculator::InitLeftL1Size() runs before CalStepKs() and can only make a conservative
    // single-baseK estimate for the scale. Once stepK is settled, kBL1 is <= G (factor-only rule, P8 v1),
    // so the scale occupies exactly one group's rows; the total is re-checked here with the final values.
    const uint64_t kAL1 = static_cast<uint64_t>(basicTiling_.stepKa) * basicTiling_.baseK;
    const uint64_t kBL1 = static_cast<uint64_t>(basicTiling_.stepKb) * basicTiling_.baseK;
    const uint64_t depthA = std::max<uint32_t>(basicTiling_.depthA1, 1U);
    const uint64_t depthB = std::max<uint32_t>(basicTiling_.depthB1, 1U);
    const uint64_t aL1Size = GetSizeWithDataType(basicTiling_.baseM * kAL1, inputParams_.aDtype) * depthA /
                             std::max<uint32_t>(basicTiling_.stepKa, 1U);
    const uint64_t bL1Size = GetSizeWithDataType(basicTiling_.baseN * kBL1, inputParams_.bDtype) * depthB /
                             std::max<uint32_t>(basicTiling_.stepKb, 1U);
    const uint64_t scaleDtypeSize = static_cast<uint64_t>(ge::GetSizeByDataType(inputParams_.scaleDtype));
    const uint64_t scaleL1Size = basicTiling_.baseN * scaleDtypeSize * GetGroupCntInL1(basicTiling_.stepKb) *
                                 qmmv3_tiling_const::DOUBLE_BUFFER_NUM;
    // bias occupies L1 too (same formula as L1TilingDataCalculator); it is optional since 2026-09-17.
    const uint64_t biasDtypeSize = static_cast<uint64_t>(ge::GetSizeByDataType(inputParams_.biasDtype));
    const uint64_t biasL1Size = inputParams_.hasBias ?
        basicTiling_.baseN * biasDtypeSize * qmmv3_tiling_const::DOUBLE_BUFFER_NUM : 0UL;
    const uint64_t totalL1 = aL1Size + bL1Size + scaleL1Size + biasL1Size;
    OP_TILING_CHECK(totalL1 > aicoreParams_.l1Size,
                    CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                          "X2PerGroup L1 budget overflow: A(%lu) + B(%lu) + scale(%lu) + "
                                          "bias(%lu) = %lu > l1Size(%lu). "
                                          "baseM=%u baseN=%u baseK=%u stepKa=%u stepKb=%u G=%lu",
                                          aL1Size, bL1Size, scaleL1Size, biasL1Size, totalL1,
                                          aicoreParams_.l1Size, basicTiling_.baseM, basicTiling_.baseN,
                                          basicTiling_.baseK, basicTiling_.stepKa, basicTiling_.stepKb,
                                          inputParams_.groupSizeK),
                    return false);
    return true;
}

bool X2PerGroupTiling::CalcL1Tiling()
{
    basicTiling_.stepM = 1U;
    basicTiling_.stepN = 1U;
    basicTiling_.iterateOrder = 0U;

    // L0C per design doc 6.9 is baseM/2 * baseN * 4: L1 keeps the full baseM while L0 works on half of
    // it along M (design doc 5.4), and L0C is overwritten per group rather than accumulated (7.2).
    // Two such halves are what the doc's "L0C 开 pingpong" refers to.
    const uint64_t l0cHalfBlock = static_cast<uint64_t>(basicTiling_.baseM) /
                                  qmmv3_tiling_const::X2_PERGROUP_L0_M_SPLIT * basicTiling_.baseN *
                                  qmmv3_tiling_const::DATA_SIZE_L0C;
    // Strict less-than per the device contract (F26): baseM/2 * baseN * elemSize * dbL0C must stay
    // strictly below l0cSize; an exactly-equal fit is illegal on device and must fall back to one buffer.
    basicTiling_.dbL0c = (l0cHalfBlock * qmmv3_tiling_const::DOUBLE_BUFFER_NUM < aicoreParams_.l0cSize) ?
                             qmmv3_tiling_const::DOUBLE_BUFFER_NUM :
                             1U;

    L1TilingDataCalculator l1Calculator(inputParams_, compileInfo_, basicTiling_.baseM, basicTiling_.baseN,
                                        basicTiling_.baseK);
    if (!l1Calculator.Compute(L1TilingMode::DEFAULT)) {
        return false;
    }
    const L1TilingData& l1TilingData = l1Calculator.GetOutput();
    basicTiling_.depthA1 = static_cast<uint32_t>(l1TilingData.depthKa_);
    basicTiling_.depthB1 = static_cast<uint32_t>(l1TilingData.depthKb_);
    basicTiling_.stepKa = static_cast<uint32_t>(l1TilingData.stepKa_);
    basicTiling_.stepKb = static_cast<uint32_t>(l1TilingData.stepKb_);

    AlignL1StepToGroup();
    return FitL1Budget();
}

bool X2PerGroupTiling::FitL1Budget()
{
    // P21: an L1 budget overflow must degrade gracefully instead of rejecting a tileable shape.
    // Shrink the larger stepK (halve, then re-floor to a factor of G) and re-derive the double-buffer
    // depth for the shrunk kL1; only when both stepKs are already 1 does the shape genuinely not fit.
    const uint64_t stepKPerGroup = inputParams_.groupSizeK / basicTiling_.baseK;
    while (!RecheckL1Budget()) {
        uint32_t& stepToShrink =
            basicTiling_.stepKa >= basicTiling_.stepKb ? basicTiling_.stepKa : basicTiling_.stepKb;
        if (stepToShrink <= 1U) {
            return false;
        }
        stepToShrink >>= 1U;
        while (stepToShrink > 1U && stepKPerGroup % stepToShrink != 0UL) { // keep the P8 factor rule
            --stepToShrink;
        }
        // depth was computed for the pre-shrink stepK; re-derive it so the re-check reflects the
        // shrunk kL1 (CalStepKs keeps depth = stepK * DOUBLE_BUFFER_NUM).
        basicTiling_.depthA1 = basicTiling_.stepKa * qmmv3_tiling_const::DOUBLE_BUFFER_NUM;
        basicTiling_.depthB1 = basicTiling_.stepKb * qmmv3_tiling_const::DOUBLE_BUFFER_NUM;
    }
    return true;
}

ge::graphStatus X2PerGroupTiling::DoOpTiling()
{
    // A failed memset_s in the constructor is unrecoverable: the raw tiling data would be partially
    // initialized, so fail before any computation instead of writing into a dirty buffer.
    if (resetFailed_) {
        OP_LOGE(inputParams_.opName, "X2PerGroup failed to clear raw tiling data in the constructor.");
        return ge::GRAPH_FAILED;
    }
    // NOTE: the core-number check lives here rather than in IsCapable(). Its semantics are
    //       "wrong environment -> hard failure", matching what AdaptiveSlidingWindowTiling::DoOpTiling()
    //       does at adaptive_sliding_window_tiling.cpp:169.
    if (!CheckCoreNum()) {
        return ge::GRAPH_FAILED;
    }
    if (!CalcBaseBlock()) {
        OP_LOGE(inputParams_.opName, "X2PerGroup CalcBaseBlock failed.");
        return ge::GRAPH_FAILED;
    }
    CalcCoreSplit();
    if (!CalcL1Tiling()) {
        OP_LOGE(inputParams_.opName, "X2PerGroup CalcL1Tiling failed.");
        return ge::GRAPH_FAILED;
    }
    SetTilingData();

    // NOTE: this log is the main handle for on-device triage, do not drop it.
    OP_LOGD(inputParams_.opName,
            "X2PerGroup tiling: G=%lu groupCnt=%lu baseM=%u baseN=%u baseK=%u stepKa=%u stepKb=%u dbL0c=%u "
            "mCnt=%lu nCnt=%lu usedCore=%u aicNum=%u aivNum=%u ubSize=%lu l1Size=%lu",
            inputParams_.groupSizeK, ops::CeilDiv(inputParams_.kSize, inputParams_.groupSizeK), basicTiling_.baseM,
            basicTiling_.baseN, basicTiling_.baseK, basicTiling_.stepKa, basicTiling_.stepKb, basicTiling_.dbL0c,
            mCnt_, nCnt_, basicTiling_.usedCoreNum, compileInfo_.aicNum, compileInfo_.aivNum, aicoreParams_.ubSize,
            aicoreParams_.l1Size);
    return ge::GRAPH_SUCCESS;
}

void X2PerGroupTiling::SetTilingData()
{
    // batch, biasDtype and groupSizeM/N/K are filled by the shared helper, do not set them by hand
    QuantBatchMatMulV3TilingUtil::SetCommonTilingData(inputParams_, tilingData_);
    // This mode has no x1Scale: the x1 side stays DEFAULT while the x2 side is per-group
    tilingData_.params.x1QuantMode = static_cast<uint32_t>(optiling::BasicQuantMode::DEFAULT);
    tilingData_.params.x2QuantMode = static_cast<uint32_t>(optiling::BasicQuantMode::PERGROUP_MODE);
    // WARNING: tilingData_.adaptiveSlidingWin is left entirely at its default of 0. This strategy does not
    //          use the adaptive sliding window, and the kernel must not read that struct either - it would
    //          read zeros rather than valid core-split information.
}

// ===================== 5. LibApi tiling =====================

ge::graphStatus X2PerGroupTiling::DoLibApiTiling()
{
    tilingData_.matmulTiling.m = static_cast<uint32_t>(inputParams_.mSize);
    tilingData_.matmulTiling.n = static_cast<uint32_t>(inputParams_.nSize);
    tilingData_.matmulTiling.k = static_cast<uint32_t>(inputParams_.kSize);
    tilingData_.matmulTiling.baseM = basicTiling_.baseM;
    tilingData_.matmulTiling.baseN = basicTiling_.baseN;
    tilingData_.matmulTiling.baseK = basicTiling_.baseK;
    tilingData_.matmulTiling.kAL1 = basicTiling_.stepKa * basicTiling_.baseK;
    tilingData_.matmulTiling.kBL1 = basicTiling_.stepKb * basicTiling_.baseK;
    // scaleKL1 (a BasicAPICubeTiling field) is reused to carry "how many scale rows fall inside one
    // kBL1 span". Under the factor-only rule kBL1 <= G, so this is always 1; the kernel treats it as
    // the per-span scale-row count. MX templates read this field with MX semantics, but they are only
    // dispatched under their own kernel types, so there is no cross-mode conflict.
    tilingData_.matmulTiling.scaleKL1 = static_cast<uint32_t>(GetGroupCntInL1(basicTiling_.stepKb));
    // bias is supported (plan P2): the checker validates it as INT32, 1D, shape [N].
    tilingData_.matmulTiling.isBias = static_cast<uint8_t>(inputParams_.hasBias ? 1U : 0U);
    tilingData_.matmulTiling.dbL0C = static_cast<uint8_t>(basicTiling_.dbL0c);
    tilingData_.matmulTiling.nBufferNum = qmmv3_tiling_const::L1_TWO_BUFFER;
    tilingData_.matmulTiling.weightMustHitL2 = static_cast<uint8_t>(
        IsWeightMustHitL2(inputParams_, basicTiling_.baseM));
    return ge::GRAPH_SUCCESS;
}

// ===================== 6. Workspace =====================

ge::graphStatus X2PerGroupTiling::GetWorkspaceSize()
{
    // Cross-group accumulation happens entirely in UB, no GM staging is needed, so only the framework's
    // basic workspace is kept.
    workspaceSize_ = inputParams_.libApiWorkSpaceSize;
    return ge::GRAPH_SUCCESS;
}

// ===================== 7. Write back =====================

ge::graphStatus X2PerGroupTiling::PostTiling()
{
    OP_TILING_CHECK(
        tilingDataSize_ % sizeof(uint64_t) != 0UL,
        CUBE_INNER_ERR_REPORT(inputParams_.opName, "Tiling data size[%zu] is not aligned to 8.", tilingDataSize_),
        return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        context_->GetRawTilingData()->GetCapacity() < tilingDataSize_,
        CUBE_INNER_ERR_REPORT(inputParams_.opName, "context tiling data capacity %zu < actual tiling data size %zu.",
                              context_->GetRawTilingData()->GetCapacity(), tilingDataSize_),
        return ge::GRAPH_FAILED);
    errno_t ret = memcpy_s(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity(),
                           static_cast<const void*>(&tilingData_), tilingDataSize_);
    if (ret != EOK) {
        OP_LOGE(context_->GetNodeName(), "Failed to copy memory with memcpy_s, ret=%d.", ret);
        return ge::GRAPH_FAILED;
    }
    context_->SetBlockDim(basicTiling_.usedCoreNum);
    // NOTE: AIC and AIV hand-shake per group through CrossCoreFlag, so the runtime must schedule in batch
    //       mode; otherwise a matching AIC/AIV pair is not guaranteed to be launched together.
    //       See qbmm_streamk_tiling.cpp:1228.
    context_->SetScheduleMode(1);
    context_->GetRawTilingData()->SetDataSize(tilingDataSize_);
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = workspaceSize_;
    return ge::GRAPH_SUCCESS;
}

// ===================== 8. Tiling key (invoked by SetTilingKey at the end of DoTiling) =====================

uint64_t X2PerGroupTiling::GetBatchMode() const
{
    // Plan P12: always WITH_BATCH; batchC == 1 degenerates to a single iteration of the batch loop.
    // A dedicated WITHOUT_BATCH template is a recorded future optimization (TODO, plan changelog).
    return TPL_WITH_BATCH;
}

// This is the "tiling key generation point" required by design doc 8.2.
// NOTE: it returns the very macro defined on the kernel side, so there is no risk of the host and the kernel
//       carrying two separately written values that drift apart.
uint64_t X2PerGroupTiling::GetKernelType() const { return TPL_VEC_EPILOGUE_X2_PERGROUP; }

uint64_t X2PerGroupTiling::GetApiLevel() const { return TPL_API_LEVEL_BASIC; }

uint64_t X2PerGroupTiling::GetTilingKey() const
{
    // Layout: ATRANS[0:1] BTRANS[2:3] BATCHMODE[4:7] KERNELTYPE[8:15] APILEVEL[16:17]
    return GET_TPL_TILING_KEY(static_cast<uint64_t>(inputParams_.transA), static_cast<uint64_t>(inputParams_.transB),
                              GetBatchMode(), GetKernelType(), GetApiLevel());
}

REGISTER_TILING_TEMPLATE_WITH_ARCH(QuantBatchMatmulV3, X2PerGroupTiling, supportedNpuArch, TILING_PRIORITY);
} // namespace optiling
