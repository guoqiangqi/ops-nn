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

#include <algorithm>

#include "base_block_calculator.h"
#include "matmul/common/cmct/utils/qbmm_x2_pergroup_config.h"
#include "common/op_host/op_tiling/tiling_type_mm.h"
#include "error_util.h"
#include "log/log.h"
#include "op_host/tiling_templates_registry.h"
#include "quant_batch_matmul_v3_tiling_strategy.h"

using namespace QuantBatchMatmulV3Arch35TilingKey;

namespace {
// NOTE: registered for DAV_RESV only. DAV_RESV is the value the framework maps from supportMmadS8S4;
//       the runtime decision is made in IsCapable(), never compare it against GetCurNpuArch().
const std::vector<int32_t> supportedNpuArch = {static_cast<int32_t>(NpuArch::DAV_RESV)};
constexpr int32_t TILING_PRIORITY = optiling::strategy::X2_PERGROUP;
constexpr uint64_t X2_PERGROUP_LOAD_BALANCE_THRESHOLD = 1792UL;
constexpr uint64_t X2_PERGROUP_PAIR_MAX_TILE_ELEMENTS = 16UL * 1024UL;
constexpr uint64_t X2_PERGROUP_PAIR_MAX_BASE_N_FOR_M128 = 128UL;
#if QBMM_X2_PERGROUP_SCALE_ALL_GROUPS
constexpr uint64_t MIN_SCALE_COALESCE_BYTES = 20UL * 1024UL;
#endif

} // namespace

namespace optiling {

X2PerGroupTiling::X2PerGroupTiling(gert::TilingContext* context)
    : AdaptiveSlidingWindowTiling(context), tilingData_(tilingDataSelf_)
{
    resetFailed_ = !Reset();
}

bool X2PerGroupTiling::Reset()
{
    adaptiveWin_ = optiling::AdaptiveSlidingWindow();
    basicTiling_ = optiling::BasicRunInfoTiling();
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
    return AdaptiveSlidingWindowTiling::GetShapeAttrsInfo();
}

// dtype / shape checks go through the arch dispatch in the util; on 1952 they land in
// QuantBatchMatmulV3Checker4MmadS8S4. Do not instantiate a checker by hand here.
bool X2PerGroupTiling::CheckDtype() const
{
    return optiling::QuantBatchMatMulV3TilingUtil::CheckDtype(context_, inputParams_, compileInfo_);
}

bool X2PerGroupTiling::CheckShape(const std::vector<gert::Shape*>& mandatoryShape,
                                  const gert::StorageShape* biasShape, const gert::StorageShape* pertokenShape,
                                  const std::vector<int64_t>& dimValueOfMKN) const
{
    return optiling::QuantBatchMatMulV3TilingUtil::CheckShape(context_, inputParams_, compileInfo_,
                                                              mandatoryShape, biasShape, pertokenShape,
                                                              dimValueOfMKN);
}

// ===================== 2. Platform information =====================

// Same shape as QBMMV3StreamKTiling and QuantBatchMatmulV3IterbatchTiling on this route.
// The base class already ran SetPlatformInfoForTiling() in GetShapeAttrsInfo(), so this only validates.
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
    // Test supportMmadS8S4, not GetCurNpuArch() != DAV_RESV: DAV_RESV is what the framework maps from
    // that same flag, so the latter form is always false and the strategy would never be selected.
    if (!compileInfo_.supportMmadS8S4) {
        return false;
    }
    // SRS 4.1.5 item 3 keeps these as IsCapable() guards: the input is well formed, this strategy
    // just does not serve that layout. trans_a joins them because SRS 3.3 pins ATRANS=0 in the tiling
    // key and the NZ weight address formulas are not re-derived for a transposed x1. Anything that
    // input itself invalid stays in CheckX2PerGroup(), which reports an error; a false here must stay
    // silent. The core-number check sits in DoOpTiling() for the same reason.
    return inputParams_.isX2PerGroup && inputParams_.aFormat == ge::FORMAT_ND &&
           inputParams_.bFormat == ge::FORMAT_FRACTAL_NZ && !inputParams_.transA;
}

// ===================== 4. Tiling computation =====================

ge::graphStatus X2PerGroupTiling::DoOpTiling()
{
    // A failed memset_s in the constructor leaves the raw tiling data partly initialized, and the
    // constructor cannot report it. Fail here before any value is written into that dirty buffer.
    if (resetFailed_) {
        OP_LOGE(inputParams_.opName, "X2PerGroup failed to clear raw tiling data in the constructor.");
        return ge::GRAPH_FAILED;
    }
    // The core-number check lives here rather than in IsCapable(): its semantics are "wrong environment
    // -> hard failure", matching what AdaptiveSlidingWindowTiling::DoOpTiling() does.
    if (!CheckCoreNum()) {
        return ge::GRAPH_FAILED;
    }
    SetBf16Compat();
    if (!AnalysePerGroupSlidingWinInfo()) {
        OP_LOGE(inputParams_.opName, "X2PerGroup AnalysePerGroupSlidingWinInfo failed.");
        return ge::GRAPH_FAILED;
    }
    if (!CalL1Tiling()) {
        OP_LOGE(inputParams_.opName, "X2PerGroup CalL1Tiling failed.");
        return ge::GRAPH_FAILED;
    }
    SetQuantMode();

    // NOTE: this log is the main handle for on-device triage, do not drop it.
    OP_LOGD(inputParams_.opName,
            "X2PerGroup tiling: G=%lu groupCnt=%lu groupsPerL1Window=%lu baseM=%u baseN=%u baseK=%u "
            "stepKa=%u stepKb=%u dbL0c=%u pairReduction=%u "
            "mCnt=%lu nCnt=%lu mTailSplitCnt=%lu mTailMain=%lu usedCore=%u "
            "aicNum=%u aivNum=%u ubSize=%lu l1Size=%lu fullLoadMode=%u",
            inputParams_.groupSizeK, ops::CeilDiv(inputParams_.kSize, inputParams_.groupSizeK),
            GetGroupCntInL1(basicTiling_.stepKb), basicTiling_.baseM,
            basicTiling_.baseN, basicTiling_.baseK, basicTiling_.stepKa, basicTiling_.stepKb, basicTiling_.dbL0c,
            static_cast<uint32_t>(
#if QBMM_X2_PERGROUP_PAIR_REDUCTION && QBMM_X2_PERGROUP_EARLY_RING_RELEASE
                basicTiling_.dbL0c == qmmv3_tiling_const::DOUBLE_BUFFER_NUM &&
                ops::CeilDiv(inputParams_.kSize, inputParams_.groupSizeK) >=
                    QBMM_X2_PERGROUP_PAIR_REDUCTION_MIN_GROUP_COUNT &&
                static_cast<uint64_t>(basicTiling_.baseM) * basicTiling_.baseN <=
                    X2_PERGROUP_PAIR_MAX_TILE_ELEMENTS
#else
                false
#endif
            ),
            adaptiveWin_.mBlockCnt, adaptiveWin_.nBlockCnt, adaptiveWin_.mBaseTailSplitCnt,
            adaptiveWin_.mTailMain, basicTiling_.usedCoreNum, compileInfo_.aicNum, compileInfo_.aivNum,
            aicoreParams_.ubSize, aicoreParams_.l1Size,
            static_cast<uint32_t>(isAFullLoad_ ? 1U : (isBFullLoad_ ? 2U : 0U)));
    return ge::GRAPH_SUCCESS;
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

bool X2PerGroupTiling::AnalysePerGroupSlidingWinInfo()
{
    if (!CalcBasicBlock()) {
        OP_LOGE(inputParams_.opName, "X2PerGroup invalid basic block.");
        return false;
    }
    CalcBlockWindowInfo();

    LoadBalanceDataReset();
    OptimizePerGroupMEdgeBasicBlock();
    AnalyseFullLoadInfo();
    CalcTailRoundBasicBlockSplit();
    return true;
}

void X2PerGroupTiling::OptimizePerGroupMEdgeBasicBlock()
{
    // Keep N-edge scheduling unchanged. Only reuse the per-channel M-edge
    // rebalance so a tiny tail is merged with preceding base-M blocks.
    if ((inputParams_.transA && !inputParams_.transB) ||
        (inputParams_.isPerBlock && inputParams_.groupSizeM != 1UL) ||
        adaptiveWin_.mBlockCnt == 1UL || adaptiveWin_.nBlockCnt == 1UL) {
        return;
    }

    const uint64_t mBaseTail = inputParams_.mSize % adaptiveWin_.baseM;
    const bool isInnerAxisAlign =
        GetSizeWithDataType(inputParams_.kSize, inputParams_.aDtype) %
            qmmv3_tiling_const::MTE2_ADDRESS_ALIGN_SIZE ==
        0UL;
    if (mBaseTail > 0UL && !inputParams_.transA &&
        (isInnerAxisAlign || inputParams_.mSize >= X2_PERGROUP_LOAD_BALANCE_THRESHOLD)) {
        GetOuterMAxisTailCnt(adaptiveWin_.mBaseTailSplitCnt, adaptiveWin_.mTailMain);
    }
}

// Both weight types use the shared full-M CMCT Cube and Vector pipeline.
bool X2PerGroupTiling::CalcBasicBlock()
{
    optiling::BaseBlockCalculator calculator(inputParams_, compileInfo_, inputParams_.batchC);
    if (!calculator.Compute(optiling::BaseBlockMode::MMAD_S8S4)) {
        return false;
    }
    const optiling::BaseBlockRes& res = calculator.GetOutput();
    const uint64_t mAlign = qmmv3_tiling_const::CUBE_BLOCK;
#if QBMM_X2_PERGROUP_L0_M128
    const uint64_t maxBaseM = inputParams_.mSize > 64UL ? 128UL : 64UL;
    // Scheme B decouples Cube's M tile from the Vector working set. For
    // 64 < M < 128, reserve only aligned rows that can actually be used.
    // The no-bias path uses one complete-M UB slot; bias retains two slices.
    uint64_t baseM = inputParams_.mSize > 64UL ?
                         std::min(ops::CeilAlign(inputParams_.mSize, mAlign), maxBaseM) :
                         ops::CeilAlign(std::min(res.baseM, maxBaseM), mAlign);
#else
    const uint64_t maxBaseM = qmmv3_tiling_const::X2_PERGROUP_MAX_BASE_M;
    uint64_t baseM = ops::CeilAlign(
        std::min(res.baseM, maxBaseM), mAlign);
#endif
    // A scale row must fit FixPipeParameter even when L0C is double buffered.
    uint64_t baseN = std::min(res.baseN, qmmv3_tiling_const::X2_PERGROUP_MAX_N0);
#if QBMM_X2_PERGROUP_PAIR_REDUCTION && QBMM_X2_PERGROUP_EARLY_RING_RELEASE
    const uint64_t groupCount = ops::CeilDiv(inputParams_.kSize, inputParams_.groupSizeK);
    const bool pairReductionCandidate =
        groupCount >= QBMM_X2_PERGROUP_PAIR_REDUCTION_MIN_GROUP_COUNT;
    if (pairReductionCandidate && baseM > 64UL) {
        // Four complete FP16 result slots require M*N <= 16K. M128 therefore
        // uses N128 instead of the split-M N256 layout.
        baseN = std::min(baseN, X2_PERGROUP_PAIR_MAX_BASE_N_FOR_M128);
    }
#else
    const bool pairReductionCandidate = false;
#endif
    const uint64_t biasUbSize = inputParams_.hasBias ?
                                    baseN * (qmmv3_tiling_const::X2_PERGROUP_ACC_DTYPE_SIZE +
                                             qmmv3_tiling_const::X2_PERGROUP_FP16_DTYPE_SIZE) :
                                    0UL;
    const auto calcUbSize = [baseN, biasUbSize, pairReductionCandidate](uint64_t computeM) {
        if (pairReductionCandidate &&
            computeM * baseN <= X2_PERGROUP_PAIR_MAX_TILE_ELEMENTS) {
            const uint64_t outputM = std::min<uint64_t>(computeM, 64UL);
            return 4UL * qmmv3_tiling_const::X2_PERGROUP_FP16_DTYPE_SIZE * computeM * baseN +
                   qmmv3_tiling_const::X2_PERGROUP_ACC_DTYPE_SIZE * computeM * baseN +
                   qmmv3_tiling_const::X2_PERGROUP_FP16_DTYPE_SIZE * outputM * baseN +
                   biasUbSize;
        }
#if QBMM_X2_PERGROUP_L0_M128
        const uint64_t vectorM = std::min<uint64_t>(computeM, 64UL);
#else
        const uint64_t vectorM = computeM;
#endif
        uint64_t size = qmmv3_tiling_const::X2_PERGROUP_RING_DEPTH *
                            qmmv3_tiling_const::X2_PERGROUP_FP16_DTYPE_SIZE * vectorM * baseN +
                        qmmv3_tiling_const::X2_PERGROUP_ACC_DTYPE_SIZE * computeM * baseN;
#if !QBMM_X2_PERGROUP_FUSED_CAST_ADD
#if QBMM_X2_PERGROUP_L0_M128
        // Scheme B fuses Cast+Add only for M>64. Preserve the established
        // FP32 cast temporary and scheduling for the M<=64 path.
        if (computeM <= 64UL) {
#endif
            size += qmmv3_tiling_const::X2_PERGROUP_ACC_DTYPE_SIZE * vectorM * baseN;
#if QBMM_X2_PERGROUP_L0_M128
        }
#endif
#endif
#if QBMM_X2_PERGROUP_ASYNC_STORE
        const uint64_t outputM = std::min<uint64_t>(computeM, 64UL);
        size += qmmv3_tiling_const::X2_PERGROUP_FP16_DTYPE_SIZE * outputM * baseN;
#endif
        return size + biasUbSize;
    };
    // L0C and the FP32 accumulator own the complete M tile. Vector consumes
    // it as two at-most-64-row slices through the double-buffered UB ring.
    while (baseM > mAlign &&
           (calcUbSize(baseM) > aicoreParams_.ubSize ||
            baseM * baseN * qmmv3_tiling_const::DATA_SIZE_L0C > aicoreParams_.l0cSize)) {
        baseM = std::max(ops::FloorAlign(baseM >> 1UL, mAlign), mAlign);
    }
    const uint64_t usedUbSize = calcUbSize(baseM);
    const uint64_t l0cBlockSize = baseM * baseN * qmmv3_tiling_const::DATA_SIZE_L0C;
    OP_TILING_CHECK(usedUbSize > aicoreParams_.ubSize || l0cBlockSize > aicoreParams_.l0cSize,
                    CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                          "X2PerGroup tile exceeds UB/L0C: UB %lu/%lu, L0C %lu/%lu, M %lu N %lu.",
                                          usedUbSize, aicoreParams_.ubSize, l0cBlockSize, aicoreParams_.l0cSize,
                                          baseM, baseN),
                    return false);
    OP_LOGD(inputParams_.opName,
            "X2PerGroup UB info: deviceUbSize=%lu bytes (%lu KiB), usedUbSize=%lu bytes (%lu KiB), "
            "freeUbSize=%lu bytes (%lu KiB), baseM=%lu, baseN=%lu, pairReduction=%u.",
            aicoreParams_.ubSize, aicoreParams_.ubSize / 1024UL,
            usedUbSize, usedUbSize / 1024UL,
            aicoreParams_.ubSize - usedUbSize, (aicoreParams_.ubSize - usedUbSize) / 1024UL,
            baseM, baseN,
            static_cast<uint32_t>(pairReductionCandidate &&
                                  baseM * baseN <= X2_PERGROUP_PAIR_MAX_TILE_ELEMENTS));

    adaptiveWin_.baseM = baseM;
    adaptiveWin_.baseN = baseN;
    basicTiling_.baseM = static_cast<uint32_t>(baseM);
    basicTiling_.baseN = static_cast<uint32_t>(baseN);
    adaptiveWin_.baseK = CalcBaseK(res.baseK);
    basicTiling_.baseK = static_cast<uint32_t>(adaptiveWin_.baseK);
    adaptiveWin_.useTailWinLogic = res.useTailWinLogic;
    OP_TILING_CHECK(adaptiveWin_.baseK == 0UL,
                    CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                          "X2PerGroup cannot fit a 64-aligned baseK in L0A/L0B."),
                    return false);
    // MMAD/FixPipe use explicit per-C1 FIX_M/M_FIX ownership, so a complete-M
    // result may remain in one half while Cube fills the other. The two-slice
    // UB path can overlap the next group's MMAD with the current FixPipe
    // slices. Equality is legal: 128x256xFP32 occupies exactly one half of C1.
#if QBMM_X2_PERGROUP_L0_M128
    basicTiling_.dbL0c = baseM > 64UL && !QBMM_X2_PERGROUP_L0C_M128_PINGPONG ? 1U :
        ((l0cBlockSize * qmmv3_tiling_const::DOUBLE_BUFFER_NUM <= aicoreParams_.l0cSize) ?
             qmmv3_tiling_const::DOUBLE_BUFFER_NUM : 1U);
#else
    basicTiling_.dbL0c = (l0cBlockSize * qmmv3_tiling_const::DOUBLE_BUFFER_NUM <= aicoreParams_.l0cSize) ?
                             qmmv3_tiling_const::DOUBLE_BUFFER_NUM : 1U;
#endif
    return true;
}

uint64_t X2PerGroupTiling::CalcBaseK(uint64_t baseKFromCalculator) const
{
    // Select the largest 64-aligned baseK that does not exceed the common
    // calculator result, divides the actual groupSizeK, and fits L0A/L0B.
    // This keeps MMAD boundaries aligned with quant-group boundaries; for
    // example G=384 selects baseK=192 instead of an uneven 256 + 128 split.
    const uint64_t baseKAlign = qmmv3_tiling_const::X2_PERGROUP_ALIGN_SIZE;
    const auto canFitBaseK = [this](uint64_t baseK) {
        const uint64_t l0aBytes = optiling::GetSizeWithDataType(
            static_cast<uint64_t>(basicTiling_.baseM) * baseK,
            inputParams_.aDtype);
        const uint64_t l0bBytes = optiling::GetSizeWithDataType(
            static_cast<uint64_t>(basicTiling_.baseN) * baseK, inputParams_.bDtype);
        return l0aBytes <= compileInfo_.l0aSize / qmmv3_tiling_const::DOUBLE_BUFFER_NUM &&
               l0bBytes <= compileInfo_.l0bSize / qmmv3_tiling_const::DOUBLE_BUFFER_NUM;
    };
    // Search every 64-aligned candidate rather than repeatedly halving, which can skip a legal
    // non-power-of-two divisor. L0B capacity is measured in packed bytes for INT4.
    uint64_t baseK = std::max(
        ops::FloorAlign(std::min(baseKFromCalculator, inputParams_.groupSizeK), baseKAlign), baseKAlign);
    for (; baseK >= baseKAlign; baseK -= baseKAlign) {
        if (inputParams_.groupSizeK % baseK == 0UL && canFitBaseK(baseK)) {
            return baseK;
        }
    }
    return 0UL;
}

bool X2PerGroupTiling::CalL1Tiling()
{
    basicTiling_.usedCoreNum = CalUsedCoreNum();
    basicTiling_.baseM = static_cast<uint32_t>(adaptiveWin_.baseM);
    basicTiling_.baseN = static_cast<uint32_t>(adaptiveWin_.baseN);
    basicTiling_.baseK = static_cast<uint32_t>(adaptiveWin_.baseK);
    basicTiling_.stepM = 1U;
    basicTiling_.stepN = 1U;
    basicTiling_.singleCoreM = std::min(inputParams_.mSize, adaptiveWin_.baseM);
    basicTiling_.singleCoreN = std::min(inputParams_.nSize, adaptiveWin_.baseN);
    basicTiling_.singleCoreK = inputParams_.kSize;
    basicTiling_.iterateOrder = 0U;
    const uint64_t l0cBlockSize = adaptiveWin_.baseM * adaptiveWin_.baseN *
                                  qmmv3_tiling_const::DATA_SIZE_L0C;
#if QBMM_X2_PERGROUP_L0_M128
    basicTiling_.dbL0c = adaptiveWin_.baseM > 64UL && !QBMM_X2_PERGROUP_L0C_M128_PINGPONG ? 1U :
        ((l0cBlockSize * qmmv3_tiling_const::DOUBLE_BUFFER_NUM <= aicoreParams_.l0cSize) ?
             qmmv3_tiling_const::DOUBLE_BUFFER_NUM : 1U);
#else
    basicTiling_.dbL0c =
        l0cBlockSize * qmmv3_tiling_const::DOUBLE_BUFFER_NUM <= aicoreParams_.l0cSize ?
            qmmv3_tiling_const::DOUBLE_BUFFER_NUM : 1U;
#endif

    const uint64_t stepK = CalcL1StepK();
    OP_TILING_CHECK(stepK == 0UL,
                    CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                          "L1 cannot hold one kL1 tile: baseM %u, baseN %u, baseK %u, G %lu, "
                                          "l1Size %lu.",
                                          basicTiling_.baseM, basicTiling_.baseN, basicTiling_.baseK,
                                          inputParams_.groupSizeK, aicoreParams_.l1Size),
                    return false);
    basicTiling_.stepKa = static_cast<uint32_t>(stepK);
    basicTiling_.stepKb = static_cast<uint32_t>(stepK);
    // L1 depth is not written: BasicAPICubeTiling has no field for it. The kernel recovers it as
    // (kAL1 / baseK) * nBufferNum, since stepM and stepN are 1 in this mode.
    return true;
}

void X2PerGroupTiling::UpdateAFullLoadStatus()
{
    uint64_t realBaseMSize =
        adaptiveWin_.mBaseTailSplitCnt == 1UL ? adaptiveWin_.baseM : adaptiveWin_.mTailMain;
    uint64_t singleCoreASize =
        realBaseMSize *
        (inputParams_.transA ?
             optiling::GetSizeWithDataType(
                 ops::CeilAlign(inputParams_.kSize, qmmv3_tiling_const::CUBE_BLOCK), inputParams_.aDtype) :
             ops::CeilAlign(optiling::GetSizeWithDataType(inputParams_.kSize, inputParams_.aDtype),
                            qmmv3_tiling_const::CUBE_REDUCE_BLOCK));

    isAFullLoad_ =
        singleCoreASize <=
            aicoreParams_.l1Size / qmmv3_tiling_const::AFULLLOAD_SINGLE_CORE_A_SCALER &&
        adaptiveWin_.mBlockCnt < qmmv3_tiling_const::WINDOW_LEN &&
        aicoreParams_.aicNum % adaptiveWin_.mBlockCnt == 0 &&
        adaptiveWin_.totalBlockCnt > aicoreParams_.aicNum && inputParams_.batchC == 1UL;
    if (isAFullLoad_ && adaptiveWin_.baseM != realBaseMSize) {
        adaptiveWin_.baseM = realBaseMSize;
        adaptiveWin_.mBaseTailSplitCnt = 1UL;
        adaptiveWin_.mTailMain = 0UL;
    }
}

void X2PerGroupTiling::UpdateBFullLoadStatus()
{
    if (isAFullLoad_ || compileInfo_.npuArch != NpuArch::DAV_RESV) {
        isBFullLoad_ = false;
        return;
    }
    uint64_t realBaseNSize =
        adaptiveWin_.nBaseTailSplitCnt == 1UL ? adaptiveWin_.baseN : adaptiveWin_.nTailMain;
    const uint64_t bC0 = inputParams_.bDtype == ge::DT_INT4 ? 64UL : 32UL;
    const uint64_t weightN = ops::CeilAlign(realBaseNSize,
                                            inputParams_.transB ? 16UL : bC0);
    const uint64_t singleCoreBSize = optiling::GetSizeWithDataType(
        weightN * ops::CeilAlign(inputParams_.kSize, bC0), inputParams_.bDtype);

    isBFullLoad_ =
        singleCoreBSize <=
            aicoreParams_.l1Size / qmmv3_tiling_const::AFULLLOAD_SINGLE_CORE_B_SCALER &&
        adaptiveWin_.nBlockCnt < qmmv3_tiling_const::WINDOW_LEN &&
        aicoreParams_.aicNum % adaptiveWin_.nBlockCnt == 0 &&
        adaptiveWin_.totalBlockCnt > aicoreParams_.aicNum && inputParams_.batchC == 1UL;
    if (isBFullLoad_ && adaptiveWin_.baseN != realBaseNSize) {
        adaptiveWin_.baseN = realBaseNSize;
        adaptiveWin_.nBaseTailSplitCnt = 1UL;
        adaptiveWin_.nTailMain = 0UL;
    }
}

void X2PerGroupTiling::AnalyseFullLoadInfo()
{
    isABFullLoad_ = false;
    isBFullLoad_ = false;
    UpdateAFullLoadStatus();
    UpdateBFullLoadStatus();
}

uint64_t X2PerGroupTiling::GetBatchCoreCnt() const { return inputParams_.batchC; }

// baseK divides groupSizeK, so one kL1 span can carry an integral number of complete groups.
// A/B and the matching scale rows grow together and use independent ping/pong storage.
uint64_t X2PerGroupTiling::CalcL1StepK() const
{
    const uint64_t stepKPerGroup = inputParams_.groupSizeK / basicTiling_.baseK;
    const uint64_t baseK = basicTiling_.baseK;
    const uint64_t bC0 = inputParams_.bDtype == ge::DT_INT4 ? 64UL : 32UL;
    const uint64_t weightN = ops::CeilAlign(static_cast<uint64_t>(basicTiling_.baseN),
                                           inputParams_.transB ? 16UL : bC0);
    const uint64_t aStepBytes =
        optiling::GetSizeWithDataType(static_cast<uint64_t>(basicTiling_.baseM) * baseK, inputParams_.aDtype);
    const uint64_t bStepBytes =
        optiling::GetSizeWithDataType(weightN * baseK, inputParams_.bDtype);
    const uint64_t scaleRowBytes =
        ops::CeilAlign(static_cast<uint64_t>(basicTiling_.baseN), qmmv3_tiling_const::CUBE_BLOCK) *
        ge::GetSizeByDataType(inputParams_.scaleDtype);

    uint64_t fixedL1Size = 0UL;
    uint64_t stepBytes = qmmv3_tiling_const::DOUBLE_BUFFER_NUM * (aStepBytes + bStepBytes);
    if (isAFullLoad_) {
        const uint64_t aKAlign = ops::CeilAlign(
            inputParams_.kSize, qmmv3_tiling_const::CUBE_REDUCE_BLOCK);
        fixedL1Size += optiling::GetSizeWithDataType(
            static_cast<uint64_t>(basicTiling_.baseM) * aKAlign, inputParams_.aDtype);
        stepBytes = qmmv3_tiling_const::DOUBLE_BUFFER_NUM * bStepBytes;
    } else if (isBFullLoad_) {
        const uint64_t bKAlign = ops::CeilAlign(inputParams_.kSize, bC0);
        fixedL1Size += optiling::GetSizeWithDataType(weightN * bKAlign, inputParams_.bDtype);
        stepBytes = qmmv3_tiling_const::DOUBLE_BUFFER_NUM * aStepBytes;
    }
    if (stepKPerGroup == 0UL || stepBytes == 0UL || fixedL1Size >= aicoreParams_.l1Size) {
        return 0UL;
    }
    const uint64_t availableL1Size = aicoreParams_.l1Size - fixedL1Size;
    // A/B and Scale use independent ping/pong slots. Once several complete
    // groups share one K window, every additional group extends both the A/B
    // window and the two batched Scale rows.
    const uint64_t perGroupSize = stepKPerGroup * stepBytes +
                                  qmmv3_tiling_const::L1_TWO_BUFFER * scaleRowBytes;
    uint64_t groupCntInL1 = availableL1Size / perGroupSize;
    if (groupCntInL1 > 0UL) {
        const uint64_t groupCnt = ops::CeilDiv(inputParams_.kSize, inputParams_.groupSizeK);
        return std::min(groupCntInL1, groupCnt) * stepKPerGroup;
    }

    const uint64_t oneScaleWindowBytes =
        qmmv3_tiling_const::L1_TWO_BUFFER * scaleRowBytes;
    if (fixedL1Size + oneScaleWindowBytes >= aicoreParams_.l1Size) {
        return 0UL;
    }
    const uint64_t partialGroupL1Size = aicoreParams_.l1Size - fixedL1Size - oneScaleWindowBytes;
    uint64_t stepK = std::min(stepKPerGroup, partialGroupL1Size / stepBytes);
    while (stepK > 1UL && stepKPerGroup % stepK != 0UL) {
        --stepK;
    }
    return stepK;
}

void X2PerGroupTiling::SetQuantMode()
{
    // batch, biasDtype and groupSizeM/N/K are filled by the shared helper, do not set them by hand
    optiling::QuantBatchMatMulV3TilingUtil::SetCommonTilingData(inputParams_, tilingData_);
    // This mode has no x1Scale: the x1 side stays DEFAULT while the x2 side is per-group
    tilingData_.params.x1QuantMode = static_cast<uint32_t>(optiling::BasicQuantMode::DEFAULT);
    tilingData_.params.x2QuantMode = static_cast<uint32_t>(optiling::BasicQuantMode::PERGROUP_MODE);
    tilingData_.adaptiveSlidingWin.mTailTile = adaptiveWin_.mTailTile;
    tilingData_.adaptiveSlidingWin.nTailTile = adaptiveWin_.nTailTile;
    tilingData_.adaptiveSlidingWin.mBaseTailSplitCnt =
        static_cast<uint32_t>(adaptiveWin_.mBaseTailSplitCnt);
    tilingData_.adaptiveSlidingWin.nBaseTailSplitCnt =
        static_cast<uint32_t>(adaptiveWin_.nBaseTailSplitCnt);
    tilingData_.adaptiveSlidingWin.mTailMain = static_cast<uint32_t>(adaptiveWin_.mTailMain);
    tilingData_.adaptiveSlidingWin.nTailMain = static_cast<uint32_t>(adaptiveWin_.nTailMain);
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
    // scaleKL1 is reused as the number of resident per-group Scale rows. It
    // may exceed the number of groups in one A/B K window: Scale has its own
    // two-buffer lifetime and is consumed by FixPipe, independently of MTE1.
    const uint64_t groupCount = ops::CeilDiv(inputParams_.kSize, inputParams_.groupSizeK);
    const uint64_t inputGroupsPerWindow =
        std::min(groupCount, GetGroupCntInL1(basicTiling_.stepKb));
    // Cube is bias-free. A8W4 checks the optional GM pointer on AIV (an absent
    // bias may still carry the INT32 dtype); A8W8 retains its FLOAT sentinel.
    tilingData_.matmulTiling.isBias = 0U;
    tilingData_.matmulTiling.dbL0C = static_cast<uint8_t>(basicTiling_.dbL0c);
    const uint64_t bC0 = inputParams_.bDtype == ge::DT_INT4 ? 64UL : 32UL;
    const uint64_t weightN = ops::CeilAlign(static_cast<uint64_t>(basicTiling_.baseN),
                                           inputParams_.transB ? 16UL : bC0);
    const uint64_t kL1 = static_cast<uint64_t>(basicTiling_.stepKa) * basicTiling_.baseK;
    const uint64_t aWindowBytes =
        optiling::GetSizeWithDataType(static_cast<uint64_t>(basicTiling_.baseM) * kL1, inputParams_.aDtype);
    const uint64_t bWindowBytes =
        optiling::GetSizeWithDataType(weightN * kL1, inputParams_.bDtype);
    const uint64_t scaleRowBytes =
        ops::CeilAlign(static_cast<uint64_t>(basicTiling_.baseN), qmmv3_tiling_const::CUBE_BLOCK) *
        ge::GetSizeByDataType(inputParams_.scaleDtype);
    uint64_t residentInputBytes = 0UL;
    uint64_t streamedWindowBytes = aWindowBytes + bWindowBytes;
    if (isAFullLoad_) {
        residentInputBytes = optiling::GetSizeWithDataType(
            static_cast<uint64_t>(basicTiling_.baseM) *
                ops::CeilAlign(inputParams_.kSize, qmmv3_tiling_const::CUBE_REDUCE_BLOCK),
            inputParams_.aDtype);
        streamedWindowBytes = bWindowBytes;
    } else if (isBFullLoad_) {
        residentInputBytes = optiling::GetSizeWithDataType(
            weightN * ops::CeilAlign(inputParams_.kSize, bC0),
            inputParams_.bDtype);
        streamedWindowBytes = aWindowBytes;
    }
    const auto l1Bytes = [residentInputBytes, streamedWindowBytes, scaleRowBytes](
                             uint64_t inputBufferCount, uint64_t scaleGroupCount) {
        return residentInputBytes + inputBufferCount * streamedWindowBytes +
               qmmv3_tiling_const::L1_TWO_BUFFER * scaleGroupCount * scaleRowBytes;
    };

    uint64_t scaleGroupCount = inputGroupsPerWindow;
    uint64_t inputBufferCount =
        l1Bytes(qmmv3_tiling_const::L1_FOUR_BUFFER, scaleGroupCount) <= aicoreParams_.l1Size ?
            qmmv3_tiling_const::L1_FOUR_BUFFER : qmmv3_tiling_const::L1_TWO_BUFFER;
#if QBMM_X2_PERGROUP_SCALE_ALL_GROUPS
    // A group-major Scale tile is physically contiguous only when this MN
    // tile covers the complete N row. For tiled N, adjacent groups are split
    // by a large GM stride and a single 2-D DataCopy is not coalesced. Never
    // reduce the A/B input-buffer count merely to make all Scale rows fit.
    const uint64_t mergedScaleBytes = groupCount * inputParams_.nSize *
                                      ge::GetSizeByDataType(inputParams_.scaleDtype);
    const bool scaleRowsContiguous = inputParams_.nSize <= basicTiling_.baseN;
    const bool scaleMergeWorthwhile = mergedScaleBytes >= MIN_SCALE_COALESCE_BYTES;
    if (scaleRowsContiguous && scaleMergeWorthwhile &&
        l1Bytes(inputBufferCount, groupCount) <= aicoreParams_.l1Size) {
        scaleGroupCount = groupCount;
    }
#endif
    tilingData_.matmulTiling.scaleKL1 = static_cast<uint32_t>(scaleGroupCount);
    tilingData_.matmulTiling.nBufferNum = static_cast<uint32_t>(inputBufferCount);
    OP_LOGD(inputParams_.opName,
            "X2PerGroup L1 layout: inputGroupsPerWindow=%lu scaleGroups=%lu "
            "inputBuffers=%lu allScale=%u usedL1=%lu/%lu.",
            inputGroupsPerWindow, scaleGroupCount, inputBufferCount,
            static_cast<uint32_t>(scaleGroupCount == groupCount),
            l1Bytes(inputBufferCount, scaleGroupCount), aicoreParams_.l1Size);
    tilingData_.matmulTiling.weightMustHitL2 = static_cast<uint8_t>(
        optiling::IsWeightMustHitL2(inputParams_, basicTiling_.baseM));

    return ge::GRAPH_SUCCESS;
}

uint64_t X2PerGroupTiling::GetGroupCntInL1(uint32_t stepK) const
{
    const uint64_t kL1 = static_cast<uint64_t>(stepK) * basicTiling_.baseK;
    return ops::CeilDiv(kL1, inputParams_.groupSizeK);
}

// ===================== 6. Workspace =====================

ge::graphStatus X2PerGroupTiling::GetWorkspaceSize()
{
    // Direct L0C -> UB needs no user GM ring. Preserve the MC62 system
    // workspace floor because the platform API may report the legacy 2 MiB size.
    workspaceSize_ = std::max<uint64_t>(inputParams_.libApiWorkSpaceSize, 16UL * 1024 * 1024);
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
    // 1 = batchmode, which SetScheduleMode() requires for any cross-core-sync operator. Without it,
    // multi-stream runs may preempt part of the cores and the CrossCoreFlag wait deadlocks.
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
    // Plan P12 / SRS 3.3: always WITH_BATCH; batchC == 1 degenerates to one iteration of the loop.
    // A dedicated WITHOUT_BATCH template is a recorded future optimization (TODO, plan changelog).
    return TPL_WITH_BATCH;
}

// The "tiling key generation point" required by SRS 3.3. It returns the very macro defined on
// the kernel side, so host and kernel cannot drift apart with two separately written values.
uint64_t X2PerGroupTiling::GetKernelType() const
{
    if (isAFullLoad_) {
        return TPL_VEC_EPILOGUE_X2_PERGROUP_CUSTOM_GMTOAL1;
    }
    if (isBFullLoad_) {
        return TPL_VEC_EPILOGUE_X2_PERGROUP_CUSTOM_GMTOBL1;
    }
    return TPL_VEC_EPILOGUE_X2_PERGROUP;
}

uint64_t X2PerGroupTiling::GetApiLevel() const { return TPL_API_LEVEL_BASIC; }

uint64_t X2PerGroupTiling::GetTilingKey() const
{
    // Layout: ATRANS[0:1] BTRANS[2:3] BATCHMODE[4:7] KERNELTYPE[8:15] APILEVEL[16:17]
    return GET_TPL_TILING_KEY(static_cast<uint64_t>(inputParams_.transA), static_cast<uint64_t>(inputParams_.transB),
                              GetBatchMode(), GetKernelType(), GetApiLevel());
}

REGISTER_TILING_TEMPLATE_WITH_ARCH(QuantBatchMatmulV3, X2PerGroupTiling, supportedNpuArch, TILING_PRIORITY);
} // namespace optiling
