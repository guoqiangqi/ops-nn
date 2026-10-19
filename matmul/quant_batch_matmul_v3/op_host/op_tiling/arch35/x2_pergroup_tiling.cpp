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
    return QuantBatchMatmulV3TilingBase::GetShapeAttrsInfo();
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
    if (!CalcBaseBlock()) {
        OP_LOGE(inputParams_.opName, "X2PerGroup CalcBaseBlock failed.");
        return ge::GRAPH_FAILED;
    }
    CalcUsedCoreNum();
    if (!CalcL1Tiling()) {
        OP_LOGE(inputParams_.opName, "X2PerGroup CalcL1Tiling failed.");
        return ge::GRAPH_FAILED;
    }
    SetQuantMode();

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

// SRS 4.1.2.3: start from the shared MMAD_S8S4 block, which already covers both INT8 and INT4
// weights, then apply the per-group constraints it knows nothing about (baseM a multiple of 32 and
// capped at 256, baseN capped at 256, and the AIV UB floor plan of SRS 4.1.3.1).
bool X2PerGroupTiling::CalcBaseBlock()
{
    optiling::BaseBlockCalculator calculator(inputParams_, compileInfo_, inputParams_.batchC);
    if (!calculator.Compute(optiling::BaseBlockMode::MMAD_S8S4)) {
        return false;
    }
    const optiling::BaseBlockRes& res = calculator.GetOutput();
    // Kernel repeat masks are uint8 and mActual can reach baseM/2, so cap baseM at 256 (M0 <= 128).
    // The shared calculator's INT8 tiles are smaller in practice; this is the hard cap. 256 is a
    // multiple of the m0 alignment below, so the following ceil can never push past it.
    uint64_t baseM = std::min(res.baseM, qmmv3_tiling_const::X2_PERGROUP_MAX_BASE_M);
    // T3 / SRS 4.1.3.1: FixPipeParameter is 4 KB = 512 UINT64 scale entries and dbL0c halves it,
    // so one scale row must fit 256 entries. The shared MMAD_S8S4 calculator has no such rule, so
    // cap baseN here; shrinking is always safe because baseN only feeds budgets, and every budget
    // grows with it.
    const uint64_t baseNLimit = std::min(res.baseN, qmmv3_tiling_const::X2_PERGROUP_MAX_N0);
    // Non-transposed NZ addresses N tiles by complete physical C0 strips:
    // 32 columns for INT8, 64 for INT4. Transposed INT4 keeps the peer's
    // 16-column N tiling; INT8 retains its original 32-column tiling.
    const uint64_t bC0 = inputParams_.bDtype == ge::DT_INT8 ? 32UL : 64UL;
    const uint64_t nAlign = inputParams_.transB && inputParams_.bDtype == ge::DT_INT4 ? 16UL : bC0;
    const uint64_t baseN = std::max(nAlign, ops::FloorAlign(baseNLimit, nAlign));

    // Same value BaseBlockCalculator::GetBaseMAlignSize() returns for a non-transposed A: 16 is the
    // TCubeTiling rule for baseM. The transposed branch is gone because the checker rejects trans_a.
    const uint64_t baseMAlign = qmmv3_tiling_const::CUBE_BLOCK;
    // The kernel indexes its m0 halves in whole 16-row fractals (l1M0BlockOff = m0 * (m0Size / 16))
    // and L0A keeps the same row-block boundaries, so baseM must be a multiple of 2 x baseMAlign =
    // 32, with each half holding at least 16 rows. The shared calculator only aligns baseM to
    // baseMAlign (m = 48 yields 48), so ceil here; a ceiled baseM may exceed m, which is safe
    // because every kernel-side tile and half tops its m-actual at the remaining rows (CopyA1Tile
    // copies mTileActual rows only), so the padded area is never read.
    const uint64_t m0SizeAlign = baseMAlign * qmmv3_tiling_const::X2_PERGROUP_L0_M_SPLIT;
    baseM = ops::CeilAlign(baseM, m0SizeAlign);
    // A8W4: two FP16 UB input/output slots (4 B/elem), two FP32 accumulators
    // (8 B/elem), one FP32 cast temp (4 B/elem): 16 bytes per M0*N0.
    // FP16 bias DMA reuses input slot 0; its FP32 row is retained for both halves.
    // A8W8 uses the same 16-byte UB budget with the CMCT epilogue.
    const bool isA8W4 = inputParams_.aDtype == ge::DT_INT8 && inputParams_.bDtype == ge::DT_INT4;
    const uint64_t ubFactor = isA8W4 ? qmmv3_tiling_const::X2_PERGROUP_A8W4_UB_FACTOR :
                                     qmmv3_tiling_const::X2_PERGROUP_UB_FACTOR;
    const uint64_t biasElementBytes = qmmv3_tiling_const::X2_PERGROUP_ACC_DTYPE_SIZE;
    const uint64_t biasUbSize = inputParams_.hasBias ?
                                    baseN * biasElementBytes :
                                    0UL;
    // A8W4 and A8W8 each use 16*M0N0 + optional 4*N0 bytes.
    // Shrink baseM until this dtype-specific layout fits the actual platform UB.
    // The floor is 2 x baseMAlign = 32, not baseMAlign: baseM = 16 would leave the halves with zero
    // valid whole-fractal row blocks. Halving must preserve the multiple of 32, so the result is
    // re-aligned; FloorAlign(baseM >> 1, ...) alone would turn 96 into the invalid 48.
    while (baseM > m0SizeAlign &&
           ubFactor *
                       (baseM / qmmv3_tiling_const::X2_PERGROUP_L0_M_SPLIT) * baseN +
                   biasUbSize >
               aicoreParams_.ubSize) {
        baseM = std::max(ops::FloorAlign(baseM >> 1UL, m0SizeAlign), m0SizeAlign);
    }
    const uint64_t usedUbSize = ubFactor *
                                    (baseM / qmmv3_tiling_const::X2_PERGROUP_L0_M_SPLIT) * baseN +
                                biasUbSize;
    OP_TILING_CHECK(usedUbSize > aicoreParams_.ubSize,
                    CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                          "X2PerGroup UB budget overflow after baseM fallback: used(%lu) > "
                                          "ubSize(%lu), baseM=%lu baseN=%lu.",
                                          usedUbSize, aicoreParams_.ubSize, baseM, baseN),
                    return false);
    // baseN is not shrunk further: non-transposed NZ tiles must stay aligned to the
    // weight C0 (32 for INT8, 64 for INT4); transposed INT4 tiles use 16 columns.
    // This UB cap also binds L1: with baseN x baseM capped by the UB budget, one baseK step of A+B
    // stays far inside the 1 MB L1, so CalcL1StepK() never has to give up.


    basicTiling_.baseM = static_cast<uint32_t>(baseM);
    basicTiling_.baseN = static_cast<uint32_t>(baseN);
    basicTiling_.baseK = static_cast<uint32_t>(CalcBaseK(res.baseK));
    // INT4 needs an even baseN (SRS 4.1.2.3); the calculator aligns it to 16 or 64, so it always is.
    mCnt_ = ops::CeilDiv(inputParams_.mSize, baseM);
    nCnt_ = ops::CeilDiv(inputParams_.nSize, baseN);

    // L0C only depends on the base block, so settle it here. It holds M0 * baseN * 4 int32
    // (SRS 4.1.3.4) and is overwritten per group, so its two halves are that table's "dbL0C = 2".
    // Strictly less than, not <=: SRS 4.1.3.4 states an exactly-full L0C is illegal because the
    // pingpong switch needs headroom, so it must fall back to one buffer. The underlying device
    // contract (F26) has still not been produced; if it turns out to allow <=, revisit this.
    const uint64_t l0cBlockSize = static_cast<uint64_t>(basicTiling_.baseM) /
                                  qmmv3_tiling_const::X2_PERGROUP_L0_M_SPLIT * basicTiling_.baseN *
                                  qmmv3_tiling_const::DATA_SIZE_L0C;
    basicTiling_.dbL0c = (l0cBlockSize * qmmv3_tiling_const::DOUBLE_BUFFER_NUM < aicoreParams_.l0cSize) ?
                             qmmv3_tiling_const::DOUBLE_BUFFER_NUM :
                             1U;
    return true;
}

uint64_t X2PerGroupTiling::CalcBaseK(uint64_t baseKFromCalculator) const
{
    // Plan D8 (C3) / SRS 4.1.2.3: K0 aligns to 64 for both A8W8 and A8W4, not GetBaseKAlignSize()
    // (32, keyed off the dtype). The checker enforces G % 64 == 0, so the search always finds at
    // least the 64-wide fallback.
    const uint64_t baseKAlign = qmmv3_tiling_const::X2_PERGROUP_ALIGN_SIZE;
    if (inputParams_.bDtype == ge::DT_INT8) {
        // Keep the original A8W8 host's divisor and 32 KiB half-buffer choices.
        uint64_t baseK = std::max(
            ops::FloorAlign(std::min(baseKFromCalculator, inputParams_.groupSizeK), baseKAlign),
            baseKAlign);
        while (baseK > baseKAlign && inputParams_.groupSizeK % baseK != 0UL) {
            baseK = std::max(ops::FloorAlign(baseK >> 1UL, baseKAlign), baseKAlign);
        }
        while (baseK > baseKAlign &&
               (inputParams_.groupSizeK % baseK != 0UL ||
                (basicTiling_.baseM / qmmv3_tiling_const::X2_PERGROUP_L0_M_SPLIT * baseK) >
                    (32UL * 1024UL) ||
                optiling::GetSizeWithDataType(
                    static_cast<uint64_t>(basicTiling_.baseN) * baseK, inputParams_.bDtype) >
                    (32UL * 1024UL))) {
            baseK = std::max(ops::FloorAlign(baseK >> 1UL, baseKAlign), baseKAlign);
        }
        return baseK;
    }
    // Search every 64-aligned candidate rather than repeatedly halving, which can skip a legal
    // non-power-of-two divisor. L0B capacity is measured in packed bytes for INT4.
    uint64_t baseK = std::max(
        ops::FloorAlign(std::min(baseKFromCalculator, inputParams_.groupSizeK), baseKAlign), baseKAlign);
    for (; baseK >= baseKAlign; baseK -= baseKAlign) {
        const uint64_t l0aBytes = optiling::GetSizeWithDataType(
            static_cast<uint64_t>(basicTiling_.baseM) /
                qmmv3_tiling_const::X2_PERGROUP_L0_M_SPLIT * baseK,
            inputParams_.aDtype);
        const uint64_t l0bBytes = optiling::GetSizeWithDataType(
            static_cast<uint64_t>(basicTiling_.baseN) * baseK, inputParams_.bDtype);
        if (inputParams_.groupSizeK % baseK == 0UL &&
            l0aBytes <= compileInfo_.l0aSize / qmmv3_tiling_const::DOUBLE_BUFFER_NUM &&
            l0bBytes <= compileInfo_.l0bSize / qmmv3_tiling_const::DOUBLE_BUFFER_NUM) {
            return baseK;
        }
    }
    return baseKAlign;
}

// 2D tiling over M/N times batch; the kernel maps blockIdx back to (batchIdx, mIdx, nIdx) itself.
// singleCoreM/N/K are not set here: BasicAPICubeTiling has no such field, the kernel derives them.
void X2PerGroupTiling::CalcUsedCoreNum()
{
    // Plan P22 (D4) / SRS 4.1.2.2: blockDim is fixed to aicNum, matching the MIX convention in this
    // repository (qbmm_streamk_tiling.cpp:1072). Blocks whose index exceeds the actual tile count are
    // inactive cores; the kernel exits them in pairs per the handshake contract (SRS 4.1.4).
    // min(totalBlockCnt, aicNum) could yield an odd blockDim, which breaks AIC/AIV pairing on 1952
    // (C:V = 1:1, one shared Scalar) and risks a cross-core flag deadlock.
    basicTiling_.usedCoreNum = static_cast<uint32_t>(aicoreParams_.aicNum);
}

bool X2PerGroupTiling::CalcL1Tiling()
{
    // L1 holds one base block along M and N. SRS 4.1.3.4 does not pin these, so follow what the
    // other strategies do; only iterbatch differs, and that is because it full-loads A.
    basicTiling_.stepM = 1U;
    basicTiling_.stepN = 1U;

    // Defensive only: the UB budget in CalcBaseBlock() caps baseM * baseN at 40960, which bounds one
    // baseK step at 217088 B against a 1 MB L1, so satisfying UB already satisfies L1 and stepK >= 1.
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

// Choose a K span that fits both L1 halves. The kernel caps each span at the remaining K of
// one group, including when the host span is larger than G. A and B grow with stepK; scale
// uses a fixed conservative reservation independent of the group count.
uint64_t X2PerGroupTiling::CalcL1StepK() const
{
    const uint64_t stepKPerGroup = inputParams_.groupSizeK / basicTiling_.baseK;
    const uint64_t baseK = basicTiling_.baseK;
    // Match the CMCT B1 allocation: non-transposed NZ uses whole N C0 strips
    // (32 INT8 / 64 INT4), while transposed NZ stores 16-wide N rows.
    const uint64_t bC0 = inputParams_.bDtype == ge::DT_INT8 ? 32UL : 64UL;
    const uint64_t bL1N = ops::CeilAlign(static_cast<uint64_t>(basicTiling_.baseN),
                                         inputParams_.transB ? 16UL : bC0);
    const uint64_t bL1K = ops::CeilAlign(baseK, bC0);
    // Cost of one baseK step, matching depthA1/depthB1: stepM/stepN blocks along M/N, double buffered.
    const uint64_t stepABSize =
        qmmv3_tiling_const::DOUBLE_BUFFER_NUM *
        (basicTiling_.stepM *
             optiling::GetSizeWithDataType(static_cast<uint64_t>(basicTiling_.baseM) * baseK, inputParams_.aDtype) +
         basicTiling_.stepN * optiling::GetSizeWithDataType(bL1N * bL1K, inputParams_.bDtype));
    // The CMCT kernel stores one scale row in each L1 half. Reserve four rows total here
    // as a conservative budget; the reservation does not grow with the group count.
    const uint64_t scalePerTile = static_cast<uint64_t>(basicTiling_.baseN) * basicTiling_.stepN *
                                  static_cast<uint64_t>(ge::GetSizeByDataType(inputParams_.scaleDtype)) *
                                  qmmv3_tiling_const::DOUBLE_BUFFER_NUM * qmmv3_tiling_const::DOUBLE_BUFFER_NUM;
    if (stepKPerGroup == 0UL || stepABSize == 0UL) {
        return 0UL;
    }
    // Bias is consumed on AIV; neither weight type needs L1/BT bias storage.
    const uint64_t fixedL1Size = scalePerTile;
    const uint64_t budget = aicoreParams_.l1Size;

    // Whole-group branch: each group costs stepKPerGroup steps of A/B. The fixed
    // scale reservation covers the two L1 halves.
    const uint64_t perGroupSize = stepKPerGroup * stepABSize;
    uint64_t groupCntInL1 = 0UL;
    if (budget > fixedL1Size) {
        groupCntInL1 = (budget - fixedL1Size) / perGroupSize;
    }
    if (groupCntInL1 > 0UL) {
        // Never reach past K: the tile would only hold groups that do not exist.
        const uint64_t groupCnt = ops::CeilDiv(inputParams_.kSize, inputParams_.groupSizeK);
        return std::min(groupCntInL1, groupCnt) * stepKPerGroup;
    }

    // Fraction branch: a single group does not fit, so take the largest factor of it that does.
    // Even a partial span needs the fixed scale reservation.
    if (budget <= fixedL1Size) {
        return 0UL;
    }
    uint64_t stepK = std::min(stepKPerGroup, (budget - fixedL1Size) / stepABSize);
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
    // tilingData_.adaptiveSlidingWin stays at its default 0: this strategy does not use it, and the
    // kernel must not read that struct either -- it would get zeros instead of core-split information.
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
    // scaleKL1 is reused to carry "how many scale rows fall inside one kBL1 span"; SRS 4.1.2.1
    // reuses the shared BasicAPI tilingData rather than adding fields for this mode.
    tilingData_.matmulTiling.scaleKL1 = static_cast<uint32_t>(GetGroupCntInL1(basicTiling_.stepKb));
    // Cube is bias-free. The shared AIV epilogue checks the optional FP16 bias GM pointer
    // for both A8W8 and A8W4.
    tilingData_.matmulTiling.isBias = 0U;
    tilingData_.matmulTiling.dbL0C = static_cast<uint8_t>(basicTiling_.dbL0c);
    tilingData_.matmulTiling.nBufferNum = qmmv3_tiling_const::L1_TWO_BUFFER;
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
