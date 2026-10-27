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

using X2Config = Cmct::Gemm::X2PerGroupConfig;
using X2LoadMode = Cmct::Gemm::X2PerGroupLoadMode;

X2PerGroupTiling::X2PerGroupTiling(gert::TilingContext* context)
    : QuantBatchMatmulV3TilingBase(context, false), tilingData_(tilingDataSelf_)
{
    resetFailed_ = !Reset();
}

bool X2PerGroupTiling::Reset()
{
    bFullLoad_ = false;
    broadcastReuse_ = false;
    loadMode_ = X2LoadMode::STREAMING;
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
    const ge::graphStatus status = QuantBatchMatmulV3TilingBase::GetShapeAttrsInfo();
    if (status != ge::GRAPH_SUCCESS || !inputParams_.isX2PerGroup || inputParams_.transA ||
        inputParams_.isPertoken || inputParams_.batchB != 1UL ||
        inputParams_.aFormat != ge::FORMAT_ND || inputParams_.bFormat != ge::FORMAT_FRACTAL_NZ) {
        return status;
    }
    // Preserve the measured explicit-broadcast path for BOTH singleton-B representations.
    // The common parser may fuse batch into M only for rank-2 B. Restore the
    // original A/C batch axes after all input/output/scale checks have succeeded.
    const gert::Shape x1Shape = GetX1Shape(GetX1Idx());
    if (x1Shape.GetDimNum() <= 2UL || GetBatchSize(x1Shape) <= 1UL) {
        return status;
    }
    inputParams_.mSize = static_cast<uint64_t>(x1Shape.GetDim(x1Shape.GetDimNum() - 2UL));
    inputParams_.batchA = GetBatchSize(x1Shape);
    inputParams_.batchC = inputParams_.batchA;
    AnalyzeBatchInfo(x1Shape, GetX2Shape(GetX2Idx()));
    OP_LOGD(inputParams_.opName, "X2PerGroup shared-B canonical batch: M=%lu batchA=%lu batchC=%lu.",
            inputParams_.mSize, inputParams_.batchA, inputParams_.batchC);
    return status;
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
    // This strategy supports non-transposed ND A and FRACTAL_NZ B.
    // The checker reports invalid inputs; capability checks only select a strategy.
    // Validate core pairing separately in DoOpTiling().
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
    SelectReuseMode();
    if (!CalcL1Tiling()) {
        OP_LOGE(inputParams_.opName, "X2PerGroup CalcL1Tiling failed.");
        return ge::GRAPH_FAILED;
    }
    SetQuantMode();

    // Keep the mode and window log for on-device triage. fullKLoad includes
    // resident reuse plans; it is not an exclusive FULL_K kernel-type flag.
    OP_LOGD(inputParams_.opName,
            "X2PerGroup tiling: G=%lu groupCnt=%lu baseM=%u baseN=%u baseK=%u stepKa=%u stepKb=%u dbL0c=%u "
            "mCnt=%lu nCnt=%lu usedCore=%u aicNum=%u aivNum=%u ubSize=%lu l1Size=%lu fullKLoad=%u aFullLoad=%u broadcastReuse=%u broadcastOrder=%u bFullLoad=%u",
            inputParams_.groupSizeK, ops::CeilDiv(inputParams_.kSize, inputParams_.groupSizeK), basicTiling_.baseM,
            basicTiling_.baseN, basicTiling_.baseK, basicTiling_.stepKa, basicTiling_.stepKb, basicTiling_.dbL0c,
            mCnt_, nCnt_, basicTiling_.usedCoreNum, compileInfo_.aicNum, compileInfo_.aivNum, aicoreParams_.ubSize,
            aicoreParams_.l1Size, static_cast<uint32_t>(loadMode_ != X2LoadMode::STREAMING),
            static_cast<uint32_t>(loadMode_ == X2LoadMode::A_FULL_LOAD),
            static_cast<uint32_t>(broadcastReuse_), static_cast<uint32_t>(HasBroadcastOrder()),
            static_cast<uint32_t>(bFullLoad_));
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

// Both weight types use the shared full-M CMCT Cube and Vector pipeline.
bool X2PerGroupTiling::CalcBaseBlock()
{
    optiling::BaseBlockCalculator calculator(inputParams_, compileInfo_, inputParams_.batchC);
    if (!calculator.Compute(optiling::BaseBlockMode::MMAD_S8S4)) {
        return false;
    }
    const optiling::BaseBlockRes& res = calculator.GetOutput();
    const uint64_t mSplit = 1UL;
    const uint64_t mAlign = qmmv3_tiling_const::CUBE_BLOCK * mSplit;
    uint64_t baseM = ops::CeilAlign(
        std::min(res.baseM, X2Config::MAX_BASE_M), mAlign);
    // A scale row must fit FixPipeParameter even when L0C is double buffered.
    const uint64_t baseN = std::min(res.baseN, X2Config::MAX_BASE_N);
    const uint64_t asyncOutputFactor = sizeof(uint16_t);
    // Two FP16 group slots + FP32 accumulator + FP32 cast temporary.
    const uint64_t ubFactor = X2Config::UB_BYTES_PER_ELEMENT + asyncOutputFactor;
    const uint64_t biasUbSize = inputParams_.hasBias ?
                                    baseN * X2Config::ACC_BYTES :
                                    0UL;
    // Both types: 14 * baseM * baseN + optional 4 * baseN.
    // L0C must hold at least one complete compute tile before considering DB.
    while (baseM > mAlign &&
           (ubFactor * (baseM / mSplit) * baseN + biasUbSize > aicoreParams_.ubSize ||
            (baseM / mSplit) * baseN * qmmv3_tiling_const::DATA_SIZE_L0C > aicoreParams_.l0cSize)) {
        baseM = std::max(ops::FloorAlign(baseM >> 1UL, mAlign), mAlign);
    }
    const uint64_t computeM = baseM / mSplit;
    const uint64_t usedUbSize = ubFactor * computeM * baseN + biasUbSize;
    const uint64_t l0cBlockSize = computeM * baseN * qmmv3_tiling_const::DATA_SIZE_L0C;
    OP_TILING_CHECK(usedUbSize > aicoreParams_.ubSize || l0cBlockSize > aicoreParams_.l0cSize,
                    CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                          "X2PerGroup tile exceeds UB/L0C: UB %lu/%lu, L0C %lu/%lu, M %lu N %lu.",
                                          usedUbSize, aicoreParams_.ubSize, l0cBlockSize, aicoreParams_.l0cSize,
                                          baseM, baseN),
                    return false);

    basicTiling_.baseM = static_cast<uint32_t>(baseM);
    basicTiling_.baseN = static_cast<uint32_t>(baseN);
    basicTiling_.baseK = static_cast<uint32_t>(CalcBaseK(res.baseK));
    OP_TILING_CHECK(basicTiling_.baseK == 0U,
                    CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                          "X2PerGroup cannot fit a 64-aligned baseK in L0A/L0B."),
                    return false);
    mCnt_ = ops::CeilDiv(inputParams_.mSize, baseM);
    nCnt_ = ops::CeilDiv(inputParams_.nSize, baseN);

    // Keep the existing conservative strict inequality for L0C ping/pong.
    basicTiling_.dbL0c = (l0cBlockSize * qmmv3_tiling_const::DOUBLE_BUFFER_NUM < aicoreParams_.l0cSize) ?
                             qmmv3_tiling_const::DOUBLE_BUFFER_NUM :
                             1U;
    OptimizeStreamingBlockShape();
    return true;
}

long double X2PerGroupTiling::EstimateStreamingLoadBytes(uint64_t baseM, uint64_t baseN) const
{
    const uint64_t mCount = ops::CeilDiv(inputParams_.mSize, baseM);
    const uint64_t nCount = ops::CeilDiv(inputParams_.nSize, baseN);
    const uint64_t weightC0 = inputParams_.bDtype == ge::DT_INT4 ? 64UL : 32UL;
    const uint64_t weightsPerByte = inputParams_.bDtype == ge::DT_INT4 ? 2UL : 1UL;
    const uint64_t groupCount = ops::CeilDiv(inputParams_.kSize, inputParams_.groupSizeK);
    // Candidates align N to 64. Group/baseK boundaries also align to 64, so only the final
    // N/K tails add NZ padding to B. A and scale DMA read only their actual M/N extents.
    const uint64_t paddedN = ops::CeilAlign(inputParams_.nSize, inputParams_.transB ? 16UL : weightC0);
    const uint64_t paddedK = ops::CeilAlign(inputParams_.kSize, inputParams_.transB ? weightC0 : 16UL);
    // Cast before multiplication: legal M/N/K can exceed a uint64_t traffic estimate.
    const long double aBytes = static_cast<long double>(nCount) * inputParams_.mSize * inputParams_.kSize;
    const long double bBytes = static_cast<long double>(mCount) * paddedN * paddedK / weightsPerByte;
    const long double scaleBytes = static_cast<long double>(mCount) * groupCount * inputParams_.nSize * sizeof(uint64_t);
    // Logical DMA bytes, NOT measured HBM traffic or an end-to-end latency prediction.
    return aBytes + bBytes + scaleBytes;
}

void X2PerGroupTiling::OptimizeStreamingBlockShape()
{
    // Keep small/skinny, single-group, batch/broadcast, resident and single-L0C cases unchanged.
    // Probe A/ordinary full-K capacity explicitly before final K windows exist.
    // Keep this search boundary unchanged; B qualification belongs to the later selector.
    const uint64_t coreCount = aicoreParams_.aicNum;
    if (coreCount == 0UL || inputParams_.batchC != 1UL || inputParams_.groupSizeK == 0UL ||
        inputParams_.kSize <= inputParams_.groupSizeK || mCnt_ < 2UL || nCnt_ < 2UL ||
        basicTiling_.dbL0c != qmmv3_tiling_const::DOUBLE_BUFFER_NUM ||
        CanAFullLoad(UINT64_MAX) || CanFullKLoad(UINT64_MAX)) {
        return;
    }
    const uint64_t originalTiles = mCnt_ * nCnt_;
    const uint64_t originalStepK = CalcL1StepK();
    if (originalTiles < coreCount || originalStepK == 0UL) {
        return;
    }
    const BasicRunInfoTiling original = basicTiling_;
    uint64_t bestM = original.baseM;
    uint64_t bestN = original.baseN;
    const long double originalBytes = EstimateStreamingLoadBytes(bestM, bestN);
    long double bestBytes = originalBytes;
    constexpr uint64_t mAlign = qmmv3_tiling_const::CUBE_BLOCK;
    // Covers both NZ weight C0 sizes and keeps non-transposed N offsets slab-aligned.
    constexpr uint64_t nAlign = X2Config::GROUP_ALIGN;
    const uint64_t maxM = std::min(X2Config::MAX_BASE_M,
                                  ops::CeilAlign(inputParams_.mSize, mAlign));
    const uint64_t maxN = std::min(X2Config::MAX_BASE_N,
                                  ops::CeilAlign(inputParams_.nSize, nAlign));
    const uint64_t ubFactor = X2Config::UB_BYTES_PER_ELEMENT + sizeof(uint16_t);
    for (uint64_t baseM = mAlign; baseM <= maxM; baseM += mAlign) {
        for (uint64_t baseN = nAlign; baseN <= maxN; baseN += nAlign) {
            const uint64_t biasBytes = inputParams_.hasBias ? baseN * sizeof(float) : 0UL;
            const uint64_t l0cBytes = baseM * baseN * qmmv3_tiling_const::DATA_SIZE_L0C;
            if (ubFactor * baseM * baseN + biasBytes > aicoreParams_.ubSize ||
                l0cBytes * qmmv3_tiling_const::DOUBLE_BUFFER_NUM >= aicoreParams_.l0cSize) {
                continue;
            }
            const uint64_t mCount = ops::CeilDiv(inputParams_.mSize, baseM);
            const uint64_t nCount = ops::CeilDiv(inputParams_.nSize, baseN);
            const uint64_t tiles = mCount * nCount;
            // No extra per-group FIX/V submissions, and no loss of active cores.
            if (tiles > originalTiles || tiles < coreCount) {
                continue;
            }
            const long double bytes = EstimateStreamingLoadBytes(baseM, baseN);
            if (bytes >= bestBytes) {
                continue;
            }
            // Probe existing capacity/mode helpers with the candidate. Restore the complete
            // baseline below, including when all candidates are rejected. baseK never changes.
            basicTiling_.baseM = static_cast<uint32_t>(baseM);
            basicTiling_.baseN = static_cast<uint32_t>(baseN);
            mCnt_ = mCount;
            nCnt_ = nCount;
            if (CalcBaseK(original.baseK) != original.baseK || CanAFullLoad(UINT64_MAX) || CanFullKLoad(UINT64_MAX) ||
                CalcL1StepK() < originalStepK) {
                continue;
            }
            bestM = baseM;
            bestN = baseN;
            bestBytes = bytes;
        }
    }
    basicTiling_ = original;
    basicTiling_.baseM = static_cast<uint32_t>(bestM);
    basicTiling_.baseN = static_cast<uint32_t>(bestN);
    mCnt_ = ops::CeilDiv(inputParams_.mSize, bestM);
    nCnt_ = ops::CeilDiv(inputParams_.nSize, bestN);
    if (bestM != original.baseM || bestN != original.baseN) {
        OP_LOGD(inputParams_.opName,
                "X2PerGroup block shape: G=%lu old=%ux%ux%u new=%ux%ux%u estimatedLoadRatio=%f",
                inputParams_.groupSizeK, original.baseM, original.baseN, original.baseK,
                basicTiling_.baseM, basicTiling_.baseN, basicTiling_.baseK,
                static_cast<double>(bestBytes / originalBytes));
    }
}

uint64_t X2PerGroupTiling::CalcBaseK(uint64_t baseKFromCalculator) const
{
    // Select the largest 64-aligned baseK that does not exceed the common
    // calculator result, divides the actual groupSizeK, and fits L0A/L0B.
    // This keeps MMAD boundaries aligned with quant-group boundaries; for
    // example G=384 selects baseK=192 instead of an uneven 256 + 128 split.
    // A8W4 loads the full baseM into each L0A ping/pong slot.
    const uint64_t mSplit = 1UL;
    const uint64_t baseKAlign = X2Config::GROUP_ALIGN;
    const auto canFitBaseK = [this, mSplit](uint64_t baseK) {
        const uint64_t l0aBytes = optiling::GetSizeWithDataType(
            static_cast<uint64_t>(basicTiling_.baseM) / mSplit * baseK,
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

// 2D tiling over M/N times batch; the kernel maps blockIdx back to (batchIdx, mIdx, nIdx) itself.
// singleCoreM/N/K are not set here: BasicAPICubeTiling has no such field, the kernel derives them.
void X2PerGroupTiling::CalcUsedCoreNum()
{
    // Keep blockDim equal to aicNum, matching the coupled MIX launch convention.
    // Blocks beyond the actual tile count remain inactive and drain paired credits.
    // min(totalBlockCnt, aicNum) could yield an odd blockDim, which breaks AIC/AIV pairing on 1952
    // (C:V = 1:1, one shared Scalar) and risks a cross-core flag deadlock.
    basicTiling_.usedCoreNum = static_cast<uint32_t>(aicoreParams_.aicNum);
}

bool X2PerGroupTiling::CalcL1Tiling()
{
    // Streaming/per-tile windows span one baseM/baseN block. A-full-load also
    // retains one M block, but keeps its complete K resident across N tiles.
    basicTiling_.stepM = 1U;
    basicTiling_.stepN = 1U;

    // Full K is rounded only for tiling metadata. The kernel allocates/copies
    // actual K with NZ padding, not CeilDiv(K, G) * G (important for K tails).
    if (bFullLoad_) {
        basicTiling_.stepKa = static_cast<uint32_t>(CalcBFullLoadStepK());
        basicTiling_.stepKb = static_cast<uint32_t>(ops::CeilDiv(inputParams_.kSize,
            static_cast<uint64_t>(basicTiling_.baseK)));
        return basicTiling_.stepKa != 0U;
    }
    const uint64_t stepK = loadMode_ != X2LoadMode::STREAMING ?
                               ops::CeilDiv(inputParams_.kSize, static_cast<uint64_t>(basicTiling_.baseK)) :
                               CalcL1StepK();
    OP_TILING_CHECK(stepK == 0UL,
                    CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                          "L1 cannot hold one kL1 tile: baseM %u, baseN %u, baseK %u, G %lu, "
                                          "l1Size %lu.",
                                          basicTiling_.baseM, basicTiling_.baseN, basicTiling_.baseK,
                                          inputParams_.groupSizeK, aicoreParams_.l1Size),
                    return false);
    basicTiling_.stepKa = static_cast<uint32_t>(stepK);
    basicTiling_.stepKb = static_cast<uint32_t>(stepK);
    // The adapter passes independent K windows to the component-owned L1 layout.
    // nBufferNum is unused by this X2 route and does not select its loading mode.
    return true;
}

bool X2PerGroupTiling::CanUseResidentLayout() const
{
    return inputParams_.aDtype == ge::DT_INT8 &&
        (inputParams_.bDtype == ge::DT_INT4 || inputParams_.bDtype == ge::DT_INT8) &&
        inputParams_.mSize != 0UL && inputParams_.nSize != 0UL && inputParams_.kSize != 0UL &&
        inputParams_.groupSizeK != 0UL && basicTiling_.baseM != 0U && basicTiling_.baseN != 0U &&
        basicTiling_.baseK != 0U && inputParams_.nSize <= UINT32_MAX / sizeof(uint64_t);
}

X2PerGroupTiling::ResidentLayout X2PerGroupTiling::GetResidentLayout() const
{
    const uint64_t c0 = inputParams_.bDtype == ge::DT_INT4 ? X2Config::GROUP_ALIGN : X2Config::DATA_BLOCK;
    const uint64_t m = ops::CeilAlign(static_cast<uint64_t>(basicTiling_.baseM), X2Config::CUBE_BLOCK);
    const uint64_t n = ops::CeilAlign(static_cast<uint64_t>(basicTiling_.baseN), X2Config::CUBE_BLOCK);
    const uint64_t weightN = ops::CeilAlign(static_cast<uint64_t>(basicTiling_.baseN),
        inputParams_.transB ? X2Config::CUBE_BLOCK : c0);
    ResidentLayout result;
    result.aPanelBytes = m * ops::CeilAlign(inputParams_.kSize, X2Config::DATA_BLOCK);
    result.bPanelBytes = GetSizeWithDataType(weightN * ops::CeilAlign(inputParams_.kSize, c0), inputParams_.bDtype);
    result.scaleBytes = ops::CeilDiv(inputParams_.kSize, inputParams_.groupSizeK) * n * sizeof(uint64_t);
    const uint64_t scaleOffset = ops::CeilAlign(result.aPanelBytes + result.bPanelBytes, X2Config::DATA_BLOCK);
    result.slotBytes = ops::CeilAlign(scaleOffset + result.scaleBytes, X2Config::DATA_BLOCK);
    return result;
}

bool X2PerGroupTiling::CanFullKLoad(uint64_t kL1) const
{
    return CanUseResidentLayout() && kL1 >= inputParams_.kSize &&
        GetResidentLayout().slotBytes * X2Config::BUFFER_COUNT <= aicoreParams_.l1Size;
}

bool X2PerGroupTiling::HasBroadcastOrder() const
{
    if (!broadcastReuse_ || mCnt_ * nCnt_ < aicoreParams_.aicNum) { return false; }
    const auto& p = tilingData_.params;
    const uint64_t a[4] = {p.batchA1,p.batchA2,p.batchA3,p.batchA4};
    const uint64_t b[4] = {p.batchB1,p.batchB2,p.batchB3,p.batchB4};
    const uint64_t c[4] = {p.batchC1,p.batchC2,p.batchC3,p.batchC4};
    uint32_t order[4],pos=0;
    for (uint32_t i=0;i<4;++i) { if (b[i]>1UL) { order[pos++]=i; } }
    for (uint32_t i=0;i<4;++i) { if (b[i]==1UL) { order[pos++]=i; } }
    uint64_t oldA=1UL,oldB=1UL,newA=1UL,newB=1UL;
    bool oa=true,ob=true,na=true,nb=true;
    for (int32_t i=3;i>=0;--i) {
        const uint32_t j=order[i];
        oa=oa&&a[i]==1UL;ob=ob&&b[i]==1UL;na=na&&a[j]==1UL;nb=nb&&b[j]==1UL;
        if (oa) { oldA*=c[i]; } if (ob) { oldB*=c[i]; }
        if (na) { newA*=c[j]; } if (nb) { newB*=c[j]; }
    }
    const uint64_t c0=inputParams_.bDtype==ge::DT_INT4?64UL:32UL;
    const uint64_t aBytes=ops::CeilAlign(static_cast<uint64_t>(basicTiling_.baseM),16UL)*ops::CeilAlign(inputParams_.kSize,32UL);
    const uint64_t wn=ops::CeilAlign(static_cast<uint64_t>(basicTiling_.baseN),inputParams_.transB?16UL:c0);
    const uint64_t bBytes=GetSizeWithDataType(wn*ops::CeilAlign(inputParams_.kSize,c0),inputParams_.bDtype)+
        ops::CeilDiv(inputParams_.kSize,inputParams_.groupSizeK)*ops::CeilAlign(static_cast<uint64_t>(basicTiling_.baseN),16UL)*sizeof(uint64_t);
    // Decline reordering if the weighted request estimate cannot fit uint64_t.
    const uint64_t bytesLimit = UINT64_MAX / inputParams_.batchC;
    if (aBytes > bytesLimit || bBytes > bytesLimit - aBytes) { return false; }
    return inputParams_.batchC/newA*aBytes+inputParams_.batchC/newB*bBytes <
           inputParams_.batchC/oldA*aBytes+inputParams_.batchC/oldB*bBytes;
}

uint64_t X2PerGroupTiling::CalcBFullLoadStepK() const
{
    // CalcBaseK() guarantees this divisor before mode selection. Reject an invalid
    // candidate; any future relaxation must update this window/group contract too.
    if (!CanUseResidentLayout() || inputParams_.groupSizeK % basicTiling_.baseK != 0UL) {
        return 0UL;
    }
    const auto layout = GetResidentLayout();
    const uint64_t residentBytes = ops::CeilAlign(layout.bPanelBytes + layout.scaleBytes, X2Config::DATA_BLOCK);
    if (residentBytes >= aicoreParams_.l1Size) {
        return 0UL;
    }
    const uint64_t groupSteps = inputParams_.groupSizeK / basicTiling_.baseK;
    const uint64_t alignedM = ops::CeilAlign(static_cast<uint64_t>(basicTiling_.baseM), X2Config::CUBE_BLOCK);
    const uint64_t twoASteps = alignedM * basicTiling_.baseK * X2Config::BUFFER_COUNT;
    uint64_t step = std::min(groupSteps, (aicoreParams_.l1Size - residentBytes) / twoASteps);
    // Each A window divides a group; B and all scale rows remain resident.
    while (step > 1UL && groupSteps % step != 0UL) {
        --step;
    }
    return step;
}

bool X2PerGroupTiling::CanBFullLoad(uint64_t kBL1, uint64_t kAL1) const
{
    if (!CanUseResidentLayout() || inputParams_.batchC != 1UL || mCnt_ <= 1UL || nCnt_ == 0UL ||
        aicoreParams_.aicNum == 0UL || kBL1 < inputParams_.kSize) {
        return false;
    }
    const uint64_t groups = std::min(mCnt_, ops::CeilDiv(static_cast<uint64_t>(aicoreParams_.aicNum), nCnt_));
    const uint64_t maxKa = CalcBFullLoadStepK() * basicTiling_.baseK;
    if (mCnt_ <= groups || maxKa == 0UL) {
        return false;
    }
    // Planning has no emitted A span; final dispatch validates it separately from B.
    return kAL1 == UINT64_MAX || (kAL1 != 0UL && kAL1 >= basicTiling_.baseK && kAL1 <= maxKa &&
        kAL1 % basicTiling_.baseK == 0UL && inputParams_.groupSizeK % kAL1 == 0UL);
}

bool X2PerGroupTiling::CanBroadcastReuse(uint64_t kL1) const
{
    if (!CanUseResidentLayout() || aicoreParams_.aicNum == 0UL || mCnt_ == 0UL || nCnt_ == 0UL ||
        inputParams_.batchC <= 1UL ||
        kL1 < inputParams_.kSize ||
        (inputParams_.batchA >= inputParams_.batchC && inputParams_.batchB >= inputParams_.batchC)) {
        return false;
    }
    const uint64_t spatial = mCnt_ * nCnt_;
    const uint64_t groups = std::min(inputParams_.batchC,
        ops::CeilDiv(static_cast<uint64_t>(aicoreParams_.aicNum), spatial));
    return ops::CeilDiv(inputParams_.batchC, groups) > 1UL &&
        GetResidentLayout().slotBytes <= aicoreParams_.l1Size;
}

void X2PerGroupTiling::SelectReuseMode(uint64_t kL1, uint64_t kBL1, uint64_t kAL1)
{
    if (CanAFullLoad(kL1)) {
        loadMode_ = X2LoadMode::A_FULL_LOAD;
    } else if (CanBFullLoad(kBL1, kAL1)) {
        loadMode_ = X2LoadMode::B_FULL_LOAD;
    } else if (CanBroadcastReuse(kL1)) {
        loadMode_ = X2LoadMode::BROADCAST_REUSE;
    } else if (CanFullKLoad(kL1)) {
        loadMode_ = X2LoadMode::FULL_K;
    } else {
        loadMode_ = X2LoadMode::STREAMING;
    }
    bFullLoad_ = loadMode_ == X2LoadMode::B_FULL_LOAD;
    broadcastReuse_ = loadMode_ == X2LoadMode::BROADCAST_REUSE;
}

bool X2PerGroupTiling::CanAFullLoad(uint64_t kL1) const
{
    // A core retains one M panel while visiting subsequent N panels.
    if (!CanUseResidentLayout() || inputParams_.batchC != 1UL || kL1 < inputParams_.kSize || mCnt_ == 0UL ||
        aicoreParams_.aicNum < mCnt_ || aicoreParams_.aicNum % mCnt_ != 0UL ||
        nCnt_ <= aicoreParams_.aicNum / mCnt_) {
        return false;
    }
    const auto layout = GetResidentLayout();
    const uint64_t bScaleSlot = layout.slotBytes - layout.aPanelBytes;
    return layout.aPanelBytes <= X2Config::A_FULL_LOAD_MAX_BYTES &&
        layout.aPanelBytes <= aicoreParams_.l1Size / X2Config::BUFFER_COUNT &&
        layout.aPanelBytes + bScaleSlot * X2Config::BUFFER_COUNT <= aicoreParams_.l1Size;
}

// baseK divides groupSizeK, so one kL1 span can carry an integral number of complete groups.
// A/B use full baseM/baseN in L1; scale rows are fixed by the backend.
uint64_t X2PerGroupTiling::CalcL1StepK() const
{
    const uint64_t stepKPerGroup = inputParams_.groupSizeK / basicTiling_.baseK;
    const uint64_t baseK = basicTiling_.baseK;
    const uint64_t bC0 = inputParams_.bDtype == ge::DT_INT4 ? 64UL : 32UL;
    const uint64_t weightN = ops::CeilAlign(static_cast<uint64_t>(basicTiling_.baseN),
                                           inputParams_.transB ? 16UL : bC0);
    // Cost of one baseK step, matching depthA1/depthB1: stepM/stepN blocks along M/N, double buffered.
    const uint64_t stepABSize =
        qmmv3_tiling_const::DOUBLE_BUFFER_NUM *
        (basicTiling_.stepM *
             optiling::GetSizeWithDataType(static_cast<uint64_t>(basicTiling_.baseM) * baseK, inputParams_.aDtype) +
         basicTiling_.stepN *
             optiling::GetSizeWithDataType(weightN * baseK, inputParams_.bDtype));
    // A8W4 keeps one scale row per L1 ping/pong slot. Legacy A8W8
    // reserves four rows. Neither layout grows scale storage with stepK.
    const bool isA8W4 = inputParams_.aDtype == ge::DT_INT8 && inputParams_.bDtype == ge::DT_INT4;
    const uint64_t scaleRows = isA8W4 ? X2Config::W4_STREAM_SCALE_ROWS :
                                       X2Config::W8_STREAM_SCALE_ROWS;
    const uint64_t scalePerTile = static_cast<uint64_t>(basicTiling_.baseN) * basicTiling_.stepN *
                                  static_cast<uint64_t>(ge::GetSizeByDataType(inputParams_.scaleDtype)) * scaleRows;
    if (stepKPerGroup == 0UL || stepABSize == 0UL) {
        return 0UL;
    }
    // Bias is consumed on AIV; neither weight type needs L1/BT bias storage.
    const uint64_t fixedL1Size = scalePerTile;
    const uint64_t budget = aicoreParams_.l1Size;

    // Whole-group branch: each group costs stepKPerGroup steps of A/B; the two scale rows are shared
    // by all groups of the tile through the slot pingpong.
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

    // Fraction branch: a single group does not fit, so take the largest factor of it that does. The
    // two scale rows still have to be there, since even a partial tile reads that group's scale.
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
    // KERNELTYPE remains the documented X2 value 12. SelectKernelType() writes
    // the X2 loading mode into adaptiveSlidingWin.reserved after final window validation.
    // The adapter alone decodes it; ASW tail/window fields keep their defaults.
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
    // Cube is bias-free. A8W4 checks the optional GM pointer on AIV (an absent
    // bias may still carry the INT32 dtype); A8W8 retains its FLOAT sentinel.
    tilingData_.matmulTiling.isBias = 0U;
    tilingData_.matmulTiling.dbL0C = static_cast<uint8_t>(basicTiling_.dbL0c);
    // These shared ABI fields have no consumer in X2 per-group. Keep them
    // neutral: the private load mode controls layout, and weights use default L2.
    tilingData_.matmulTiling.scaleKL1 = 0U;
    tilingData_.matmulTiling.nBufferNum = 0U;
    tilingData_.matmulTiling.weightMustHitL2 = 0U;
    SelectKernelType();

    return ge::GRAPH_SUCCESS;
}

void X2PerGroupTiling::SelectKernelType()
{
    const auto& mm = tilingData_.matmulTiling;
    const uint64_t kL1 = std::max(static_cast<uint64_t>(mm.baseK),
        std::min(static_cast<uint64_t>(mm.kAL1), static_cast<uint64_t>(mm.kBL1)));
    SelectReuseMode(kL1, static_cast<uint64_t>(mm.kBL1), static_cast<uint64_t>(mm.kAL1));
    // Private X2 extension of the existing reserved word; the public layout is unchanged.
    tilingData_.adaptiveSlidingWin.reserved = static_cast<uint32_t>(loadMode_);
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
    // Always use WITH_BATCH; batchC == 1 executes one batch iteration.
    return TPL_WITH_BATCH;
}

// The X2 kernel type is fixed; private loading metadata does not extend TilingKey.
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
