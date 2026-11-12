/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file batch_matmul_v3_asw_al1_full_load_basic_tiling.cpp
 * \brief
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#include "batch_matmul_v3_asw_al1_full_load_basic_tiling.h"
#include "batch_matmul_v3_tiling_strategy.h"
#include "batch_matmul_v3_common_advanced.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_tiling_registry.h"
#include "batch_matmul_v3_tiling_key.h"
#include "matmul/common/op_host/log_format_util.h"

namespace optiling {
namespace batch_matmul_v3_advanced {
using namespace strategy;

namespace {
// Rounded DV120 ND->NZ efficiency trends, not absolute bandwidth. Above
// 64 KiB / 256-byte rows we assume saturation. Source-stride effects and
// pipeline overlap are deliberately not predicted by this host heuristic.
inline double ResidentImportEfficiency(uint64_t bytes, uint64_t rowBytes)
{
    constexpr uint64_t sizes[] = {4096, 8192, 16384, 65536};
    constexpr double narrow[] = {0.30, 0.55, 0.60, 0.60};
    constexpr double wide[] = {0.35, 0.60, 0.90, 1.00};
    double a = narrow[3], b = wide[3];
    if (bytes < sizes[0]) {
        a = narrow[0] * bytes / sizes[0];
        b = wide[0] * bytes / sizes[0];
    } else {
        for (uint32_t i = 1; i < 4; ++i) {
            if (bytes <= sizes[i]) {
                const double w = std::log2(static_cast<double>(bytes) / sizes[i - 1]) /
                                 std::log2(static_cast<double>(sizes[i]) / sizes[i - 1]);
                a = narrow[i - 1] + w * (narrow[i] - narrow[i - 1]);
                b = wide[i - 1] + w * (wide[i] - wide[i - 1]);
                break;
            }
        }
    }
    if (rowBytes < 128) {
        return a * rowBytes / 128;
    }
    return a + (b - a) * std::min(1.0, static_cast<double>(rowBytes - 128) / 128);
}

inline double ResidentImportCost(bool residentA, uint64_t axis, uint64_t fixed, uint64_t k, uint64_t panel, uint64_t kl)
{
    const uint64_t residentBytes = 2 * k * fixed;
    double cost = residentBytes / ResidentImportEfficiency(residentBytes, 2 * (residentA ? k : fixed));
    // Four groups suffice: full/full, MN tail/full, full/K tail, tail/tail.
    const uint64_t ps[] = {panel, axis % panel}, pn[] = {axis / panel, axis % panel != 0};
    const uint64_t ks[] = {kl, k % kl}, kn[] = {k / kl, k % kl != 0};
    for (uint32_t i = 0; i < 2; ++i) {
        for (uint32_t j = 0; j < 2; ++j) {
            if (pn[i] && kn[j]) {
                const uint64_t bytes = 2 * ps[i] * ks[j];
                cost += pn[i] * kn[j] * bytes / ResidentImportEfficiency(bytes, 2 * (residentA ? ps[i] : ks[j]));
            }
        }
    }
    return cost;
}

// Keep complete-panel admission and use its plan as the fallback. Score only the new
// residency mode; legacy broadcast planners and shared ASW helpers are untouched.
inline void ImproveResidentPlan(bool residentA, uint64_t axis, uint64_t fixed, uint64_t k, uint64_t l1,
                                uint64_t l0Stream, uint64_t l0Resident, uint64_t l0c, uint32_t& panelOut,
                                uint32_t& bkOut, uint32_t& klOut)
{
    const double original = ResidentImportCost(residentA, axis, fixed, k, panelOut, klOut);
    // FP16/BF16 NN: B's streamed inner axis is N for A residency;
    // A's streamed inner axis is K for B residency. Only ordinary chunks
    // must be 128-byte aligned; their final effective tails may be shorter.
    const bool originalAligned = residentA ? panelOut % 64 == 0 : klOut % 64 == 0;
    double best = originalAligned ? original : std::numeric_limits<double>::infinity();
    uint64_t bestMmad = UINT64_MAX, bestCopies = UINT64_MAX;
    uint64_t bestDb = 0;
    uint32_t bp = panelOut, bb = bkOut, bl = klOut;
    const uint64_t residentBytes = 2 * k * fixed;
    const uint64_t maxPanel = std::min({axis, uint64_t(4080), l0c / (4 * fixed)}) / 16 * 16;
    for (uint64_t p = 16; p <= maxPanel; p += 16) {
        if (p * fixed < 4096 || (residentA && p % 64 != 0)) {
            continue;
        }
        const uint64_t maxBk = std::min({l0Stream / (4 * p), l0Resident / (4 * fixed), k}) / 16 * 16;
        for (uint64_t bk = 16; bk <= maxBk; bk += 16) {
            for (uint64_t step = 1; step <= 4; ++step) {
                const uint64_t kl = bk * step;
                if ((!residentA && kl % 64 != 0) || kl < 64 || kl > k || 2 * p * kl < 16384 ||
                    2 * residentBytes + 4 * p * kl > l1) {
                    continue;
                }
                const double cost = ResidentImportCost(residentA, axis, fixed, k, p, kl);
                const uint64_t panels = (axis + p - 1) / p;
                const uint64_t mmads = panels * ((k + bk - 1) / bk);
                const uint64_t copies = panels * ((k + kl - 1) / kl);
                const uint64_t db = 8 * p * fixed <= l0c ? 2 : 1;
                const bool tie = std::abs(cost - best) < 1e-6;
                if (cost < best - 1e-6 ||
                    (tie && (mmads < bestMmad ||
                             (mmads == bestMmad && (copies < bestCopies || (copies == bestCopies && db > bestDb)))))) {
                    best = cost;
                    bestMmad = mmads;
                    bestCopies = copies;
                    bestDb = db;
                    bp = p;
                    bb = bk;
                    bl = kl;
                }
            }
        }
    }
    // Never restore an unaligned reference plan, even if the estimated cost
    // is unchanged. If no aligned candidate exists, decline this strategy.
    if (!originalAligned && bestDb == 0) {
        panelOut = bkOut = klOut = 0;
        return;
    }
    // Do not chase sub-1% differences when the reference itself is aligned.
    if (!originalAligned || best < original * 0.99) {
        panelOut = bp;
        bkOut = bb;
        klOut = bl;
    }
}

} // namespace

MM_REGISTER_TILING_TEMPLATE(BatchMatMulV3, BatchMatMulV3AswAL1FullLoadBasicTiling, DAV_3510, AL1_FULL_LOAD_BASIC);
MM_REGISTER_TILING_TEMPLATE(BatchMatMulV3, BatchMatMulV3AswAL1FullLoadBasicTiling, DAV_9201, AL1_FULL_LOAD_BASIC);
MM_REGISTER_TILING_TEMPLATE(BatchMatMulV3, BatchMatMulV3AswAL1FullLoadBasicTiling, DAV_9202, AL1_FULL_LOAD_BASIC);

// supportMmadS8S4平台
MM_REGISTER_TILING_TEMPLATE(BatchMatMulV3, BatchMatMulV3AswAL1FullLoadBasicTiling, DAV_RESV, AL1_FULL_LOAD_BASIC);

// Select a complete-panel reference before scoring full-K and tail candidates.
bool BatchMatMulV3AswAL1FullLoadBasicTiling::SelectAL1BatchPlan(uint64_t batch, uint64_t m, uint64_t k, uint64_t n,
                                                                uint64_t cores, uint64_t l1, uint64_t l0a, uint64_t l0b,
                                                                uint64_t l0c, AL1BatchPlan& result)
{
    result = {};
    if (!cores || batch <= cores || batch > UINT32_MAX || n <= 256 || !k || m < 64 || m > 256 || n > 65520 ||
        k > 65520 || n % 16 || k % 16 || m % 16) {
        return false;
    }
    // Only intercept shapes where ordinary ASW splits N and rereads A.
    const uint64_t resident = 2 * k * m;
    // Match the physical layout: A0 | B0 | B1 | A1. Reserve both
    // resident A slots before budgeting the two streamed B slots.
    if (resident < 16384 || 2 * resident >= l1) {
        return false;
    }
    const uint64_t streamBudget = l1 - 2 * resident;
    uint64_t bestCopies = UINT64_MAX;
    for (uint64_t panel = std::min<uint64_t>(n, 4080) / 16 * 16; panel >= 16; panel -= 16) {
        if (n % panel || panel * m < 4096 || 8 * panel * m > l0c) {
            continue;
        }
        const uint64_t maxKl = std::min(k, streamBudget / (4 * panel));
        for (uint64_t kl = 64; kl <= maxKl; kl += 16) {
            const uint64_t stream = 2 * panel * kl;
            if (k % kl || stream < 16384 || 2 * stream > streamBudget) {
                continue;
            }
            uint64_t bk = std::min({l0b / (4 * panel), l0a / (4 * m), kl, uint64_t(4080)});
            for (bk = bk / 16 * 16; bk >= 16; bk -= 16) {
                if (kl % bk == 0 && kl / bk <= 4) {
                    break;
                }
            }
            if (bk < 16) {
                continue;
            }
            const uint64_t copies = 1 + (n / panel) * (k / kl);
            if (copies < bestCopies ||
                (copies == bestCopies &&
                 (panel > result.panelN ||
                  (panel == result.panelN && (bk > result.baseK || (bk == result.baseK && kl > result.kL1)))))) {
                result = {static_cast<uint32_t>(panel), static_cast<uint32_t>(bk), static_cast<uint32_t>(kl)};
                bestCopies = copies;
            }
        }
    }
    if (result.baseK != 0) {
        ImproveResidentPlan(true, n, m, k, l1, l0b, l0a, l0c, result.panelN, result.baseK, result.kL1);
    }
    return result.baseK != 0;
}

bool BatchMatMulV3AswAL1FullLoadBasicTiling::TryBatchedResident()
{
    const bool equalAxes = batchInfo_->batchA0 == batchInfo_->batchB0 && batchInfo_->batchA1 == batchInfo_->batchB1 &&
                           batchInfo_->batchA2 == batchInfo_->batchB2 && batchInfo_->batchA3 == batchInfo_->batchB3;
    if (compileInfo_.npuArch != NpuArch::DAV_3510 || args_.isAvoidTensorApi ||
        strcmp(context_->GetNodeType(), "BatchMatMulV3") != 0 || args_.hasBias || args_.isATrans || args_.isBTrans ||
        !equalAxes || batchInfo_->batchA != batchInfo_->batchC || batchInfo_->batchB != batchInfo_->batchC ||
        args_.aFormat != ge::FORMAT_ND || args_.bFormat != ge::FORMAT_ND || args_.outFormat != ge::FORMAT_ND ||
        args_.aType != args_.bType || args_.aType != args_.cType ||
        (args_.aType != ge::DT_FLOAT16 && args_.aType != ge::DT_BF16) ||
        MatMulV3TilingHelper::IsSelfNonContiguous(context_)) {
        return false;
    }
    return SelectAL1BatchPlan(batchInfo_->batchC, args_.mValue, args_.kValue, args_.nValue, compileInfo_.aicNum,
                              compileInfo_.l1Size, compileInfo_.l0ASize, compileInfo_.l0BSize, compileInfo_.l0CSize,
                              batchPlan_);
}

bool BatchMatMulV3AswAL1FullLoadBasicTiling::IsCapable()
{
    batchedResident_ = false;
    batchPlan_ = {};
    if (batchInfo_->batchA > 1UL) {
        batchedResident_ = TryBatchedResident();
        return batchedResident_;
    }
    if (IsInputNonContiguousTranspose(context_, 0UL) || IsInputNonContiguousTranspose(context_, 1UL)) {
        OP_LOGD(args_.opName, "Non-contiguous transpose does not support AL1 full load.");
        return false;
    }
    bool isSupportType = (args_.aType == ge::DT_FLOAT16 || args_.aType == ge::DT_BF16) &&
                         (args_.bType == ge::DT_FLOAT16 || args_.bType == ge::DT_BF16) &&
                         (args_.cType == ge::DT_FLOAT16 || args_.cType == ge::DT_BF16 || args_.cType == ge::DT_FLOAT);
    if ((!isSupportType) && args_.bFormat == ge::FORMAT_FRACTAL_NZ) {
        OP_LOGE_FOR_INVALID_FORMAT(
            args_.opName, "mat2", Ops::Base::ToString(args_.bFormat).c_str(),
            Ops::NN::FormatString("%s when the dtype of %s is %s", "ND", "input", "FP32").c_str());
        return false;
    }
    if (batchInfo_->batchA > 1UL) { // matrix A should not have batch when AL1FullLoad
        return false;
    }
    if (args_.mValue > BASIC_BLOCK_SIZE_256) { // m should be larger than 256
        return false;
    }
    if (batchInfo_->batchBias > 1UL) {
        return false;
    }
    // get align m,k,n value
    uint64_t alignMValue = ops::CeilAlign(args_.mValue, BASIC_BLOCK_SIZE_16);
    uint64_t alignKaValue = ops::CeilAlign(args_.kValue, BASIC_BLOCK_SIZE_16);
    uint64_t alignKbValue = ops::CeilAlign(args_.kValue, BASIC_BLOCK_SIZE_16);
    uint64_t alignNValue = ops::CeilAlign(args_.nValue, BASIC_BLOCK_SIZE_16);
    uint64_t alignMatASize = batchInfo_->batchA * alignMValue * alignKaValue * args_.aDtypeSize;
    uint64_t alignMatBSize = batchInfo_->batchB * alignKbValue * alignNValue * args_.bDtypeSize;
    // each core needs to loop at least 4 batch for MatB
    // 总数据量大于2轮 batch大于4轮
    if (alignMatBSize < compileInfo_.l1Size * compileInfo_.aicNum &&
        batchInfo_->batchB * ops::CeilDiv(args_.nValue, BASIC_BLOCK_SIZE_256) < 4UL * compileInfo_.aicNum) {
        return false;
    }
    if (alignMatASize * NUM_TWO > compileInfo_.l1Size) {
        return false;
    }
    return true;
}

ge::graphStatus BatchMatMulV3AswAL1FullLoadBasicTiling::DoOpTiling()
{
    if (batchedResident_) {
        MatMulV3TilingHelper::ResetBase(compileInfo_, args_, runInfo_);
        runInfo_.baseM = args_.mValue;
        runInfo_.baseN = batchPlan_.panelN;
        runInfo_.baseK = batchPlan_.baseK;
        runInfo_.stepM = runInfo_.stepN = 1;
        runInfo_.stepKb = batchPlan_.kL1 / batchPlan_.baseK;
        runInfo_.stepKa = ops::CeilDiv(args_.kValue, static_cast<uint64_t>(batchPlan_.baseK));
        runInfo_.singleCoreM = args_.mValue;
        runInfo_.singleCoreN = batchPlan_.panelN;
        runInfo_.usedCoreNum = compileInfo_.aicNum;
        runInfo_.l1BufferNum = 2;
        runInfo_.dbL0C = 8UL * runInfo_.baseM * runInfo_.baseN <= compileInfo_.l0CSize ? 2 : 1;
        apiLevel_ = MatMulV3ApiLevel::TENSOR_LEVEL;
        OP_LOGI(args_.opName,
                "[al1_batch_resident] B=%lu M=%lu K=%lu N=%lu panelN=%u baseK=%u kL1=%u residentSlots=2 l0cSlots=%lu",
                batchInfo_->batchC, args_.mValue, args_.kValue, args_.nValue, batchPlan_.panelN, batchPlan_.baseK,
                batchPlan_.kL1, runInfo_.dbL0C);
        return ge::GRAPH_SUCCESS;
    }

    MatMulV3TilingHelper::ResetBase(compileInfo_, args_, runInfo_);
    MatMulV3TilingHelper::CalL1Tiling(compileInfo_, args_, runInfo_);
    // 复用基础API A全载
    MatMulV3BasicAswtTiling::DoAL1FullLoad();

    // l1开2db后依然只使用了一半的空间，则开启4 db。该字段仅在基础api场景生效
    uint64_t alignMValue = ops::CeilAlign(args_.mValue, BASIC_BLOCK_SIZE_16);
    uint64_t alignKaValue = ops::CeilAlign(args_.kValue, BASIC_BLOCK_SIZE_16);
    uint64_t aL1TensorSize = alignKaValue * alignMValue * args_.aDtypeSize;                        // a全载数据量
    uint64_t bL1TensorSize = runInfo_.baseN * runInfo_.baseK * runInfo_.stepKb * args_.bDtypeSize; // stepN即buffer数
    uint64_t bias4BufferSize = args_.hasBias ? runInfo_.baseN * GetSizeByDataType(args_.biasType) * NUM_FOUR : 0UL;
    uint64_t dtypeSize = GetSizeByDataType(ge::DT_FLOAT);
    // 是否开启dbLoc
    runInfo_.dbL0C = runInfo_.baseM * runInfo_.baseN * dtypeSize * DB_SIZE <= compileInfo_.l0CSize ? DB_SIZE : 1UL;
    // A全载更新stepM
    runInfo_.stepM = ops::CeilDiv(args_.mValue, runInfo_.baseM);
    // A全载对matB开启4buffer
    if (bL1TensorSize * NUM_FOUR + aL1TensorSize + bias4BufferSize <= compileInfo_.l1Size) {
        runInfo_.l1BufferNum = NUM_FOUR;
    } else {
        runInfo_.l1BufferNum = NUM_TWO;
    }

    // DAV_RESV及CV自动融合当前只支持基础API
    bool isBatchMatmul = strcmp(context_->GetNodeType(), "BatchMatMulV3") == 0;
    apiLevel_ = (args_.isAvoidTensorApi || compileInfo_.npuArch == NpuArch::DAV_RESV || !isBatchMatmul) ?
                    MatMulV3ApiLevel::BASIC_LEVEL :
                    MatMulV3ApiLevel::TENSOR_LEVEL;

    return ge::GRAPH_SUCCESS;
}

uint64_t BatchMatMulV3AswAL1FullLoadBasicTiling::GetTilingKey() const
{
    return BatchMatMulV3TilingKey()
        .SetTrans(args_.isATrans, args_.isBTrans)
        .SetModel(MatMulV3Model::BASIC)
        .SetFullLoad(MatMulV3FullLoad::A_FULL_LOAD)
        .SetApiLevel(apiLevel_) // 赋值apiLevel
        .GetTilingKey();
}

ge::graphStatus BatchMatMulV3AswAL1FullLoadBasicTiling::GetTilingData(TilingResult& tiling) const
{
    const auto status = GetTilingDataImpl<BatchMatMulV3BasicTilingData>(tiling);
    if (status == ge::GRAPH_SUCCESS && batchedResident_) {
        auto data = std::static_pointer_cast<BatchMatMulV3BasicTilingData>(tiling.tilingData);
        data->residentBatchStride = args_.mValue * args_.kValue;
        data->matMulTilingData.rowStride = args_.kValue;
    }
    return status;
}
} // namespace batch_matmul_v3_advanced
} // namespace optiling
