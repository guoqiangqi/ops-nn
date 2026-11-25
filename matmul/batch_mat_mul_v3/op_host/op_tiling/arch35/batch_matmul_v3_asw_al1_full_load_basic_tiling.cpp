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
#include <iterator>
#include <limits>
#include <numeric>
#include <tuple>

#include "batch_matmul_v3_asw_al1_full_load_basic_tiling.h"
#include "batch_matmul_v3_asw_basic_tiling.h"
#include "batch_matmul_v3_tiling_strategy.h"
#include "batch_matmul_v3_common_advanced.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_tiling_registry.h"
#include "batch_matmul_v3_tiling_key.h"
#include "matmul/common/op_host/log_format_util.h"

namespace optiling {
namespace batch_matmul_v3_advanced {
using namespace strategy;

namespace {
constexpr uint64_t MIN_RESIDENT_BYTES = 16UL * matmul_v3_advanced::KB_SIZE;
constexpr uint64_t MIN_STREAM_TRANSFER_BYTES = 16UL * matmul_v3_advanced::KB_SIZE;
constexpr uint64_t MIN_STREAM_K_ELEMENTS = ALIGN_128 / DATA_SIZE_FP16;
constexpr uint64_t MAX_STREAM_K_STEPS = 4;
constexpr uint64_t RESIDENT_STREAM_ALIGNMENT_BYTES = matmul_v3_advanced::BASIC_BLOCK_K_256_BYTE;
constexpr uint64_t STREAM_ALIGNMENT_ELEMENTS = RESIDENT_STREAM_ALIGNMENT_BYTES / DATA_SIZE_FP16;
constexpr double MIN_RESIDENT_BATCH_BALANCE = 0.8;

// 流式侧每个 L1 槽预留 64 KiB，避免驻留矩阵挤小普通流式分片。
constexpr uint64_t MIN_STREAM_L1_BYTES_PER_SLOT = 64UL * matmul_v3_advanced::KB_SIZE;

inline bool HasResidentL1Budget(uint64_t l1Bytes, uint64_t residentSlotBytes)
{
    // 驻留侧和流式侧各用双槽，residentSlotBytes 是单个驻留槽的对齐后大小。
    constexpr uint64_t streamReserveBytes =
        matmul_v3_advanced::DB_SIZE * MIN_STREAM_L1_BYTES_PER_SLOT;
    return l1Bytes >= streamReserveBytes &&
           residentSlotBytes <= (l1Bytes - streamReserveBytes) / matmul_v3_advanced::DB_SIZE;
}

// 按 256 B 对齐粒度估算流式搬移效率，假定跨边界的数据不复用。
inline double StreamAlignmentEfficiency(uint64_t rowBytes, uint64_t pitchBytes, uint64_t firstRow,
                                        uint64_t rowCount, uint64_t rowsPerBatch, uint64_t batchCount)
{
    constexpr uint64_t alignment = RESIDENT_STREAM_ALIGNMENT_BYTES;
    const uint64_t pitch = pitchBytes % alignment;
    const uint64_t paddingBytes = (alignment - rowBytes % alignment) % alignment;
    const uint64_t alignedBytes = rowBytes + paddingBytes;
    if (pitch == 0) {
        return static_cast<double>(rowBytes) / alignedBytes;
    }

    const uint64_t strideGcd = std::gcd(pitch, alignment);
    const uint64_t rowPeriod = alignment / strideGcd;
    const uint64_t batchStep = pitch * (rowsPerBatch % alignment) % alignment;
    const uint64_t batchPeriod = alignment / std::gcd(batchStep, alignment);
    // 完整周期内每种偏移出现一次，只统计需多覆盖一个对齐单元的行。
    const uint64_t extraPerPeriod = (alignment - 1) / strideGcd - paddingBytes / strideGcd;
    const uint64_t remainingRows = rowCount % rowPeriod;
    double extraRows = static_cast<double>(rowCount / rowPeriod * extraPerPeriod);
    if (remainingRows != 0) {
        // 余下行的起始偏移随 batch 变化，只遍历一个 batch 周期。
        uint64_t weightedTailExtraRows = 0;
        for (uint64_t b = 0; b < std::min(batchCount, batchPeriod); ++b) {
            uint64_t offset = (pitch * (firstRow % alignment) + b * batchStep) % alignment;
            uint64_t tailExtraRows = 0;
            for (uint64_t r = 0; r < remainingRows; ++r) {
                tailExtraRows += offset > paddingBytes;
                offset = (offset + pitch) % alignment;
            }
            weightedTailExtraRows += tailExtraRows * (batchCount / batchPeriod + (b < batchCount % batchPeriod));
        }
        extraRows += static_cast<double>(weightedTailExtraRows) / batchCount;
    }
    return rowBytes / (alignedBytes + extraRows * alignment / rowCount);
}

// 按分片字节数和连续内轴宽度插值得到相对搬移效率。
inline double StreamImportEfficiency(uint64_t bytes, uint64_t rowBytes)
{
    constexpr uint64_t IMPORT_SIZE_BYTES[] = {4096, 8192, 16384, 65536};
    constexpr uint64_t IMPORT_D_VALUES_BYTES[2] = {128, 256};
    constexpr double IMPORT_BANDWIDTH_RATIOS[std::size(IMPORT_SIZE_BYTES)][2] = {
        {0.30, 0.35}, {0.55, 0.60}, {0.60, 0.90}, {0.60, 1.00}};
    double ratios[2];
    for (uint32_t row = 0; row < std::size(ratios); ++row) {
        ratios[row] = IMPORT_BANDWIDTH_RATIOS[std::size(IMPORT_SIZE_BYTES) - 1][row];
        if (bytes < IMPORT_SIZE_BYTES[0]) {
            ratios[row] = IMPORT_BANDWIDTH_RATIOS[0][row] * bytes / IMPORT_SIZE_BYTES[0];
            continue;
        }
        for (uint32_t i = 1; i < std::size(IMPORT_SIZE_BYTES); ++i) {
            if (bytes <= IMPORT_SIZE_BYTES[i]) {
                const double weight = std::log2(static_cast<double>(bytes) / IMPORT_SIZE_BYTES[i - 1]) /
                                      std::log2(static_cast<double>(IMPORT_SIZE_BYTES[i]) / IMPORT_SIZE_BYTES[i - 1]);
                ratios[row] = IMPORT_BANDWIDTH_RATIOS[i - 1][row] +
                              weight * (IMPORT_BANDWIDTH_RATIOS[i][row] - IMPORT_BANDWIDTH_RATIOS[i - 1][row]);
                break;
            }
        }
    }
    if (rowBytes < IMPORT_D_VALUES_BYTES[0]) {
        return ratios[0] * rowBytes / IMPORT_D_VALUES_BYTES[0];
    }
    const double weight = std::min(1.0, static_cast<double>(rowBytes - IMPORT_D_VALUES_BYTES[0]) /
                                            (IMPORT_D_VALUES_BYTES[1] - IMPORT_D_VALUES_BYTES[0]));
    return ratios[0] + (ratios[1] - ratios[0]) * weight;
}

struct ResidentScore {
    double importCost = std::numeric_limits<double>::infinity();
    uint64_t mmads = UINT64_MAX;
    uint64_t copies = UINT64_MAX;
    uint64_t l0cRegions = 0;
    bool outputWidthAligned = false;
    uint64_t panel = 0;

    bool IsBetterThan(const ResidentScore& other) const
    {
        // 先比较流式搬入成本，再比较 MMAD 和流式搬移次数。
        const auto work = std::tie(importCost, mmads, copies);
        const auto otherWork = std::tie(other.importCost, other.mmads, other.copies);
        if (work != otherWork) {
            return work < otherWork;
        }
        // 工作量相同时，依次优先 L0C 槽数、C 普通块写出宽度对齐和较大的 panel。
        return std::tie(l0cRegions, outputWidthAligned, panel) >
               std::tie(other.l0cRegions, other.outputWidthAligned, other.panel);
    }
};

// 通过回调接收普通 ASW 的 tiling 结果，供驻留准入判断。
class AswProbeConfig : public MatMulTilingCfg {
public:
    AswProbeConfig(const MatmulV3CompileInfo& info, const MatMulV3Args& args) : MatMulTilingCfg(true, &info, &args) {}
    ge::graphStatus Update(const TilingResult& value) override
    {
        result = value;
        return ge::GRAPH_SUCCESS;
    }
    TilingResult result{};
};

class AswReloadProbe : public BatchMatMulV3AswBasicTiling {
public:
    using BatchMatMulV3AswBasicTiling::BatchMatMulV3AswBasicTiling;

protected:
    void DumpTilingInfo() override {}
};

inline bool IsFp16OrBf16(ge::DataType type) { return type == ge::DT_FLOAT16 || type == ge::DT_BF16; }

inline bool IsStreamAligned(uint64_t block, uint64_t total)
{
    return block % STREAM_ALIGNMENT_ELEMENTS == 0 || (total < STREAM_ALIGNMENT_ELEMENTS && block >= total);
}

} // namespace

MM_REGISTER_TILING_TEMPLATE(BatchMatMulV3, BatchMatMulV3AswAL1FullLoadBasicTiling, DAV_3510, AL1_FULL_LOAD_BASIC);
MM_REGISTER_TILING_TEMPLATE(BatchMatMulV3, BatchMatMulV3AswAL1FullLoadBasicTiling, DAV_9201, AL1_FULL_LOAD_BASIC);
MM_REGISTER_TILING_TEMPLATE(BatchMatMulV3, BatchMatMulV3AswAL1FullLoadBasicTiling, DAV_9202, AL1_FULL_LOAD_BASIC);

// supportMmadS8S4平台
MM_REGISTER_TILING_TEMPLATE(BatchMatMulV3, BatchMatMulV3AswAL1FullLoadBasicTiling, DAV_RESV, AL1_FULL_LOAD_BASIC);

// 转置仅改变连续内轴的选择，NN/NT/TN/TT 复用同一套枚举与计分。
double BatchMatMulV3AswAL1FullLoadBasicTiling::StreamImportCost(uint64_t panelN, uint64_t kL1) const
{
    const uint64_t nValue = args_.nValue;
    const uint64_t kValue = args_.kValue;
    // 驻留侧成本对所有候选相同，不参与评分，避免累加舍入影响同分排序。
    const bool streamKInner = args_.isBTrans;
    const uint64_t pitchBytes = DATA_SIZE_FP16 * (streamKInner ? kValue : nValue);
    const uint64_t rowsPerBatch = streamKInner ? nValue : kValue;
    double cost = 0.0;
    const uint64_t panelLengths[] = {panelN, nValue % panelN};
    const uint64_t panelCounts[] = {nValue / panelN, nValue % panelN != 0};
    const uint64_t kLengths[] = {kL1, kValue % kL1};
    const uint64_t kCounts[] = {kValue / kL1, kValue % kL1 != 0};
    for (uint32_t i = 0; i < 2; ++i) {
        for (uint32_t j = 0; j < 2; ++j) {
            // 空尾块不能参与效率计算，否则零字节除以零效率会产生NaN。
            if (panelCounts[i] == 0 || kCounts[j] == 0) {
                continue;
            }
            const uint64_t bytes = DATA_SIZE_FP16 * panelLengths[i] * kLengths[j];
            const uint64_t rowBytes = DATA_SIZE_FP16 * (streamKInner ? kLengths[j] : panelLengths[i]);
            const uint64_t rowCount = streamKInner ? panelCounts[i] * panelLengths[i] : kCounts[j] * kLengths[j];
            const uint64_t firstRow = streamKInner ? i * panelCounts[0] * panelN : j * kCounts[0] * kL1;
            const double alignmentEfficiency =
                StreamAlignmentEfficiency(rowBytes, pitchBytes, firstRow, rowCount, rowsPerBatch, batchInfo_->batchC);
            cost += panelCounts[i] * kCounts[j] * bytes /
                    (StreamImportEfficiency(bytes, rowBytes) * alignmentEfficiency);
        }
    }
    return cost;
}

BatchMatMulV3AswAL1FullLoadBasicTiling::AL1BatchPlan BatchMatMulV3AswAL1FullLoadBasicTiling::SearchModelPlan() const
{
    const uint64_t nValue = args_.nValue;
    const uint64_t kValue = args_.kValue;
    const uint64_t mAlignedValue = ops::CeilAlign(args_.mValue, BASIC_BLOCK_SIZE_16);
    const uint64_t kAlignedValue = ops::CeilAlign(kValue, BASIC_BLOCK_SIZE_16);
    const uint64_t residentBytes = DATA_SIZE_FP16 * mAlignedValue * kAlignedValue;
    // L1 先预留两个驻留槽，剩余空间用于流式侧双缓冲。
    const uint64_t streamBudget = compileInfo_.l1Size - 2 * residentBytes;
    const bool streamKInner = args_.isBTrans;
    const uint64_t cDtypeSize = ge::GetSizeByDataType(args_.cType);
    ResidentScore bestScore;
    AL1BatchPlan bestPlan{};
    const uint64_t maxPanel = ops::FloorAlign(
        std::min(ops::CeilAlign(nValue, BASIC_BLOCK_SIZE_16), compileInfo_.l0CSize / (DATA_SIZE_FP32 * mAlignedValue)),
        BASIC_BLOCK_SIZE_16);
    // 沿连续内轴切普通块；整轴不足对齐宽度时用一块覆盖。
    const uint64_t panelStep = !streamKInner && nValue >= STREAM_ALIGNMENT_ELEMENTS ? STREAM_ALIGNMENT_ELEMENTS :
                                                                                      BASIC_BLOCK_SIZE_16;
    const uint64_t firstPanel = !streamKInner && nValue < STREAM_ALIGNMENT_ELEMENTS ?
                                    ops::CeilAlign(nValue, BASIC_BLOCK_SIZE_16) :
                                    panelStep;
    for (uint64_t panelN = firstPanel; panelN <= maxPanel; panelN += panelStep) {
        const uint64_t maxKL1 = std::min(kAlignedValue, streamBudget / (2 * DATA_SIZE_FP16 * panelN));
        const uint64_t maxBaseK = ops::FloorAlign(
            std::min({compileInfo_.l0BSize / (2 * DATA_SIZE_FP16 * panelN),
                      compileInfo_.l0ASize / (2 * DATA_SIZE_FP16 * mAlignedValue), kAlignedValue}),
            BASIC_BLOCK_SIZE_16);
        for (uint64_t baseK = BASIC_BLOCK_SIZE_16; baseK <= maxBaseK; baseK += BASIC_BLOCK_SIZE_16) {
            // 将K范围和L1容量合并到枚举上界，循环内无需重复过滤。
            const uint64_t maxStep = std::min(MAX_STREAM_K_STEPS, maxKL1 / baseK);
            for (uint64_t step = 1; step <= maxStep; ++step) {
                const uint64_t kL1 = baseK * step;
                // K 为连续内轴时检查块宽对齐，否则只限制普通 K 块的最小长度。
                const bool validKFragment = streamKInner ? IsStreamAligned(kL1, kValue) :
                                                           (kL1 >= MIN_STREAM_K_ELEMENTS || kL1 >= kValue);
                if (!validKFragment ||
                    DATA_SIZE_FP16 * std::min(nValue, panelN) * std::min(kValue, kL1) < MIN_STREAM_TRANSFER_BYTES) {
                    continue;
                }
                const uint64_t panels = ops::CeilDiv(nValue, panelN);
                // panelN 同时是 baseN；每个 panel 按 baseK 计算，按 kL1 搬入。
                const ResidentScore score{
                    StreamImportCost(panelN, kL1), panels * ops::CeilDiv(kValue, baseK),
                    panels * ops::CeilDiv(kValue, kL1),
                    2 * DATA_SIZE_FP32 * panelN * mAlignedValue <= compileInfo_.l0CSize ? 2UL : 1UL,
                    std::min(panelN, nValue) * cDtypeSize % ALIGN_128 == 0, panelN};
                if (score.IsBetterThan(bestScore)) {
                    bestScore = score;
                    bestPlan = {static_cast<uint32_t>(panelN), static_cast<uint32_t>(baseK),
                                static_cast<uint32_t>(kL1)};
                }
            }
        }
    }
    return bestPlan;
}

bool BatchMatMulV3AswAL1FullLoadBasicTiling::SelectAL1BatchPlan(AL1BatchPlan& result) const
{
    result = {};
    const uint64_t batch = batchInfo_->batchC;
    if (batch <= compileInfo_.aicNum || batch > UINT32_MAX || args_.mValue == 0 || args_.nValue == 0 ||
        args_.kValue == 0 || GetResidentBatchBalance(batch, compileInfo_.aicNum) < MIN_RESIDENT_BATCH_BALANCE) {
        return false;
    }
    const uint64_t residentBytes = DATA_SIZE_FP16 * ops::CeilAlign(args_.mValue, BASIC_BLOCK_SIZE_16) *
                                   ops::CeilAlign(args_.kValue, BASIC_BLOCK_SIZE_16);
    if (DATA_SIZE_FP16 * args_.mValue * args_.kValue < MIN_RESIDENT_BYTES ||
        !HasResidentL1Budget(compileInfo_.l1Size, residentBytes)) {
        return false;
    }
    result = SearchModelPlan();
    return result.baseK != 0;
}

bool BatchMatMulV3AswAL1FullLoadBasicTiling::HasAswOperandReload() const
{
    if (context_ == nullptr || context_->GetPlatformInfo() == nullptr) {
        return false;
    }
    AswProbeConfig probeConfig(compileInfo_, args_);
    AswReloadProbe probe(context_, probeConfig);
    if (probe.DoTiling() != ge::GRAPH_SUCCESS || probeConfig.result.tilingData == nullptr) {
        return false;
    }
    const auto data = std::static_pointer_cast<BatchMatMulV3BasicTilingData>(probeConfig.result.tilingData);
    // 普通 ASW 沿 N 切成多个 L1 块时，同一 batch 的 A 会被重复搬入。
    const uint64_t tile = data->matMulTilingData.nL1;
    return tile != 0 && args_.nValue > tile;
}

bool BatchMatMulV3AswAL1FullLoadBasicTiling::TryBatchedResident()
{
    if (compileInfo_.npuArch != NpuArch::DAV_3510 || args_.isAvoidTensorApi) {
        return false;
    }
    if (strcmp(context_->GetNodeType(), "BatchMatMulV3") != 0 || args_.hasBias) {
        return false;
    }
    // 逐轴匹配 batch 形状，保证 A、B 能按 batch 序号一一配对。
    const bool sameBatchShape = batchInfo_->batchA0 == batchInfo_->batchB0 &&
                                batchInfo_->batchA1 == batchInfo_->batchB1 &&
                                batchInfo_->batchA2 == batchInfo_->batchB2 &&
                                batchInfo_->batchA3 == batchInfo_->batchB3;
    if (!sameBatchShape) {
        return false;
    }
    if (args_.aFormat != ge::FORMAT_ND || args_.bFormat != ge::FORMAT_ND || args_.outFormat != ge::FORMAT_ND) {
        return false;
    }
    if (!IsFp16OrBf16(args_.aType) || args_.aType != args_.bType || args_.aType != args_.cType) {
        return false;
    }
    if (MatMulV3TilingHelper::IsSelfNonContiguous(context_)) {
        OP_LOGD(args_.opName, "Non-contiguous tensors do not support batched AL1 full load.");
        return false;
    }
    if (!SelectAL1BatchPlan(batchPlan_)) {
        OP_LOGD(args_.opName, "No valid plan for batched AL1 full load.");
        return false;
    }
    if (!HasAswOperandReload()) {
        OP_LOGD(args_.opName, "ASW probe did not confirm repeated reads of A for batched AL1 full load.");
        batchPlan_ = {};
        return false;
    }
    return true;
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
    bool isSupportType = IsFp16OrBf16(args_.aType) && IsFp16OrBf16(args_.bType) &&
                         (IsFp16OrBf16(args_.cType) || args_.cType == ge::DT_FLOAT);
    if ((!isSupportType) && args_.bFormat == ge::FORMAT_FRACTAL_NZ) {
        OP_LOGE_FOR_INVALID_FORMAT(
            args_.opName, "mat2", Ops::Base::ToString(args_.bFormat).c_str(),
            Ops::NN::FormatString("%s when the dtype of %s is %s", "ND", "input", "FP32").c_str());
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
        runInfo_.baseM = ops::CeilAlign(args_.mValue, BASIC_BLOCK_SIZE_16);
        runInfo_.baseN = batchPlan_.panelN;
        runInfo_.baseK = batchPlan_.baseK;
        runInfo_.stepM = runInfo_.stepN = 1;
        runInfo_.stepKa = runInfo_.stepKb = batchPlan_.kL1 / batchPlan_.baseK;
        runInfo_.singleCoreM = args_.mValue;
        runInfo_.singleCoreN = batchPlan_.panelN;
        runInfo_.usedCoreNum = compileInfo_.aicNum;
        runInfo_.l1BufferNum = 2;
        runInfo_.dbL0C = 2 * DATA_SIZE_FP32 * runInfo_.baseM * runInfo_.baseN <= compileInfo_.l0CSize ? 2 : 1;
        apiLevel_ = MatMulV3ApiLevel::TENSOR_LEVEL;
        OP_LOGI(args_.opName,
                "[al1_batch_resident] B=%lu M=%lu K=%lu N=%lu panelN=%u baseK=%u kL1=%u residentSlots=2 l0cSlots=%lu",
                batchInfo_->batchC, args_.mValue, args_.kValue, args_.nValue, batchPlan_.panelN, batchPlan_.baseK,
                batchPlan_.kL1, runInfo_.dbL0C);
        return ge::GRAPH_SUCCESS;
    } else {
        MatMulV3TilingHelper::ResetBase(compileInfo_, args_, runInfo_);
        MatMulV3TilingHelper::CalL1Tiling(compileInfo_, args_, runInfo_);
        // 复用基础API A全载
        MatMulV3BasicAswtTiling::DoAL1FullLoad();

        // l1开2db后依然只使用了一半的空间，则开启4 db。该字段仅在基础api场景生效
        uint64_t alignMValue = ops::CeilAlign(args_.mValue, BASIC_BLOCK_SIZE_16);
        uint64_t alignKaValue = ops::CeilAlign(args_.kValue, BASIC_BLOCK_SIZE_16);
        uint64_t aL1TensorSize = alignKaValue * alignMValue * args_.aDtypeSize; // a全载数据量
        uint64_t bL1TensorSize = runInfo_.baseN * runInfo_.baseK * runInfo_.stepKb *
                                 args_.bDtypeSize; // stepN即buffer数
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
        // GM 中相邻 batch 的步长按实际元素数计算，L1 的对齐补齐不计入。
        data->residentBatchStride = args_.mValue * args_.kValue;
        data->matMulTilingData.rowStride = args_.isATrans ? 1 : args_.kValue;
        // 驻留侧由 L1 复用，双侧绕过 L2 可降低这批用例的整体搬移耗时。
        data->matMulTilingData.l2CacheDisable = L2CacheMode::ALL_L2_CACHE_DISABLE;
    }
    return status;
}
} // namespace batch_matmul_v3_advanced
} // namespace optiling
