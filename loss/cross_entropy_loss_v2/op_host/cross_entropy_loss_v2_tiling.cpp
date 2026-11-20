/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Copyright (c) 2026 CANN Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "cross_entropy_loss_v2_common.h"
#include "op_common/op_host/util/platform_util.h"
#include "util/math_util.h"
#include "../op_kernel/arch35/cross_entropy_loss_v2_tiling_key.h"
namespace optiling {
namespace CeLseForwardV2 {
constexpr uint32_t DIM_0 = 0;
constexpr uint32_t DIM_1 = 1;
constexpr uint32_t DIM_2 = 2;
constexpr int64_t CONST_3 = 3;   // loss smooth weight总共需要3块
constexpr int64_t CONST_64 = 64; // n方向处理固定一次是64个数
constexpr int64_t CONST_96 = 96; // clearUb大小，固定是3*8*4
constexpr uint32_t INPUT_DATA_IDX = 0;
constexpr uint32_t INPUT_TARGET_IDX = 1;
constexpr uint32_t INPUT_WEIGHT_IDX = 2;
constexpr uint32_t ATTR_REDUCTION_IDX = 0;
constexpr uint32_t ATTR_IGNORE_INDEX_IDX = 1;
constexpr uint32_t ATTR_LABEL_SMOOTHING_IDX = 2;

constexpr int64_t DEFAULT_IGNORE_INDEX = -100LL;
constexpr int64_t DTYPE_LEN_FP16 = 2;
constexpr int64_t DTYPE_LEN_FP32 = 4;
constexpr int64_t DTYPE_LEN_INT64 = 8;
constexpr uint64_t REDUCTION_NONE = 0;
constexpr uint64_t REDUCTION_MEAN = 1;
constexpr uint64_t REDUCTION_SUM = 2;
constexpr int64_t AR_DB_NUM = 2; // 需要开db且shape为AR的的ub数量
constexpr int64_t AR_NUM = 2;    // 不需要开db且shape为AR的的ub数量
constexpr int64_t A_NUM = 6;     // shape为A的的ub数量
constexpr int64_t SUM_NUM = 6;   // redution为sum和mean时所需要reduceSum的数量
constexpr int64_t DOUBLE_BUFFER_2 = 2;
constexpr int64_t DOUBLE_BUFFER_1 = 1;

struct BaseTilingData {
    int64_t realCoreNum;
    int64_t frontCoreNum;
    int64_t frontCoreNSize;
    int64_t nLoopTimesB;
    int64_t onceNSize;
    int64_t onceNAlign;
    int64_t nTailNumB;
    int64_t nLoopTimesT;
    int64_t nTailNumT;
    int64_t ignoreIndex;
    int64_t cLoopTimes;
    int64_t cOnceNum;
    int64_t cOnceNumTail;
    int64_t onceNSizeT;
    int64_t N;
    int64_t C;
    int64_t kTimesTail;
    int64_t kTimes;
    float labelSmoothing;
    float labelSmooth1;
    float labelSmoothC;
    int64_t cacheStart;
    int64_t db;
};

class ForwardTiling {
public:
    explicit ForwardTiling(gert::TilingContext* context) : context_(context) {}
    ge::graphStatus Run();

private:
    bool IsAllC();
    void ComputeAllC(int64_t aNum, int64_t perBlock, int64_t blockNum);
    int64_t CeilDiv(int64_t a, int64_t b) const;
    int64_t CalculateTail(int64_t a, int64_t b, int64_t c) const;
    int64_t CeilDivMul(int64_t a, int64_t b) const;
    void ComputeUbTiling(int64_t reserveUb, int64_t isWeightQue, int64_t isWeightUb, int64_t isCleanUb,
                         int64_t isSmoothUb);
    void ComputeNotAllC();
    gert::TilingContext* context_;
    BaseTilingData BaseTiling_{};
    int64_t blockSize = 32, dtypeX = 0, dtypeTarget = 0;
    uint64_t ubSize = 0, reduction = 0, isWeight = 0, labelS = 0;
};
int64_t findClosestPowerOfTwo(uint64_t a)
{
    int64_t k = 0;
    while (static_cast<bool>(a >>= 1ULL) && a != 0ULL) {
        k++;
    }
    return k;
}

int64_t countOnes(uint64_t num)
{
    if (num == static_cast<uint64_t>(0)) {
        return static_cast<int64_t>(0);
    }
    int64_t count = 0;
    while (num != 0ULL) {
        count += static_cast<int64_t>(num & 1ULL); // 检查最低位是否为1
        num >>= 1ULL;
    }
    return count - 1;
}

void ForwardTiling::ComputeAllC(int64_t aNum, int64_t perBlock, int64_t blockNum)
{
    BaseTiling_.cOnceNum = (BaseTiling_.C + perBlock - 1) / perBlock * perBlock;
    BaseTiling_.onceNSize = aNum > blockNum ? blockNum : aNum;
    BaseTiling_.nLoopTimesB = blockNum / BaseTiling_.onceNSize;
    BaseTiling_.nLoopTimesT = BaseTiling_.frontCoreNSize / BaseTiling_.onceNSize;
    auto nTailNumB = blockNum % BaseTiling_.onceNSize;
    BaseTiling_.nLoopTimesB = nTailNumB == 0 ? BaseTiling_.nLoopTimesB - 1 : BaseTiling_.nLoopTimesB;
    BaseTiling_.nTailNumB = nTailNumB == 0 ? BaseTiling_.onceNSize : nTailNumB;
    auto nTailNumT = BaseTiling_.frontCoreNSize % BaseTiling_.onceNSize;
    BaseTiling_.nLoopTimesT = nTailNumT == 0 ? BaseTiling_.nLoopTimesT - 1 : BaseTiling_.nLoopTimesT;
    BaseTiling_.nTailNumT = nTailNumT == 0 ? BaseTiling_.onceNSize : nTailNumT;
}

bool ForwardTiling::IsAllC()
{
    int64_t blockNum = Ops::Base::CeilDiv(BaseTiling_.N, BaseTiling_.realCoreNum);
    int64_t perBlock = blockSize / dtypeX;
    int64_t cAligned = (BaseTiling_.C + perBlock - 1) / perBlock * perBlock;
    int64_t allUbSize = static_cast<int64_t>(ubSize);
    int64_t allReduceUbSize = reduction == REDUCTION_NONE ? 0 : BaseTiling_.realCoreNum * CONST_3 * blockSize;
    int64_t arBuf_db2 = DOUBLE_BUFFER_2 * AR_DB_NUM * cAligned * dtypeX + AR_NUM * cAligned * DTYPE_LEN_FP32;
    int64_t aBuf_db2 = dtypeX + dtypeTarget + A_NUM * DTYPE_LEN_FP32;
    int64_t aNum_db2 = (allUbSize - cAligned * DTYPE_LEN_FP32 - SUM_NUM * blockSize - allReduceUbSize) /
                       (arBuf_db2 + aBuf_db2);
    auto shape = ge::Shape({aNum_db2, cAligned});
    uint32_t maxValue = 0;
    uint32_t minValue = 0;
    AscendC::GetReduceSumMaxMinTmpSize(shape, ge::DT_FLOAT, AscendC::ReducePattern::AR, true, false, maxValue,
                                       minValue);
    int64_t aNum_res = (allUbSize - static_cast<int64_t>(maxValue) - cAligned * DTYPE_LEN_FP32 - SUM_NUM * blockSize -
                        allReduceUbSize) /
                       (arBuf_db2 + aBuf_db2);
    OP_LOGI(context_,
            "blockNum:%ld, cAligned:%ld, allUbSize:%ld, aBuf_db2:%ld, aNum_db2:%ld, maxValue:%u, aNum_res:%ld",
            blockNum, cAligned, allUbSize, aBuf_db2, aNum_db2, maxValue, aNum_res);
    if (aNum_res < perBlock) {
        int64_t arBuf_db1 = DOUBLE_BUFFER_1 * AR_DB_NUM * cAligned * dtypeX + AR_NUM * cAligned * DTYPE_LEN_FP32;
        int64_t aBuf_db1 = dtypeX + dtypeTarget + A_NUM * DTYPE_LEN_FP32;
        int64_t aNum_db1 = (allUbSize - cAligned * DTYPE_LEN_FP32 - SUM_NUM * blockSize - allReduceUbSize) /
                           (arBuf_db1 + aBuf_db1);
        shape = ge::Shape({aNum_db1, cAligned});
        AscendC::GetReduceSumMaxMinTmpSize(shape, ge::DT_FLOAT, AscendC::ReducePattern::AR, true, false, maxValue,
                                           minValue);
        aNum_res = (allUbSize - static_cast<int64_t>(maxValue) - cAligned * DTYPE_LEN_FP32 - SUM_NUM * blockSize -
                    allReduceUbSize) /
                   (arBuf_db1 + aBuf_db1);
        OP_LOGI(context_,
                "blockNum:%ld, cAligned:%ld, allUbSize:%ld, aBuf_db1:%ld, aNum_db1:%ld, maxValue:%u, aNum_res:%ld",
                blockNum, cAligned, allUbSize, aBuf_db1, aNum_db1, maxValue, aNum_res);
        if (aNum_res < perBlock) {
            return false;
        } else {
            ComputeAllC(aNum_res, perBlock, blockNum);
            BaseTiling_.db = DOUBLE_BUFFER_1;
            return true;
        }
    } else {
        ComputeAllC(aNum_res, perBlock, blockNum);
        BaseTiling_.db = DOUBLE_BUFFER_2;
        return true;
    }
}

int64_t ForwardTiling::CeilDiv(int64_t a, int64_t b) const
{
    if (b == 0) {
        return b;
    }
    int64_t result = a / b;
    if (a % b == 0) {
        return result;
    } else {
        return result + 1;
    }
}

int64_t ForwardTiling::CalculateTail(int64_t a, int64_t b, int64_t c) const
{
    if (a % b == 0) {
        return 0;
    } else {
        return a - b * (c - 1);
    }
}

int64_t ForwardTiling::CeilDivMul(int64_t a, int64_t b) const { return ((a + b - 1) / b) * b; }

void ForwardTiling::ComputeUbTiling(int64_t reserveUb, int64_t isWeightQue, int64_t isWeightUb, int64_t isCleanUb,
                                    int64_t isSmoothUb)
{
    int64_t nUb = CONST_64 * DTYPE_LEN_FP32;
    int64_t needNub = reserveUb + nUb + isCleanUb * CONST_96 + isSmoothUb * nUb + isWeightUb * nUb +
                      CONST_64 * dtypeTarget;
    int64_t queUb = DTYPE_LEN_FP16 * dtypeX + isWeightQue * DTYPE_LEN_FP32 + DTYPE_LEN_FP32;
    int64_t cUbParams = queUb + DTYPE_LEN_FP32 + isSmoothUb * DTYPE_LEN_FP32;
    int64_t onceC = (static_cast<int64_t>(ubSize) - needNub) / cUbParams;
    int64_t oneBlock = blockSize / dtypeX;
    BaseTiling_.cOnceNum = (onceC / oneBlock) * oneBlock;
    // 此时计算下cacheUb，看是否够用，不够用需要重新计算下
    int64_t tailUb = static_cast<int64_t>(ubSize) - needNub - cUbParams * BaseTiling_.cOnceNum;

    BaseTiling_.cLoopTimes = CeilDiv(BaseTiling_.C, BaseTiling_.cOnceNum);

    int64_t log2k = findClosestPowerOfTwo(static_cast<uint64_t>(BaseTiling_.cLoopTimes));
    // 找到最近的整数n
    BaseTiling_.kTimes = static_cast<int64_t>(1ULL << log2k);
    BaseTiling_.kTimesTail = BaseTiling_.cLoopTimes - BaseTiling_.kTimes;
    int64_t result = (BaseTiling_.kTimes - 1) ^ (BaseTiling_.kTimes);
    BaseTiling_.cacheStart = countOnes(static_cast<uint64_t>(result));
    int64_t cacheUb = (BaseTiling_.cacheStart + 1) * DTYPE_LEN_INT64 * DTYPE_LEN_FP32;
    OP_LOGI(context_, "needNub is %ld, cUbParams is %ld, tailUb is %ld, cacheStart %ld", needNub, cUbParams, tailUb,
            BaseTiling_.cacheStart);
    while (cacheUb > tailUb) { // 这里注意，如果剩余ub不够cacheUb,那么上面的需要重新计算
        BaseTiling_.cOnceNum = BaseTiling_.cOnceNum - oneBlock;
        tailUb = static_cast<int64_t>(ubSize) - needNub - cUbParams * BaseTiling_.cOnceNum;

        BaseTiling_.cLoopTimes = CeilDiv(BaseTiling_.C, BaseTiling_.cOnceNum);
        log2k = findClosestPowerOfTwo(static_cast<uint64_t>(BaseTiling_.cLoopTimes));
        // 找到最近的整数n
        BaseTiling_.kTimes = static_cast<int64_t>(1ULL << log2k);
        BaseTiling_.kTimesTail = BaseTiling_.cLoopTimes - BaseTiling_.kTimes;
        result = (BaseTiling_.kTimes - 1) ^ (BaseTiling_.kTimes);
        BaseTiling_.cacheStart = countOnes(static_cast<uint64_t>(result));
        cacheUb = (BaseTiling_.cacheStart + 1) * DTYPE_LEN_INT64 * DTYPE_LEN_FP32;
        OP_LOGI(context_, "cOnceNum %ld, tailUb %ld, cacheStart %ld, cacheUb %ld", BaseTiling_.cOnceNum, tailUb,
                BaseTiling_.cacheStart, cacheUb);
    }
    BaseTiling_.cOnceNumTail = CalculateTail(BaseTiling_.C, BaseTiling_.cOnceNum, BaseTiling_.cLoopTimes);
}

void ForwardTiling::ComputeNotAllC()
{
    int64_t nFrontCore = BaseTiling_.frontCoreNSize + 1;
    int64_t nTailCore = BaseTiling_.frontCoreNSize;
    // 计算n方向的tiling参数
    BaseTiling_.onceNSize = nFrontCore >= CONST_64 ? CONST_64 : nFrontCore;
    BaseTiling_.onceNSizeT = nTailCore >= CONST_64 ? CONST_64 : nTailCore;
    BaseTiling_.nLoopTimesB = CeilDiv(nFrontCore, BaseTiling_.onceNSize);
    BaseTiling_.nTailNumB = CalculateTail(nFrontCore, BaseTiling_.onceNSize, BaseTiling_.nLoopTimesB);
    BaseTiling_.nLoopTimesT = CeilDiv(nTailCore, BaseTiling_.onceNSizeT);
    BaseTiling_.nTailNumT = CalculateTail(nTailCore, BaseTiling_.onceNSizeT, BaseTiling_.nLoopTimesT);
    // 计算C方向tiling参数
    int64_t reserveUb = CONST_64;
    int64_t isWeightQue = 0;
    int64_t isWeightUb = 0;
    int64_t isCleanUb = 0;
    int64_t isSmoothUb = 0;
    if (isWeight == REDUCTION_MEAN && (labelS != REDUCTION_NONE)) {
        isWeightQue = 1;
    }
    if ((isWeight == REDUCTION_MEAN) || (reduction == REDUCTION_MEAN && isWeight == REDUCTION_SUM)) {
        isWeightUb = 1;
    }
    if (labelS != REDUCTION_NONE) {
        isSmoothUb = 1;
    }
    if (reduction != REDUCTION_NONE) {
        isCleanUb = 1;
    }
    ComputeUbTiling(reserveUb, isWeightQue, isWeightUb, isCleanUb, isSmoothUb);
}

ge::graphStatus ForwardTiling::Run()
{
    using namespace CeLossV2;
    OP_CHECK_IF(CheckMatrix(context_, 0, 1) != ge::GRAPH_SUCCESS, OP_LOGE(context_, "invalid logits/target"),
                return ge::GRAPH_FAILED);
    OP_CHECK_NULL_WITH_CONTEXT(context_, context_->GetPlatformInfo());
    auto platform = platform_ascendc::PlatformAscendC(context_->GetPlatformInfo());
    const int64_t cores = platform.GetCoreNumAiv();
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    blockSize = Ops::Base::GetUbBlockSize(context_);
    OP_CHECK_IF(cores <= 0 || ubSize == 0 || blockSize <= 0, OP_LOGE(context_, "invalid platform resources"),
                return ge::GRAPH_FAILED);
    const auto& x = context_->GetInputShape(0)->GetStorageShape();
    BaseTiling_.N = x.GetDim(0);
    BaseTiling_.C = x.GetDim(1);
    OP_CHECK_IF(
        CheckVector(context_, 0, BaseTiling_.N, true, context_->GetInputDesc(0)->GetDataType()) != ge::GRAPH_SUCCESS ||
            CheckVector(context_, 1, BaseTiling_.N, true) != ge::GRAPH_SUCCESS,
        OP_LOGE(context_, "loss must match input dtype; lse must be FP32; both must be [N]"), return ge::GRAPH_FAILED);
    BaseTiling_.realCoreNum = BaseTiling_.N == 0 ? 1 : std::min(BaseTiling_.N, cores);
    BaseTiling_.frontCoreNSize = BaseTiling_.N / BaseTiling_.realCoreNum;
    BaseTiling_.frontCoreNum = BaseTiling_.N % BaseTiling_.realCoreNum;
    BaseTiling_.ignoreIndex = GetIgnore(context_->GetAttrs(), 0);
    BaseTiling_.labelSmooth1 = 1.0f;
    dtypeX = context_->GetInputDesc(0)->GetDataType() == ge::DT_FLOAT ? 4 : 2;
    dtypeTarget = context_->GetInputDesc(1)->GetDataType() == ge::DT_INT64 ? 8 : 4;
    uint64_t schedule = 1;
    if (BaseTiling_.N != 0) {
        if (IsAllC()) {
            schedule = 2;
        } else {
            schedule = 0;
            ComputeNotAllC();
        }
    }
    auto* out = context_->GetTilingData<CrossEntropyLossRegBaseTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context_, out);
    *out = {};
    out->realCoreNum = BaseTiling_.realCoreNum;
    out->frontCoreNum = BaseTiling_.frontCoreNum;
    out->frontCoreNSize = BaseTiling_.frontCoreNSize;
    out->onceNSize = BaseTiling_.onceNSize;
    out->onceNSizeT = BaseTiling_.onceNSizeT;
    out->nLoopTimesB = BaseTiling_.nLoopTimesB;
    out->nLoopTimesT = BaseTiling_.nLoopTimesT;
    out->nTailNumB = BaseTiling_.nTailNumB;
    out->nTailNumT = BaseTiling_.nTailNumT;
    out->ignoreIndex = BaseTiling_.ignoreIndex;
    out->cLoopTimes = BaseTiling_.cLoopTimes;
    out->cOnceNum = BaseTiling_.cOnceNum;
    out->cOnceNumTail = BaseTiling_.cOnceNumTail;
    out->C = BaseTiling_.C;
    out->kTimesTail = BaseTiling_.kTimesTail;
    out->kTimes = BaseTiling_.kTimes;
    out->cacheStart = BaseTiling_.cacheStart;
    out->db = BaseTiling_.db;
    out->labelSmooth1 = BaseTiling_.labelSmooth1;
    out->labelSmoothC = BaseTiling_.labelSmoothC;
    context_->SetBlockDim(out->realCoreNum);
    context_->SetScheduleMode(1);
    context_->SetTilingKey(schedule);
    auto* workspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspace);
    workspace[0] = platform.GetLibApiWorkSpaceSize();
    return ge::GRAPH_SUCCESS;
}
struct CeLseV2CompileInfo {};
static ge::graphStatus TilingForwardV2(gert::TilingContext* ctx) { return ForwardTiling(ctx).Run(); }
static ge::graphStatus ParseForwardV2(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
} // namespace CeLseForwardV2
IMPL_OP_OPTILING(CrossEntropyLossV2)
    .Tiling(CeLseForwardV2::TilingForwardV2)
    .TilingParse<CeLseForwardV2::CeLseV2CompileInfo>(CeLseForwardV2::ParseForwardV2);
} // namespace optiling
