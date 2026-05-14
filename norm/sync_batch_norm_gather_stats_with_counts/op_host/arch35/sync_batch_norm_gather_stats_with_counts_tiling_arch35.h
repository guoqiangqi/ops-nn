/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */

/*!
 * \file sync_batch_norm_gather_stats_with_counts_tiling_arch35.h
 * \brief Tiling header for SyncBatchNormGatherStatsWithCounts on arch35
 */

#ifndef SYNC_BATCH_NORM_GATHER_STATS_WITH_COUNTS_TILING_ARCH35_H_
#define SYNC_BATCH_NORM_GATHER_STATS_WITH_COUNTS_TILING_ARCH35_H_

#include <cstdint>

namespace optiling {

constexpr int64_t kCacheBufUbSize = 16384; // 16KB binary accumulation cache
constexpr int64_t kDoubleBufferCnt = 2;
constexpr int64_t kMinUbCopySize = 2048; // 2KB minimum per UB copy
constexpr int64_t kCoreUsageThresholdDiv = 2; // coreNum_ / 2 threshold
constexpr int64_t kPreReduceInputNum = 4; // mean_all, inv_std_all, count_all, mean_broadcast
constexpr int64_t kPostReduceInputNum = 2; // count_sum, running_var
constexpr int64_t kOutputNum = 2; // invert_std, running_var_update
constexpr int64_t kTmpBufCount = 2; // temp buf for Phase A dual compute
constexpr int64_t kInputSizeFactor = kDoubleBufferCnt + 2; // DB inv_std_all + mean_all + mean_bc
constexpr int64_t kTmpSizeFactor = 2; // fp32 tmpBuf x 2
constexpr int64_t kOutputSizeFactor = 2; // 2 output buffers
constexpr int64_t kFp32Size = 4; // sizeof(float)
constexpr size_t kInputCountAllIndex = 2; // count_all is input[2]
constexpr size_t kInputMeanBcIndex = 3; // mean_broadcast is input[3]
constexpr size_t kInputCountSumIndex = 4; // count_sum is input[4]
constexpr size_t kInputRunningVarIndex = 5; // running_var is input[5]
constexpr size_t kMomentumAttrIndex = 0; // momentum attr index
constexpr size_t kEpsilonAttrIndex = 1; // epsilon attr index

struct PlatformInfo {
    uint64_t ubSize;
    int64_t coreNum;
    uint64_t blockSize;
    uint64_t cacheLineSize;
    uint64_t vectorSize;
};

struct ShapeAttrsInfo {
    int64_t r;
    int64_t a;
    int64_t dtypeSize;
    float momentum;
    float epsilon;
};

} // namespace optiling

#endif // SYNC_BATCH_NORM_GATHER_STATS_WITH_COUNTS_TILING_ARCH35_H_
