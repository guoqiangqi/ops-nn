/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0 (the "License").
 */

/*!
 * \file sync_batch_norm_gather_stats_with_counts_tiling_data.h
 * \brief Tiling data structs for SyncBatchNormGatherStatsWithCounts
 */

#ifndef SYNC_BATCH_NORM_GATHER_STATS_WITH_COUNTS_TILING_DATA_H_
#define SYNC_BATCH_NORM_GATHER_STATS_WITH_COUNTS_TILING_DATA_H_

#include <cstdint>

// 二分累加缓存buffer大小, tiling和kernel共用
constexpr uint64_t SYNC_BN_GATHER_CACHE_BUF_SIZE = 16384;

struct SyncBatchNormGatherStatsWithCountsTilingDataNormal {
    int64_t r;                   // R轴总大小 (reduce轴)
    int64_t a;                   // A轴总大小 (非reduce轴)
    int64_t rUbFactor;           // R轴UB切分因子
    int64_t aUbFactor;           // A轴UB切分因子
    int64_t aUbFactorAlign;      // aUbFactor 对齐到blocksize, 以float元素个数计
    int64_t aBlkFactor;          // A轴多核切分因子
    int64_t preReduceUbSize;     // reduce前单路输入占用的UB大小(byte), blockSize对齐
    int64_t postReduceUbSize;    // reduce后单路输入/单路输出占用的UB大小(byte), blockSize对齐
    int64_t tmpBufUbSize;        // 中间计算buffer占用的UB大小(byte), blockSize对齐
    int64_t cacheBufUbSize;      // UB间二分累加缓存树大小(byte), 固定16KB
    float momentum;              // EMA动量系数
    float epsilon;               // 防零微小量
};

struct SyncBatchNormGatherStatsWithCountsTilingDataGroup {
    int64_t r;                   // R轴总大小 (reduce轴)
    int64_t a;                   // A轴总大小 (非reduce轴)
    int64_t rUbFactor;           // R轴UB切分因子
    int64_t aUbFactor;           // A轴UB切分因子 (group模板下也是A轴的多核切分因子)
    int64_t aUbFactorAlign;      // aUbFactor 对齐到blocksize, 以float元素个数计
    int64_t rBlkCnt;             // R轴用来开多核的个数
    int64_t rBlkFactor;          // R轴多核切分因子 (每个核处理的R轴元素数)
    int64_t preReduceUbSize;     // reduce前单路输入占用的UB大小(byte), blockSize对齐
    int64_t postReduceUbSize;    // reduce后单路输入/单路输出占用的UB大小(byte), blockSize对齐
    int64_t tmpBufUbSize;        // 中间计算buffer占用的UB大小(byte), blockSize对齐
    int64_t cacheBufUbSize;      // UB间二分累加缓存树大小(byte), 固定16KB
    float momentum;              // EMA动量系数
    float epsilon;               // 防零微小量
};

#endif  // SYNC_BATCH_NORM_GATHER_STATS_WITH_COUNTS_TILING_DATA_H_
