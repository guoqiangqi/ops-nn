/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef HUBER_LOSS_TILING_PLAN_H_
#define HUBER_LOSS_TILING_PLAN_H_

#include <cstdint>

// 纯计算的 tiling 决策，不依赖 gert / platform：核数启发式、tile 求解、元素均分与
// workspace 估算集中于此，可被主机侧测试直接复用，避免 tiling 公式出现
// "真机一份、验证一份"的双实现漂移。
namespace huber_loss_host {

constexpr uint32_t kBlockSize = 32;      // 平台 block bytes
constexpr uint32_t kUbSafetyBytes = 512; // UB 预留安全余量
// GM 访存对齐粒度：官方明确 GM 地址 512B 对齐才能最大化带宽效率
// （programug/Ascendcopdevg/atlas_ascendc_best_practices_10_0014）。
// 核切分与 tile 长度都以此为粒度，使每次 GM 搬运的起始地址保持 512B 对齐。
constexpr uint32_t kGmAlignBytes = 512;
constexpr uint32_t kReduceFloatsPerCore = 8; // 每核跨核归约 float 槽位（32B 对齐）
// 910B3 上无参 SyncAll 硬同步仍需要 workspace 里的 sync region（与已合入 smooth_l1_loss_v2 一致：
// SYNC_WORKSPACE_REGION_NUM=2，每核 2×32B=64B）。此前第五轮按"文档说无参硬同步不需要 gmWorkspace"
// 删除 sync region 是错的——真机实测会死锁 1.28s。文档描述与 910B3 实现不符。
constexpr uint32_t kSyncWorkspaceRegionNum = 2;
// 归约缓冲四段：Kahan 累加器 / Kahan 补偿量 / 临时量 / 朴素累加器，每段 8 个 float（32B）。
// 第 4 段用于兜住非有限值：Kahan 补偿在遇到 Inf 时会退化为 NaN 并污染后续 tile
// （c = (Inf - accum) - Inf = NaN），而 PyTorch 对含 Inf 的求和给出 Inf。
// 故并行维护一路朴素累加，全部 tile 结束后逐槽择优。
constexpr uint32_t kReduceAccumBytes = 4 * 8 * sizeof(float);
constexpr uint32_t kScalarOutBytes = 32;       // 归约标量结果写回 GM 的 UB 中转缓冲
constexpr uint32_t kTileSplitNumNone = 4096;   // reduction=none 时每核算力估算基准
constexpr uint32_t kTileSplitNumReduce = 2048; // reduction!=0 时每核算力估算基准

struct TilingInput {
    uint64_t totalDataNum = 0;
    uint32_t elemBytes = 4;
    bool elemIsFloat32 = true;
    int32_t reduction = 1;
    uint64_t ubSize = 0;
    int64_t platformCoreNum = 1;
};

struct TilingPlan {
    bool valid = false;
    const char* error = nullptr;
    uint64_t coreNum = 1;
    uint64_t coreAlignElements = 1; // 核切分粒度（元素数），= 512B / elemBytes
    uint64_t tileDataNum = 0;
    uint64_t smallCoreDataNum = 0;
    uint64_t bigCoreDataNum = 0;
    uint64_t finalSmallTileNum = 0;
    uint64_t finalBigTileNum = 0;
    uint64_t smallTailDataNum = 0;
    uint64_t bigTailDataNum = 0;
    uint64_t tailBlockNum = 0;
    uint64_t usrWorkspaceBytes = 0;
};

// 核数启发式：reduction 路径的档位来自等梯度全排列调优（verify/tune_huber_params.py）。
inline uint64_t DecideCoreNum(const TilingInput& in)
{
    const uint64_t total = in.totalDataNum;
    const uint64_t split = (in.reduction == 0) ? kTileSplitNumNone : kTileSplitNumReduce;
    uint64_t coreNum = total / split;
    if (total % split != 0) {
        coreNum += 1;
    }

    if (in.reduction == 0) {
        if (total <= 128) {
            coreNum = 1;
        } else if (total <= 1024) {
            coreNum = 2;
        } else if (total <= 8192) {
            coreNum = 8;
        } else if (total <= 32768) {
            coreNum = 12;
        }
        // fp32 短 shape 降低并行度，避免切分开销。
        if (in.elemIsFloat32 && total <= 8192 && coreNum > 4) {
            coreNum = 4;
        }
    } else {
        if (total <= 1024) {
            coreNum = 1;
        } else if (total <= 8192) {
            coreNum = 8;
        } else if (total <= 32768) {
            coreNum = 16;
        } else if (total <= 131072) {
            coreNum = 32;
        } else if (total <= 524288) {
            coreNum = coreNum > 48 ? 48 : coreNum;
        }
    }

    if (coreNum == 0) {
        coreNum = 1;
    }
    // 核数不得超过 512B 对齐块的总数，避免切分出无数据的核。
    const uint64_t alignElements = kGmAlignBytes / in.elemBytes;
    if (total > 0 && alignElements > 0) {
        const uint64_t totalAlignedBlocks = (total + alignElements - 1) / alignElements;
        if (coreNum > totalAlignedBlocks) {
            coreNum = totalAlignedBlocks;
        }
    }
    const int64_t platformCoreNum = in.platformCoreNum;
    if (platformCoreNum > 0 && coreNum > static_cast<uint64_t>(platformCoreNum)) {
        coreNum = static_cast<uint64_t>(platformCoreNum);
    }
    return coreNum == 0 ? 1 : coreNum;
}

inline TilingPlan ResolveTiling(const TilingInput& in)
{
    TilingPlan plan;
    if (in.elemBytes == 0) {
        plan.error = "invalid element bytes";
        return plan;
    }
    if (in.reduction < 0 || in.reduction > 2) {
        plan.error = "invalid reduction";
        return plan;
    }

    plan.coreNum = DecideCoreNum(in);

    // 队列双缓冲：none 为 2 输入 + 1 输出（6T），reduce 仅 2 输入（4T）。
    // float 逐元素路径直接计算到输出缓冲（1 个 float 临时），upcast 与 reduce 路径需 2 个 float 临时。
    const uint64_t queueBytesPerElement = (in.reduction == 0) ? 6ULL * in.elemBytes : 4ULL * in.elemBytes;
    const uint64_t tmpFloatBytesPerElement = (in.elemIsFloat32 && in.reduction == 0) ? 1ULL * sizeof(float) :
                                                                                       2ULL * sizeof(float);
    const uint64_t bytesPerElement = queueBytesPerElement + tmpFloatBytesPerElement;
    const uint64_t reduceFixedBytes = (in.reduction == 0) ?
                                          0ULL :
                                          (kReduceAccumBytes + kScalarOutBytes +
                                           plan.coreNum * kReduceFloatsPerCore * sizeof(float) +
                                           // 软同步 SyncAll 的 ubWorkspace（UB 缓冲）：官方约束 ≥ 核数×32B。
                                           plan.coreNum * kBlockSize);
    const uint64_t reservedBytes = static_cast<uint64_t>(kUbSafetyBytes) + reduceFixedBytes;
    const uint64_t usableUb = (in.ubSize > reservedBytes) ? (in.ubSize - reservedBytes) : 0;
    const uint64_t alignElements = kGmAlignBytes / in.elemBytes;
    if (alignElements == 0) {
        plan.error = "element larger than the GM alignment granularity";
        return plan;
    }
    const uint64_t rawTile = usableUb / bytesPerElement;
    // tile 长度也按 512B 对齐，使每个 tile 的 GM 搬运起始地址保持 512B 对齐。
    plan.tileDataNum = (rawTile / alignElements) * alignElements;
    if (plan.tileDataNum == 0) {
        plan.error = "UB cannot hold one 512B-aligned tile";
        return plan;
    }

    // 按 512B 对齐块切分核数据：前 tailBlockNum 个核各多一个对齐块，
    // 最后一个有数据的核由 kernel 侧夹取到实际元素总数（尾块不足一个对齐块时）。
    const uint64_t total = in.totalDataNum;
    plan.coreAlignElements = alignElements;
    const uint64_t totalAlignedBlocks = (total + alignElements - 1) / alignElements;
    const uint64_t blocksPerCore = totalAlignedBlocks / plan.coreNum;
    plan.tailBlockNum = totalAlignedBlocks % plan.coreNum;
    plan.smallCoreDataNum = blocksPerCore * alignElements;
    plan.bigCoreDataNum = plan.smallCoreDataNum + (plan.tailBlockNum == 0 ? 0 : alignElements);
    plan.finalSmallTileNum = plan.smallCoreDataNum == 0 ?
                                 0 :
                                 (plan.smallCoreDataNum + plan.tileDataNum - 1) / plan.tileDataNum;
    plan.finalBigTileNum = plan.bigCoreDataNum == 0 ? 0 :
                                                      (plan.bigCoreDataNum + plan.tileDataNum - 1) / plan.tileDataNum;
    plan.smallTailDataNum = plan.smallCoreDataNum == 0 ?
                                0 :
                                plan.smallCoreDataNum - (plan.finalSmallTileNum - 1) * plan.tileDataNum;
    plan.bigTailDataNum = plan.bigCoreDataNum == 0 ?
                              0 :
                              plan.bigCoreDataNum - (plan.finalBigTileNum - 1) * plan.tileDataNum;

    // 覆盖性检查：各核跨度之和必须覆盖全部元素，且多出的部分不超过一个对齐块
    // （即只有最后一个有数据的核会被夹取）。
    const uint64_t spanSum = plan.tailBlockNum * plan.bigCoreDataNum +
                             (plan.coreNum - plan.tailBlockNum) * plan.smallCoreDataNum;
    if (spanSum < total || spanSum - total >= alignElements) {
        plan.error = "core split does not cover the logical element count exactly once";
        return plan;
    }

    // SyncAll 软同步（SyncAll(gmWorkspace, ubWorkspace, usedCores)）：
    //   gmWorkspace = workspace 用户区开头的 sync region（每核 2×32B=64B，官方要求 ≥ 核数×32B）；
    //   ubWorkspace = 每核 UB 缓冲（官方要求 ≥ 核数×32B，见 kernel InitBuffer(syncUbBuf)）；
    //   归约槽在 sync region 之后。用户区布局：[sync region coreNum*64B][归约槽 coreNum*32B]。
    plan.usrWorkspaceBytes = (in.reduction == 0) ? 0 :
                                                   plan.coreNum * kBlockSize * kSyncWorkspaceRegionNum +
                                                       plan.coreNum * kReduceFloatsPerCore * sizeof(float);

    plan.valid = true;
    return plan;
}

} // namespace huber_loss_host

#endif // HUBER_LOSS_TILING_PLAN_H_
