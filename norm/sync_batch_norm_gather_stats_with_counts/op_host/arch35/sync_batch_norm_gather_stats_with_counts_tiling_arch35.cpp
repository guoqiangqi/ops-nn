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
 * \file sync_batch_norm_gather_stats_with_counts_tiling_arch35.cpp
 * \brief SyncBatchNormGatherStatsWithCounts tiling 实现（arch35 / Ascend950）
 *
 * 设计依据：sync_batch_norm_design.md §十。
 *
 * 输入 shape：mean_all/invert_std_all/count_all/mean_broadcast 形为 (K, C) 或 (K, C, 1...)；
 *             count_sum/running_var 形为 (1, C) 或 (C,)。
 * Pattern 预处理（去 1 → 合轴 → 补 leading A → 补 ARA，见 [[reduce-normal-pattern-design]] §1.1）：
 *   - (K≥2, C≥2)：ARA (isTailR=0, axisNum=3)，多核切 C
 *   - (K≥2, C=1)：AR  (isTailR=1, axisNum=2)，单核处理
 *   - (K=1, C≥2)：去 1 删 K → 补 ARA 前置 [A=1, R=1] → ARA (isTailR=0, axisShape={1,1,C})
 *   - (K=1, C=1)：去 1 全删 → §1.1 步骤 1 "非空保留" 不变量保留 [A=1] → 补 ARA → ARA (isTailR=0, axisShape={1,1,1})
 * 即：除 (K≥2, C=1) 之外，所有 case 都收敛到 ARA。判定改用 isTailR = (axisNum % 2 == 0)。
 */

#include "sync_batch_norm_gather_stats_with_counts_tiling_arch35.h"

#include <algorithm>
#include <cstring>

#include "log/log.h"
#include "util/math_util.h"
#include "util/platform_util.h"
#include "op_host/tiling_util.h"
#include "norm/sync_batch_norm_gather_stats_with_counts/op_kernel/arch35/sync_batch_norm_gather_stats_with_counts_tiling_data.h"
#include "norm/sync_batch_norm_gather_stats_with_counts/op_kernel/arch35/sync_batch_norm_gather_stats_with_counts_tiling_key.h"

namespace optiling {

// ─────────────────────────── 常量 ───────────────────────────
namespace {
constexpr int32_t  kBlockSize           = 32;
constexpr int64_t  kCacheBufBytes       = 16 * 1024;          // 16KB 二分缓存树
constexpr int64_t  kMaxInnerAInitBytes  = 512;                // §6.1 atmp 字节上限
constexpr size_t   kInputMeanAll        = 0;
constexpr size_t   kInputInvertStdAll   = 1;
constexpr size_t   kInputCountAll       = 2;
constexpr size_t   kInputMeanBroadcast  = 3;
constexpr size_t   kInputCountSum       = 4;
constexpr size_t   kInputRunningVar     = 5;
constexpr size_t   kAttrMomentum        = 0;
constexpr size_t   kAttrEpsilon         = 1;

// 工作空间：normal 模板核间无依赖，workspace = 0
constexpr size_t   kWorkspaceSize       = 0;

template <typename T>
inline T CeilAlign(T v, T align) { return (v + align - 1) / align * align; }
template <typename T>
inline T FloorAlign(T v, T align) { return (v / align) * align; }
template <typename T>
inline T CeilDiv(T v, T d) { return (v + d - 1) / d; }
}  // namespace

// ─────────────────────────── 平台信息 ───────────────────────────
static ge::graphStatus GetPlatformInfo(gert::TilingContext* context,
                                       int64_t& coreNum, uint64_t& ubSize)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);

    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

// ─────────────────────────── shape / dtype 校验 ───────────────────────────
//
// 把 (K, C[, 1...]) 与 (1, C[, 1...]) / (C,) 都规范成 (K, C)。
// 校验：
//  - K ≥ 1（K=1 走 §3.1 ARA 路径的 R=1 子情形，由 §1.1 步骤 4 "补 ARA" 增广覆盖）
//  - 4 路 preIn shape 必须一致：(K, C)
//  - count_sum / running_var 末维必须 == C
//
static ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context,
                                         int64_t& K, int64_t& C,
                                         ge::DataType& dataType,
                                         float& momentum, float& epsilon)
{
    // 4 路 preIn shape：mean_all 是首个，按其推 K, C
    auto meanAllShape = context->GetInputShape(kInputMeanAll);
    OP_CHECK_NULL_WITH_CONTEXT(context, meanAllShape);
    const gert::Shape& s0 = meanAllShape->GetStorageShape();
    OP_CHECK_IF(s0.GetDimNum() < 2u,
                OP_LOGE(context, "mean_all must have >= 2 dims, got %zu", s0.GetDimNum()),
                return ge::GRAPH_FAILED);
    K = s0.GetDim(0);
    C = 1;
    for (size_t i = 1; i < s0.GetDimNum(); ++i) {
        C *= s0.GetDim(i);
    }
    OP_CHECK_IF(K < 1 || C < 1,
                OP_LOGE(context, "invalid K=%ld, C=%ld", static_cast<long>(K), static_cast<long>(C)),
                return ge::GRAPH_FAILED);

    // 同 shape 校验
    for (size_t idx : {kInputInvertStdAll, kInputCountAll, kInputMeanBroadcast}) {
        auto sh = context->GetInputShape(idx);
        OP_CHECK_NULL_WITH_CONTEXT(context, sh);
        int64_t kk = sh->GetStorageShape().GetDim(0);
        int64_t cc = 1;
        for (size_t i = 1; i < sh->GetStorageShape().GetDimNum(); ++i) {
            cc *= sh->GetStorageShape().GetDim(i);
        }
        OP_CHECK_IF(kk != K || cc != C,
                    OP_LOGE(context,
                            "preIn shape mismatch at idx %zu: got (K=%ld,C=%ld), expect (K=%ld,C=%ld)",
                            idx, static_cast<long>(kk), static_cast<long>(cc),
                            static_cast<long>(K), static_cast<long>(C)),
                    return ge::GRAPH_FAILED);
    }

    // count_sum / running_var：末维 == C
    for (size_t idx : {kInputCountSum, kInputRunningVar}) {
        auto sh = context->GetInputShape(idx);
        OP_CHECK_NULL_WITH_CONTEXT(context, sh);
        int64_t total = 1;
        for (size_t i = 0; i < sh->GetStorageShape().GetDimNum(); ++i) {
            total *= sh->GetStorageShape().GetDim(i);
        }
        OP_CHECK_IF(total != C,
                    OP_LOGE(context,
                            "count_sum/running_var total elems %ld != C %ld",
                            static_cast<long>(total), static_cast<long>(C)),
                    return ge::GRAPH_FAILED);
    }

    // dtype 校验（fp16/bf16/fp32）
    auto desc = context->GetInputDesc(kInputMeanAll);
    OP_CHECK_NULL_WITH_CONTEXT(context, desc);
    dataType = desc->GetDataType();
    const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16};
    OP_CHECK_IF(supportedDtype.count(dataType) == 0,
                OP_LOGE(context, "unsupported dtype %d", static_cast<int>(dataType)),
                return ge::GRAPH_FAILED);

    // attrs
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const float* momentumPtr = attrs->GetAttrPointer<float>(kAttrMomentum);
    const float* epsilonPtr  = attrs->GetAttrPointer<float>(kAttrEpsilon);
    momentum = momentumPtr ? *momentumPtr : 0.01f;
    epsilon  = epsilonPtr  ? *epsilonPtr  : 0.00001f;

    return ge::GRAPH_SUCCESS;
}

// ─────────────────────────── dtype → byte size ───────────────────────────
static int64_t DtypeBytes(ge::DataType dt)
{
    switch (dt) {
        case ge::DT_FLOAT:   return 4;
        case ge::DT_FLOAT16: return 2;
        case ge::DT_BF16:    return 2;
        default:             return 4;
    }
}

// ─────────────────────────── UB 切分（ARA 路径） ───────────────────────────
// 设计 §6.1 / §6.2 / §6.3：典型场景 aSplit 停在 LastA，再反解 rUbFactor，
// 若 R 全载则反过来扩 aUbFactor。
static void ComputeUbSplitARA(int64_t K, int64_t C, int64_t dtBytes, int64_t ubSize,
                               int64_t& aUbFactor, int64_t& aUbFactorAlign, int64_t& rUbFactor)
{
    const int64_t bsElem        = kBlockSize / dtBytes;    // fp32=8, fp16/bf16=16
    const int64_t maxAInitElems = kMaxInnerAInitBytes / dtBytes;
    const int64_t atmp          = std::min<int64_t>(C, maxAInitElems);

    aUbFactor      = std::min<int64_t>(atmp, C);
    aUbFactorAlign = CeilAlign<int64_t>(aUbFactor, bsElem);

    // 反解 r.i_max
    const int64_t bytesPerRElem = 4 * dtBytes + 8;            // 4 路 preIn (D_T) + 2 份 tmpBuf (fp32)
    const int64_t ubAvail       = static_cast<int64_t>(ubSize) - kCacheBufBytes
                                  - 2 * aUbFactorAlign * dtBytes;   // outBuf 2 路
    int64_t r_i_max = (ubAvail > 0 && aUbFactorAlign > 0)
                      ? (ubAvail / (aUbFactorAlign * bytesPerRElem))
                      : 0;
    if (r_i_max < 1) r_i_max = 1;
    rUbFactor = std::min<int64_t>(r_i_max, K);

    // R 全载 → 扩 A
    // §5.3 / §5.0.4：aNew 是预算反推的 aTotal = aUbFactorAlign × innerAProdAlign 上限
    //   （本算子 innerAProdAlign==1，aTotal == aUbFactorAlign）
    //   →  必须 FloorAlign 到 bsElem 边界，让 aUbFactorAlign ≤ aNew，预算才不破。
    //      若用 CeilAlign(aUbFactor, bsElem)，会把 aUbFactorAlign 推过 aNew，
    //      实际 UB 占用比预算多吃 (bsElem-1) × denom 字节直接溢出
    //      （典型踩坑：K=64,C=3200,fp32 → aNew=153, CeilAlign 到 160，超 9.25KB）。
    if (rUbFactor == K) {
        const int64_t aMaxCache = kCacheBufBytes / static_cast<int64_t>(sizeof(float));
        const int64_t denom     = K * bytesPerRElem + 2 * dtBytes;
        const int64_t aMaxUb    = denom > 0
                                  ? (static_cast<int64_t>(ubSize) - kCacheBufBytes) / denom
                                  : 0;
        int64_t aNew = std::min<int64_t>({aMaxCache, aMaxUb, C});
        // FloorAlign 到 bsElem 边界（向下取，预算硬要求）
        int64_t aNewAlign = FloorAlign<int64_t>(aNew, bsElem);
        if (aNewAlign == 0) {
            // UB 不够装最小 1 个 block —— 守住原 aUbFactor 不扩
            return;
        }
        // aUbFactor 是逻辑值（≤ aUbFactorAlign 且 ≤ C）
        const int64_t aUbFactorNew      = std::min<int64_t>(aNewAlign, C);
        const int64_t aUbFactorAlignNew = aNewAlign;   // 已对齐
        if (aUbFactorNew > aUbFactor) {
            aUbFactor      = aUbFactorNew;
            aUbFactorAlign = aUbFactorAlignNew;
        }
    }
}

// ─────────────────────────── UB 切分（AR 路径，C=1） ───────────────────────────
// 设计 §6.5：aUbFactor = 1，rUbFactor 反解后视 R 全载 / partial 决定 FloorAlign
static ge::graphStatus ComputeUbSplitAR(gert::TilingContext* context,
                                         int64_t K, int64_t dtBytes, int64_t ubSize,
                                         int64_t& aUbFactor, int64_t& aUbFactorAlign,
                                         int64_t& rUbFactor)
{
    const int64_t bsElem = kBlockSize / dtBytes;

    aUbFactor      = 1;
    aUbFactorAlign = 1;

    const int64_t bytesPerRElem = 4 * dtBytes + 8;
    const int64_t ubAvail       = static_cast<int64_t>(ubSize) - kCacheBufBytes - 2 * dtBytes;
    int64_t r_i_max = (ubAvail > 0) ? (ubAvail / bytesPerRElem) : 0;
    if (r_i_max < 1) r_i_max = 1;
    const int64_t rUbFactorPre = std::min<int64_t>(r_i_max, K);

    if (rUbFactorPre < K) {
        // 切多 chunk → FloorAlign 让每 chunk burst 整 block
        rUbFactor = FloorAlign<int64_t>(rUbFactorPre, bsElem);
        OP_CHECK_IF(rUbFactor == 0,
                    OP_LOGE(context,
                            "AR path: K * sizeof(D_T) < blockSize, normal template not supported"),
                    return ge::GRAPH_FAILED);
    } else {
        rUbFactor = K;
    }
    return ge::GRAPH_SUCCESS;
}

// ─────────────────────────── 主 tiling 函数 ───────────────────────────
static ge::graphStatus SyncBatchNormGscTilingFunc(gert::TilingContext* context)
{
    // 1) 平台信息
    int64_t coreNum = 0;
    uint64_t ubSize = 0;
    OP_CHECK_IF(GetPlatformInfo(context, coreNum, ubSize) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo failed"), return ge::GRAPH_FAILED);

    // 2) shape / dtype / attrs
    int64_t K = 0, C = 0;
    ge::DataType dataType = ge::DT_FLOAT;
    float momentum = 0.0f, epsilon = 0.0f;
    OP_CHECK_IF(GetShapeAttrsInfo(context, K, C, dataType, momentum, epsilon) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetShapeAttrsInfo failed"), return ge::GRAPH_FAILED);

    // 3) §1.1 四步预处理（去 1 → 合轴 → 补 leading A → 补 ARA）
    //   针对 SBN (K, C) 2 维输入，闭式映射只有 2 个分支：
    //     - (K≥2, C=1)：去 1 删 C → [R=K] → 补 leading A → [A=1, R=K]               → AR  (axisNum=2)
    //     - 其余三种   ：统一收敛到 ARA (axisNum=3)
    //         (K≥2, C≥2)：去 1 不动 → 补 leading A → [A=1, R=K, A=C]
    //         (K=1, C≥2)：去 1 删 K → [A=C] → 补 ARA 前置 [A=1, R=1] → [A=1, R=1, A=C]
    //         (K=1, C=1)：去 1 全删 → §1.1 非空保留 [A=1] → 补 ARA → [A=1, R=1, A=1]
    int32_t axisNum = 0;
    int64_t axisShape0 = 1, axisShape1 = 1, axisShape2 = 1;
    int64_t axisStride0 = 0, axisStride1 = 0, axisStride2 = 0;
    if (C == 1 && K >= 2) {
        // AR
        axisNum     = 2;
        axisShape0  = 1;  axisShape1  = K;  axisShape2  = 1;        // axisShape[2] 占位未用
        axisStride0 = K;  axisStride1 = 1;  axisStride2 = 0;
    } else {
        // ARA (含 K=1 / (1,1) 全 1 情形)
        axisNum     = 3;
        axisShape0  = 1;       axisShape1  = K;  axisShape2  = C;
        axisStride0 = K * C;   axisStride1 = C;  axisStride2 = 1;
    }

    // 4) 由 axisNum 推 isTailR（[[reduce-normal-pattern-design]] §1.2）
    const bool isTailR = (axisNum % 2 == 0);

    // 5) 路径分发：分支体不再赋 axisNum/axisShape/axisStride
    const int64_t dtBytes = DtypeBytes(dataType);
    const int64_t bsElem  = kBlockSize / dtBytes;

    int64_t aUbFactor = 0, aUbFactorAlign = 0, rUbFactor = 0;
    int64_t aBlkFactor = 0, usedCoreNum = 0;
    int32_t aBlkSplitAxisIdx = 0;
    int32_t aSplitAxisIdx = 0;
    int32_t rSplitAxisIdx = 1;

    if (!isTailR) {
        // ARA：aSplit=2 (LastA, 即 C 维)，rSplit=1 (R 维)
        aBlkSplitAxisIdx = 2;
        aSplitAxisIdx    = 2;
        ComputeUbSplitARA(axisShape1, axisShape2, dtBytes, static_cast<int64_t>(ubSize),
                           aUbFactor, aUbFactorAlign, rUbFactor);

        // 多核切分（§7）：aBlkSplit == aSplit，每核至少装一次 UB
        aBlkFactor   = std::max<int64_t>(CeilDiv<int64_t>(axisShape2, coreNum), aUbFactor);
        usedCoreNum  = CeilDiv<int64_t>(axisShape2, aBlkFactor);
    } else {
        // AR
        aBlkSplitAxisIdx = 0;
        aSplitAxisIdx    = 0;
        OP_CHECK_IF(ComputeUbSplitAR(context, axisShape1, dtBytes, static_cast<int64_t>(ubSize),
                                       aUbFactor, aUbFactorAlign, rUbFactor) != ge::GRAPH_SUCCESS,
                    OP_LOGE(context, "ComputeUbSplitAR failed"), return ge::GRAPH_FAILED);
        aBlkFactor  = 1;
        usedCoreNum = 1;
    }
    if (usedCoreNum < 1) usedCoreNum = 1;
    (void)bsElem;

    // 5) 二分用：rLoopCntTotal
    const int64_t rLoopCntTotal = CeilDiv<int64_t>(K, rUbFactor);

    // 6) UB sizes（详见 §九）
    const int64_t preReduceUbSize  = CeilAlign<int64_t>(rUbFactor * aUbFactorAlign * dtBytes, kBlockSize);
    const int64_t postReduceUbSize = CeilAlign<int64_t>(aUbFactorAlign * dtBytes, kBlockSize);
    const int64_t tmpBufUbSize     = CeilAlign<int64_t>(
        rUbFactor * aUbFactorAlign * static_cast<int64_t>(sizeof(float)), kBlockSize);

    // 7) 写 TilingData
    auto tiling = context->GetTilingData<SyncBatchNormGatherStatsWithCountsTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(*tiling), 0, sizeof(*tiling)) != EOK,
                OP_LOGE(context, "memset tiling failed"), return ge::GRAPH_FAILED);

    tiling->axisNum         = axisNum;
    tiling->axisShape[0]    = axisShape0;
    tiling->axisShape[1]    = axisShape1;
    tiling->axisShape[2]    = axisShape2;
    tiling->axisStride[0]   = axisStride0;
    tiling->axisStride[1]   = axisStride1;
    tiling->axisStride[2]   = axisStride2;

    tiling->aBlkSplitAxisIdx = aBlkSplitAxisIdx;
    tiling->aBlkFactor       = aBlkFactor;
    tiling->usedCoreNum      = static_cast<int32_t>(usedCoreNum);

    tiling->aSplitAxisIdx    = aSplitAxisIdx;
    tiling->rSplitAxisIdx    = rSplitAxisIdx;
    tiling->aUbFactor        = aUbFactor;
    tiling->aUbFactorAlign   = aUbFactorAlign;
    tiling->rUbFactor        = rUbFactor;
    tiling->innerAProd       = 1;
    tiling->innerAProdAlign  = 1;
    tiling->innerRProd       = 1;
    tiling->innerRProdAlign  = 1;

    tiling->rLoopCntTotal    = rLoopCntTotal;
    tiling->preReduceUbSize  = preReduceUbSize;
    tiling->postReduceUbSize = postReduceUbSize;
    tiling->tmpBufUbSize     = tmpBufUbSize;
    tiling->cacheBufUbSize   = kCacheBufBytes;

    tiling->epsilon          = epsilon;
    tiling->momentum         = momentum;

    OP_LOGI(context, "tilingdata: axisNum:%d axisShape0:%ld axisShape1:%ld axisShape2:%ld axisStride0:%ld axisStride1:%ld axisStride2:%ld "
        "aBlkSplitAxisIdx:%d aBlkFactor:%ld usedCoreNum:%ld aSplitAxisIdx:%ld rSplitAxisIdx:%ld aUbFactor:%ld aUbFactorAlign:%ld "
        "rUbFactor:%ld rLoopCntTotal:%ld preReduceUbSize:%ld postReduceUbSize:%ld tmpBufUbSize:%ld kCacheBufBytes:%ld epsilon:%f momentum:%f"
        "isTailR:%d",
        axisNum, axisShape0, axisShape1, axisShape2, axisStride0, axisStride1, axisStride2,
        aBlkSplitAxisIdx, aBlkFactor, usedCoreNum, aSplitAxisIdx, rSplitAxisIdx, aUbFactor, aUbFactorAlign,
        rUbFactor, rLoopCntTotal, preReduceUbSize, postReduceUbSize, tmpBufUbSize, kCacheBufBytes, epsilon, momentum, isTailR);

    // 8) workspace
    size_t* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    workspace[0] = kWorkspaceSize;

    // 9) block dim + tiling key
    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));
    const uint64_t tilingKey = isTailR
        ? GET_TPL_TILING_KEY(SYNC_BN_GSC_TPL_IS_TAIL_R_1)
        : GET_TPL_TILING_KEY(SYNC_BN_GSC_TPL_IS_TAIL_R_0);
    context->SetTilingKey(tilingKey);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SyncBatchNormGscTilingParse([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SyncBatchNormGatherStatsWithCounts)
    .Tiling(SyncBatchNormGscTilingFunc)
    .TilingParse<SyncBatchNormGscCompileInfo>(SyncBatchNormGscTilingParse);

}  // namespace optiling
