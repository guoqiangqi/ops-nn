/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file max_pool_v3_grad_nhwc_tiling.cpp
 * \brief MaxPoolV3Grad NHWC 快速通道 tiling 实现
 *        (参考 pool3d_grad_ndhwc_small_kernel_tiling.cpp + max_pool3d_grad_ndhwc_small_kernel_tiling.cpp,
 *         去除 D 轴; 三分支: 大C / 小C小kernel / 小C大kernel)
 */

#include "error_util.h"
#include "max_pool_v3_grad_tiling.h"

namespace optiling {

// FLOAT32_SIZE / DOUBLE_BUFFER / KERNEL_OFFSET 由 max_pool_v3_grad_tiling_base.h 统一提供，
// 此处不再重复定义，避免同一命名空间下的重定义冲突。
static constexpr int64_t FLOAT16_SIZE = 2;
static constexpr int64_t BATCH_LIMIT = 256;
static constexpr int64_t MAX_INPUT_ELEMENTS = std::numeric_limits<uint16_t>::max();
static constexpr int64_t UB_RESERVED_SIZE = 5120;
static constexpr int64_t CACHE_LINE_SIZE = 128;

// ==================== InitializationVars ====================

void MaxPoolV3GradNHWCTilingImpl::InitializationVars(gert::TilingContext* context, int64_t ubSize, int64_t coreNum)
{
    baseData.vRegSize = Ops::Base::GetVRegSize(context);
    baseData.ubBlockSize = Ops::Base::GetUbBlockSize(context);
    baseData.inputBytes = ge::GetSizeByDataType(inputData->inputDtype);
    baseData.indexBytes = INT32_SIZE;
    baseData.availableUb = ubSize - UB_RESERVED_SIZE;
    baseData.totalCoreNum = coreNum;
    baseData.coreUsedForBestPerformance = baseData.totalCoreNum;

    int64_t oneBlockNumT1 = baseData.ubBlockSize / baseData.inputBytes;
    int64_t oneBlockNumT2 = baseData.ubBlockSize / baseData.indexBytes;
    baseData.maxDataNumInOneBlock = std::max(oneBlockNumT1, oneBlockNumT2);
    baseData.proDataNumInOneBeat = baseData.vRegSize / std::max(baseData.inputBytes, baseData.indexBytes);
    baseData.moveDataNumCacheLine = CACHE_LINE_SIZE / baseData.inputBytes;

    baseData.isPad = 0;
    if (inputData->padH != 0 || inputData->padW != 0 || inputData->padHBack != 0 || inputData->padWBack != 0) {
        baseData.isPad = 1;
    }

    baseData.hProBatchSize = 1;
    if (inputData->hKernel > inputData->hStride) {
        baseData.hProBatchSize = Ops::Base::CeilDiv(inputData->hKernel, inputData->hStride);
    }
    baseData.wProBatchSize = 1;
    if (inputData->wKernel > inputData->wStride) {
        baseData.wProBatchSize = Ops::Base::CeilDiv(inputData->wKernel, inputData->wStride);
    }

    baseData.isOverlap = 0;
    if (baseData.hProBatchSize != 1 || baseData.wProBatchSize != 1) {
        baseData.isOverlap = 1;
    }
}

// ==================== 核数/UB 判定 ====================

bool MaxPoolV3GradNHWCTilingImpl::IsMeetTargetCoreNum() const
{
    int64_t wOuter = Ops::Base::CeilDiv(inputData->wX, splitData.wOutputInner);
    int64_t hOuter = Ops::Base::CeilDiv(inputData->hX, splitData.hOutputInner);
    int64_t nOuter = Ops::Base::CeilDiv(inputData->nX, splitData.nOutputInner);
    int64_t cOuter = Ops::Base::CeilDiv(inputData->cX, splitData.cOutputInner);
    return wOuter * hOuter * nOuter * cOuter >= baseData.coreUsedForBestPerformance;
}

// ==================== TrySplit 系列 ====================

bool MaxPoolV3GradNHWCTilingImpl::TrySplitN()
{
    splitData.wOutputInner = inputData->wX;
    splitData.hOutputInner = inputData->hX;
    splitData.cOutputInner = inputData->cX;

    splitData.nOutputInner = Ops::Base::CeilDiv(inputData->nX, baseData.coreUsedForBestPerformance);
    if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
        return true;
    }

    splitData.nOutputInner = 1;
    if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
        int64_t left = 1;
        int64_t right = inputData->nX;
        int64_t bestSplit = 1;
        while (left <= right) {
            int64_t mid = left + (right - left) / 2;
            splitData.nOutputInner = mid;
            if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
                bestSplit = mid;
                left = mid + 1;
            } else {
                right = mid - 1;
            }
        }
        splitData.nOutputInner = bestSplit;
        return true;
    }
    return false;
}

bool MaxPoolV3GradNHWCTilingImpl::TrySplitAlignH()
{
    splitData.nOutputInner = 1;
    splitData.wOutputInner = inputData->wX;
    splitData.cOutputInner = inputData->cX;

    splitData.hOutputInner = inputData->hStride;
    int64_t halfInput = inputData->hX / 2;
    if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
        int64_t left = 1;
        int64_t right = Ops::Base::CeilDiv(halfInput, inputData->hStride);
        int64_t bestSplit = 1;
        while (left <= right) {
            int64_t mid = left + (right - left) / 2;
            splitData.hOutputInner = mid * inputData->hStride;
            if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
                bestSplit = mid;
                left = mid + 1;
            } else {
                right = mid - 1;
            }
        }
        splitData.hOutputInner = bestSplit * inputData->hStride;
        return true;
    }
    return false;
}

bool MaxPoolV3GradNHWCTilingImpl::TrySplitAlignW()
{
    splitData.nOutputInner = 1;
    splitData.hOutputInner = inputData->hX;
    splitData.cOutputInner = inputData->cX;

    splitData.wOutputInner = inputData->wStride;
    int64_t halfInput = inputData->wX / 2;
    if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
        int64_t left = 1;
        int64_t right = Ops::Base::CeilDiv(halfInput, inputData->wStride);
        int64_t bestSplit = 1;
        while (left <= right) {
            int64_t mid = left + (right - left) / 2;
            splitData.wOutputInner = mid * inputData->wStride;
            if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
                bestSplit = mid;
                left = mid + 1;
            } else {
                right = mid - 1;
            }
        }
        splitData.wOutputInner = bestSplit * inputData->wStride;
        return true;
    }
    return false;
}

bool MaxPoolV3GradNHWCTilingImpl::TrySplitAlignC()
{
    splitData.nOutputInner = 1;
    splitData.hOutputInner = inputData->hStride;
    splitData.wOutputInner = inputData->wStride;

    int64_t tmpCAligned = (inputData->cX < baseData.moveDataNumCacheLine) ? inputData->cX :
                                                                            baseData.moveDataNumCacheLine;
    splitData.cOutputInner = tmpCAligned;
    if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
        int64_t left = 1;
        int64_t right = Ops::Base::CeilDiv(inputData->cX / 2, baseData.moveDataNumCacheLine);
        // 入口 tmpCAligned 已通过校验; 二分无成功候选时必须保留该值, 不可无条件回写
        // bestSplit(默认 1)*moveDataNumCacheLine, 否则 cX < moveDataNumCacheLine 时会下发
        // 未通过校验的超额预留(cInner 被抬到超过 cX, 接近 UB 上限时越界)
        int64_t bestCInner = tmpCAligned;
        while (left <= right) {
            int64_t mid = left + (right - left) / 2;
            splitData.cOutputInner = mid * baseData.moveDataNumCacheLine;
            if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
                bestCInner = splitData.cOutputInner;
                left = mid + 1;
            } else {
                right = mid - 1;
            }
        }
        splitData.cOutputInner = bestCInner;
        if (splitData.cOutputInner > baseData.proDataNumInOneBeat) {
            splitData.cOutputInner = baseData.proDataNumInOneBeat;
        }
        return true;
    }
    return false;
}

void MaxPoolV3GradNHWCTilingImpl::DynamicAdjustmentHW()
{
    if (splitData.hOutputInner != 1) {
        splitData.hOutputOuter++;
        splitData.hOutputInner = Ops::Base::CeilDiv(inputData->hX, splitData.hOutputOuter);
        return;
    }
    splitData.wOutputOuter++;
    splitData.wOutputInner = Ops::Base::CeilDiv(inputData->wX, splitData.wOutputOuter);
}

void MaxPoolV3GradNHWCTilingImpl::SplitUnalignHWC()
{
    splitData.nOutputInner = 1;
    if (baseData.isPad == 0 && baseData.isOverlap == 0) {
        splitData.hOutputInner = inputData->hStride;
        splitData.wOutputInner = inputData->wStride;
        int64_t tmpCAligned = (inputData->cX < baseData.moveDataNumCacheLine) ? inputData->cX :
                                                                                baseData.moveDataNumCacheLine;
        splitData.cOutputInner = tmpCAligned;
    } else {
        splitData.hOutputInner = inputData->hX;
        splitData.wOutputInner = inputData->wX;
        splitData.cOutputInner = inputData->cX;
    }

    splitData.wOutputOuter = Ops::Base::CeilDiv(inputData->wX, splitData.wOutputInner);
    splitData.hOutputOuter = Ops::Base::CeilDiv(inputData->hX, splitData.hOutputInner);

    while (splitData.hOutputInner != 1 || splitData.wOutputInner > baseData.proDataNumInOneBeat) {
        if (!IsMeetTargetCoreNum() || !IsMeetUBSize()) {
            DynamicAdjustmentHW();
        } else {
            break;
        }
    }

    // C 轴收缩先于 W 收缩: C 档位在当前(较大) W 下校验通过, 后续 W 只减不增, 校验结果保持有效。
    // 修复: 原实现先在残留 cInner(pad/overlap 分支为整轴 cX, 无 pad 分支为 moveDataNum 档)
    // 上校验, 通过后直接置 proDataNumInOneBeat, 校验态与下发态不一致(64 档缓冲可能大于校验档,
    // 接近 UB 上限时下发越界态); 二分全败时又无条件回写 64 档。改为对下发值本身校验:
    // 64 档通过则向上二分取更大档位; 64 档超限则回退 moveDataNum 档。
    if (inputData->cX <= baseData.proDataNumInOneBeat) {
        splitData.cOutputInner = inputData->cX;
    } else {
        splitData.cOutputInner = baseData.proDataNumInOneBeat;
        if (IsMeetUBSize()) {
            int64_t left = 1;
            int64_t right = Ops::Base::CeilDiv(inputData->cX / 2, baseData.proDataNumInOneBeat);
            int64_t bestCInner = baseData.proDataNumInOneBeat;
            while (left <= right) {
                int64_t mid = left + (right - left) / 2;
                splitData.cOutputInner = mid * baseData.proDataNumInOneBeat;
                if (IsMeetUBSize()) {
                    bestCInner = splitData.cOutputInner;
                    left = mid + 1;
                } else {
                    right = mid - 1;
                }
            }
            splitData.cOutputInner = bestCInner;
        } else {
            splitData.cOutputInner = std::min(inputData->cX, baseData.moveDataNumCacheLine);
            if (!IsMeetUBSize()) {
                // 防御: 理论不可达(最小 tile 下该档不劣于 IsCapable 校验域), 恢复 64 档交 W 收缩兜底
                splitData.cOutputInner = baseData.proDataNumInOneBeat;
            }
        }
    }

    // 修复: 原流程在 hInner==1 且 wInner<=proDataNumInOneBeat 时即结束, 不再校验 UB。
    // 大 kernel(如 kH=127, sH=1)场景 hIn=CeilDiv(kH,sH) 很大, 即使 hInner 已缩到 1,
    // argmax/grad 缓冲仍可能远超可用 UB 而被直接下发(板上 VEC_ERROR)。
    // 此处继续缩 W 直到 UB 满足或 W 到最小 tile; 到最小 tile 仍不满足时,
    // 最终态不劣于 IsCapable 已校验通过的最小 tile(cInner<=64 且 hInner/wInner 均已到 1)。
    while (!IsMeetUBSize() && splitData.wOutputInner > 1) {
        DynamicAdjustmentHW();
    }
}

void MaxPoolV3GradNHWCTilingImpl::SearchBestTiling()
{
    splitData.isCheckRange = 0;
    if (TrySplitN()) {
        return;
    }
    if (baseData.isPad == 0 && baseData.isOverlap == 0) {
        if (TrySplitAlignH()) {
            return;
        }
        if (TrySplitAlignW()) {
            return;
        }
        // bigK(窗口流式加载)与 TrySplitAlignC 的 H/W 双向 stride 网格切分组合,
        // 板上存在 kernel 侧挂死(AIC Task TIMEOUT, 单核正常/多核挂死, 见验证报告);
        // 收敛到 SplitUnalignHWC(checkRange=1, 板上已验证)兜底, 待 kernel 根因修复后放开
        if (splitData.isBigKernel != 1 && TrySplitAlignC()) {
            return;
        }
    }
    splitData.isCheckRange = 1;
    SplitUnalignHWC();
}

// ==================== DoUBTiling / DoBlockTiling ====================

void MaxPoolV3GradNHWCTilingImpl::DoUBTiling()
{
    SearchBestTiling();
    IsMeetUBSize();

    splitData.wOutputOuter = Ops::Base::CeilDiv(inputData->wX, splitData.wOutputInner);
    int64_t wTail = inputData->wX % splitData.wOutputInner;
    splitData.wOutputTail = (wTail == 0) ? splitData.wOutputInner : wTail;

    splitData.hOutputOuter = Ops::Base::CeilDiv(inputData->hX, splitData.hOutputInner);
    int64_t hTail = inputData->hX % splitData.hOutputInner;
    splitData.hOutputTail = (hTail == 0) ? splitData.hOutputInner : hTail;

    splitData.nOutputOuter = Ops::Base::CeilDiv(inputData->nX, splitData.nOutputInner);
    int64_t nTail = inputData->nX % splitData.nOutputInner;
    splitData.nOutputTail = (nTail == 0) ? splitData.nOutputInner : nTail;

    splitData.cOutputOuter = Ops::Base::CeilDiv(inputData->cX, splitData.cOutputInner);
    int64_t cTail = inputData->cX % splitData.cOutputInner;
    splitData.cOutputTail = (cTail == 0) ? splitData.cOutputInner : cTail;
}

void MaxPoolV3GradNHWCTilingImpl::DoBlockTiling()
{
    // inner 变化后 outer/tail 需同步重算, 保证 SearchOuterSingle 调整过程中多核分配自洽
    splitData.wOutputOuter = Ops::Base::CeilDiv(inputData->wX, splitData.wOutputInner);
    int64_t wTail = inputData->wX % splitData.wOutputInner;
    splitData.wOutputTail = (wTail == 0) ? splitData.wOutputInner : wTail;

    splitData.hOutputOuter = Ops::Base::CeilDiv(inputData->hX, splitData.hOutputInner);
    int64_t hTail = inputData->hX % splitData.hOutputInner;
    splitData.hOutputTail = (hTail == 0) ? splitData.hOutputInner : hTail;

    splitData.nOutputOuter = Ops::Base::CeilDiv(inputData->nX, splitData.nOutputInner);
    int64_t nTail = inputData->nX % splitData.nOutputInner;
    splitData.nOutputTail = (nTail == 0) ? splitData.nOutputInner : nTail;

    splitData.cOutputOuter = Ops::Base::CeilDiv(inputData->cX, splitData.cOutputInner);
    int64_t cTail = inputData->cX % splitData.cOutputInner;
    splitData.cOutputTail = (cTail == 0) ? splitData.cOutputInner : cTail;

    splitData.totalBaseBlockNum = splitData.nOutputOuter * splitData.cOutputOuter * splitData.hOutputOuter *
                                  splitData.wOutputOuter;
    splitData.normalCoreProcessNum = Ops::Base::CeilDiv(splitData.totalBaseBlockNum, baseData.totalCoreNum);
    splitData.usedCoreNum = Ops::Base::CeilDiv(splitData.totalBaseBlockNum, splitData.normalCoreProcessNum);
    splitData.tailCoreProcessNum = splitData.totalBaseBlockNum -
                                   splitData.normalCoreProcessNum * (splitData.usedCoreNum - 1);
}

// ==================== 多核调整 ====================

void MaxPoolV3GradNHWCTilingImpl::SearchOuterSingle(int64_t& inner, int64_t step)
{
    int64_t lastNormCoreProcessNum = splitData.normalCoreProcessNum;
    while (inner > step) {
        inner -= step;
        DoBlockTiling();
        int64_t newNormCoreProcessNum = splitData.normalCoreProcessNum;
        if (newNormCoreProcessNum > lastNormCoreProcessNum) {
            inner += step;
            DoBlockTiling();
            break;
        }
        lastNormCoreProcessNum = newNormCoreProcessNum;
    }
}

void MaxPoolV3GradNHWCTilingImpl::SearchOuterSingleAligned(int64_t& inner, int64_t stride, int64_t kernelSize)
{
    if (kernelSize == 1) {
        // 窗口为单点, 任意 tile 边界均不切割窗口
        SearchOuterSingle(inner, 1);
        return;
    }
    if (inner <= stride) {
        return;
    }
    if (inner % stride != 0) {
        // 整轴(TrySplitN/对齐路径的未切分轴)未按 stride 对齐: 先向下对齐到 stride 网格;
        // CeilDiv(totalBaseBlockNum, totalCoreNum) 跳升则回退, 该轴不可切
        int64_t originInner = inner;
        int64_t lastNormCoreProcessNum = splitData.normalCoreProcessNum;
        inner = inner / stride * stride;
        DoBlockTiling();
        if (splitData.normalCoreProcessNum > lastNormCoreProcessNum) {
            inner = originInner;
            DoBlockTiling();
            return;
        }
    }
    SearchOuterSingle(inner, stride);
}

void MaxPoolV3GradNHWCTilingImpl::AdjustInnerSplitForMultiCore()
{
    DoBlockTiling();
    if (splitData.usedCoreNum >= baseData.totalCoreNum) {
        return;
    }

    // N 轴(高轴): 各平面独立, 任意 inner 均安全
    SearchOuterSingle(splitData.nOutputInner, 1);
    if (splitData.usedCoreNum >= baseData.totalCoreNum) {
        DoBufferCalculate();
        return;
    }

    if (splitData.isCheckRange == 1) {
        // 非对齐兜底路径: kernel 侧 IS_CHECK_RANGE=1 逐 lane 过滤越界写, 任意 inner 安全
        SearchOuterSingle(splitData.hOutputInner, 1);
        if (splitData.usedCoreNum >= baseData.totalCoreNum) {
            DoBufferCalculate();
            return;
        }
        SearchOuterSingle(splitData.wOutputInner, 1);
    } else if (baseData.isPad == 0 && baseData.isOverlap == 0) {
        // 对齐/N 路径(isCheckRange=0): kernel 侧 scatter 无越界过滤,
        // H/W tile 边界必须保持在 stride 网格上(无 pad 无 overlap 时窗口不跨边界)
        SearchOuterSingleAligned(splitData.hOutputInner, inputData->hStride, inputData->hKernel);
        if (splitData.usedCoreNum >= baseData.totalCoreNum) {
            DoBufferCalculate();
            return;
        }
        SearchOuterSingleAligned(splitData.wOutputInner, inputData->wStride, inputData->wKernel);
    }
    // isCheckRange=0 且有 pad/overlap 的 N 路径: H/W 为整轴(单 tile), 切分会产生跨界窗口,
    // 仅调整 N 轴
    DoBufferCalculate();
}

// ==================== DoBufferCalculate (三分支 buffer 口径) ====================

void MaxPoolV3GradNHWCTilingImpl::DoBufferCalculate()
{
    int64_t hInputInner = Ops::Base::CeilDiv(splitData.hOutputInner + inputData->hKernel - KERNEL_OFFSET,
                                             inputData->hStride);
    int64_t wInputInner = Ops::Base::CeilDiv(splitData.wOutputInner + inputData->wKernel - KERNEL_OFFSET,
                                             inputData->wStride);

    int64_t cAligned = Ops::Base::CeilAlign(splitData.cOutputInner, baseData.maxDataNumInOneBlock);

    splitData.gradBufferSize = splitData.nOutputInner * hInputInner * wInputInner * cAligned * baseData.inputBytes;
    splitData.outputBufferSize = splitData.nOutputInner * splitData.hOutputInner * splitData.wOutputInner * cAligned *
                                 std::max(FLOAT32_SIZE, baseData.inputBytes);
    splitData.argmaxBufferSize = splitData.nOutputInner * splitData.cOutputInner * hInputInner * wInputInner *
                                 baseData.indexBytes;

    if (splitData.isBigKernel == 1) {
        // 小C大kernel: 前向窗口流式加载, 输入缓冲可小于整窗, merge 缓冲缓存当前最大值
        const int64_t kv = inputData->hKernel * inputData->wKernel;
        const int64_t mergeSize = cAligned * baseData.inputBytes;
        const int64_t fullWindowBytes = kv * cAligned * baseData.inputBytes;
        const int64_t minInput = cAligned * baseData.inputBytes;
        const int64_t forwardInputAvailableBytes = std::max<int64_t>(
            0, (baseData.availableUb - splitData.argmaxBufferSize - mergeSize) / DOUBLE_BUFFER);
        const int64_t maxLoadBytes = std::max<int64_t>(minInput, forwardInputAvailableBytes);
        splitData.inputBufferSize = std::min(fullWindowBytes, maxLoadBytes);
        const int64_t forwardSize = splitData.inputBufferSize * DOUBLE_BUFFER + mergeSize;
        const int64_t backwardSize = splitData.gradBufferSize + splitData.outputBufferSize;
        const int64_t sharedSize = (forwardSize > backwardSize) ? forwardSize : backwardSize;
        splitData.totalBufferSize = splitData.argmaxBufferSize + sharedSize;
        return;
    }

    // 小C小kernel(含大C分支): 输入缓冲装载完整 tile 的重叠外扩窗
    int64_t hInExpect = splitData.hOutputInner + (inputData->hKernel - KERNEL_OFFSET) * DOUBLE_BUFFER;
    int64_t wInExpect = splitData.wOutputInner + (inputData->wKernel - KERNEL_OFFSET) * DOUBLE_BUFFER;
    splitData.inputBufferSize = splitData.nOutputInner * hInExpect * wInExpect * cAligned * baseData.inputBytes;

    int64_t calcSize = baseData.isPad ? splitData.inputBufferSize : 0;
    int64_t forwardSize = splitData.inputBufferSize * DOUBLE_BUFFER + calcSize;
    int64_t backwardSize = splitData.gradBufferSize * DOUBLE_BUFFER + splitData.outputBufferSize * DOUBLE_BUFFER;
    int64_t sharedSize = (forwardSize > backwardSize) ? forwardSize : backwardSize;
    splitData.totalBufferSize = splitData.argmaxBufferSize + sharedSize;
}

bool MaxPoolV3GradNHWCTilingImpl::IsMeetUBSize()
{
    DoBufferCalculate();
    if (baseData.inputBytes <= FLOAT16_SIZE) {
        return splitData.totalBufferSize <= baseData.availableUb &&
               splitData.inputBufferSize <= MAX_INPUT_ELEMENTS * baseData.inputBytes &&
               splitData.gradBufferSize <= MAX_INPUT_ELEMENTS * baseData.inputBytes;
    }
    return splitData.totalBufferSize <= baseData.availableUb;
}

// ==================== SetTilingData ====================

void MaxPoolV3GradNHWCTilingImpl::SetTilingData(gert::TilingContext* context)
{
    MaxPoolV3GradNHWCTilingData* tilingData = context->GetTilingData<MaxPoolV3GradNHWCTilingData>();

    tilingData->base.hArgmax = inputData->hGrad;
    tilingData->base.wArgmax = inputData->wGrad;
    tilingData->base.hOutput = inputData->hX;
    tilingData->base.wOutput = inputData->wX;
    tilingData->base.hKernel = inputData->hKernel;
    tilingData->base.wKernel = inputData->wKernel;
    tilingData->base.hStride = inputData->hStride;
    tilingData->base.wStride = inputData->wStride;
    tilingData->base.padH = inputData->padH;
    tilingData->base.padW = inputData->padW;
    tilingData->base.padHBack = inputData->padHBack;
    tilingData->base.padWBack = inputData->padWBack;

    tilingData->base.highAxisInner = splitData.nOutputInner;
    tilingData->base.highAxisTail = splitData.nOutputTail;
    tilingData->base.highAxisOuter = splitData.nOutputOuter;
    tilingData->base.hOutputInner = splitData.hOutputInner;
    tilingData->base.hOutputTail = splitData.hOutputTail;
    tilingData->base.hOutputOuter = splitData.hOutputOuter;
    tilingData->base.wOutputInner = splitData.wOutputInner;
    tilingData->base.wOutputTail = splitData.wOutputTail;
    tilingData->base.wOutputOuter = splitData.wOutputOuter;
    tilingData->base.normalCoreProcessNum = splitData.normalCoreProcessNum;
    tilingData->base.tailCoreProcessNum = splitData.tailCoreProcessNum;
    tilingData->base.usedCoreNum = splitData.usedCoreNum;
    tilingData->base.inputBufferSize = splitData.inputBufferSize;
    tilingData->base.outputBufferSize = splitData.outputBufferSize;
    tilingData->base.gradBufferSize = splitData.gradBufferSize;
    tilingData->base.argmaxBufferSize = splitData.argmaxBufferSize;
    tilingData->base.hProBatchSize = baseData.hProBatchSize;
    tilingData->base.wProBatchSize = baseData.wProBatchSize;
    tilingData->base.isBigKernel = splitData.isBigKernel;

    tilingData->cDim = inputData->cX;
    tilingData->cOutputInner = splitData.cOutputInner;
    tilingData->cOutputTail = splitData.cOutputTail;
    tilingData->cOutputOuter = splitData.cOutputOuter;
    tilingData->isBigKernel = splitData.isBigKernel;
}

// ==================== DoOpTiling / PostTiling ====================

ge::graphStatus MaxPoolV3GradNHWCTilingImpl::DoOpTiling(gert::TilingContext* context)
{
    DoUBTiling();
    AdjustInnerSplitForMultiCore();
    DoBlockTiling(); // 安全冗余, 确保最终 outer/tail 与多核分配一致
    SetTilingData(context);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPoolV3GradNHWCTilingImpl::PostTiling(gert::TilingContext* context, uint64_t key)
{
    context->SetTilingKey(key);
    context->SetBlockDim(static_cast<uint32_t>(splitData.usedCoreNum));
    return ge::GRAPH_SUCCESS;
}

// ==================== NHWC 模板 ====================

ge::graphStatus MaxPoolV3GradNHWCSmallKernelTiling::GetShapeAttrsInfo()
{
    auto ret = MaxPoolV3GradTilingBase::GetShapeAttrsInfo();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    nhwcInputData.nX = inputData.nX;
    nhwcInputData.cX = inputData.cX;
    nhwcInputData.hX = inputData.hX;
    nhwcInputData.wX = inputData.wX;
    nhwcInputData.nGrad = inputData.nGrad;
    nhwcInputData.cGrad = inputData.cGrad;
    nhwcInputData.hGrad = inputData.hGrad;
    nhwcInputData.wGrad = inputData.wGrad;
    nhwcInputData.hKernel = inputData.hKernel;
    nhwcInputData.wKernel = inputData.wKernel;
    nhwcInputData.hStride = inputData.hStride;
    nhwcInputData.wStride = inputData.wStride;
    nhwcInputData.padH = inputData.hPad;
    nhwcInputData.padW = inputData.wPad;
    nhwcInputData.padHBack = padBottom_;
    nhwcInputData.padWBack = padRight_;
    nhwcInputData.ceilMode = inputData.ceilMode;
    nhwcInputData.gradShapeSize = inputData.gradShapeSize;
    nhwcInputData.inputDataCount = totalInputElements_;
    nhwcInputData.inputDtype = inputData.inputDtype;
    nhwcInputData.inputFormat = inputData.inputFormat;
    return ge::GRAPH_SUCCESS;
}

bool MaxPoolV3GradNHWCSmallKernelTiling::IsCapable()
{
    if (nhwcInputData.inputFormat != ge::Format::FORMAT_NHWC) {
        OP_LOGW("IsCapable", "inputFormat invalid, expected NHWC");
        return false;
    }

    if (nhwcInputData.inputDtype != ge::DT_FLOAT && nhwcInputData.inputDtype != ge::DT_FLOAT16 &&
        nhwcInputData.inputDtype != ge::DT_BF16 && nhwcInputData.inputDtype != ge::DT_INT8 &&
        nhwcInputData.inputDtype != ge::DT_UINT8 && nhwcInputData.inputDtype != ge::DT_INT16 &&
        nhwcInputData.inputDtype != ge::DT_UINT16 && nhwcInputData.inputDtype != ge::DT_INT32 &&
        nhwcInputData.inputDtype != ge::DT_INT64) {
        OP_LOGI("IsCapable", "dtype %d not supported by nhwc fast path",
                static_cast<int32_t>(nhwcInputData.inputDtype));
        return false;
    }

    // 空间/批次维度必须非空, 空场景由 SIMT 兜底
    if (nhwcInputData.nX <= 0 || nhwcInputData.cX <= 0 || nhwcInputData.hX <= 0 || nhwcInputData.wX <= 0 ||
        nhwcInputData.hGrad <= 0 || nhwcInputData.wGrad <= 0) {
        OP_LOGI("IsCapable", "empty dimension, fallback to simt");
        return false;
    }

    if (nhwcInputData.inputDataCount > MAX_INT32) {
        OP_LOGI("IsCapable", "inputDataCount:%ld exceeds int32, fast div not supported", nhwcInputData.inputDataCount);
        return false;
    }

    int64_t kv = nhwcInputData.hKernel * nhwcInputData.wKernel;

    nhwcBase.InitializationVars(context_, ubSize_, coreNum_);

    int64_t batchSize = nhwcBase.GetBaseData().hProBatchSize * nhwcBase.GetBaseData().wProBatchSize;
    if (batchSize >= BATCH_LIMIT) {
        OP_LOGI("IsCapable", "batch size too large: %ld", batchSize);
        return false;
    }

    auto& split = nhwcBase.GetSplitData();
    split.isBigKernel = (kv >= KSIZE_THRESHOLD) ? 1 : 0;

    split.nOutputInner = 1;
    split.hOutputInner = 1;
    split.wOutputInner = (split.isBigKernel == 1) ?
                             1 :
                             std::min(nhwcInputData.wX, nhwcBase.GetBaseData().proDataNumInOneBeat);
    split.cOutputInner = std::min(nhwcInputData.cX, nhwcBase.GetBaseData().proDataNumInOneBeat);

    nhwcBase.DoBufferCalculate();
    return split.totalBufferSize <= nhwcBase.GetBaseData().availableUb;
}

ge::graphStatus MaxPoolV3GradNHWCSmallKernelTiling::DoOpTiling()
{
    nhwcBase.DoOpTiling(context_);
    isCheckRange_ = nhwcBase.GetSplitData().isCheckRange;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPoolV3GradNHWCSmallKernelTiling::GetWorkspaceSize()
{
    size_t* workspaceSizes = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaceSizes);
    workspaceSizes[0] = 0;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPoolV3GradNHWCSmallKernelTiling::PostTiling()
{
    return nhwcBase.PostTiling(context_, GetTilingKey());
}

uint64_t MaxPoolV3GradNHWCSmallKernelTiling::GetTilingKey() const
{
    uint32_t kernelMode = TPL_NHWC_KERNEL;
    uint32_t format = TPL_NHWC_FORMAT;
    uint32_t indicesDtype = TPL_INT32;
    uint32_t isCheckRange = static_cast<uint32_t>(isCheckRange_);
    return GET_TPL_TILING_KEY(kernelMode, format, indicesDtype, isCheckRange);
}

REGISTER_OPS_TILING_TEMPLATE(MaxPoolV3Grad, MaxPoolV3GradNHWCSmallKernelTiling, 2);

} // namespace optiling
