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
 * \file max_pool_grad_nchw_big_kernel_tiling.cpp
 * \brief Big Kernel Tiling实现，统一支持 overlap / non-overlap 场景
 */

#include <algorithm>
#include "platform/platform_info.h"
#include "op_host/tiling_templates_registry.h"
#include "max_pool_grad_tiling.h"

namespace optiling {

static constexpr int64_t FLOAT32_SIZE = 4;
static constexpr int64_t DOUBLE_BUFFER = 2;

/* 与 kernel 侧保持一致的临时 buffer 常量 */
static constexpr int64_t MERGE_BUF_ALIGN = 32;
static constexpr int64_t HELP_BUFFER_SIZE = 1024;
static constexpr int64_t UB_RESERVED_EXT = 512;
static constexpr int64_t BIG_KERNEL_THRESHOLD = 128;

namespace {
inline bool IsOverlapScene(int64_t hKernel, int64_t wKernel, int64_t hStride, int64_t wStride)
{
    return (hKernel > hStride) || (wKernel > wStride);
}

inline int64_t GetTail(int64_t total, int64_t inner)
{
    if (inner <= 0) {
        return 0;
    }
    const int64_t tail = total % inner;
    return tail == 0 ? inner : tail;
}

inline int64_t PStart(int64_t index, int64_t pad, int64_t kernel, int64_t dilation, int64_t stride)
{
    const int64_t kernelCover = (kernel - 1) * dilation + 1;
    return (index + pad < kernelCover) ? 0 : ((index + pad - kernelCover) / stride + 1);
}

inline int64_t PEnd(int64_t index, int64_t pad, int64_t stride, int64_t pooledSize)
{
    const int64_t end = (index + pad) / stride + 1;
    return end < pooledSize ? end : pooledSize;
}
} // namespace

void MaxPoolGradNCHWBigKernelTilingCommon::DoBufferCalculate()
{
    const bool isOverlap = IsOverlapScene(
        inputData->hKernel, inputData->wKernel,
        inputData->hStride, inputData->wStride);

    const int64_t hOutputInner = splitData.hOutputInner;
    const int64_t wOutputInner = splitData.wOutputInner;

    int64_t hGradInner = 0;
    int64_t wGradInner = 0;
    if (isOverlap) {
        // overlap 场景下按设计文档：HW 面整面给单核，不切 HW
        hGradInner = inputData->hGrad;
        wGradInner = inputData->wGrad;
    } else {
        // non-overlap 场景：按 output tile 估算其覆盖的 grad tile
        hGradInner = Ops::Base::CeilDiv(hOutputInner + inputData->hKernel - 1, inputData->hStride);
        wGradInner = Ops::Base::CeilDiv(wOutputInner + inputData->wKernel - 1, inputData->wStride);
    }

    const int64_t hInputInner =
        (hGradInner - 1) * inputData->hStride + (inputData->hKernel - 1) * inputData->hDilation + 1;
    const int64_t wInputInner =
        (wGradInner - 1) * inputData->wStride + (inputData->wKernel - 1) * inputData->wDilation + 1;

    const int64_t wGradAligned =
        Ops::Base::CeilAlign(wGradInner, baseData.maxDataNumInOneBlock);
    const int64_t wOutputAligned =
        Ops::Base::CeilAlign(wOutputInner, baseData.maxDataNumInOneBlock);
    const int64_t wInputAligned =
        Ops::Base::CeilAlign(wInputInner, baseData.maxDataNumInOneBlock);

    // backward 读取的 grad 平面
    splitData.gradBufferSize =
        splitData.highAxisInner * hGradInner * wGradAligned * baseData.inputBytes;

    // 正向得到的 argmax，全量 / 当前处理块都统一按当前 grad tile 规模来约束
    splitData.argmaxBufferSize =
        splitData.highAxisInner * hGradInner * wGradAligned * baseData.indexBytes;

    // backward 输出的 y 平面（fp32 accumulate）
    splitData.outputBufferSize =
        splitData.highAxisInner * hOutputInner * wOutputAligned * FLOAT32_SIZE;

    // forward 输入 tile；大 kernel 场景允许 kernel 大于单次输入 buffer，kernel 侧分次搬运
    const int64_t fullInputTileBytes =
        splitData.highAxisInner * hInputInner * wInputAligned * baseData.inputBytes;

    // 保守估算：
    // gradQue * 2 + outputQue * 2 + argmaxBuf + curArgmaxBuf + tempBuf + inputQue
    const int64_t fixedBufferSize =
        splitData.gradBufferSize * DOUBLE_BUFFER +
        splitData.outputBufferSize * DOUBLE_BUFFER +
        splitData.argmaxBufferSize +  // argmaxBuf_
        splitData.argmaxBufferSize +  // curArgmaxBuf_
        MERGE_BUF_ALIGN +
        HELP_BUFFER_SIZE +
        UB_RESERVED_EXT;

    const int64_t remainForInput =
        baseData.availableUb > fixedBufferSize ? (baseData.availableUb - fixedBufferSize) : 0;

    if (remainForInput < baseData.inputBytes * baseData.maxDataNumInOneBlock) {
        splitData.inputBufferSize = 0;
        splitData.totalBufferSize = baseData.availableUb + 1;
        return;
    }

    // inputQue 按剩余 UB 进行裁剪；kernel 侧分次搬运
    splitData.inputBufferSize = std::min<int64_t>(fullInputTileBytes, remainForInput);

    splitData.totalBufferSize = fixedBufferSize + splitData.inputBufferSize;
}

bool MaxPoolGradNCHWBigKernelTiling::IsCapable()
{
    if (!MaxPoolGradTilingBase::CheckInputValid()) {
        return false;
    }
    if (inputData.hDilation != 1 || inputData.wDilation != 1) {
        return false;
    }
    if (inputData.inputFormat != ge::Format::FORMAT_NCHW) {
        return false;
    }

    // 按设计文档：大 kernel 模板条件 ksize > 128
    if (inputData.hKernel * inputData.wKernel <= BIG_KERNEL_THRESHOLD) {
        return false;
    }

    if (hwInfo_.coreNum == 0 || hwInfo_.ubSize == 0) {
        if (GetPlatformInfo() != ge::GRAPH_SUCCESS) {
            return false;
        }
    }

    commonTiling.InitializationVars(context_, &hwInfo_);
    MaxPoolGradNCHWBaseInfo baseData = commonTiling.GetBaseData();

    const bool isOverlap = IsOverlapScene(
        inputData.hKernel, inputData.wKernel,
        inputData.hStride, inputData.wStride);

    if (isOverlap) {
        // overlap 场景：设计文档要求单个 NC 面对应的 grad + index < availableUb / 2
        const int64_t wGradAligned =
            Ops::Base::CeilAlign(inputData.wGrad, baseData.maxDataNumInOneBlock);
        const int64_t oneNcGradBytes =
            inputData.hGrad * wGradAligned * baseData.inputBytes;
        const int64_t oneNcIndexBytes =
            inputData.hGrad * wGradAligned * baseData.indexBytes;

        if (oneNcGradBytes + oneNcIndexBytes > baseData.availableUb / 2) {
            return false;
        }
    } else {
        // non-overlap 场景：至少保证最小 tile 可以落入 UB
        MaxPoolGradNCHWSplitInfo& splitData = commonTiling.GetSplitData();
        splitData.highAxisInner = 1;
        splitData.hOutputInner = 1;
        splitData.wOutputInner = 1;
        commonTiling.DoBufferCalculate();
        if (splitData.totalBufferSize > baseData.availableUb) {
            return false;
        }
    }

    return true;
}

uint64_t MaxPoolGradNCHWBigKernelTiling::GetTilingKey() const
{
    // 保持与现有结构兼容：最后一个 1 表示 big-kernel 模板
    return GET_TPL_TILING_KEY(0, 0, 0, 0, inputData.isInt32Meet, 1);
}

ge::graphStatus MaxPoolGradNCHWBigKernelTiling::GetPlatformInfo()
{
    auto platformPtr = context_->GetPlatformInfo();
    if (platformPtr == nullptr) {
        auto compileInfoPtr = static_cast<const MaxPoolGradWithArgmaxCompileInfo*>(context_->GetCompileInfo());
        OP_CHECK_IF(
            compileInfoPtr == nullptr,
            OP_LOGE(context_->GetNodeName(), "compile info is null"),
            return ge::GRAPH_FAILED);
        hwInfo_.coreNum = compileInfoPtr->coreNum;
        hwInfo_.ubSize = compileInfoPtr->ubSize;
    } else {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformPtr);
        hwInfo_.coreNum = ascendcPlatform.GetCoreNumAiv();
        uint64_t ubSizePlatform = 0;
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatform);
        hwInfo_.ubSize = static_cast<int64_t>(ubSizePlatform);
    }

    OP_CHECK_IF(
        hwInfo_.coreNum == 0,
        OP_LOGE(context_->GetNodeName(), "coreNum is 0"),
        return ge::GRAPH_FAILED);

    coreNum_ = hwInfo_.coreNum;
    ubSize_ = hwInfo_.ubSize;
    return ge::GRAPH_SUCCESS;
}

// 非 overlap 场景下给 H/W 搜索最大可落 UB 的 inner，优先返回 stride 对齐值
int64_t MaxPoolGradNCHWBigKernelTiling::BinarySearchBestSplit(
    int64_t dim, bool isH, int64_t availableUb, MaxPoolGradNCHWSplitInfo& splitData)
{
    int64_t best = 0;
    int64_t left = 1;
    int64_t right = dim;

    while (left <= right) {
        const int64_t mid = left + (right - left) / 2;
        if (isH) {
            splitData.hOutputInner = mid;
        } else {
            splitData.wOutputInner = mid;
        }

        commonTiling.DoBufferCalculate();
        if (splitData.totalBufferSize <= availableUb) {
            best = mid;
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }

    if (best <= 0) {
        return 0;
    }

    const int64_t stride = isH ? inputData.hStride : inputData.wStride;
    if (stride > 1 && best > stride) {
        int64_t alignedBest = (best / stride) * stride;
        while (alignedBest > 0) {
            if (isH) {
                splitData.hOutputInner = alignedBest;
                splitData.wOutputInner = splitData.wOutputInner;
            } else {
                splitData.wOutputInner = alignedBest;
                splitData.hOutputInner = splitData.hOutputInner;
            }

            commonTiling.DoBufferCalculate();
            if (splitData.totalBufferSize <= availableUb) {
                return alignedBest;
            }
            alignedBest -= stride;
        }
    }

    return best;
}

ge::graphStatus MaxPoolGradNCHWBigKernelTiling::DoOpTiling()
{
    if (GetPlatformInfo() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    commonTiling.InitializationVars(context_, &hwInfo_);
    MaxPoolGradNCHWSplitInfo& splitData = commonTiling.GetSplitData();
    MaxPoolGradNCHWBaseInfo& baseData = commonTiling.GetBaseData();

    const bool isOverlap = IsOverlapScene(
        inputData.hKernel, inputData.wKernel,
        inputData.hStride, inputData.wStride);
    const int64_t totalNC = inputData.nX * inputData.cX;

    auto SearchMaxHighAxisInner = [&](int64_t hInner, int64_t wInner) -> int64_t {
        int64_t best = 0;
        int64_t left = 1;
        int64_t right = totalNC;

        splitData.hOutputInner = hInner;
        splitData.wOutputInner = wInner;

        while (left <= right) {
            const int64_t mid = left + (right - left) / 2;
            splitData.highAxisInner = mid;
            commonTiling.DoBufferCalculate();

            if (splitData.totalBufferSize <= baseData.availableUb) {
                best = mid;
                left = mid + 1;
            } else {
                right = mid - 1;
            }
        }
        return best;
    };

    if (isOverlap) {
        // overlap：HW 不切，只切 NC
        splitData.hOutputInner = inputData.hX;
        splitData.hOutputTail = inputData.hX;
        splitData.hOutputOuter = 1;

        splitData.wOutputInner = inputData.wX;
        splitData.wOutputTail = inputData.wX;
        splitData.wOutputOuter = 1;

        const int64_t maxFitHighAxisInner =
            SearchMaxHighAxisInner(splitData.hOutputInner, splitData.wOutputInner);

        OP_CHECK_IF(
            maxFitHighAxisInner <= 0,
            OP_LOGE(
                context_->GetNodeName(),
                "BigKernel overlap UB is not enough, totalNC=%ld, availableUb=%ld",
                totalNC, baseData.availableUb),
            return ge::GRAPH_FAILED);

        const int64_t targetHighAxisInner = Ops::Base::CeilDiv(totalNC, coreNum_);
        splitData.highAxisInner = std::min(maxFitHighAxisInner, targetHighAxisInner);
    } else {
        // non-overlap：统一用一套实现；允许按 H/W 切，优先 stride 对齐
        int64_t bestHInner = 0;
        int64_t bestWInner = 0;
        int64_t bestArea = 0;

        // 先固定 NC=1 搜索最优 H/W tile，再回头放大 NC
        splitData.highAxisInner = 1;

        // H-first
        int64_t hCandidateA = 1;
        int64_t wCandidateA = 1;
        splitData.hOutputInner = inputData.hX;
        splitData.wOutputInner = inputData.wX;
        hCandidateA = BinarySearchBestSplit(inputData.hX, true, baseData.availableUb, splitData);
        if (hCandidateA <= 0) {
            hCandidateA = 1;
        }
        splitData.hOutputInner = hCandidateA;
        splitData.wOutputInner = inputData.wX;
        wCandidateA = BinarySearchBestSplit(inputData.wX, false, baseData.availableUb, splitData);
        if (wCandidateA <= 0) {
            wCandidateA = 1;
        }

        int64_t areaA = hCandidateA * wCandidateA;
        bestHInner = hCandidateA;
        bestWInner = wCandidateA;
        bestArea = areaA;

        // W-first
        int64_t hCandidateB = 1;
        int64_t wCandidateB = 1;
        splitData.hOutputInner = inputData.hX;
        splitData.wOutputInner = inputData.wX;
        wCandidateB = BinarySearchBestSplit(inputData.wX, false, baseData.availableUb, splitData);
        if (wCandidateB <= 0) {
            wCandidateB = 1;
        }
        splitData.wOutputInner = wCandidateB;
        splitData.hOutputInner = inputData.hX;
        hCandidateB = BinarySearchBestSplit(inputData.hX, true, baseData.availableUb, splitData);
        if (hCandidateB <= 0) {
            hCandidateB = 1;
        }

        const int64_t areaB = hCandidateB * wCandidateB;
        if (areaB > bestArea) {
            bestHInner = hCandidateB;
            bestWInner = wCandidateB;
            bestArea = areaB;
        }

        OP_CHECK_IF(
            bestArea <= 0,
            OP_LOGE(
                context_->GetNodeName(),
                "BigKernel non-overlap cannot find valid HW tile, availableUb=%ld",
                baseData.availableUb),
            return ge::GRAPH_FAILED);

        splitData.hOutputInner = bestHInner;
        splitData.wOutputInner = bestWInner;

        const int64_t maxFitHighAxisInner =
            SearchMaxHighAxisInner(splitData.hOutputInner, splitData.wOutputInner);

        OP_CHECK_IF(
            maxFitHighAxisInner <= 0,
            OP_LOGE(
                context_->GetNodeName(),
                "BigKernel non-overlap cannot find valid NC tile, hInner=%ld, wInner=%ld, availableUb=%ld",
                splitData.hOutputInner,
                splitData.wOutputInner,
                baseData.availableUb),
            return ge::GRAPH_FAILED);

        const int64_t targetHighAxisInner = Ops::Base::CeilDiv(totalNC, coreNum_);
        splitData.highAxisInner = std::min(maxFitHighAxisInner, targetHighAxisInner);

        splitData.hOutputOuter = Ops::Base::CeilDiv(inputData.hX, splitData.hOutputInner);
        splitData.hOutputTail = GetTail(inputData.hX, splitData.hOutputInner);

        splitData.wOutputOuter = Ops::Base::CeilDiv(inputData.wX, splitData.wOutputInner);
        splitData.wOutputTail = GetTail(inputData.wX, splitData.wOutputInner);
    }

    splitData.highAxisOuter = Ops::Base::CeilDiv(totalNC, splitData.highAxisInner);
    splitData.highAxisTail = GetTail(totalNC, splitData.highAxisInner);

    if (isOverlap) {
        splitData.hOutputOuter = 1;
        splitData.hOutputTail = splitData.hOutputInner;
        splitData.wOutputOuter = 1;
        splitData.wOutputTail = splitData.wOutputInner;
    }

    commonTiling.DoBufferCalculate();

    OP_CHECK_IF(
        splitData.totalBufferSize > baseData.availableUb,
        OP_LOGE(
            context_->GetNodeName(),
            "BigKernel tiling buffer overflow, totalBufferSize=%ld, availableUb=%ld",
            splitData.totalBufferSize,
            baseData.availableUb),
        return ge::GRAPH_FAILED);

    // common block 语义保持与 BackwardBase 兼容
    splitData.totalBaseBlockNum =
        splitData.highAxisOuter * splitData.hOutputOuter * splitData.wOutputOuter;
    splitData.normalCoreProcessNum = Ops::Base::CeilDiv(splitData.totalBaseBlockNum, coreNum_);
    splitData.usedCoreNum = Ops::Base::CeilDiv(splitData.totalBaseBlockNum, splitData.normalCoreProcessNum);
    splitData.tailCoreProcessNum =
        splitData.totalBaseBlockNum - splitData.normalCoreProcessNum * (splitData.usedCoreNum - 1);

    // common data：严格按 BackwardBase 的字段语义填
    bigKernelTilingData_.common.hArgmax = inputData.hGrad;
    bigKernelTilingData_.common.wArgmax = inputData.wGrad;
    bigKernelTilingData_.common.hOutput = inputData.hX;
    bigKernelTilingData_.common.wOutput = inputData.wX;
    bigKernelTilingData_.common.hKernel = inputData.hKernel;
    bigKernelTilingData_.common.wKernel = inputData.wKernel;
    bigKernelTilingData_.common.hStride = inputData.hStride;
    bigKernelTilingData_.common.wStride = inputData.wStride;
    bigKernelTilingData_.common.padH = inputData.hPad;
    bigKernelTilingData_.common.padW = inputData.wPad;
    bigKernelTilingData_.common.dilationH = inputData.hDilation;
    bigKernelTilingData_.common.dilationW = inputData.wDilation;

    bigKernelTilingData_.common.highAxisInner = splitData.highAxisInner;
    bigKernelTilingData_.common.highAxisTail = splitData.highAxisTail;
    bigKernelTilingData_.common.highAxisOuter = splitData.highAxisOuter;

    bigKernelTilingData_.common.hOutputInner = splitData.hOutputInner;
    bigKernelTilingData_.common.hOutputTail = splitData.hOutputTail;
    bigKernelTilingData_.common.hOutputOuter = splitData.hOutputOuter;

    bigKernelTilingData_.common.wOutputInner = splitData.wOutputInner;
    bigKernelTilingData_.common.wOutputTail = splitData.wOutputTail;
    bigKernelTilingData_.common.wOutputOuter = splitData.wOutputOuter;

    bigKernelTilingData_.common.normalCoreProcessNum = splitData.normalCoreProcessNum;
    bigKernelTilingData_.common.tailCoreProcessNum = splitData.tailCoreProcessNum;
    bigKernelTilingData_.common.usedCoreNum = splitData.usedCoreNum;

    bigKernelTilingData_.common.inputBufferSize = splitData.inputBufferSize;
    bigKernelTilingData_.common.outputBufferSize = splitData.outputBufferSize;
    bigKernelTilingData_.common.gradBufferSize = splitData.gradBufferSize;
    bigKernelTilingData_.common.argmaxBufferSize = splitData.argmaxBufferSize;

    bigKernelTilingData_.common.hProBatchSize = baseData.hProBatchSize;
    bigKernelTilingData_.common.wProBatchSize = baseData.wProBatchSize;
    bigKernelTilingData_.common.tilingKey = GetTilingKey();

    // big-kernel 专用字段：保持与现有 kernel 侧接口兼容
    bigKernelTilingData_.ncPerUb = splitData.highAxisInner;
    bigKernelTilingData_.ncOuter = splitData.highAxisOuter;
    bigKernelTilingData_.ncPerCore = splitData.highAxisInner * splitData.normalCoreProcessNum;

    OP_LOGI(
        context_,
        "[MaxPoolGradNCHWBigKernel][%s] "
        "totalNC:%ld highAxisInner:%ld highAxisOuter:%ld highAxisTail:%ld "
        "hOutputInner:%ld hOutputOuter:%ld hOutputTail:%ld "
        "wOutputInner:%ld wOutputOuter:%ld wOutputTail:%ld "
        "normalCoreProcessNum:%ld tailCoreProcessNum:%ld usedCoreNum:%ld "
        "inputBufferSize:%ld argmaxBufferSize:%ld gradBufferSize:%ld outputBufferSize:%ld totalBufferSize:%ld",
        isOverlap ? "overlap" : "non-overlap",
        totalNC,
        splitData.highAxisInner,
        splitData.highAxisOuter,
        splitData.highAxisTail,
        splitData.hOutputInner,
        splitData.hOutputOuter,
        splitData.hOutputTail,
        splitData.wOutputInner,
        splitData.wOutputOuter,
        splitData.wOutputTail,
        splitData.normalCoreProcessNum,
        splitData.tailCoreProcessNum,
        splitData.usedCoreNum,
        splitData.inputBufferSize,
        splitData.argmaxBufferSize,
        splitData.gradBufferSize,
        splitData.outputBufferSize,
        splitData.totalBufferSize);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPoolGradNCHWBigKernelTiling::PostTiling()
{
    auto* tilingData = context_->GetTilingData<MaxPoolGradNCHWBigKernelTilingData>();
    if (tilingData != nullptr) {
        *tilingData = bigKernelTilingData_;
    }
    context_->SetTilingKey(bigKernelTilingData_.common.tilingKey);
    context_->SetBlockDim(bigKernelTilingData_.common.usedCoreNum);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPoolGradNCHWBigKernelTiling::GetWorkspaceSize()
{
    size_t* workspaceSize = context_->GetWorkspaceSizes(1);
    workspaceSize[0] = 0;
    return ge::GRAPH_SUCCESS;
}

REGISTER_TILING_TEMPLATE("MaxPoolGrad", MaxPoolGradNCHWBigKernelTiling, 10);

} // namespace optiling