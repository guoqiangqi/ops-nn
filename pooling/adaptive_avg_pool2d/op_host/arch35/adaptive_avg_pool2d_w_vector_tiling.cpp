/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms of conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root directory of the software repository for the full text of the License.
 */

/*!
 * \file adaptive_avg_pool2d_w_vector_tiling.cpp
 * \brief Tiling for WVector template (vectorize along W, no transpose).
 *        Buffer layout differs from the C-vectorized family:
 *          inputQue : [ncFactor, hiNum, wInAlign] along-W contiguous (NO transpose buf)
 *          outQue   : [hoFactor, wOutAlign] (fp16 output)
 *          outBuf   : [hoFactor, wOutAlign] (fp32 accumulator)
 *          rowSum/hStart/hKer/wStart/wKerSize : small scalar bufs
 *        hiNum (worst) = hoFactor * kernelHMax + 1 (covers H up/down sampling).
 */

#include "log/log.h"
#include "adaptive_avg_pool2d_w_vector_tiling.h"

using namespace std;

namespace optiling {

// IsCapable: 收窄到 "小C + 大W下采样 + 小kH(H近免费)", 精准命中 000257, 不抢 000394/000429.
bool AdaptiveAvgPool2dWVectorTiling::IsCapable()
{
    if (!InitComputeBase(computeInfo_)) {
        return false;
    }
    bool isSmallC = input_.cIn <= 16U;                          // C 小 -> 沿 C 吃亏, 沿 W 更优
    bool isWDown = input_.wOut <= input_.wIn;                    // W 下采样
    bool isLargeW = input_.wIn > 1024U;                          // W 大 -> 沿 W 利用率高
    bool isSmallKH = computeInfo_.kernelHMax <= 2U;              // H 上采样/小核, H 方向近免费
    if (!(isSmallC && isWDown && isLargeW && isSmallKH)) {
        OP_LOGI(context_->GetNodeName(),
                "AdaptiveAvgPool2dWVectorTiling IsCapable: cIn=%lu wIn=%lu wOut=%lu kHMax=%lu -> false (shape)",
                input_.cIn, input_.wIn, input_.wOut, computeInfo_.kernelHMax);
        return false;
    }
    // 沿 W 不切 W, inputQue=ncFactor*hiNum*wInAlign. vfLen(128) 起点 ncFactor 会让 inputQue 爆 UB,
    // 所以 IsCapable 用最小 ncFactor=1 探 UB 可行性; DoOpTiling 再二分搜最大 ncFactor.
    computeInfo_.hoFactor = 1U;
    computeInfo_.ncFactor = 1U;
    bool isCapable = IsMeetUbSize();
    OP_LOGI(context_->GetNodeName(),
            "AdaptiveAvgPool2dWVectorTiling IsCapable: cIn=%lu wIn=%lu wOut=%lu kHMax=%lu kWMax=%lu -> %s",
            input_.cIn, input_.wIn, input_.wOut, computeInfo_.kernelHMax, computeInfo_.kernelWMax,
            isCapable ? "true" : "false");
    return isCapable;
}

// CalUbSplitSize: 沿 W 布局 buffer (与沿 C 转置族不同).
void AdaptiveAvgPool2dWVectorTiling::CalUbSplitSize()
{
    uint64_t wInAlign = Ops::Base::CeilAlign(input_.wIn, computeInfo_.alignNum);
    // rowWAlign: outBuf/rowSum/wStart/wKerSize 行宽, 按 fp32 VReg lane 对齐 (与 kernel rowWAlign_ 一致,
    // 供向量分段读写 wOut>64 的情形).
    uint64_t vfLenFp32 = Ops::Base::GetVRegSize(context_) / sizeof(float);
    uint64_t rowWAlign = Ops::Base::CeilAlign(input_.wOut, vfLenFp32);
    uint64_t hiNum = computeInfo_.hoFactor * computeInfo_.kernelHMax + 1U; // worst-case input hi rows
    // inputQue: [ncFactor, hiNum, wInAlign] along-W contiguous, dtype T
    computeInfo_.inputQueSize = computeInfo_.ncFactor * hiNum * wInAlign * computeInfo_.xDtypeSize;
    // outQue: fp16 output [hoFactor, rowWAlign]
    computeInfo_.resQue1Size = computeInfo_.hoFactor * rowWAlign * computeInfo_.xDtypeSize;
    // outBuf: fp32 accumulator [hoFactor, rowWAlign]
    computeInfo_.resQue2Size = computeInfo_.hoFactor * rowWAlign * sizeof(float);
}

bool AdaptiveAvgPool2dWVectorTiling::IsMeetUbSize()
{
    CalUbSplitSize();
    uint64_t dataBlock = Ops::Base::GetUbBlockSize(context_);
    uint64_t vfLenFp32 = Ops::Base::GetVRegSize(context_) / sizeof(float);
    uint64_t rowWAlign = Ops::Base::CeilAlign(input_.wOut, vfLenFp32);
    uint64_t rowSumSize = Ops::Base::CeilAlign(rowWAlign * sizeof(float), dataBlock);
    uint64_t hBufSize = Ops::Base::CeilAlign(computeInfo_.hoFactor * sizeof(int32_t), dataBlock) * TILING_DOUBLE;
    uint64_t wBufSize = Ops::Base::CeilAlign(rowWAlign * sizeof(int32_t), dataBlock) * TILING_DOUBLE;
    uint64_t occupy = computeInfo_.inputQueSize + computeInfo_.resQue1Size + computeInfo_.resQue2Size + rowSumSize +
                      hBufSize + wBufSize;
    return occupy <= computeInfo_.availableUbSize;
}

ge::graphStatus AdaptiveAvgPool2dWVectorTiling::DoOpTiling()
{
    const char* opName_ = "AdaptiveAvgPool2d";
    OP_LOGI(context_->GetNodeName(), "AdaptiveAvgPool2dWVectorTiling DoOpTiling start.");
    if (!InitComputeBase(computeInfo_)) {
        OP_LOGE(opName_, "WVectorTiling InitComputeBase failed");
        return ge::GRAPH_FAILED;
    }

    // hoFactor=1 (每 block 1 个 ho 段); 沿 W 向量化, nc 是标量外层, ncFactor = block 内 nc 数.
    computeInfo_.hoFactor = 1U;

    // 二分搜索 ncFactor 满足 UB (从 vfLen 起, 不满足则减半).
    computeInfo_.ncFactor = computeInfo_.vfLen;
    if (!IsMeetUbSize()) {
        uint64_t left = 1U;
        uint64_t right = computeInfo_.vfLen;
        uint64_t best = 1U;
        while (left <= right) {
            uint64_t mid = left + (right - left) / TILING_DOUBLE;
            computeInfo_.ncFactor = mid;
            if (IsMeetUbSize()) {
                best = mid;
                left = mid + 1U;
            } else {
                right = mid - 1U;
            }
        }
        computeInfo_.ncFactor = best > 0U ? best : 1U;
    }

    // hiFactor 沿 W 无意义 (kernel 按 ho->hi 映射, 不沿 hi 切); 置 1 占位.
    computeInfo_.hiFactor = 1U;

    CalUbBlockFactor(computeInfo_); // base: ncOuter/hoOuter/blockFactor/useCoreNum/blockTail
    CalUbSplitSize();

    if (SetTilingData() != ge::GRAPH_SUCCESS) {
        OP_LOGE(opName_, "WVectorTiling SetTilingData failed");
        return ge::GRAPH_FAILED;
    }
    PrintTilingData();
    OP_LOGI(context_->GetNodeName(), "AdaptiveAvgPool2dWVectorTiling DoOpTiling end.");
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool2dWVectorTiling::SetTilingData()
{
    return FillCommonTilingData<AdaptivePool2dCommonSplitTilingData>(context_, input_, computeInfo_);
}

void AdaptiveAvgPool2dWVectorTiling::PrintTilingData() const
{
    PrintCommonTilingData(context_, input_, computeInfo_);
}

// 沿 W 不沿 nc 向量化, NC_FACTOR 固定 64 (apt dispatch 与 struct ASCENDC_TPL_SEL 对应).
uint64_t AdaptiveAvgPool2dWVectorTiling::GetTilingKey() const
{
    int64_t maxIdxValue = std::max(input_.hIn * input_.hOut, input_.wIn * input_.wOut);
    uint64_t idxTypeMode =
        static_cast<uint64_t>(maxIdxValue) < TILING_INT32_MAX_VALUE ? TPL_INT32_UINT32 : TPL_INT64_UINT64;
    return GET_TPL_TILING_KEY(TPL_W_VECTOR_KERNEL, idxTypeMode, TPL_NC_FACTOR_64, TPL_BIG_KERNEL_NDDMA);
}

ge::graphStatus AdaptiveAvgPool2dWVectorTiling::PostTiling()
{
    context_->SetBlockDim(computeInfo_.useCoreNum);
    return ge::GRAPH_SUCCESS;
}

// 优先级 2: 在 SplitH(1) 与 SplitW(3) 之间, 确保 000257 被本模板收 (而非 SplitC=5).
REGISTER_OPS_TILING_TEMPLATE(AdaptiveAvgPool2d, AdaptiveAvgPool2dWVectorTiling, 2);

} // namespace optiling
