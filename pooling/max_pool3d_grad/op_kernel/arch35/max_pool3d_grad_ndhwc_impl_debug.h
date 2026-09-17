/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file max_pool3d_grad_ndhwc_impl_debug.h
 * \brief NDHWC Small Kernel 调试打印
 *
 * 使用方式：取消下行注释后重新编译即生效（全核全量打印，日志量与 shape 成正比）。
 * 打印原语：AscendC::PRINTF（arch35 NPU 编译可用，CPU debug 编译不可用——宏默认关闭即规避）。
 * 注意：格式串使用 %lld + long long 强转；若上板日志解析异常，改为 %d + int32 强转。
 */
#ifndef MAX_POOL3D_GRAD_NDHWC_IMPL_DEBUG_H
#define MAX_POOL3D_GRAD_NDHWC_IMPL_DEBUG_H

// #define MAX_POOL3D_GRAD_NDHWC_DEBUG

#include "max_pool3d_grad_ndhwc_small_kernel.h"

#ifdef MAX_POOL3D_GRAD_NDHWC_DEBUG
#define NDHWC_DBG_PRINTF(...) AscendC::PRINTF(__VA_ARGS__)
#else
#define NDHWC_DBG_PRINTF(...)
#endif

namespace MaxPool3DGradNDHWCNameSpace {

#ifdef MAX_POOL3D_GRAD_NDHWC_DEBUG

// 标量全打印：tile 索引 / actuals / 输入范围 / 正向偏移步长 / 分发标志
// 调用时机：ForwardScalarCompute 之后（此时正反向标量均已就绪）
template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCSmallKernel<T, INDEX_T, IS_CHECK_RANGE>::DebugPrintScalar(
    int64_t loopNum)
{
    NDHWC_DBG_PRINTF("[SCALAR][b%d][loop%lld] curCore=%lld tile(n=%lld,c=%lld,d=%lld,h=%lld,w=%lld)"
                     " actual(n=%lld,c=%lld,d=%lld,h=%lld,w=%lld)\n",
                     (int32_t)blockIdx_, (long long)loopNum, (long long)curCoreProcessNum_,
                     (long long)nAxisIndex_, (long long)cAxisIndex_, (long long)dAxisIndex_,
                     (long long)hAxisIndex_, (long long)wAxisIndex_,
                     (long long)nOutputActual_, (long long)cOutputActual_, (long long)dOutputActual_,
                     (long long)hOutputActual_, (long long)wOutputActual_);

    NDHWC_DBG_PRINTF("[SCALAR][b%d][loop%lld] range d[%lld,%lld) h[%lld,%lld) w[%lld,%lld)"
                     " actual(d=%lld,h=%lld,w=%lld)\n",
                     (int32_t)blockIdx_, (long long)loopNum,
                     (long long)dArgmaxActualStart_, (long long)dArgmaxActualEnd_,
                     (long long)hArgmaxActualStart_, (long long)hArgmaxActualEnd_,
                     (long long)wArgmaxActualStart_, (long long)wArgmaxActualEnd_,
                     (long long)dArgmaxActual_, (long long)hArgmaxActual_, (long long)wArgmaxActual_);

    NDHWC_DBG_PRINTF("[SCALAR][b%d][loop%lld] fwd gmOff=%lld stride(w=%lld,h=%lld,d=%lld)"
                     " pad(d=%lld,h=%lld,w=%lld) cAligned=%lld\n",
                     (int32_t)blockIdx_, (long long)loopNum, (long long)forwardInputOffset_,
                     (long long)inputStrideW_, (long long)inputStrideH_, (long long)inputStrideD_,
                     (long long)tilingData_.base.dStride, (long long)tilingData_.base.hStride,
                     (long long)tilingData_.base.wStride, (long long)cAligned_);

    NDHWC_DBG_PRINTF("[SCALAR][b%d][loop%lld] padIn(d=%lld,h=%lld,w=%lld) step(nc=%lld,d=%lld,h=%lld)"
                     " flag(bigC=%d,pad=%d) vlT2=%lld argmaxBytes=%lld\n",
                     (int32_t)blockIdx_, (long long)loopNum,
                     (long long)dInputActualPad_, (long long)hInputActualPad_, (long long)wInputActualPad_,
                     (long long)ncBaseStep_, (long long)dBaseStep_, (long long)hBaseStep_,
                     (int32_t)isBigC_, (int32_t)isPad_,
                     (long long)vlT2_, (long long)argmaxBufferSize_);
}

// argmax 紧凑打印：dense [n][d'][h'][w'][C] 顺序，仅打 c=0（各通道 argmax 相同），槽位顺序离线解码
template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCSmallKernel<T, INDEX_T, IS_CHECK_RANGE>::DebugPrintArgmax(
    int64_t loopNum)
{
    (void)loopNum;
    PipeBarrier<PIPE_ALL>();   // 向量 store 对标量读可见

    LocalTensor<INDEX_T> argmaxLocal = argmaxBuff_.template Get<INDEX_T>();

    int64_t C = cOutputActual_;
    int64_t wc = wArgmaxActual_ * C;
    int64_t hwc = hArgmaxActual_ * wc;
    int64_t dhwc = dArgmaxActual_ * hwc;
    int64_t actualCount = nOutputActual_ * dhwc;

    NDHWC_DBG_PRINTF("[AR]\n");
    // 设备端禁止除法/取模 (含 64 位): 用计数器代替 i % C
    int64_t cCnt = 0;
    for (int64_t i = 0; i < actualCount; i++) {
        INDEX_T val = argmaxLocal.GetValue(i);

        // dense 布局 [n][d'][h'][w'][C]，C 最内层：仅打 c=0（各通道 argmax 相同）
        if (cCnt != 0) {
            cCnt++;
            if (cCnt >= C) {
                cCnt = 0;
            }
            continue;
        }
        NDHWC_DBG_PRINTF(" %d\n", static_cast<int32_t>(val));
        cCnt = 1;
    }
    NDHWC_DBG_PRINTF("\n");
}

#else   // !MAX_POOL3D_GRAD_NDHWC_DEBUG —— 空实现，调用点零成本，用户可随时插桩

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCSmallKernel<T, INDEX_T, IS_CHECK_RANGE>::DebugPrintScalar(
    int64_t loopNum)
{
    (void)loopNum;
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCSmallKernel<T, INDEX_T, IS_CHECK_RANGE>::DebugPrintArgmax(
    int64_t loopNum)
{
    (void)loopNum;
}

#endif  // MAX_POOL3D_GRAD_NDHWC_DEBUG

} // namespace MaxPool3DGradNDHWCNameSpace

#endif // MAX_POOL3D_GRAD_NDHWC_IMPL_DEBUG_H
