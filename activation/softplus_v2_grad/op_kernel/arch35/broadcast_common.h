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
 * \file broadcast_common.h
 * \brief AscendC 广播算子通用件：四类广播原语中 softplus_v2_grad 实际使用的子集。
 *        平台：DAV_3510（A5 / Ascend950，C310）。
 *
 * 实际使用的广播实现：
 *   ② DataCopyPadCompact  —— 每轮紧凑搬入，广播由 CalcOffset 的 stride=0 寻址实现（外层广播轴用）
 *   ③ UbBroadcast         —— DataCopyPad 搬紧凑源后用 Broadcast 矢量指令在 UB 内展开
 */
#ifndef BROADCAST_COMMON_H
#define BROADCAST_COMMON_H

#include "kernel_operator.h"

namespace BrcDemo {
using namespace AscendC;

constexpr int64_t BROADCAST_MAX_DIMS = 8;   // 支持的最大维数
constexpr int64_t BLOCK_LENGTH       = 32;  // 对齐字节

// ============================ 实现②：DataCopyPad 紧凑搬入 ============================

// 紧凑连续搬一段（不复制，lenEle 可非 32B 对齐，DataCopyPad 自动 pad）。② 广播效果不在这里，
// 而在 GM offset：外层广播轴 stride=0，GetGmOffset 会让这些轴推进时仍指向同一段 GM。
template <typename T>
__aicore__ inline void DataCopyPadCompact(const GlobalTensor<T>& gm, const LocalTensor<T>& ub, int64_t lenEle) {
    AscendC::DataCopyExtParams ext{1, (uint32_t)(lenEle * sizeof(T)), 0, 0, 0};
    AscendC::DataCopyPadExtParams<T> pad{false, 0, 0, 0};
    AscendC::DataCopyPad(ub, gm, ext, pad);
}

// ============================ 实现③：UB 内 Broadcast 指令 ============================

// src 已是 UB 内紧凑源（GM 输入先 DataCopyPadCompact，或上游计算结果）；dst 为展开目标
template <typename T>
__aicore__ inline void UbBroadcast(const LocalTensor<T>& dst, const LocalTensor<T>& src,
        const int64_t (&outputDims)[BROADCAST_MAX_DIMS], const int64_t (&inDims)[BROADCAST_MAX_DIMS],
        int64_t ubSplitAxis, int64_t shapeLen, int64_t curRows) {
    uint32_t dShape[BROADCAST_MAX_DIMS], sShape[BROADCAST_MAX_DIMS];
    // 填 UB 内 Broadcast 的 dst/src shape（首轴随主块/尾块变化）
    dShape[0] = (uint32_t)curRows;
    sShape[0] = (inDims[ubSplitAxis] == 1) ? 1u : (uint32_t)curRows;
    for (int64_t i = ubSplitAxis + 1, j = 1; i < shapeLen; i++, j++) {
        dShape[j] = (uint32_t)outputDims[i];
        sShape[j] = (uint32_t)inDims[i];
    }
    int64_t rank = shapeLen - ubSplitAxis;
    // 退化守卫：无任何可展开维（所有 dShape==sShape）时，Broadcast 会变成空广播并产生 nan，
    // 此时直接拷贝 src→dst。
    bool anyExpand = false; int64_t cnt = 1;
    for (int64_t k = 0; k < rank; k++) { if (dShape[k] > sShape[k]) anyExpand = true; cnt *= dShape[k]; }
    if (!anyExpand) {
        int32_t alignEle = BLOCK_LENGTH / sizeof(T);
        int32_t cntAlign = ((int32_t)cnt + alignEle - 1) / alignEle * alignEle;
        AscendC::DataCopy(dst, src, cntAlign);
        return;
    }
    AscendC::BroadcastTiling bt;
    AscendC::GetBroadcastTilingInfo<T>(rank, dShape, sShape, false, bt);
    AscendC::Broadcast<T>(dst, src, dShape, sShape, &bt);
}

} // namespace BrcDemo
#endif // BROADCAST_COMMON_H
