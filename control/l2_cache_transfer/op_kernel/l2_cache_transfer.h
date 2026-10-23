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
 * \file l2_cache_transfer.h
 * \brief L2CacheTransfer 算子 kernel 实现（arch35 - Ascend950）
 *
 * 输入 addr/len 均为 uint64 张量，逐条目处理：
 *   curLen = min(len[i], maxLen)，数据量按 uint64 元素个数计
 *   action == 0: 从 GM 地址 addr[i] 读取 curLen 个元素，L2 cache hint 置为
 *                PERSISTENT，数据经 MTE 搬入 UB 时驻留 L2（常驻）
 *   action == 1: 同样是从 GM 地址 addr[i] **读取** curLen 个元素，但 L2 cache hint
 *                置为 LAST（最后一次访问，之后可淘汰），用于解除常驻。
 *                ★ 不是写回 GM。详见 TransferOneEntry() 内的说明：UB 内容跨 kernel
 *                launch 不保留，写回会把业务算子的 UB 残留覆盖进目标缓冲。
 */

#ifndef L2_CACHE_TRANSFER_H
#define L2_CACHE_TRANSFER_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "l2_cache_transfer_tiling_data.h"

namespace NsL2CacheTransfer {

using namespace AscendC;

constexpr int64_t ACTION_GM_TO_L2 = 0;

class L2CacheTransfer {
public:
    __aicore__ inline L2CacheTransfer() {}

    __aicore__ inline void Init(GM_ADDR addr, GM_ADDR len, const L2CacheTransferTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void TransferOneEntry(int64_t idx);

    TPipe pipe;
    TBuf<QuePosition::VECCALC> ubBuf;
    LocalTensor<uint64_t> ubLocal;

    GlobalTensor<uint64_t> addrGm;
    GlobalTensor<uint64_t> lenGm;

    int64_t startIdx_ = 0;
    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    int64_t action_ = 0;
    int64_t maxLen_ = 0;
};

__aicore__ inline void L2CacheTransfer::Init(GM_ADDR addr, GM_ADDR len, const L2CacheTransferTilingData* tilingData)
{
    addrGm.SetGlobalBuffer((__gm__ uint64_t*)addr);
    lenGm.SetGlobalBuffer((__gm__ uint64_t*)len);

    startIdx_ = tilingData->blockFactor * GetBlockIdx();
    int64_t remainderLength = tilingData->totalNum - startIdx_;
    blockLength_ = (remainderLength > tilingData->blockFactor) ? tilingData->blockFactor : remainderLength;
    ubLength_ = tilingData->ubFactor;
    action_ = tilingData->action;
    maxLen_ = tilingData->maxLen;

    pipe.InitBuffer(ubBuf, ubLength_ * sizeof(uint64_t));
    ubLocal = ubBuf.Get<uint64_t>();
}

__aicore__ inline void L2CacheTransfer::TransferOneEntry(int64_t idx)
{
    int64_t curLen = static_cast<int64_t>(lenGm.GetValue(idx));
    curLen = (curLen > maxLen_) ? maxLen_ : curLen;
    if (curLen <= 0) {
        return;
    }

    GlobalTensor<uint64_t> dataGm;
    dataGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(addrGm.GetValue(idx)));

    if (action_ == ACTION_GM_TO_L2) {
        dataGm.SetL2CacheHint(CacheMode::CACHE_MODE_PERSISTENT);
    } else {
        dataGm.SetL2CacheHint(CacheMode::CACHE_MODE_LAST);
    }

    for (int64_t offset = 0; offset < curLen; offset += ubLength_) {
        int64_t curNum = ((curLen - offset) > ubLength_) ? ubLength_ : (curLen - offset);
        DataCopyParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = curNum * sizeof(uint64_t);
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        // ★★ 两个 action 都是 GM -> UB 的**读**，差别只在上面设的 cache hint。
        //
        // 原实现在 action == 1 时做的是 DataCopyPad(dataGm[offset], ubLocal, ...)，
        // 即把 UB 内容**写回** GM，这是错的，会静默破坏目标缓冲：
        //
        //   1) ubLocal 从未被填入目标缓冲的原数据。它在 Init() 里由
        //      pipe.InitBuffer() 新分配，内容未定义；
        //   2) 前置（action=0）与后置（action=1）是**两次独立的 kernel launch**
        //      （GE 侧插的是两个节点、两个 task），中间还夹着全部业务 task。
        //      UB 是 per-AI-Core 片上 SRAM，跨 launch 不保证保留，而中间那些业务
        //      算子会大量使用 UB，必然把它覆写掉；
        //   3) 于是 action == 1 会把业务算子的 UB 残留写进目标缓冲。写的是合法
        //      GM 地址、合法长度，所以**不报错**，属于静默数据破坏 —— 对 args 表
        //      这种被所有 task 读取的缓冲尤其致命。
        //
        // 解除常驻不需要写数据。CACHE_MODE_LAST 是挂在**访问**上的 hint，语义是
        // 「这是最后一次访问，之后可淘汰」。用一次读即可把 hint 送达 L2，同时
        // 完全不修改 GM。读进来的数据丢弃即可（ubLocal 之后不再使用）。
        DataCopyPad(ubLocal, dataGm[offset], copyParams, {false, 0, 0, 0});
    }
}

__aicore__ inline void L2CacheTransfer::Process()
{
    for (int64_t i = startIdx_; i < startIdx_ + blockLength_; i++) {
        TransferOneEntry(i);
    }
}

} // namespace NsL2CacheTransfer
#endif // L2_CACHE_TRANSFER_H
