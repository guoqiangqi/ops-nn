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
 * \file ttt.h
 * \brief Ttt 算子 kernel 实现（arch35 - Ascend950）
 *
 * 输入 addr/len 均为 uint64 张量，逐条目处理：
 *   curLen = min(len[i], maxLen)，数据量按 uint64 元素个数计
 *   action == 0: 从 GM 地址 addr[i] 读取 curLen 个元素，L2 cache hint 置为
 *                PERSISTENT，数据经 MTE 搬入 UB 时驻留 L2（GM -> L2）
 *   action == 1: 将 UB 数据写出到 GM 地址 addr[i]，L2 cache hint 置为 LAST
 *                （L2 -> GM）
 */

#ifndef TTT_H
#define TTT_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "ttt_tiling_data.h"

namespace NsTtt {

using namespace AscendC;

constexpr int64_t ACTION_GM_TO_L2 = 0;

class Ttt {
public:
    __aicore__ inline Ttt() {}

    __aicore__ inline void Init(GM_ADDR addr, GM_ADDR len, const TttTilingData* tilingData);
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

__aicore__ inline void Ttt::Init(GM_ADDR addr, GM_ADDR len, const TttTilingData* tilingData)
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

__aicore__ inline void Ttt::TransferOneEntry(int64_t idx)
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
        if (action_ == ACTION_GM_TO_L2) {
            DataCopyPad(ubLocal, dataGm[offset], copyParams, {false, 0, 0, 0});
        } else {
            DataCopyPad(dataGm[offset], ubLocal, copyParams);
        }
    }
}

__aicore__ inline void Ttt::Process()
{
    for (int64_t i = startIdx_; i < startIdx_ + blockLength_; i++) {
        TransferOneEntry(i);
    }
}

} // namespace NsTtt
#endif // TTT_H
