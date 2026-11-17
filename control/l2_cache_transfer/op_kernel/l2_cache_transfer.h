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
 *
 * 调测开关 L2CT_DEBUG_PRINTF（默认关闭）：
 *   打开后编入 4 处 device printf，用于端到端对账（host 补写的 addr/len 是否真到了
 *   kernel、cache hint 有没有编进地址 bit60-62、解引用读到的是不是 args 表、
 *   GM->UB 搬运是否真发生）。
 *
 *   ★ 带 printf 的包不能用于性能测量。device printf 要做格式化并写 dump 缓冲，
 *     实测在 convnext_tiny 上把端到端时延抬高约 4%、并把抖动放大一倍以上
 *     （CV 2.16% -> 4.38%，p99 +22%），会把「2 个 task 的真实成本」完全掩盖。
 *
 *   打开方式：在下面 include 之后、namespace 之前加一行
 *       #define L2CT_DEBUG_PRINTF
 *     然后重新编包。（ops-nn 的 kernel 编译没有对外暴露单算子级的 -D 入口，
 *     cmake/func.cmake:1537 的 PE_COMPILE_ARGS 属于 add_sources 宏路径，
 *     本算子走 add_modules_sources，不保证生效，故用改源码这种确定可行的办法。）
 *
 *   printf 输出位置：静态图全下沉场景不打屏幕，落
 *     $ASCEND_WORK_PATH/printf/<ts>/asc_kernel_data_aiv_<taskid>.bin，
 *     用 show_kernel_debug_data <bin> <out_dir> 解析（结果打 stdout）。
 *     每核 Dump 上限 1 MB，故只在 GetBlockIdx()==0 上打。
 *     平台可用性见 asc_aicore_printf_impl.h:40-41，启用列表含 2201(A3)/3510(A5)，
 *     不含 1001(910A)。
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
    const uint64_t rawAddr = addrGm.GetValue(idx);
    const int64_t rawLen = static_cast<int64_t>(lenGm.GetValue(idx));
    int64_t curLen = (rawLen > maxLen_) ? maxLen_ : rawLen;

#ifdef L2CT_DEBUG_PRINTF
    // ★ 调测打印（验证 host 侧补写的两个值是否真到了 kernel），由 L2CT_DEBUG_PRINTF 控制。
    //   默认不编：device printf 很贵（格式化 + 写 dump 缓冲），实测会显著抬高端到端时延
    //   并把抖动放大一倍以上，带 printf 的包不能用于性能测量。
    //   只在 block 0 打：每核 Dump 上限 1 MB，多核齐打会超限被丢。
    //   静态图全下沉场景 printf 不打屏幕，落 $ASCEND_WORK_PATH/printf/ 下的二进制，
    //   需 show_kernel_debug_data 解析。放在 curLen<=0 的 return 之前，
    //   否则「len 传成 0」这种最该被看见的情况反而不打。
    if (GetBlockIdx() == 0) {
        AscendC::printf("[L2CT] action=%d idx=%d rawLen=%d curLen=%d maxLen=%d addr=0x%x\n", action_, idx, rawLen,
                        curLen, maxLen_, rawAddr);
    }
#endif

    if (curLen <= 0) {
        return;
    }

    GlobalTensor<uint64_t> dataGm;
    dataGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(rawAddr));

    if (action_ == ACTION_GM_TO_L2) {
        dataGm.SetL2CacheHint(CacheMode::CACHE_MODE_PERSISTENT);
    } else {
        dataGm.SetL2CacheHint(CacheMode::CACHE_MODE_LAST);
    }

#ifdef L2CT_DEBUG_PRINTF
    // ★ 调测：A3/A5 的唯一可观测差别就在这里。
    //   L2CacheAlter 的真实现（kernel_utils_macros.h:226-245，门控 3510/5102/5162/
    //   9201/9202 等）把 cache mode 编进地址 bit60-62：DISABLE=0b100、NORMAL=0b000、
    //   PERSISTENT=0b010。A3(2201) 走 :276 的 #else 分支，末尾直接 return addr，
    //   所以 hi3bits 恒为 0 —— 这就是「A3 上 hint 空转」的直接观测点。
    //   A5(3510) 上 action=0 应看到 hi3bits=2，action=1 因为 CACHE_MODE_LAST 在
    //   L2CacheAlter 里没有分支、落空成 0，预期仍是 0（这正是要在 A5 上证实的）。
    //   用 GetPhyAddr() 自己取位，不用 ExtractCacheMode —— 后者只在上述 arch 有定义，
    //   A3 上编不过。
    if (GetBlockIdx() == 0) {
        const uint64_t hintedAddr = reinterpret_cast<uint64_t>(dataGm.GetPhyAddr());
        AscendC::printf("[L2CT] action=%d hint: rawAddr=0x%x hi3bits=%d base=0x%x\n", action_, hintedAddr,
                        static_cast<int32_t>((hintedAddr >> 60) & 0x7ULL),
                        static_cast<uint64_t>(hintedAddr & ((1ULL << 60) - 1ULL)));
    }
#endif

#ifdef L2CT_DEBUG_PRINTF
    // ★ 解引用 addr 读头两个 uint64。只打印「收到了 X」仅证明值传到了 kernel；
    //   解引用才证明这个地址真指向 args 表——与 host 侧 [A5][Patch] 的 args_addr
    //   以及 args 表实际内容对账。args 表 384 B = 48 个 uint64，下标 0/1 必然合法。
    if (GetBlockIdx() == 0) {
        AscendC::printf("[L2CT] action=%d deref addr[0]=0x%x addr[1]=0x%x\n", action_, dataGm.GetValue(0),
                        dataGm.GetValue(1));
    }
#endif

#ifdef L2CT_DEBUG_PRINTF
    // ★ 调测：本次 launch 一开始 UB 里的残留内容（Init 之后无人写过 UB）。见下方 [2]。
    const uint64_t ubBefore0 = ubLocal.GetValue(0);
#endif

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

#ifdef L2CT_DEBUG_PRINTF
        // ★ 调测：
        //   [1] 验 GM->UB 搬运真的发生。DataCopyPad 走 MTE2，标量侧读 UB 前必须用
        //       MTE2_S 事件同步，否则读到的是搬运前残留。写法照抄
        //       common/inc/op_kernel/kernel_safe_data_copy.h:53-55 的 MTE3_S 用法。
        //   [2] ubBefore0 是本次 launch 一开始 UB 里的内容（Init 之后没人写过）。
        //       若 ubBefore0 != gm[0]，则「原实现 action=1 把 UB 写回 GM」会拿这份
        //       残留覆盖掉正确的 GM 数据——这是判定原实现对错的直接证据，不用真去
        //       破坏 args 表就能看出来。
        if (GetBlockIdx() == 0 && offset == 0) {
            event_t copyEvent = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_S));
            SetFlag<HardEvent::MTE2_S>(copyEvent);
            WaitFlag<HardEvent::MTE2_S>(copyEvent);
            AscendC::printf("[L2CT] action=%d copy: ub[0]=0x%x ub[1]=0x%x | gm[0]=0x%x gm[1]=0x%x | ubBefore0=0x%x\n",
                            action_, ubLocal.GetValue(0), ubLocal.GetValue(1), dataGm.GetValue(0), dataGm.GetValue(1),
                            ubBefore0);
        }
#endif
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
