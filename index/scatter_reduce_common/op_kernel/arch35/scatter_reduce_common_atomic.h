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
 * \file scatter_reduce_common_atomic.h
 * \brief sliceSize==1 MAX/MIN path driven by the HARDWARE atomic reduce (SetAtomicMax / SetAtomicMin) instead
 *        of the global index sort. Each core owns a contiguous slice of M, stages idx/upd in UB and writes
 *        每个命中元素 straight to var with the atomic mode armed -- 硬件在写回时做归约, 所以**不需要先排序去重**。
 *
 * 为什么 MAX/MIN 能用原子, 而 MUL/DIV 不能:
 *   - MAX/MIN 可结合可交换(sort.h 的 partial 跨核合并注释同源), 且结果恒为某个输入, **不存在溢出**
 *     (scalar.h: "MAX/MIN never overflow (result is one of the inputs)")。所以乱序归约与参考实现逐位一致,
 *     也不引入不确定性 —— 确定性声明不受影响。
 *   - MUL 的跨核 partial 会脱离 var 量级约束而溢出(见 sort.h 行归属切分的取舍), DIV 不可交换。两者都没有
 *     对应的硬件原子指令, 维持原路径。
 *
 * 与被移除的旧 SIMT-atomic fallback 的区别(simt.h 注释: "Replaces the old fp16-overflowing SIMT-atomic
 * fallback" / "no SIMT atomic CAS storm"): 旧实现是**软件 CAS 重试**, 重复索引下活锁, 且 MUL 在 fp16 溢出。
 * 本路径是**硬件原生原子归约**, 无重试循环; 且只服务 MAX/MIN, 不碰溢出语义。
 *
 * FRAGMENT header: #include'd from the dispatcher INSIDE namespace ScatterReduceCommon, after the
 * `using namespace AscendC`. 与 scatter_reduce_common_scalar.h 同款约定, 不独立编译。
 */
#ifndef SCATTER_REDUCE_COMMON_ATOMIC_H
#define SCATTER_REDUCE_COMMON_ATOMIC_H

// 硬件原子 Max/Min 的 dtype 支持面。取自同族已上库算子的实证用法: scatter_nd_common_base.h 对
// MODE_MAX/MODE_MIN 直接调用 SetAtomicMax<T>() / SetAtomicMin<T>(), 其 bool 档用 int8_t 承载。
// 这里保守地只放开 ScatterNdMax/Min 已声明且本算子也支持的 dtype; int64/uint8 不在其中, 继续走排序路径,
// 以免把未经实测的 dtype 带进原子路径(宁可慢, 不可错)。
template <typename T>
__aicore__ inline constexpr bool IsAtomicMaxMinSupported()
{
    return AscendC::IsSameType<T, float>::value || AscendC::IsSameType<T, half>::value ||
           AscendC::IsSameType<T, bfloat16_t>::value || AscendC::IsSameType<T, int32_t>::value ||
           AscendC::IsSameType<T, int16_t>::value || AscendC::IsSameType<T, int8_t>::value;
}

// 每核一次搬入的 index 数。只占 idx+upd 两块 UB, 取 4096 使窄 dtype 下也远低于 UB 容量
// (4096*(8+4)=48KB 最坏情形, UB 253952B), 不需要 host 反解。
constexpr uint32_t ATOMIC_TILE = 4096U;

// sliceSize==1, MAX/MIN: 按 M 均分到各核, 逐元素原子写回。
// 越界索引(r<0 || r>=varFirstDim)直接跳过 —— 与 scalar/sort 两条路径同一口径(ScalarDivCore/ScalarReduce*
// 都是 continue), 不做任何钳位。
template <uint8_t Mode, typename PARAMS_T, typename INDICES_T, typename ADDR_T>
__aicore__ inline void AtomicReduceRow1D(TPipe& pipe, GlobalTensor<INDICES_T>& idxGm, GlobalTensor<PARAMS_T>& xGm,
                                         GlobalTensor<PARAMS_T>& outputGm, ADDR_T M, ADDR_T varFirstDim,
                                         ADDR_T blockIdx, ADDR_T blockNum)
{
    if (blockNum <= 0) {
        return;
    }
    const ADDR_T per = (M + blockNum - 1) / blockNum;
    const ADDR_T mBegin = per * blockIdx;
    if (mBegin >= M) {
        return; // 尾部空核
    }
    const ADDR_T mLeft = M - mBegin;
    const ADDR_T mCount = (per < mLeft) ? per : mLeft;

    TBuf<TPosition::VECCALC> idxBuf, updBuf, oneBuf;
    pipe.InitBuffer(idxBuf, ATOMIC_TILE * sizeof(INDICES_T));
    pipe.InitBuffer(updBuf, ATOMIC_TILE * sizeof(PARAMS_T));
    // 单元素搬出的对齐暂存槽: DataCopyPad 的 GM 侧可以非对齐(Pad 的用途就是这个), 但 **UB 侧源地址
    // 必须 32B 对齐**。直接写 DataCopyPad(gm[r], updUb[j], 1elem) 在 j 非对齐处会触发设备 VEC_ERROR
    // (实测如此)。所以命中元素先标量落到这个 buffer 起始(InitBuffer 保证 32B 对齐), 再从这里搬出。
    pipe.InitBuffer(oneBuf, UB_BLOCK_BYTES);
    LocalTensor<INDICES_T> idxUb = idxBuf.Get<INDICES_T>();
    LocalTensor<PARAMS_T> updUb = updBuf.Get<PARAMS_T>();
    LocalTensor<PARAMS_T> oneUb = oneBuf.Get<PARAMS_T>();

    const event_t e2s = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_S));
    const event_t es3 = static_cast<event_t>(pipe.FetchEventID(HardEvent::S_MTE3));
    const event_t e3s = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_S));
    const event_t e3v = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_MTE2));

    for (ADDR_T done = 0; done < mCount; done += static_cast<ADDR_T>(ATOMIC_TILE)) {
        const ADDR_T rest = mCount - done;
        const uint32_t n = static_cast<uint32_t>((rest < static_cast<ADDR_T>(ATOMIC_TILE)) ? rest
                                                                                          : static_cast<ADDR_T>(ATOMIC_TILE));
        const ADDR_T base = mBegin + done;
        DataCopyExtParams cpIdx{1, n * static_cast<uint32_t>(sizeof(INDICES_T)), 0, 0, 0};
        DataCopyExtParams cpUpd{1, n * static_cast<uint32_t>(sizeof(PARAMS_T)), 0, 0, 0};
        DataCopyPad(idxUb, idxGm[base], cpIdx, DataCopyPadExtParams<INDICES_T>{false, 0, 0, 0});
        DataCopyPad(updUb, xGm[base], cpUpd, DataCopyPadExtParams<PARAMS_T>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_S>(e2s);
        WaitFlag<HardEvent::MTE2_S>(e2s);

        // 原子模式只在整个分片外围开/关一次: 命中元素之间无需反复切换, 省掉每元素的模式切换开销。
        if constexpr (Mode == MODE_MAX) {
            SetAtomicMax<PARAMS_T>();
        } else {
            SetAtomicMin<PARAMS_T>();
        }
        DataCopyExtParams cpOne{1, static_cast<uint32_t>(sizeof(PARAMS_T)), 0, 0, 0};
        for (uint32_t j = 0; j < n; j++) {
            const ADDR_T r = static_cast<ADDR_T>(idxUb.GetValue(j));
            if (r < 0 || r >= varFirstDim) {
                continue; // 越界索引不更新, 与 scalar/sort 路径同口径
            }
            // 命中元素先落到对齐暂存槽起始, 再搬出 —— 见 oneBuf 处注释(UB 侧 32B 对齐硬约束)。
            oneUb.SetValue(0, updUb.GetValue(j));
            SetFlag<HardEvent::S_MTE3>(es3);
            WaitFlag<HardEvent::S_MTE3>(es3);
            DataCopyPad(outputGm[r], oneUb, cpOne);
            // 下一个命中元素会复写同一个暂存槽, 所以要等本次搬出读完再放行标量写。
            SetFlag<HardEvent::MTE3_S>(e3s);
            WaitFlag<HardEvent::MTE3_S>(e3s);
        }
        SetAtomicNone();
        // 下一轮 MTE2 搬入前, 等本轮 MTE3 原子写落完: 复用同一对 UB 暂存槽, 不等会被覆写。
        SetFlag<HardEvent::MTE3_MTE2>(e3v);
        WaitFlag<HardEvent::MTE3_MTE2>(e3v);
    }
}

#endif // SCATTER_REDUCE_COMMON_ATOMIC_H
