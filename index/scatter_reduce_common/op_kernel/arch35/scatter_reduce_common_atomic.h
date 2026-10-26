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
 *        of the global index sort. 硬件在写回时完成"同一行多次更新的折叠", 所以不需要先排序聚合。
 *
 * 为什么 MAX/MIN 能用原子, 而 MUL/DIV 不能:
 *   - MAX/MIN 可结合可交换, 且结果恒为某个输入, 不存在溢出(scalar.h: "MAX/MIN never overflow")。
 *     乱序归约与参考实现一致, 不引入不确定性。
 *   - MUL 的跨核 partial 会脱离 var 量级约束而溢出, DIV 不可交换; 两者都没有对应的硬件原子指令。
 *
 * 写回按 32B granule 对齐整块下发, 非目标槽位填该 dtype 的 MAX/MIN 单位元(浮点取 ∓inf):
 *   - 原子写的源/目的都落在 32B 边界, 不依赖"亚 32B 非对齐原子写"这一未经文档确认的行为;
 *   - 邻居不被改动, 因为 max(x, -inf) == x。非饱和模式下 max(nan, -inf) == nan, NaN 邻居同样存活
 *     (docs/zh/api/appendix/atomic_operations_interface_boundary_value_summary.md 表2; 该表标注覆盖
 *     A2/A3, 950 由 ±0/NaN 档用例实测确认)。整型无 inf, 单位元取 dtype 的 lowest/highest。
 *   - 尾部 granule 只截短长度、起址仍对齐, 不会越界写到 var 之外。
 *
 * 同步按批摊薄: 命中元素先逐个落到 SLOT_NUM 个 32B 槽, 每批只做一次 S->MTE3 与一次 MTE3->V。
 * 逐元素 set/wait 会把所有原子写串行化, 那是比排序更高的天花板。
 *
 * ⚠️ 本文件只服务 sliceSize==1。sliceSize>=2 的推广(命中切片按 granule 对齐 + 对齐档零暂存直搬)写过一版,
 * 实测三例(含原本正常的稀疏档)全部设备侧 EZ9999, 已整体撤回。再做必须单独一轮增量验证、不与其它改动同批
 * —— 本轮因为攒了三项未验证改动, 连续误判了三次根因(消融补丁/FetchEventID/标量栈规模)。
 *
 * FRAGMENT header: #include'd from the dispatcher INSIDE namespace ScatterReduceCommon, after the
 * `using namespace AscendC`. 与 scatter_reduce_common_scalar.h 同款约定, 不独立编译。
 */
#ifndef SCATTER_REDUCE_COMMON_ATOMIC_H
#define SCATTER_REDUCE_COMMON_ATOMIC_H

// 硬件原子 Max/Min 的 dtype 支持面, 取自 SetAtomicMax/SetAtomicMin 的"数据类型"章节
// (docs/zh/api/SIMD-API/basic_api/atomic_operations/SetAtomicMax_ISASI.md: int8_t/int16_t/half/
// bfloat16_t/int32_t/float)。uint8/int64 不在其中, 继续走排序路径。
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
// 一批同时在飞的 granule 槽数。槽越多批末的等待越摊薄, 32B*64=2KB 的 UB 代价可忽略。
constexpr uint32_t SLOT_NUM = 64U;

// 用 Duplicate 把 dst 填满 MAX/MIN 的单位元。浮点按位模式填 ∓inf(仓内惯例见
// index/apply_top_k_top_p_with_sorted/op_kernel/arch20: FLOAT32_n=0xFF800000 等);
// int8 借 int16 位模式填(0x8080/0x7F7F), 避开窄 dtype 的 Duplicate 支持面。
template <uint8_t Mode, typename T>
__aicore__ inline void FillReduceIdentity(const LocalTensor<T>& dst, uint32_t count)
{
    constexpr bool IS_MAX = (Mode == MODE_MAX);
    if constexpr (AscendC::IsSameType<T, float>::value) {
        constexpr int32_t NEG_INF_F32 = static_cast<int32_t>(0xFF800000);
        constexpr int32_t POS_INF_F32 = static_cast<int32_t>(0x7F800000);
        Duplicate(dst.template ReinterpretCast<int32_t>(), IS_MAX ? NEG_INF_F32 : POS_INF_F32, count);
    } else if constexpr (AscendC::IsSameType<T, half>::value) {
        constexpr int16_t NEG_INF_F16 = static_cast<int16_t>(0xFC00);
        constexpr int16_t POS_INF_F16 = static_cast<int16_t>(0x7C00);
        Duplicate(dst.template ReinterpretCast<int16_t>(), IS_MAX ? NEG_INF_F16 : POS_INF_F16, count);
    } else if constexpr (AscendC::IsSameType<T, bfloat16_t>::value) {
        constexpr int16_t NEG_INF_BF16 = static_cast<int16_t>(0xFF80);
        constexpr int16_t POS_INF_BF16 = static_cast<int16_t>(0x7F80);
        Duplicate(dst.template ReinterpretCast<int16_t>(), IS_MAX ? NEG_INF_BF16 : POS_INF_BF16, count);
    } else if constexpr (AscendC::IsSameType<T, int32_t>::value) {
        constexpr int32_t I32_LOW = static_cast<int32_t>(0x80000000);
        constexpr int32_t I32_HIGH = static_cast<int32_t>(0x7FFFFFFF);
        Duplicate(dst.template ReinterpretCast<int32_t>(), IS_MAX ? I32_LOW : I32_HIGH, count);
    } else if constexpr (AscendC::IsSameType<T, int16_t>::value) {
        constexpr int16_t I16_LOW = static_cast<int16_t>(0x8000);
        constexpr int16_t I16_HIGH = static_cast<int16_t>(0x7FFF);
        Duplicate(dst.template ReinterpretCast<int16_t>(), IS_MAX ? I16_LOW : I16_HIGH, count);
    } else { // int8_t: 两个 lane 一组按 int16 位模式填
        constexpr int16_t I8_LOW_PAIR = static_cast<int16_t>(0x8080);  // (int8)-128 x2
        constexpr int16_t I8_HIGH_PAIR = static_cast<int16_t>(0x7F7F); // (int8)127 x2
        Duplicate(dst.template ReinterpretCast<int16_t>(), IS_MAX ? I8_LOW_PAIR : I8_HIGH_PAIR, count / 2);
    }
}

// sliceSize==1, MAX/MIN: 按 M 均分到各核, 命中元素按 32B granule 原子写回。
// 越界索引(r<0 || r>=varFirstDim)直接跳过 —— 与 scalar/sort 两条路径同一口径(都是 continue), 不钳位。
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

    // 一个 granule = 32B = GRAN_ELEMS 个元素; 原子写的最小对齐单位。
    constexpr uint32_t GRAN_ELEMS = UB_BLOCK_BYTES / sizeof(PARAMS_T);

    TBuf<TPosition::VECCALC> idxBuf, updBuf, slotBuf;
    pipe.InitBuffer(idxBuf, ATOMIC_TILE * sizeof(INDICES_T));
    pipe.InitBuffer(updBuf, ATOMIC_TILE * sizeof(PARAMS_T));
    pipe.InitBuffer(slotBuf, SLOT_NUM * UB_BLOCK_BYTES);
    LocalTensor<INDICES_T> idxUb = idxBuf.Get<INDICES_T>();
    LocalTensor<PARAMS_T> updUb = updBuf.Get<PARAMS_T>();
    LocalTensor<PARAMS_T> slotUb = slotBuf.Get<PARAMS_T>();

    const event_t e2s = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_S));
    const event_t es3 = static_cast<event_t>(pipe.FetchEventID(HardEvent::S_MTE3));
    const event_t e3v = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_V));
    const event_t evs = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_S));
    const event_t e32 = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_MTE2));

    // 原子模式在整个核的处理外围开/关一次。Duplicate 只写 UB, 不受原子模式影响。
    if constexpr (Mode == MODE_MAX) {
        SetAtomicMax<PARAMS_T>();
    } else {
        SetAtomicMin<PARAMS_T>();
    }

    // 一批内各命中的 granule 起址与下发长度, 供第二轮下发搬运时复用。
    ADDR_T batchGran[SLOT_NUM];
    uint32_t batchLen[SLOT_NUM];
    uint32_t batchCnt = 0;
    bool slotsDirty = false; // slotUb 是否已被上一批写脏(决定首批是否要等 MTE3)

    for (ADDR_T done = 0; done < mCount; done += static_cast<ADDR_T>(ATOMIC_TILE)) {
        const ADDR_T rest = mCount - done;
        const uint32_t n = static_cast<uint32_t>(
            (rest < static_cast<ADDR_T>(ATOMIC_TILE)) ? rest : static_cast<ADDR_T>(ATOMIC_TILE));
        const ADDR_T base = mBegin + done;
        DataCopyExtParams cpIdx{1, n * static_cast<uint32_t>(sizeof(INDICES_T)), 0, 0, 0};
        DataCopyExtParams cpUpd{1, n * static_cast<uint32_t>(sizeof(PARAMS_T)), 0, 0, 0};
        DataCopyPad(idxUb, idxGm[base], cpIdx, DataCopyPadExtParams<INDICES_T>{false, 0, 0, 0});
        DataCopyPad(updUb, xGm[base], cpUpd, DataCopyPadExtParams<PARAMS_T>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_S>(e2s);
        WaitFlag<HardEvent::MTE2_S>(e2s);

        for (uint32_t j = 0; j < n; j++) {
            const ADDR_T r = static_cast<ADDR_T>(idxUb.GetValue(j));
            if (r < 0 || r >= varFirstDim) {
                continue; // 越界索引不更新
            }
            if (batchCnt == 0) {
                // 新一批: 整块填单位元。上一批的搬出必须读完才能覆写(WAR), 故先等 MTE3。
                if (slotsDirty) {
                    SetFlag<HardEvent::MTE3_V>(e3v);
                    WaitFlag<HardEvent::MTE3_V>(e3v);
                }
                FillReduceIdentity<Mode, PARAMS_T>(slotUb, SLOT_NUM * GRAN_ELEMS);
                SetFlag<HardEvent::V_S>(evs);
                WaitFlag<HardEvent::V_S>(evs);
                slotsDirty = true;
            }
            const ADDR_T gran = r / static_cast<ADDR_T>(GRAN_ELEMS) * static_cast<ADDR_T>(GRAN_ELEMS);
            const ADDR_T tail = varFirstDim - gran;
            batchGran[batchCnt] = gran;
            batchLen[batchCnt] =
                (tail < static_cast<ADDR_T>(GRAN_ELEMS)) ? static_cast<uint32_t>(tail) : GRAN_ELEMS;
            slotUb.SetValue(batchCnt * GRAN_ELEMS + static_cast<uint32_t>(r - gran), updUb.GetValue(j));
            batchCnt++;

            if (batchCnt == SLOT_NUM) {
                SetFlag<HardEvent::S_MTE3>(es3);
                WaitFlag<HardEvent::S_MTE3>(es3);
                for (uint32_t s = 0; s < batchCnt; s++) {
                    DataCopyExtParams cpOut{1, batchLen[s] * static_cast<uint32_t>(sizeof(PARAMS_T)), 0, 0, 0};
                    DataCopyPad(outputGm[batchGran[s]], slotUb[s * GRAN_ELEMS], cpOut);
                }
                batchCnt = 0;
            }
        }
        // 下一轮 MTE2 搬入前等本轮 MTE3 落完: idx/upd 缓冲会被覆写。
        SetFlag<HardEvent::MTE3_MTE2>(e32);
        WaitFlag<HardEvent::MTE3_MTE2>(e32);
    }

    if (batchCnt > 0) { // 尾批
        SetFlag<HardEvent::S_MTE3>(es3);
        WaitFlag<HardEvent::S_MTE3>(es3);
        for (uint32_t s = 0; s < batchCnt; s++) {
            DataCopyExtParams cpOut{1, batchLen[s] * static_cast<uint32_t>(sizeof(PARAMS_T)), 0, 0, 0};
            DataCopyPad(outputGm[batchGran[s]], slotUb[s * GRAN_ELEMS], cpOut);
        }
    }
    SetAtomicNone();
}

#endif // SCATTER_REDUCE_COMMON_ATOMIC_H
