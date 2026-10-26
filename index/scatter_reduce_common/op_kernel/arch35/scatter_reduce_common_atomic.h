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
// 64 -> 256: 批末要等本批 MTE3 读完才能覆写槽, 该等待摊到批内每个写上。实测 c_write=42.8ns/次
// 且与 dtype(载荷字节)无关 -> 代价是每次写的固定开销与批末等待, 不是带宽; 放大批次直接摊薄它。
// UB 代价: 槽 256x32B=8KB; 标量栈两个元数据数组约 3KB。
constexpr uint32_t SLOT_NUM = 256U;

// 用 Duplicate 把 dst 填满 MAX/MIN 的单位元。浮点按位模式填 ∓inf(仓内惯例见
// index/apply_top_k_top_p_with_sorted/op_kernel/arch20: FLOAT32_n=0xFF800000 等);
// int8 借 int16 位模式填(0x8080/0x7F7F), 避开窄 dtype 的 Duplicate 支持面。
template <uint8_t Mode, typename T>
__aicore__ inline void FillReduceIdentity(const LocalTensor<T>& dst, uint32_t count)
{
    constexpr bool IS_MAX = (Mode == MODE_MAX);
    if (count == 0) {
        return; // 调用方给 0 时直接返回: 各 Duplicate 对 count=0 的行为不在文档保证内
    }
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
    } else { // int8_t/uint8_t: 两个 lane 一组按 int16 位模式填(窄 dtype 的 Duplicate 支持面不含 int8)
        constexpr int16_t I8_LOW_PAIR = static_cast<int16_t>(0x8080);  // (int8)-128 x2
        constexpr int16_t I8_HIGH_PAIR = static_cast<int16_t>(0x7F7F); // (int8)127 x2
        // 取上整而非 count/2: count 为奇数时下取整会漏掉最后一个字节, count==1 时更会算出 0 ——
        // 那等于"槽没被初始化", UB 残留会被当真值原子写出(静默写错, 不报错)。
        // 多填的那一个字节落在 InitBuffer 的 32B 对齐余量内(int8 张量的实际分配恒为 32B 整数倍),
        // 不会越界; 且它必然在真值写入范围之外, 不影响结果。
        const uint32_t n16 = (count + 1U) / 2U;
        Duplicate(dst.template ReinterpretCast<int16_t>(), IS_MAX ? I8_LOW_PAIR : I8_HIGH_PAIR, n16);
    }
}

// uint8 要走原子, 必须先把值域映射到有硬件原子的 int8 上。
// 映射取 x ^ 0x80: 它是 uint8 -> int8 的保序双射(0->-128, 127->-1, 128->0, 255->127),
// 于是 max_uint8(a,b) == (max_int8(a^0x80, b^0x80)) ^ 0x80, 整型运算、无精度损失。
// 实现不用 Xor: 950 的 Xor 只在 regbase VF(RegTensor/MaskReg)里有, 基础 API 无。改用三步合成
// x^m = (x & ~m) | (~x & m), 在 uint16 lane 上做(Ands 在 950 只支持 int16/uint16, 不支持 uint8;
// Not/Or 支持 uint8 但为统一 lane 宽一并按 uint16 处理)。count 必为偶数: tile 均为 32B 整数倍。
constexpr uint16_t U8_SIGN_PAIR = 0x8080U; // 每字节的符号位
constexpr uint16_t U8_LOW_PAIR = 0x7F7FU;  // 每字节的低 7 位

template <typename T>
__aicore__ inline void FlipSignBitPerByte(const LocalTensor<T>& inout, const LocalTensor<T>& tmpA,
                                          const LocalTensor<T>& tmpB, uint32_t bytes)
{
    const uint32_t n16 = bytes / static_cast<uint32_t>(sizeof(uint16_t));
    LocalTensor<uint16_t> x = inout.template ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> a = tmpA.template ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> b = tmpB.template ReinterpretCast<uint16_t>();
    Ands(a, x, U8_LOW_PAIR, n16);
    Not(b, x, n16);
    PipeBarrier<PIPE_V>();
    Ands(b, b, U8_SIGN_PAIR, n16);
    PipeBarrier<PIPE_V>();
    Or(x, a, b, n16);
    PipeBarrier<PIPE_V>();
}

// var 原地做保序映射: 各核分担一段, 搬入 -> 翻符号位 -> 搬回。
// ⚠️ 不能对空区间提前 return: 调用方随后有集合性 SyncAll, 早退的核会把其他核挂死
// (同 scatter_reduce_common_sort.h:550 的告警)。所以空区间也要走完、只是不搬运。
template <typename PARAMS_T, typename ADDR_T>
__aicore__ inline void FlipVarInPlace(TPipe& pipe, GlobalTensor<PARAMS_T>& varGm, ADDR_T varElems,
                                      ADDR_T blockIdx, ADDR_T blockNum)
{
    constexpr uint32_t XF_TILE = 16U * 1024U; // 每轮搬 16KB, 三块缓冲共 48KB
    TBuf<TPosition::VECCALC> bufX, bufA, bufB;
    pipe.InitBuffer(bufX, XF_TILE);
    pipe.InitBuffer(bufA, XF_TILE);
    pipe.InitBuffer(bufB, XF_TILE);
    LocalTensor<PARAMS_T> x = bufX.Get<PARAMS_T>();
    LocalTensor<PARAMS_T> a = bufA.Get<PARAMS_T>();
    LocalTensor<PARAMS_T> b = bufB.Get<PARAMS_T>();
    const event_t e2v = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_V));
    const event_t ev3 = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE3));
    const event_t e32 = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_MTE2));

    const ADDR_T per = (varElems + blockNum - 1) / blockNum;
    const ADDR_T begin = per * blockIdx;
    const ADDR_T cnt = (begin >= varElems) ? 0 : ((per < varElems - begin) ? per : varElems - begin);
    for (ADDR_T done = 0; done < cnt; done += static_cast<ADDR_T>(XF_TILE)) {
        const ADDR_T rest = cnt - done;
        const uint32_t n = static_cast<uint32_t>(
            (rest < static_cast<ADDR_T>(XF_TILE)) ? rest : static_cast<ADDR_T>(XF_TILE));
        DataCopyExtParams cp{1, n, 0, 0, 0}; // uint8: 元素数 == 字节数
        DataCopyPad(x, varGm[begin + done], cp, DataCopyPadExtParams<PARAMS_T>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_V>(e2v);
        WaitFlag<HardEvent::MTE2_V>(e2v);
        // 尾段可能是奇数字节: 向上取偶做变换, 多翻的那一字节落在搬出长度之外, 不会写回。
        FlipSignBitPerByte<PARAMS_T>(x, a, b, (n + 1U) / 2U * 2U);
        SetFlag<HardEvent::V_MTE3>(ev3);
        WaitFlag<HardEvent::V_MTE3>(ev3);
        DataCopyPad(varGm[begin + done], x, cp);
        SetFlag<HardEvent::MTE3_MTE2>(e32);
        WaitFlag<HardEvent::MTE3_MTE2>(e32);
    }
    // 其它核随后要原子读改写这些字节, 必须先把本核的写回刷出缓存(同 sort 路径 DCCI + SyncAll 的处置)
    AscendC::DataCacheCleanAndInvalid<PARAMS_T, AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                      AscendC::DcciDst::CACHELINE_OUT>(varGm);
    AscendC::SyncAll();
}

// 向量化命中筛选: 把 tile 内落在 [0, varFirstDim) 的元素位置压缩到 posUb, 返回命中数。
//
// 为什么必须做(实测依据): 稀疏档的耗时 100% 花在"逐元素标量读索引判越界"上, 一次原子写都没发生。
//   ScatterMax_L0_004: M=3.48 亿、索引全是 INT64_MAX(全越界), 实测 95263us
//   ≈ 每核 6.2M 次 idxUb.GetValue(j) × ~15ns。批次放大/双缓冲对这一档实测 1.00x(无效),
//   因为瓶颈不在批末等待, 而在 O(M) 的标量读。筛选向量化后标量工作量从 O(M) 降到 O(命中数)。
//
// 实现照 index/non_zero_with_value/op_kernel/arch35/non_zero_with_value_general.h 的压缩范式
// (CompactIdx 的 4 字节分支与 CompactIdxB64): Arange 位置斜坡 + CompareScalar 出掩码 +
// (8 字节再 MaskPack 到 int32 粒度) + GatherMask 压缩 + DataCopyUnAlign 追加 + GetSpr<AR> 取个数。
//
// 越界判定用**无符号单比较**: (unsigned)idx < (unsigned)varFirstDim 等价于 0<=idx<varFirstDim,
// 省掉"两次比较 + 掩码求与"。负索引在无符号下变成极大值, 自然落在界外。
template <typename INDICES_T>
__aicore__ inline uint32_t CompactInRangePos(const LocalTensor<INDICES_T>& idxUb, const LocalTensor<int32_t>& posUb,
                                             uint32_t n, int64_t varFirstDim)
{
    if (n == 0) {
        return 0;
    }
    auto posPtr = (__ubuf__ int32_t*)posUb.GetPhyAddr();
    const uint16_t repeatElm = static_cast<uint16_t>(platform::GetVRegSize() / sizeof(INDICES_T));
    const uint16_t repeatTimes = static_cast<uint16_t>((n + repeatElm - 1U) / repeatElm);
    uint32_t sreg1 = n;
    const int32_t advance = static_cast<int32_t>(repeatElm);
    if constexpr (sizeof(INDICES_T) == sizeof(int64_t)) {
        auto idxPtr = (__ubuf__ uint64_t*)idxUb.GetPhyAddr();
        const uint64_t dimU = static_cast<uint64_t>(varFirstDim);
        __VEC_SCOPE__
        {
            AscendC::Reg::ClearSpr<AscendC::SpecialPurposeReg::AR>();
            AscendC::Reg::UnalignReg ureg;
            AscendC::Reg::RegTensor<int32_t> idsReg, sqzIdx;
            AscendC::Reg::RegTensor<uint64_t> xReg;
            AscendC::Reg::MaskReg cmpReg, packedMask;
            AscendC::Reg::MaskReg preg = AscendC::Reg::CreateMask<int32_t, AscendC::Reg::MaskPattern::ALL>();
            AscendC::Reg::Arange(idsReg, (int32_t)0);
            for (uint16_t i = 0; i < repeatTimes; i++) {
                AscendC::Reg::MaskReg pnum = AscendC::Reg::UpdateMask<uint64_t>(sreg1);
                AscendC::Reg::AddrReg off = AscendC::Reg::CreateAddrReg<uint64_t>(i, repeatElm);
                AscendC::Reg::DataCopy(xReg, idxPtr, off);
                AscendC::Reg::CompareScalar<uint64_t, CMPMODE::LT>(cmpReg, xReg, dimU, pnum);
                AscendC::Reg::MaskPack<AscendC::Reg::HighLowPart::LOWEST>(packedMask, cmpReg);
                AscendC::Reg::GatherMask<int32_t, AscendC::Reg::GatherMaskMode::STORE_REG>(sqzIdx, idsReg, packedMask);
                AscendC::Reg::DataCopyUnAlign<int32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(posPtr, sqzIdx, ureg);
                AscendC::Reg::Adds(idsReg, idsReg, advance, preg);
            }
            AscendC::Reg::DataCopyUnAlignPost(posPtr, ureg);
        }
    } else {
        auto idxPtr = (__ubuf__ uint32_t*)idxUb.GetPhyAddr();
        const uint32_t dimU = static_cast<uint32_t>(varFirstDim);
        __VEC_SCOPE__
        {
            AscendC::Reg::ClearSpr<AscendC::SpecialPurposeReg::AR>();
            AscendC::Reg::UnalignReg ureg;
            AscendC::Reg::RegTensor<int32_t> idsReg, sqzIdx;
            AscendC::Reg::RegTensor<uint32_t> xReg;
            AscendC::Reg::MaskReg cmpReg;
            AscendC::Reg::MaskReg preg = AscendC::Reg::CreateMask<int32_t, AscendC::Reg::MaskPattern::ALL>();
            AscendC::Reg::Arange(idsReg, (int32_t)0);
            for (uint16_t i = 0; i < repeatTimes; i++) {
                AscendC::Reg::MaskReg pnum = AscendC::Reg::UpdateMask<uint32_t>(sreg1);
                AscendC::Reg::AddrReg off = AscendC::Reg::CreateAddrReg<uint32_t>(i, repeatElm);
                AscendC::Reg::DataCopy(xReg, idxPtr, off);
                AscendC::Reg::CompareScalar<uint32_t, CMPMODE::LT>(cmpReg, xReg, dimU, pnum);
                AscendC::Reg::GatherMask<int32_t, AscendC::Reg::GatherMaskMode::STORE_REG>(sqzIdx, idsReg, cmpReg);
                AscendC::Reg::DataCopyUnAlign<int32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(posPtr, sqzIdx, ureg);
                AscendC::Reg::Adds(idsReg, idsReg, advance, preg);
            }
            AscendC::Reg::DataCopyUnAlignPost(posPtr, ureg);
        }
    }
    return static_cast<uint32_t>(AscendC::Reg::GetSpr<AscendC::SpecialPurposeReg::AR>() / sizeof(int32_t));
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
    // 向量化筛选的输出: tile 内命中元素的局部位置(int32), 最坏情形全命中故按 tile 等长开。
    TBuf<TPosition::VECCALC> posBuf;
    pipe.InitBuffer(posBuf, ATOMIC_TILE * sizeof(int32_t));
    LocalTensor<INDICES_T> idxUb = idxBuf.Get<INDICES_T>();
    LocalTensor<PARAMS_T> updUb = updBuf.Get<PARAMS_T>();
    LocalTensor<PARAMS_T> slotUb = slotBuf.Get<PARAMS_T>();
    LocalTensor<int32_t> posUb = posBuf.Get<int32_t>();
    // uint8 变换的两块临时缓冲(与 updates tile 等宽)。非 uint8 时不分配, 不占 UB。
    TBuf<TPosition::VECCALC> xfABuf, xfBBuf;
    LocalTensor<PARAMS_T> xfA, xfB;
    if constexpr (AscendC::IsSameType<PARAMS_T, uint8_t>::value) {
        pipe.InitBuffer(xfABuf, ATOMIC_TILE * sizeof(PARAMS_T));
        pipe.InitBuffer(xfBBuf, ATOMIC_TILE * sizeof(PARAMS_T));
        xfA = xfABuf.Get<PARAMS_T>();
        xfB = xfBBuf.Get<PARAMS_T>();
    }

    const event_t e2s = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_S));
    const event_t e2v = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_V));
    const event_t es3 = static_cast<event_t>(pipe.FetchEventID(HardEvent::S_MTE3));
    const event_t e3v = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_V));
    const event_t evs = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_S));
    const event_t e32 = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_MTE2));

    // uint8 无硬件原子 -> 先把 var 与 updates 保序映射到 int8 域(x^0x80), 原子按 int8 下发, 收尾再映射回来。
    constexpr bool XFORM = AscendC::IsSameType<PARAMS_T, uint8_t>::value;
    if constexpr (XFORM) {
        FlipVarInPlace<PARAMS_T, ADDR_T>(pipe, outputGm, varFirstDim, blockIdx, blockNum);
    }

    // 原子模式在整个核的处理外围开/关一次。Duplicate 只写 UB, 不受原子模式影响。
    if constexpr (XFORM) {
        if constexpr (Mode == MODE_MAX) {
            SetAtomicMax<int8_t>();
        } else {
            SetAtomicMin<int8_t>();
        }
    } else if constexpr (Mode == MODE_MAX) {
        SetAtomicMax<PARAMS_T>();
    } else {
        SetAtomicMin<PARAMS_T>();
    }
    // 变换域下的单位元: int8 的 min/max(0x80 / 0x7F), 恰好对应 uint8 的 0 / 255。
    // FillReduceIdentity 对 uint8 落到 int8 分支, 填的就是这两个位模式, 无需额外处理。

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
        if constexpr (XFORM) { // updates 也要进变换域, 才能与已变换的 var 正确比较
            SetFlag<HardEvent::MTE2_V>(e2v);
            WaitFlag<HardEvent::MTE2_V>(e2v);
            FlipSignBitPerByte<PARAMS_T>(updUb, xfA, xfB, (n + 1U) / 2U * 2U);
            SetFlag<HardEvent::V_S>(evs);
            WaitFlag<HardEvent::V_S>(evs);
        }
        // 向量化筛选: 先把命中位置压缩出来, 整 tile 无命中就直接跳过(不再逐元素标量读)。
        SetFlag<HardEvent::MTE2_V>(e2v);
        WaitFlag<HardEvent::MTE2_V>(e2v);
        const uint32_t hits = CompactInRangePos<INDICES_T>(idxUb, posUb, n, static_cast<int64_t>(varFirstDim));
        SetFlag<HardEvent::MTE2_S>(e2s);
        WaitFlag<HardEvent::MTE2_S>(e2s);
        SetFlag<HardEvent::V_S>(evs);
        WaitFlag<HardEvent::V_S>(evs);

        for (uint32_t k = 0; k < hits; k++) {
            const uint32_t j = static_cast<uint32_t>(posUb.GetValue(k));
            const ADDR_T r = static_cast<ADDR_T>(idxUb.GetValue(j));
            if (r < 0 || r >= varFirstDim) {
                continue; // 兜底: 筛选已排除, 这里只防御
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
    if constexpr (XFORM) {
        // 所有核的原子写必须落完才能逆变换, 否则会把别人还没写的值提前还原。
        AscendC::DataCacheCleanAndInvalid<PARAMS_T, AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                          AscendC::DcciDst::CACHELINE_OUT>(outputGm);
        AscendC::SyncAll();
        FlipVarInPlace<PARAMS_T, ADDR_T>(pipe, outputGm, varFirstDim, blockIdx, blockNum); // x^0x80 自逆
    }
}


// sliceSize>=2, MAX/MIN: 与 ss==1 同机理, 只是每个命中搬 sliceSize 个**连续**元素。
// 独立成函数、不改 AtomicReduceRow1D —— 上一版把两者合并改写, 结果 ss==1 也一起崩,
// 归因花了四轮。此处 ss==1 的已验证路径一行不动。
//
// 写回仍按 32B granule 对齐: 命中区间 [r*ss, r*ss+ss) 起址向下对齐、末址向上对齐,
// 非真值槽位填单位元, 故邻居不变; 尾部只截长度、起址保持对齐, 不越界写出 var。
// 槽宽 = ss + 2*GRAN_ELEMS(小切片最多跨 2 个 granule)。槽数与 tile 都按 UB 预算反解,
// 装不下就少开几个槽; 连一个槽都装不下时返回 false, 由调用方回落排序路径(不拒收)。
template <uint8_t Mode, typename PARAMS_T, typename INDICES_T, typename ADDR_T>
__aicore__ inline bool AtomicReduceSliceN(TPipe& pipe, GlobalTensor<INDICES_T>& idxGm, GlobalTensor<PARAMS_T>& xGm,
                                          GlobalTensor<PARAMS_T>& outputGm, ADDR_T M, ADDR_T varFirstDim,
                                          ADDR_T sliceSize, ADDR_T blockIdx, ADDR_T blockNum)
{
    constexpr uint32_t GRAN_ELEMS = UB_BLOCK_BYTES / sizeof(PARAMS_T);
    constexpr uint32_t SLOT_BUDGET = 32U * 1024U; // 槽缓冲预算
    constexpr uint32_t UPD_BUDGET = 48U * 1024U;  // updates 暂存预算
    // 槽宽向上取整到 granule 倍数, 两个原因:
    //   1) 每个槽的起址必须 32B 对齐 —— 原子 DMA 的 UB 源地址有此要求;
    //   2) FillReduceIdentity 的 int8 分支按 count/2 填 int16, 槽宽为奇数时末字节不被填,
    //      残留数据会被当真值写出(静态自查抓到, 未上机)。
    const uint32_t slotSpan =
        (static_cast<uint32_t>(sliceSize) + 2U * GRAN_ELEMS + GRAN_ELEMS - 1U) / GRAN_ELEMS * GRAN_ELEMS;
    const uint32_t slotBytes = slotSpan * static_cast<uint32_t>(sizeof(PARAMS_T));
    if (blockNum <= 0 || sliceSize < 2 || slotBytes > SLOT_BUDGET) {
        return false; // 切片过宽, 回落排序
    }
    uint32_t slotN = SLOT_BUDGET / slotBytes;
    if (slotN > SLOT_NUM) {
        slotN = SLOT_NUM;
    }
    const uint64_t sliceBytes = static_cast<uint64_t>(sliceSize) * sizeof(PARAMS_T);
    uint32_t tile = ATOMIC_TILE;
    if (static_cast<uint64_t>(tile) * sliceBytes > UPD_BUDGET) {
        const uint64_t t = UPD_BUDGET / sliceBytes;
        tile = (t == 0) ? 1U : static_cast<uint32_t>(t);
    }

    const ADDR_T per = (M + blockNum - 1) / blockNum;
    const ADDR_T mBegin = per * blockIdx;
    if (mBegin >= M) {
        return true; // 尾部空核: 本路径已接管, 不回落
    }
    const ADDR_T mLeft = M - mBegin;
    const ADDR_T mCount = (per < mLeft) ? per : mLeft;
    const ADDR_T varElems = varFirstDim * sliceSize;

    TBuf<TPosition::VECCALC> idxBuf, updBuf, slotBuf, posBuf;
    pipe.InitBuffer(idxBuf, tile * sizeof(INDICES_T));
    pipe.InitBuffer(updBuf, static_cast<uint32_t>(tile * sliceBytes));
    pipe.InitBuffer(slotBuf, slotN * slotBytes);
    pipe.InitBuffer(posBuf, tile * sizeof(int32_t));
    LocalTensor<INDICES_T> idxUb = idxBuf.Get<INDICES_T>();
    LocalTensor<PARAMS_T> updUb = updBuf.Get<PARAMS_T>();
    LocalTensor<PARAMS_T> slotUb = slotBuf.Get<PARAMS_T>();
    LocalTensor<int32_t> posUb = posBuf.Get<int32_t>();

    const event_t e2s = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_S));
    const event_t e2v = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_V));
    const event_t es3 = static_cast<event_t>(pipe.FetchEventID(HardEvent::S_MTE3));
    const event_t e3v = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_V));
    const event_t evs = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_S));
    const event_t e32 = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_MTE2));

    if constexpr (Mode == MODE_MAX) {
        SetAtomicMax<PARAMS_T>();
    } else {
        SetAtomicMin<PARAMS_T>();
    }

    ADDR_T batchDst[SLOT_NUM];
    uint32_t batchLen[SLOT_NUM];
    uint32_t batchCnt = 0;
    bool slotsDirty = false;

    for (ADDR_T done = 0; done < mCount; done += static_cast<ADDR_T>(tile)) {
        const ADDR_T rest = mCount - done;
        const uint32_t n =
            static_cast<uint32_t>((rest < static_cast<ADDR_T>(tile)) ? rest : static_cast<ADDR_T>(tile));
        const ADDR_T base = mBegin + done;
        DataCopyExtParams cpIdx{1, n * static_cast<uint32_t>(sizeof(INDICES_T)), 0, 0, 0};
        DataCopyExtParams cpUpd{1, static_cast<uint32_t>(n * sliceBytes), 0, 0, 0};
        DataCopyPad(idxUb, idxGm[base], cpIdx, DataCopyPadExtParams<INDICES_T>{false, 0, 0, 0});
        DataCopyPad(updUb, xGm[base * sliceSize], cpUpd, DataCopyPadExtParams<PARAMS_T>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_V>(e2v);
        WaitFlag<HardEvent::MTE2_V>(e2v);
        const uint32_t hits = CompactInRangePos<INDICES_T>(idxUb, posUb, n, static_cast<int64_t>(varFirstDim));
        SetFlag<HardEvent::MTE2_S>(e2s);
        WaitFlag<HardEvent::MTE2_S>(e2s);
        SetFlag<HardEvent::V_S>(evs);
        WaitFlag<HardEvent::V_S>(evs);

        for (uint32_t k = 0; k < hits; k++) {
            const uint32_t j = static_cast<uint32_t>(posUb.GetValue(k));
            const ADDR_T r = static_cast<ADDR_T>(idxUb.GetValue(j));
            if (r < 0 || r >= varFirstDim) {
                continue;
            }
            if (batchCnt == 0) {
                if (slotsDirty) {
                    SetFlag<HardEvent::MTE3_V>(e3v);
                    WaitFlag<HardEvent::MTE3_V>(e3v);
                }
                FillReduceIdentity<Mode, PARAMS_T>(slotUb, slotN * slotSpan);
                SetFlag<HardEvent::V_S>(evs);
                WaitFlag<HardEvent::V_S>(evs);
                slotsDirty = true;
            }
            const ADDR_T s = r * sliceSize;
            const ADDR_T g = s / static_cast<ADDR_T>(GRAN_ELEMS) * static_cast<ADDR_T>(GRAN_ELEMS);
            const uint32_t off = static_cast<uint32_t>(s - g);
            uint32_t span = (off + static_cast<uint32_t>(sliceSize) + GRAN_ELEMS - 1U) / GRAN_ELEMS * GRAN_ELEMS;
            if (g + static_cast<ADDR_T>(span) > varElems) {
                span = static_cast<uint32_t>(varElems - g);
            }
            const uint32_t slotOff = batchCnt * slotSpan;
            for (ADDR_T q = 0; q < sliceSize; q++) {
                slotUb.SetValue(slotOff + off + static_cast<uint32_t>(q),
                                updUb.GetValue(static_cast<uint32_t>(j * sliceSize + q)));
            }
            batchDst[batchCnt] = g;
            batchLen[batchCnt] = span;
            batchCnt++;

            if (batchCnt == slotN) {
                SetFlag<HardEvent::S_MTE3>(es3);
                WaitFlag<HardEvent::S_MTE3>(es3);
                for (uint32_t t2 = 0; t2 < batchCnt; t2++) {
                    DataCopyExtParams cpOut{1, batchLen[t2] * static_cast<uint32_t>(sizeof(PARAMS_T)), 0, 0, 0};
                    DataCopyPad(outputGm[batchDst[t2]], slotUb[t2 * slotSpan], cpOut);
                }
                batchCnt = 0;
            }
        }
        if (batchCnt > 0) { // 本轮尾批必须在覆写 updUb 前下发完
            SetFlag<HardEvent::S_MTE3>(es3);
            WaitFlag<HardEvent::S_MTE3>(es3);
            for (uint32_t t2 = 0; t2 < batchCnt; t2++) {
                DataCopyExtParams cpOut{1, batchLen[t2] * static_cast<uint32_t>(sizeof(PARAMS_T)), 0, 0, 0};
                DataCopyPad(outputGm[batchDst[t2]], slotUb[t2 * slotSpan], cpOut);
            }
            batchCnt = 0;
        }
        SetFlag<HardEvent::MTE3_MTE2>(e32);
        WaitFlag<HardEvent::MTE3_MTE2>(e32);
    }
    SetAtomicNone();
    return true;
}

#endif // SCATTER_REDUCE_COMMON_ATOMIC_H
