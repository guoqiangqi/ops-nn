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
 *     ascend910b/ascend910_93, ascend950 由 ±0/NaN 档用例实测确认)。整型无 inf, 单位元取 dtype 的 lowest/highest。
 *   - 尾部 granule 只截短长度、起址仍对齐, 不会越界写到 var 之外。
 *
 * 同步按批摊薄: 命中元素先逐个落到 SLOT_NUM_MAX 个 32B 槽, 每批只做一次 S->MTE3 与一次 MTE3->V。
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

// uint8 没有硬件原子, 但 x^0x80 是 uint8 -> int8 的**保序双射**(0->-128, 127->-1, 128->0, 255->127),
// 于是 max_uint8(a,b) == max_int8(a^0x80, b^0x80) ^ 0x80, 整型运算无精度损失, 可以借 int8 的原子跑。
// ⚠️ 该变换只在 sliceSize==1 的 AtomicReduceRow1D 里接完整(var 原地翻转 + updates 逐 tile 翻转 +
//    收尾 DCCI/SyncAll 后翻回); AtomicReduceSliceN **没接**。所以本判据只能用于 ss==1 的入口,
//    ss>=2 的 uint8 仍按 IsAtomicMaxMinSupported 落到排序路径。
template <typename T>
__aicore__ inline constexpr bool IsAtomicMaxMinUsableRow1D()
{
    return IsAtomicMaxMinSupported<T>() || AscendC::IsSameType<T, uint8_t>::value;
}

// 每轮搬入的 index 数与批内槽数都由 host 按实测 UB 反解后经 tiling 下发(ResolveAtomicUbSpec:
// idx + updates + 槽 + pos 四块真的放得下才算, 装不下就折半, 保底各留一份、绝不拒收)。
// 这里只保留**编译期上限** —— 批内元数据数组开在标量栈上, 尺寸必须是编译期常量;
// 运行时实际条数取 min(tiling 下发值, 上限)。
constexpr uint32_t ATOMIC_TILE_MAX = 4096U;
// 在飞 granule 槽数。**抬它无效, 已实测**: 2026-10-28 把 256->1024 在写主导档(含靶子 L1_086/
// L1_1185)实测 6/6 全 1.000x。结论: 原子写已经是流水化的, 瓶颈不在"在飞数量不够", 而在
// 每次 32B 事务的固定开销(42.8ns, 与载荷字节无关)。交接件把"批次放大"列为失败尝试但理由写错了
// (它那次测在零原子写的扫描主导档上, 等于没测); 这里补上正确的证据, 别再试第三次。
constexpr uint32_t SLOT_NUM_MAX = 256U;

// 用 Duplicate 把 dst 填满 MAX/MIN 的单位元。浮点按位模式填 ∓inf(仓内惯例见
// index/apply_top_k_top_p_with_sorted/op_kernel/arch20: FLOAT32_n=0xFF800000 等);
// int8 借 int16 位模式填(0x8080/0x7F7F), 避开窄 dtype 的 Duplicate 支持面。
//
// 🔴 U8_XFORMED = 累加器是否活在 x^0x80 的**翻转域**。单位元取值由"域"决定, 不只由 dtype 决定:
//   - true : uint8 走变换路径(AtomicReduceRow1D / AtomicReduceSliceN), acc 实为 int8 域,
//            单位元取 int8 的 0x80/0x7F —— 与 var/updates 的翻转值同域;
//   - false: 在**原生 uint8 域**折叠(UbResidentReduceRow1D 的 workspace 跨核合并, 它刻意不做变换),
//            单位元必须取 uint8 自己的 0x00/0xFF。
// 填错会被数据掩盖而非报错: MAX 填成 0x80 时, 所有 <=128 的数据都被压成 128, 而含 255 的用例
// (泛化集的 *_extreme 轴)却因 max(128,255)=255 恰好通过 —— 假阴性。
// 实证: 泛化 case00064_*(uint8, ss=48) bin_precision=0.0%, 全 48 个输出元素恒为 128。
// int8 不受本参数影响(它没有变换域, 0x80 就是 INT8_MIN)。
template <uint8_t Mode, typename T, bool U8_XFORMED>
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
    } else if constexpr (AscendC::IsSameType<T, uint8_t>::value && !U8_XFORMED) {
        // 原生 uint8 域: 单位元是 uint8 自己的下/上界, 不是 int8 的
        constexpr int16_t U8_LOW_PAIR = static_cast<int16_t>(0x0000);  // (uint8)0 x2
        constexpr int16_t U8_HIGH_PAIR = static_cast<int16_t>(0xFFFF); // (uint8)255 x2
        const uint32_t n16 = (count + 1U) / 2U;                        // 取上整, 理由同下面 int8 分支
        Duplicate(dst.template ReinterpretCast<int16_t>(), IS_MAX ? U8_LOW_PAIR : U8_HIGH_PAIR, n16);
    } else { // int8_t, 或 uint8 的翻转域: 两个 lane 一组按 int16 位模式填(窄 dtype 的 Duplicate 支持面不含 int8)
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
__aicore__ inline void FlipVarInPlace(TPipe& pipe, GlobalTensor<PARAMS_T>& varGm, ADDR_T varElems, ADDR_T blockIdx,
                                      ADDR_T blockNum)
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
        const uint32_t n = static_cast<uint32_t>((rest < static_cast<ADDR_T>(XF_TILE)) ? rest :
                                                                                         static_cast<ADDR_T>(XF_TILE));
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
    AscendC::DataCacheCleanAndInvalid<PARAMS_T, AscendC::CacheLine::ENTIRE_DATA_CACHE, AscendC::DcciDst::CACHELINE_OUT>(
        varGm);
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
                AscendC::Reg::DataCopyUnAlign<int32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(posPtr, sqzIdx,
                                                                                                    ureg);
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
                AscendC::Reg::DataCopyUnAlign<int32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(posPtr, sqzIdx,
                                                                                                    ureg);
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
                                         ADDR_T blockIdx, ADDR_T blockNum, uint32_t tileN, uint32_t slotsN)
{
    if (blockNum <= 0) {
        return;
    }
    const ADDR_T per = (M + blockNum - 1) / blockNum;
    const ADDR_T mBegin = per * blockIdx;
    // 🔴 尾部空核**不得提前 return**: uint8 走 XFORM 时 FlipVarInPlace 里有集合性 SyncAll,
    //    早退的核会把其余还有活的核全部挂死(同 scatter_reduce_common_sort.h:546-552 的告警)。
    //    空核照样走完全程, 只是 mCount=0 ⇒ 搬运循环不进、batchCnt 恒 0 ⇒ 尾部刷也是空转。
    //    blockNum <= M 不保证没有空核: M=100/blockNum=56 时 per=2, blockIdx>=50 的核就是空的。
    const ADDR_T mLeft = (mBegin >= M) ? static_cast<ADDR_T>(0) : (M - mBegin);
    const ADDR_T mCount = (mLeft == 0) ? static_cast<ADDR_T>(0) : ((per < mLeft) ? per : mLeft);

    // 一个 granule = 32B = GRAN_ELEMS 个元素; 原子写的最小对齐单位。
    constexpr uint32_t GRAN_ELEMS = UB_BLOCK_BYTES / sizeof(PARAMS_T);

    TBuf<TPosition::VECCALC> idxBuf, updBuf, slotBuf;
    // 缓冲按 tiling 下发的实际规格开, 不按编译期上限开 —— 上限只约束栈数组。
    pipe.InitBuffer(idxBuf, tileN * sizeof(INDICES_T));
    pipe.InitBuffer(updBuf, tileN * sizeof(PARAMS_T));
    pipe.InitBuffer(slotBuf, slotsN * UB_BLOCK_BYTES);
    // 向量化筛选的输出: tile 内命中元素的局部位置(int32), 最坏情形全命中故按 tile 等长开。
    TBuf<TPosition::VECCALC> posBuf;
    pipe.InitBuffer(posBuf, tileN * sizeof(int32_t));
    LocalTensor<INDICES_T> idxUb = idxBuf.Get<INDICES_T>();
    LocalTensor<PARAMS_T> updUb = updBuf.Get<PARAMS_T>();
    LocalTensor<PARAMS_T> slotUb = slotBuf.Get<PARAMS_T>();
    LocalTensor<int32_t> posUb = posBuf.Get<int32_t>();
    // uint8 变换的两块临时缓冲(与 updates tile 等宽)。非 uint8 时不分配, 不占 UB。
    TBuf<TPosition::VECCALC> xfABuf, xfBBuf;
    LocalTensor<PARAMS_T> xfA, xfB;
    if constexpr (AscendC::IsSameType<PARAMS_T, uint8_t>::value) {
        pipe.InitBuffer(xfABuf, tileN * sizeof(PARAMS_T));
        pipe.InitBuffer(xfBBuf, tileN * sizeof(PARAMS_T));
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
    ADDR_T batchGran[SLOT_NUM_MAX];
    uint32_t batchLen[SLOT_NUM_MAX];
    uint32_t batchCnt = 0;
    bool slotsDirty = false; // slotUb 是否已被上一批写脏(决定首批是否要等 MTE3)

    for (ADDR_T done = 0; done < mCount; done += static_cast<ADDR_T>(tileN)) {
        const ADDR_T rest = mCount - done;
        const uint32_t n = static_cast<uint32_t>((rest < static_cast<ADDR_T>(tileN)) ? rest :
                                                                                       static_cast<ADDR_T>(tileN));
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
                FillReduceIdentity<Mode, PARAMS_T, true>(slotUb, slotsN * GRAN_ELEMS); // uint8 在翻转域
                SetFlag<HardEvent::V_S>(evs);
                WaitFlag<HardEvent::V_S>(evs);
                slotsDirty = true;
            }
            const ADDR_T gran = r / static_cast<ADDR_T>(GRAN_ELEMS) * static_cast<ADDR_T>(GRAN_ELEMS);
            const ADDR_T tail = varFirstDim - gran;
            batchGran[batchCnt] = gran;
            batchLen[batchCnt] = (tail < static_cast<ADDR_T>(GRAN_ELEMS)) ? static_cast<uint32_t>(tail) : GRAN_ELEMS;
            slotUb.SetValue(batchCnt * GRAN_ELEMS + static_cast<uint32_t>(r - gran), updUb.GetValue(j));
            batchCnt++;

            if (batchCnt == slotsN) {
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
// ===== var 整体驻留 UB 的多核归约 (sliceSize==1, MAX/MIN) =====
//
// 机理: 当整个 var 装得进 UB 时, 每核持一份**私有副本**, 把本核那段 M 的命中全部在 UB 内折叠,
// 收尾只做一次"整份 var 的原子写"。每命中的成本从一次 32B GM 原子事务(实测 c_write=42.8ns,
// 与载荷字节无关)降到 UB 内一次标量比较(约 2~4ns)。
//
// 为什么非得有这条路(2026-10-28 实测): 不达标集里 `L1_107` 的整个 var 只有 16 字节(1 个 granule),
// 却有 6250 万个命中 —— AtomicReduceRow1D 按"每命中一个槽、一次 DMA"发了 6250 万次原子事务,
// 而物理上 1 次就够。该档 25 例占不达标集 46% 的耗时, 需提升中位仅 2.02x。
//
// 为什么这条路成立而分桶/每核重扫不成立(两者均已实测否决):
//   - **不增加扫 M 的趟数**(仍是一趟), **不引入 M 量级的中间落盘** —— 那两项正是分桶被否决的
//     根因(L0 实测最好 1.215x, 主靶子反而慢 2.45x, 零命中档慢 26x);
//   - 搬运量不乘核数 —— 那是"每核重扫全量 M"方案漏掉的 ×P;
//   - **不含任何集合性 SyncAll** —— 各核独立原子写整份 var, 所以没有"空核早退挂死"的风险,
//     空核写进去的是单位元, 本身就是安全的 no-op, 不需要特殊处理。
//
// 正确性: acc 初值为单位元(MAX 取 lowest / MIN 取 highest), 故 atomicMax(var, acc) 恒等于
// max(var, 本核所有命中)。跨核合并即 P 次整份原子写, 总搬运 P*varBytes(<=56*126KB≈7MB)可忽略。
// UB 内折叠复用 scalar.h 的 ScalarReduceFold —— 与既有 scalar 路径同一套 ±0/NaN 处置, 不引入
// 新的实现自由度(NaN 经 `a != a` 自比较传播)。
//
// ⚠️ 只服务 sliceSize==1 且 dtype 有硬件原子。uint8 需要 x^0x80 变换才能借 int8 原子, 本路径
//    暂不接(该档仅 4 例、占 3% 耗时), 由调用方的 IsAtomicMaxMinSupported 判据挡在外面走原路。
template <uint8_t Mode, typename PARAMS_T, typename INDICES_T, typename ADDR_T>
__aicore__ inline bool UbResidentReduceRow1D(TPipe& pipe, GlobalTensor<INDICES_T>& idxGm, GlobalTensor<PARAMS_T>& xGm,
                                             GlobalTensor<PARAMS_T>& outputGm, ADDR_T M, ADDR_T varFirstDim,
                                             ADDR_T sliceSize, ADDR_T blockIdx, ADDR_T blockNum, uint32_t tileN,
                                             ADDR_T ubUsable, GM_ADDR wsBase, ADDR_T wsBytes)
{
    if (blockNum <= 0 || varFirstDim <= 0 || tileN == 0U || ubUsable <= 0) {
        return false;
    }
    constexpr ADDR_T BLK = static_cast<ADDR_T>(UB_BLOCK_BYTES);
    // rowBytes: 一行(一个切片)的字节数。ss==1 时等于 sizeof(PARAMS_T), ss>=2 时按切片宽度。
    const ADDR_T rowBytes = sliceSize * static_cast<ADDR_T>(sizeof(PARAMS_T));
    const ADDR_T varBytes = varFirstDim * rowBytes;
    const ADDR_T accBytes = (varBytes + BLK - 1) / BLK * BLK;
    // UB 账本: acc + idx + updates + pos 四块都要真的装得下。预算用 host 按实测 UB 反解下发的
    // ubUsable(保守, 它只是 UB 的一半), 内核不写死 KB 级常量 —— 同 L1_105 那次越界的教训。
    const ADDR_T perTile = static_cast<ADDR_T>(sizeof(INDICES_T)) + rowBytes + static_cast<ADDR_T>(4);
    const ADDR_T reserve = 8 * BLK;
    uint32_t tile = (tileN < ATOMIC_TILE_MAX) ? tileN : ATOMIC_TILE_MAX;
    while (tile > 1U && accBytes + static_cast<ADDR_T>(tile) * perTile + reserve > ubUsable) {
        tile /= 2U;
    }
    // ===== var 整体装不下时: 退而求"**本核实际触达的行区间**"装得下 =====
    // 2026-10-28 实测依据: 不达标集里 var 装不下 UB 的 44 例, **触达行区间只有 1~101 行**
    // (如 L1_332 的索引数据范围是 (0,1), 9782 万索引全指向第 0/1 行, 触达 8 字节)。
    // 这些例之前走逐命中原子写(42.8ns/命中)或分桶; 分桶已实测否决 —— 它按**行**分并行, 遇到
    // 热点行分布时全部命中落进 1 个桶、1 个核串行折叠(逐阶段截断实测: 阶段4 占 92.1%, 其中
    // DMA 仅 0.1%), 55 核空转。本路径按 **M** 分并行, 对热点行天然免疫。
    //
    // 做法: 先用一趟预扫求本核 in-range 索引的 [minRow, maxRow](各核各算自己的, **无需跨核同步**),
    // 再按该区间开累加器折叠, 收尾只写回该区间。代价是多一趟 M 的扫描(向量化筛选 ~0.4ns/元素),
    // 相对省下的 42.8ns/命中可忽略。
    ADDR_T spanLo = 0;
    ADDR_T spanRows = varFirstDim;
    bool spanEmpty = false;
    ADDR_T spanBytes = varBytes;
    ADDR_T accBytesEff = accBytes;
    bool needPrescan = false;
    if (accBytes + static_cast<ADDR_T>(tile) * perTile + reserve > ubUsable) {
        needPrescan = true;
        // 预扫阶段只需要 idx + pos 两块, tile 另算一次(不含 acc)
        uint32_t ptile = (tileN < ATOMIC_TILE_MAX) ? tileN : ATOMIC_TILE_MAX;
        const ADDR_T pPerTile = static_cast<ADDR_T>(sizeof(INDICES_T)) + static_cast<ADDR_T>(4);
        while (ptile > 1U && static_cast<ADDR_T>(ptile) * pPerTile + reserve > ubUsable) {
            ptile /= 2U;
        }
        if (static_cast<ADDR_T>(ptile) * pPerTile + reserve > ubUsable) {
            return false;
        }
        const ADDR_T per0 = (M + blockNum - 1) / blockNum;
        const ADDR_T mb0 = per0 * blockIdx;
        const ADDR_T ml0 = (mb0 >= M) ? static_cast<ADDR_T>(0) : (M - mb0);
        const ADDR_T mc0 = (ml0 == 0) ? static_cast<ADDR_T>(0) : ((per0 < ml0) ? per0 : ml0);
        ADDR_T lo = varFirstDim;
        ADDR_T hi = static_cast<ADDR_T>(-1);
        {
            TBuf<TPosition::VECCALC> ib0, pb0;
            pipe.InitBuffer(ib0, ptile * sizeof(INDICES_T));
            pipe.InitBuffer(pb0, ptile * sizeof(int32_t));
            LocalTensor<INDICES_T> iu = ib0.Get<INDICES_T>();
            LocalTensor<int32_t> pu = pb0.Get<int32_t>();
            const event_t a2s = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_S));
            const event_t avs = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_S));
            for (ADDR_T d = 0; d < mc0; d += static_cast<ADDR_T>(ptile)) {
                const ADDR_T rest = mc0 - d;
                const uint32_t n0 = static_cast<uint32_t>(
                    (rest < static_cast<ADDR_T>(ptile)) ? rest : static_cast<ADDR_T>(ptile));
                DataCopyExtParams cp0{1, n0 * static_cast<uint32_t>(sizeof(INDICES_T)), 0, 0, 0};
                DataCopyPad(iu, idxGm[mb0 + d], cp0, DataCopyPadExtParams<INDICES_T>{false, 0, 0, 0});
                SetFlag<HardEvent::MTE2_S>(a2s);
                WaitFlag<HardEvent::MTE2_S>(a2s);
                const uint32_t h0 = CompactInRangePos<INDICES_T>(iu, pu, n0, static_cast<int64_t>(varFirstDim));
                SetFlag<HardEvent::V_S>(avs);
                WaitFlag<HardEvent::V_S>(avs);
                for (uint32_t k = 0; k < h0; k++) {
                    const ADDR_T r = static_cast<ADDR_T>(iu.GetValue(static_cast<uint32_t>(pu.GetValue(k))));
                    if (r < lo) {
                        lo = r;
                    }
                    if (r > hi) {
                        hi = r;
                    }
                }
            }
        }
        pipe.Reset();
        if (hi < 0) {
            // 本核无命中。有硬件原子时各核独立写回, 直接返回即正确;
            // 无硬件原子时后面有集合性 barrier, **绝不能在此早退** —— 置空区间继续走完全程。
            if constexpr (IsAtomicMaxMinSupported<PARAMS_T>()) {
                return true;
            }
            lo = 0;
            hi = 0;
            spanEmpty = true;
        }
        spanLo = lo;
        spanRows = hi - lo + 1;
        spanBytes = spanRows * rowBytes;
        accBytesEff = (spanBytes + BLK - 1) / BLK * BLK;
        tile = (tileN < ATOMIC_TILE_MAX) ? tileN : ATOMIC_TILE_MAX;
        while (tile > 1U && accBytesEff + static_cast<ADDR_T>(tile) * perTile + reserve > ubUsable) {
            tile /= 2U;
        }
        if (accBytesEff + static_cast<ADDR_T>(tile) * perTile + reserve > ubUsable) {
            return false; // 触达区间也装不下 -> 回落原路
        }
    }
    // 无硬件原子的 dtype 走 workspace 跨核合并, 额外要求: slot 区装得下 P 份 var,
    // 且本核负责的 var 区段装得进 updUb(合并时逐核 slot 读入该缓冲)。任一不满足即回落。
    // ⚠️ workspace 合并按**整个 var** 布局 slot, 与"触达区间"不兼容(各核区间不同, 无法共用 slot),
    //    故预扫路径只服务有硬件原子的 dtype; uint8 仍要求整个 var 装得下。
    // 无硬件原子的 dtype(uint8) 走 workspace 跨核合并, 两种布局:
    //   - 未预扫(整个 var 装得下): 每核 slot = 整个 var, 合并时各核分担一段 var 区间;
    //   - 预扫(只有触达区间装得下): 每核 slot = [32B 头(spanLo/spanRows)] + ubUsable 数据,
    //     合并时先从 P 个头求**并集区间**, 再各核分担并集的一段。热点行档并集同样极窄。
    // ⚠️ 本分支含集合性 SyncAll, 所以进入判据只能用 shape/dtype/UB/wsBytes(各核一致),
    //    且进入后**不得有任何提前 return** —— 空命中的核写 spanRows=0 照样走完。
    const ADDR_T slotStride = 32 + ubUsable;
    if constexpr (!IsAtomicMaxMinSupported<PARAMS_T>()) {
        if (wsBase == nullptr) {
            return false;
        }
        if (needPrescan) {
            if (blockNum * slotStride > wsBytes) {
                return false;
            }
        } else {
            const ADDR_T segPer = (varFirstDim + blockNum - 1) / blockNum;
            if (blockNum * varBytes > wsBytes || segPer > static_cast<ADDR_T>(tile)) {
                return false;
            }
        }
    }

    TBuf<TPosition::VECCALC> accBuf, idxBuf, updBuf, posBuf;
    pipe.InitBuffer(accBuf, static_cast<uint32_t>(accBytesEff));
    pipe.InitBuffer(idxBuf, tile * sizeof(INDICES_T));
    pipe.InitBuffer(updBuf, static_cast<uint32_t>(static_cast<ADDR_T>(tile) * rowBytes));
    pipe.InitBuffer(posBuf, tile * sizeof(int32_t));
    LocalTensor<PARAMS_T> accUb = accBuf.Get<PARAMS_T>();
    LocalTensor<INDICES_T> idxUb = idxBuf.Get<INDICES_T>();
    LocalTensor<PARAMS_T> updUb = updBuf.Get<PARAMS_T>();
    LocalTensor<int32_t> posUb = posBuf.Get<int32_t>();

    const event_t e2s = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_S));
    const event_t e2v = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_V));
    const event_t evs = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_S));
    const event_t es3 = static_cast<event_t>(pipe.FetchEventID(HardEvent::S_MTE3));

    // 单位元填满整份 acc(含 32B 对齐余量: 余量落在 varFirstDim 之外, 收尾按真实字节数搬出, 不写出界)
    // 🔴 false = 原生域: 本函数的 uint8 分支走 workspace 跨核合并、**不做** x^0x80 变换,
    // 所以单位元必须是 uint8 的 0x00/0xFF, 不能用 int8 的 0x80/0x7F(否则 <=128 的数据被压成 128)。
    FillReduceIdentity<Mode, PARAMS_T, false>(accUb, static_cast<uint32_t>(accBytesEff / sizeof(PARAMS_T)));
    SetFlag<HardEvent::V_S>(evs);
    WaitFlag<HardEvent::V_S>(evs);

    const ADDR_T per = (M + blockNum - 1) / blockNum;
    const ADDR_T mBegin = per * blockIdx;
    const ADDR_T mLeft = (mBegin >= M) ? static_cast<ADDR_T>(0) : (M - mBegin);
    const ADDR_T mCount = (mLeft == 0) ? static_cast<ADDR_T>(0) : ((per < mLeft) ? per : mLeft);

    for (ADDR_T done = 0; done < mCount; done += static_cast<ADDR_T>(tile)) {
        const ADDR_T rest = mCount - done;
        const uint32_t n = static_cast<uint32_t>((rest < static_cast<ADDR_T>(tile)) ? rest : static_cast<ADDR_T>(tile));
        const ADDR_T base = mBegin + done;
        DataCopyExtParams cpIdx{1, n * static_cast<uint32_t>(sizeof(INDICES_T)), 0, 0, 0};
        DataCopyExtParams cpUpd{1, static_cast<uint32_t>(static_cast<ADDR_T>(n) * rowBytes), 0, 0, 0};
        DataCopyPad(idxUb, idxGm[base], cpIdx, DataCopyPadExtParams<INDICES_T>{false, 0, 0, 0});
        DataCopyPad(updUb, xGm[base * sliceSize], cpUpd, DataCopyPadExtParams<PARAMS_T>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_V>(e2v);
        WaitFlag<HardEvent::MTE2_V>(e2v);
        // 向量化筛选越界(同 AtomicReduceRow1D): 标量工作量从 O(tile) 降到 O(命中数)
        const uint32_t hits = CompactInRangePos<INDICES_T>(idxUb, posUb, n, static_cast<int64_t>(varFirstDim));
        SetFlag<HardEvent::MTE2_S>(e2s);
        WaitFlag<HardEvent::MTE2_S>(e2s);
        SetFlag<HardEvent::V_S>(evs);
        WaitFlag<HardEvent::V_S>(evs);
        for (uint32_t k = 0; k < hits; k++) {
            const uint32_t j = static_cast<uint32_t>(posUb.GetValue(k));
            const ADDR_T r = static_cast<ADDR_T>(idxUb.GetValue(j));
            if (r < spanLo || r >= spanLo + spanRows) {
                continue; // 冗余保险: 预扫已界定区间, 筛选已排除越界
            }
            const ADDR_T ab = (r - spanLo) * sliceSize;
            const ADDR_T ub = static_cast<ADDR_T>(j) * sliceSize;
            for (ADDR_T k = 0; k < sliceSize; k++) {
                const uint32_t ao = static_cast<uint32_t>(ab + k);
                accUb.SetValue(ao, ScalarReduceFold<static_cast<uint64_t>(Mode), PARAMS_T>(
                                       accUb.GetValue(ao), updUb.GetValue(static_cast<uint32_t>(ub + k))));
            }
        }
    }

    // 收尾: 整份 acc 一次写回。长度按**真实** varBytes 下发, 32B 对齐余量不写出界。
    SetFlag<HardEvent::S_MTE3>(es3);
    WaitFlag<HardEvent::S_MTE3>(es3);
    DataCopyExtParams cpOut{1, static_cast<uint32_t>(spanBytes), 0, 0, 0};
    if constexpr (IsAtomicMaxMinSupported<PARAMS_T>()) {
        // 有硬件原子: 各核独立原子写整份 var, 无需任何跨核同步。
        if constexpr (Mode == MODE_MAX) {
            SetAtomicMax<PARAMS_T>();
        } else {
            SetAtomicMin<PARAMS_T>();
        }
        DataCopyPad(outputGm[spanLo * sliceSize], accUb, cpOut);
        AscendC::SetAtomicNone();
    } else {
        // 无硬件原子(uint8/int64): 不借 x^0x80 变换 —— 那要把 var 整体翻到 int8 域再翻回来,
        // 两次集合性翻转 + 域混合, 复杂且易错。改用 **workspace 跨核合并**:
        //   各核把私有 acc 落到自己的 slot -> 一次 SyncAll -> 各核分担一段 var 区间,
        //   把 P 份 slot 连同 var 原值折叠后普通写回。
        // 这条路同时把"必须有硬件原子"这个限制整个去掉, 且折叠仍是 ScalarReduceFold, 语义不变。
        // 代价: P*varBytes 的 workspace(var 已判定 <= UB 窗口, 故 <=56*126KB≈7MB)与一次 SyncAll。
        // ⚠️ SyncAll 是集合性的: 本路径的进入判定只依赖 shape/dtype/UB 容量, 各核结论必然一致,
        //    所以不存在"部分核进来、部分核没进"导致挂死的可能; 空核也照样走完收尾。
        if (needPrescan) {
            // ---- 预扫布局: 每核 slot = [32B 头] + 数据; 合并前先求并集区间 ----
            GM_ADDR myBase = wsBase + blockIdx * slotStride;
            GlobalTensor<int64_t> hdrGm;
            hdrGm.SetGlobalBuffer((__gm__ int64_t*)myBase);
            GlobalTensor<PARAMS_T> dataGm;
            dataGm.SetGlobalBuffer((__gm__ PARAMS_T*)(myBase + 32));
            {
                TBuf<TPosition::VECCALC> hb;
                pipe.InitBuffer(hb, 32);
                LocalTensor<int64_t> hu = hb.Get<int64_t>();
                hu.SetValue(0, static_cast<int64_t>(spanLo));
                hu.SetValue(1, static_cast<int64_t>(spanEmpty ? 0 : spanRows));
                SetFlag<HardEvent::S_MTE3>(es3);
                WaitFlag<HardEvent::S_MTE3>(es3);
                DataCopyExtParams cpH{1, 16, 0, 0, 0};
                DataCopyPad(hdrGm, hu, cpH);
                if (!spanEmpty) {
                    DataCopyPad(dataGm, accUb, cpOut);
                }
            }
            AscendC::DataCacheCleanAndInvalid<int64_t, AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                              AscendC::DcciDst::CACHELINE_OUT>(hdrGm);
            AscendC::SyncAll();
            pipe.Reset();
            // 读 P 个头求并集
            ADDR_T uLo = varFirstDim;
            ADDR_T uHi = static_cast<ADDR_T>(-1);
            {
                TBuf<TPosition::VECCALC> ab;
                pipe.InitBuffer(ab, 32);
                LocalTensor<int64_t> au = ab.Get<int64_t>();
                const event_t h2s = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_S));
                for (ADDR_T c = 0; c < blockNum; c++) {
                    GlobalTensor<int64_t> oneH;
                    oneH.SetGlobalBuffer((__gm__ int64_t*)(wsBase + c * slotStride));
                    DataCopyExtParams cpH{1, 16, 0, 0, 0};
                    DataCopyPad(au, oneH, cpH, DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
                    SetFlag<HardEvent::MTE2_S>(h2s);
                    WaitFlag<HardEvent::MTE2_S>(h2s);
                    const ADDR_T cl = static_cast<ADDR_T>(au.GetValue(0));
                    const ADDR_T cr = static_cast<ADDR_T>(au.GetValue(1));
                    if (cr <= 0) {
                        continue;
                    }
                    if (cl < uLo) {
                        uLo = cl;
                    }
                    if (cl + cr - 1 > uHi) {
                        uHi = cl + cr - 1;
                    }
                }
            }
            pipe.Reset();
            if (uHi < 0) {
                return true; // 全核都没命中: var 不变即正确(所有核在此处结论一致, 无 barrier 之后的分叉)
            }
            // 本核分担并集区间的一段(各核区间互不相交 ⇒ 普通写回, 无需原子)
            const ADDR_T uRows = uHi - uLo + 1;
            const ADDR_T segPer2 = (uRows + blockNum - 1) / blockNum;
            const ADDR_T sLo = uLo + segPer2 * blockIdx;
            const ADDR_T sLeft = (sLo > uHi) ? static_cast<ADDR_T>(0) : (uHi - sLo + 1);
            const ADDR_T sCnt = (sLeft == 0) ? static_cast<ADDR_T>(0) : ((segPer2 < sLeft) ? segPer2 : sLeft);
            if (sCnt > 0) {
                const uint32_t sBytes = static_cast<uint32_t>(sCnt * rowBytes);
                TBuf<TPosition::VECCALC> vb2, tb2, hb2;
                pipe.InitBuffer(vb2, static_cast<uint32_t>((sBytes + 31U) / 32U * 32U));
                pipe.InitBuffer(tb2, static_cast<uint32_t>((sBytes + 31U) / 32U * 32U));
                pipe.InitBuffer(hb2, 32);
                LocalTensor<PARAMS_T> vu = vb2.Get<PARAMS_T>();
                LocalTensor<PARAMS_T> tu = tb2.Get<PARAMS_T>();
                LocalTensor<int64_t> au2 = hb2.Get<int64_t>();
                const event_t m2s2 = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_S));
                const event_t s2m3 = static_cast<event_t>(pipe.FetchEventID(HardEvent::S_MTE3));
                DataCopyExtParams cpS{1, sBytes, 0, 0, 0};
                DataCopyPad(vu, outputGm[sLo * sliceSize], cpS, DataCopyPadExtParams<PARAMS_T>{false, 0, 0, 0});
                SetFlag<HardEvent::MTE2_S>(m2s2);
                WaitFlag<HardEvent::MTE2_S>(m2s2);
                for (ADDR_T c = 0; c < blockNum; c++) {
                    GM_ADDR cb = wsBase + c * slotStride;
                    GlobalTensor<int64_t> oneH;
                    oneH.SetGlobalBuffer((__gm__ int64_t*)cb);
                    DataCopyExtParams cpH{1, 16, 0, 0, 0};
                    DataCopyPad(au2, oneH, cpH, DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
                    SetFlag<HardEvent::MTE2_S>(m2s2);
                    WaitFlag<HardEvent::MTE2_S>(m2s2);
                    const ADDR_T cl = static_cast<ADDR_T>(au2.GetValue(0));
                    const ADDR_T cr = static_cast<ADDR_T>(au2.GetValue(1));
                    if (cr <= 0) {
                        continue;
                    }
                    // 该核区间与本核分片的交集
                    const ADDR_T oLo = (cl > sLo) ? cl : sLo;
                    const ADDR_T oHi = ((cl + cr - 1) < (sLo + sCnt - 1)) ? (cl + cr - 1) : (sLo + sCnt - 1);
                    if (oHi < oLo) {
                        continue;
                    }
                    const ADDR_T oCnt = oHi - oLo + 1;
                    GlobalTensor<PARAMS_T> oneD;
                    oneD.SetGlobalBuffer((__gm__ PARAMS_T*)(cb + 32));
                    DataCopyExtParams cpO{1, static_cast<uint32_t>(oCnt * rowBytes), 0, 0, 0};
                    DataCopyPad(tu, oneD[(oLo - cl) * sliceSize], cpO, DataCopyPadExtParams<PARAMS_T>{false, 0, 0, 0});
                    SetFlag<HardEvent::MTE2_S>(m2s2);
                    WaitFlag<HardEvent::MTE2_S>(m2s2);
                    for (ADDR_T t = 0; t < oCnt * sliceSize; t++) {
                        const uint32_t du = static_cast<uint32_t>((oLo - sLo) * sliceSize + t);
                        vu.SetValue(du, ScalarReduceFold<static_cast<uint64_t>(Mode), PARAMS_T>(
                                            vu.GetValue(du), tu.GetValue(static_cast<uint32_t>(t))));
                    }
                }
                SetFlag<HardEvent::S_MTE3>(s2m3);
                WaitFlag<HardEvent::S_MTE3>(s2m3);
                DataCopyPad(outputGm[sLo * sliceSize], vu, cpS);
            }
        } else {
            GlobalTensor<PARAMS_T> slotGm;
            slotGm.SetGlobalBuffer((__gm__ PARAMS_T*)(wsBase) + blockIdx * varFirstDim * sliceSize);
            DataCopyPad(slotGm, accUb, cpOut);
            AscendC::DataCacheCleanAndInvalid<PARAMS_T, AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                              AscendC::DcciDst::CACHELINE_OUT>(slotGm);
            AscendC::SyncAll();
            // 本核负责的 var 区间 [lo, hi)
            const ADDR_T segPer = (varFirstDim + blockNum - 1) / blockNum;
            const ADDR_T lo = segPer * blockIdx;
            const ADDR_T segLeft = (lo >= varFirstDim) ? static_cast<ADDR_T>(0) : (varFirstDim - lo);
            const ADDR_T segCnt = (segLeft == 0) ? static_cast<ADDR_T>(0) : ((segPer < segLeft) ? segPer : segLeft);
            if (segCnt > 0) {
                const uint32_t segBytes = static_cast<uint32_t>(segCnt * rowBytes);
                DataCopyExtParams cpSeg{1, segBytes, 0, 0, 0};
                // 复用 acc 缓冲的前段做折叠(本核已不再需要其余部分), 逐核 slot 读入 updUb 暂存位
                DataCopyPad(accUb, outputGm[lo * sliceSize], cpSeg, DataCopyPadExtParams<PARAMS_T>{false, 0, 0, 0});
                SetFlag<HardEvent::MTE2_S>(e2s);
                WaitFlag<HardEvent::MTE2_S>(e2s);
                for (ADDR_T c = 0; c < blockNum; c++) {
                    GlobalTensor<PARAMS_T> one;
                    one.SetGlobalBuffer((__gm__ PARAMS_T*)(wsBase) + (c * varFirstDim + lo) * sliceSize);
                    DataCopyPad(updUb, one, cpSeg, DataCopyPadExtParams<PARAMS_T>{false, 0, 0, 0});
                    SetFlag<HardEvent::MTE2_S>(e2s);
                    WaitFlag<HardEvent::MTE2_S>(e2s);
                    for (ADDR_T t = 0; t < segCnt * sliceSize; t++) {
                        const uint32_t u = static_cast<uint32_t>(t);
                        accUb.SetValue(u, ScalarReduceFold<static_cast<uint64_t>(Mode), PARAMS_T>(accUb.GetValue(u),
                                                                                                  updUb.GetValue(u)));
                    }
                }
                SetFlag<HardEvent::S_MTE3>(es3);
                WaitFlag<HardEvent::S_MTE3>(es3);
                DataCopyPad(outputGm[lo * sliceSize], accUb, cpSeg);
            }
        }
    }
    return true;
}

// 独立成函数、不改 AtomicReduceRow1D —— 上一版把两者合并改写, 结果 ss==1 也一起崩,
// 归因花了四轮。此处 ss==1 的已验证路径一行不动。
//
// 写回仍按 32B granule 对齐: 命中区间 [r*ss, r*ss+ss) 起址向下对齐、末址向上对齐,
// 非真值槽位填单位元, 故邻居不变; 尾部只截长度、起址保持对齐, 不越界写出 var。
// 槽宽 = ss + 2*GRAN_ELEMS(小切片最多跨 2 个 granule)。槽数与 tile 由 host 按**实测 UB** 反解后
// 经 tiling 下发(ResolveAtomicUbSpec), 内核不再写死任何 KB 级预算常量 —— 那两个常量(SLOT_BUDGET
// 32KB / UPD_BUDGET 48KB)既不是真 UB, 也没把 uint8 XFORM 的 xfA/xfB 与 FlipVarInPlace 的 48KB
// 算进去, L1_105(uint8, ss=11, int64 索引)就是这么把整卡打到 aivec UB 越界的。
// host 判定装不下时下发 slots==0, 这里返回 false 由调用方回落排序路径(不拒收)。
template <uint8_t Mode, typename PARAMS_T, typename INDICES_T, typename ADDR_T>
__aicore__ inline bool AtomicReduceSliceN(TPipe& pipe, GlobalTensor<INDICES_T>& idxGm, GlobalTensor<PARAMS_T>& xGm,
                                          GlobalTensor<PARAMS_T>& outputGm, ADDR_T M, ADDR_T varFirstDim,
                                          ADDR_T sliceSize, ADDR_T blockIdx, ADDR_T blockNum, uint32_t tileN,
                                          uint32_t slotsN)
{
    constexpr uint32_t GRAN_ELEMS = UB_BLOCK_BYTES / sizeof(PARAMS_T);
    // 槽宽向上取整到 granule 倍数, 两个原因:
    //   1) 每个槽的起址必须 32B 对齐 —— 原子 DMA 的 UB 源地址有此要求;
    //   2) FillReduceIdentity 的 int8 分支按 count/2 填 int16, 槽宽为奇数时末字节不被填,
    //      残留数据会被当真值写出(静态自查抓到, 未上机)。
    // ⚠️ 这个算式与 host ResolveAtomicUbSpec 里的 slotSpan **必须逐字一致**, 否则 host 按一个宽度
    //    记账、内核按另一个宽度开缓冲, 账本就是假的。
    const uint32_t slotSpan = (static_cast<uint32_t>(sliceSize) + 2U * GRAN_ELEMS + GRAN_ELEMS - 1U) / GRAN_ELEMS *
                              GRAN_ELEMS;
    const uint32_t slotBytes = slotSpan * static_cast<uint32_t>(sizeof(PARAMS_T));
    if (blockNum <= 0 || sliceSize < 2 || slotsN == 0U) {
        return false; // 切片过宽(host 反解判定装不下), 回落排序
    }
    uint32_t slotN = (slotsN < SLOT_NUM_MAX) ? slotsN : SLOT_NUM_MAX;
    const uint64_t sliceBytes = static_cast<uint64_t>(sliceSize) * sizeof(PARAMS_T);
    // 上限只因批内元数据数组开在标量栈上、尺寸必须是编译期常量; 实际条数取下发值。
    uint32_t tile = (tileN < ATOMIC_TILE_MAX) ? tileN : ATOMIC_TILE_MAX;
    if (tile == 0U) {
        tile = 1U;
    }

    const ADDR_T per = (M + blockNum - 1) / blockNum;
    const ADDR_T mBegin = per * blockIdx;
    // 🔴 尾部空核**不得提前 return**: uint8 走 XFORM 时 FlipVarInPlace 内含集合性 SyncAll,
    //    早退的核会挂死其余核(同 sort.h:546-552)。空核照样走完, 只是 mCount=0 ⇒ 不进搬运循环。
    const ADDR_T mLeft = (mBegin >= M) ? static_cast<ADDR_T>(0) : (M - mBegin);
    const ADDR_T mCount = (mLeft == 0) ? static_cast<ADDR_T>(0) : ((per < mLeft) ? per : mLeft);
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
    // uint8 保序映射的两块临时缓冲(与 updates tile 等宽)。非 uint8 时不分配, 不占 UB。
    constexpr bool XFORM = AscendC::IsSameType<PARAMS_T, uint8_t>::value;
    TBuf<TPosition::VECCALC> xfABuf, xfBBuf;
    LocalTensor<PARAMS_T> xfA, xfB;
    if constexpr (XFORM) {
        pipe.InitBuffer(xfABuf, static_cast<uint32_t>(tile * sliceBytes));
        pipe.InitBuffer(xfBBuf, static_cast<uint32_t>(tile * sliceBytes));
        xfA = xfABuf.Get<PARAMS_T>();
        xfB = xfBBuf.Get<PARAMS_T>();
    }

    const event_t e2s = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_S));
    const event_t e2v = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_V));
    const event_t es3 = static_cast<event_t>(pipe.FetchEventID(HardEvent::S_MTE3));
    const event_t e3v = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_V));
    const event_t evs = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_S));
    const event_t e32 = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_MTE2));

    // uint8 无硬件原子 -> 先把 var 保序映射到 int8 域(x^0x80), 原子按 int8 下发, 收尾再映射回来。
    // 与 ss==1 的 AtomicReduceRow1D 同一套变换; 单位元由 FillReduceIdentity 的 int8 分支给出
    // (0x80/0x7F 恰对应 uint8 的 0/255), 无需额外处理。
    if constexpr (XFORM) {
        FlipVarInPlace<PARAMS_T, ADDR_T>(pipe, outputGm, varElems, blockIdx, blockNum);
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

    ADDR_T batchDst[SLOT_NUM_MAX];
    uint32_t batchLen[SLOT_NUM_MAX];
    uint32_t batchCnt = 0;
    bool slotsDirty = false;

    for (ADDR_T done = 0; done < mCount; done += static_cast<ADDR_T>(tile)) {
        const ADDR_T rest = mCount - done;
        const uint32_t n = static_cast<uint32_t>((rest < static_cast<ADDR_T>(tile)) ? rest : static_cast<ADDR_T>(tile));
        const ADDR_T base = mBegin + done;
        DataCopyExtParams cpIdx{1, n * static_cast<uint32_t>(sizeof(INDICES_T)), 0, 0, 0};
        DataCopyExtParams cpUpd{1, static_cast<uint32_t>(n * sliceBytes), 0, 0, 0};
        DataCopyPad(idxUb, idxGm[base], cpIdx, DataCopyPadExtParams<INDICES_T>{false, 0, 0, 0});
        DataCopyPad(updUb, xGm[base * sliceSize], cpUpd, DataCopyPadExtParams<PARAMS_T>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_V>(e2v);
        WaitFlag<HardEvent::MTE2_V>(e2v);
        if constexpr (XFORM) { // updates 也要进变换域, 才能与已变换的 var 正确比较
            FlipSignBitPerByte<PARAMS_T>(updUb, xfA, xfB,
                                         static_cast<uint32_t>((static_cast<uint64_t>(n) * sliceBytes + 1U) / 2U * 2U));
        }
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
                FillReduceIdentity<Mode, PARAMS_T, true>(slotUb, slotN * slotSpan); // uint8 在翻转域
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
    if constexpr (XFORM) {
        // 所有核的原子写必须落完才能逆变换, 否则会把别人还没写的值提前还原。
        AscendC::DataCacheCleanAndInvalid<PARAMS_T, AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                          AscendC::DcciDst::CACHELINE_OUT>(outputGm);
        AscendC::SyncAll();
        FlipVarInPlace<PARAMS_T, ADDR_T>(pipe, outputGm, varElems, blockIdx, blockNum); // x^0x80 自逆
    }
    return true;
}

#endif // SCATTER_REDUCE_COMMON_ATOMIC_H
