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
 * \file lamb_brc_kernel.h
 * \brief LAMB 族「多入多出 + 任意 numpy 广播」逐元素算子的共用搬运/分核/广播骨架
 *
 * 为什么不走 ATVOSS: 本族算子入参 12~13 个, DAGSch 在
 * (mte2Count + mte3Count) * BUF_PING_PONG + tempBufCount <= 32 上编不过;
 * 且 ATVOSS 的 Vec::Brc 未实现, UB 广播档不可用, 只剩 NDDMA 档, 铺不平
 * 「尾轴 1->n」与「低秩补维」两类广播。
 *
 * 本骨架:
 *   - 广播在搬入阶段铺平, 计算段只看逐元素数据; 铺平只用平台已验证的 2D
 *     AscendC::Broadcast 由内向外迭代展开, 因此支持任意 numpy 广播形态。
 *   - 分片长度/行块轴由 host 从 ubSize 反解下发, 内核不做"算完再跟 UB 比大小"的判断,
 *     也没有经验阈值; 行块轴退化到最内层必然成立, 故不存在因尺寸拒收的分支。
 *   - 计算段由算子自己以 Compute::Run(in[], out[], count) 提供。
 */

#ifndef LAMB_BRC_KERNEL_H
#define LAMB_BRC_KERNEL_H

#include "kernel_operator.h"
#include "op_kernel/platform_util.h"
#include "lamb_brc_tiling_data.h"

namespace LambBrc {
using namespace AscendC;

static constexpr Reg::CastTrait LAMB_CAST_UP = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
static constexpr Reg::CastTrait LAMB_CAST_DOWN = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT,
                                                  Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

constexpr uint32_t LAMB_VF_LEN = Ops::Base::GetVRegSize() / sizeof(float);

// host 侧无法调用 __aicore__ 的平台接口, 只能在共用头里写常量; 这里回连校验, 防止两侧走偏。
static_assert(Ops::Base::GetUbBlockSize() == LAMB_BRC_GM_BLOCK_BYTES, "UB block size mismatch");
static_assert(Ops::Base::GetVRegSize() == LAMB_BRC_VREG_BYTES, "vector register size mismatch");

// 精度档: 默认的 DivAlgo/SqrtAlgo::INTRINSIC 是硬件近似实现, 且按 FTZ(非规格数归零)处理 ——
// 非规格中间量被冲刷成 ±0 后, sqrt(-tiny) 应得的 NaN 会退化成 sqrt(-0)=-0, 再除即成 inf,
// 与 CPU 参照定性不符。取仓内通行的 0ULP + FTZ_FALSE 档(见 index/scatter_reduce_common、
// loss/soft_margin_loss_grad 等), 由库完成非规格数的完整处理。
static constexpr AscendC::Reg::DivSpecificMode LAMB_PRECISE_DIV = {AscendC::Reg::MaskMergeMode::ZEROING, false,
                                                                   AscendC::DivAlgo::PRECISION_0ULP_FTZ_FALSE};
static constexpr AscendC::Reg::SqrtSpecificMode LAMB_PRECISE_SQRT = {AscendC::Reg::MaskMergeMode::ZEROING, false,
                                                                     AscendC::SqrtAlgo::PRECISION_0ULP_FTZ_FALSE};
static constexpr AscendC::Reg::ExpSpecificMode LAMB_PRECISE_EXP = {AscendC::Reg::MaskMergeMode::ZEROING,
                                                                   AscendC::ExpAlgo::PRECISION_1ULP_FTZ_FALSE};
static constexpr AscendC::Reg::LnSpecificMode LAMB_PRECISE_LN = {AscendC::Reg::MaskMergeMode::ZEROING,
                                                                 AscendC::LnAlgo::PRECISION_1ULP_FTZ_FALSE};
// FTZ_TRUE 档: exp 的下溢结果按冲刷到 ±0 处理。ln(b)*steps 小于 fp32 exp 的下溢边界时,
// b^steps 的数学真值本就小于最小非规格数, 冲刷到 0 即是正确结果(b_corr=1)。
static constexpr AscendC::Reg::ExpSpecificMode LAMB_PRECISE_EXP_FTZT = {AscendC::Reg::MaskMergeMode::ZEROING,
                                                                        AscendC::ExpAlgo::PRECISION_1ULP_FTZ_TRUE};
static constexpr AscendC::Reg::LnSpecificMode LAMB_PRECISE_LN_FTZT = {AscendC::Reg::MaskMergeMode::ZEROING,
                                                                      AscendC::LnAlgo::PRECISION_1ULP_FTZ_TRUE};

// corr = 1 - exp(x)。x -> 0 时 exp(x) -> 1, 直写 1-exp(x) 是灾难性抵消(fp32 在 1.0 附近
// 间距 6e-8), 与 exp 实现多准无关。故 |x| < 0.1 走 5 项 Horner 多项式直算 expm1(x) 绕开该减法,
// 否则直算 exp(x)-1。同式同阈值见 activation/elu。
__aicore__ inline void OneMinusExp(Reg::RegTensor<float>& dst, Reg::RegTensor<float>& x, Reg::RegTensor<float>& t1,
                                   Reg::RegTensor<float>& t2, Reg::MaskReg& cmp, Reg::MaskReg& preg)
{
    Reg::Muls(t1, x, 1.0f / 120.0f, preg);
    Reg::Adds(t1, t1, 1.0f / 24.0f, preg);
    Reg::Mul(t1, t1, x, preg);
    Reg::Adds(t1, t1, 1.0f / 6.0f, preg);
    Reg::Mul(t1, t1, x, preg);
    Reg::Adds(t1, t1, 0.5f, preg);
    Reg::Mul(t1, t1, x, preg);
    Reg::Adds(t1, t1, 1.0f, preg);
    Reg::Mul(t1, t1, x, preg); // t1 = expm1(x), 多项式支
    Reg::Exp<float, &LAMB_PRECISE_EXP_FTZT>(t2, x, preg);
    Reg::Adds(t2, t2, -1.0f, preg); // t2 = expm1(x), exp 支
    Reg::Abs(dst, x, preg);         // x 之后不再用, dst 可与 x 同寄存器
    Reg::Compares<float, CMPMODE::LT>(cmp, dst, 0.1f, preg);
    Reg::Select<float>(dst, t1, t2, cmp);
    Reg::Muls(dst, dst, -1.0f, preg); // 1 - exp(x) = -expm1(x)
}

template <typename T>
__aicore__ inline void Load(__local_mem__ T* base, Reg::RegTensor<float>& dst, Reg::MaskReg& preg, uint32_t offset)
{
    if constexpr (std::is_same_v<T, float>) {
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(dst, base + offset);
    } else {
        Reg::RegTensor<T> narrow;
        Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(narrow, base + offset);
        Reg::Cast<float, T, LAMB_CAST_UP>(dst, narrow, preg);
    }
}

template <typename T>
__aicore__ inline void Store(__local_mem__ T* base, Reg::RegTensor<float>& src, Reg::MaskReg& preg, uint32_t offset)
{
    if constexpr (std::is_same_v<T, float>) {
        Reg::StoreAlign<float, Reg::StoreDist::DIST_NORM>(base + offset, src, preg);
    } else {
        Reg::RegTensor<T> narrow;
        Reg::Cast<T, float, LAMB_CAST_DOWN>(narrow, src, preg);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(base + offset, narrow, preg);
    }
}

// UB 内非对齐拷贝: 源按向量寄存器整段对齐读, 目的侧任意偏移整段写(vstus/vstas)。
// 用于行批聚合展开时把整批装载的连续源段铺到行偏移非 32B 对齐的槽位区间。
// vstus/vstas 属 VF 指令, 必须在 __simd_vf__ 域内下发, 否则 ccec 后端报
// "Do not know how to split the result of this operator"; 读写用等宽无符号寄存器
// (half→uint16/float→uint32, 与 Broadcast 内部实现同型)。
template <typename CopyT>
__simd_vf__ inline void UbCopyUnalignedVf(__ubuf__ CopyT* dst, __ubuf__ CopyT* src, uint32_t n)
{
    // 源随行推进时目的与源都任意偏移, 读用非对齐三件套(vldus, 与 Broadcast 库内 BrcNlast
    // 实现同型), 写用 vstus: LoadAlign 要求源 32B 对齐, 段重复/逐行线性展开的行源
    // 偏移 (行号*srcLen) 不满足该约束。
    constexpr uint32_t VF = Ops::Base::GetVRegSize() / sizeof(CopyT);
    Reg::RegTensor<CopyT> reg;
    Reg::UnalignRegForLoad uregL;
    Reg::UnalignRegForStore uregS;
    __ubuf__ CopyT* pd = dst;
    uint32_t off = 0;
    while (off < n) {
        uint32_t cnt = (n - off < VF) ? (n - off) : VF;
        __ubuf__ CopyT* ps = src + off;
        Reg::LoadUnAlignPre<CopyT>(uregL, ps);
        Reg::LoadUnAlign(reg, uregL, ps, cnt);
        Reg::StoreUnAlign(pd, reg, uregS, cnt);
        off += VF;
    }
    Reg::StoreUnAlignPost(pd, uregS, 0);
}

template <typename T>
__aicore__ inline void UbCopyUnaligned(__local_mem__ T* dst, __local_mem__ T* src, uint32_t n)
{
    if (n == 0) {
        return;
    }
    using CopyT = typename std::conditional<sizeof(T) == 4, uint32_t, uint16_t>::type;
    UbCopyUnalignedVf<CopyT>((__ubuf__ CopyT*)dst, (__ubuf__ CopyT*)src, n);
}

// 行重复: 一行数据连续重复 times 份写到目的区(目的偏移任意)。times 大于单向量段可容纳的
// 行数 rep 时, 先在调用方给的临时区构造一个 [行]*rep 的重复块, 再按块整段拷出(拷出用
// 已验证的逐段非对齐拷贝) —— 调用量从行数降到 rep + times/rep; 小于 rep 时逐行拷贝。
// 不能用单寄存器多写: vstus 的对齐状态(vector_align)随目的基址连续推进, 跨基址跳变写
// 会得到错位数据(L1_022/L1_038 实测)。
template <typename T>
__aicore__ inline void UbRepeatRow(__local_mem__ T* dst, __local_mem__ T* src, uint32_t n, uint32_t times,
                                   __local_mem__ T* blk)
{
    constexpr uint32_t VF = Ops::Base::GetVRegSize() / sizeof(T);
    if (n == 0 || times == 0) {
        return;
    }
    uint32_t rep = VF / n;
    if (rep < 2 || times < rep) {
        for (uint32_t t = 0; t < times; t++) {
            UbCopyUnaligned(dst + static_cast<uint64_t>(t) * n, src, n);
        }
        return;
    }
    for (uint32_t t = 0; t < rep; t++) {
        UbCopyUnaligned(blk + static_cast<uint64_t>(t) * n, src, n);
    }
    uint32_t done = 0;
    while (done < times) {
        uint32_t k = (times - done < rep) ? (times - done) : rep;
        UbCopyUnaligned(dst + static_cast<uint64_t>(done) * n, blk, k * n);
        done += k;
    }
}

template <typename T, uint32_t NIN, uint32_t NOUT, class Compute>
class BrcElementwiseKernel {
public:
    using Tiling = LambBrcTilingData<NIN, NOUT>;
    static constexpr uint32_t SLOT_NUM = NIN + NOUT + 1;
    static constexpr uint32_t TMP_SLOT = SLOT_NUM - 1;

    __aicore__ inline BrcElementwiseKernel() {}

    __aicore__ inline void Init(GM_ADDR (&inAddr)[NIN], GM_ADDR (&outAddr)[NOUT], const Tiling* tiling, TPipe* pipe)
    {
        tiling_ = tiling;
        blockIdx_ = GetBlockIdx();
        for (uint32_t i = 0; i < NIN; i++) {
            inGm_[i].SetGlobalBuffer((__gm__ T*)inAddr[i]);
        }
        for (uint32_t o = 0; o < NOUT; o++) {
            outGm_[o].SetGlobalBuffer((__gm__ T*)outAddr[o]);
        }
        // 槽位 + fp32 暂存区(4*tileLen): 计算段过长时可拆成两个 __VEC_SCOPE__,
        // 中间量用 fp32 暂存传递, 与单段版数值完全一致(不经 T 的舍入)。
        pipe->InitBuffer(ubBuf_, SLOT_NUM * tiling_->tileLen * sizeof(T) + 4U * tiling_->tileLen * sizeof(float));
        LocalTensor<T> all = ubBuf_.Get<T>();
        for (uint32_t s = 0; s < SLOT_NUM; s++) {
            slot_[s] = all[s * tiling_->tileLen];
        }
        scratch_ = (__local_mem__ float*)((__local_mem__ uint8_t*)all.GetPhyAddr() +
                                          SLOT_NUM * tiling_->tileLen * sizeof(T));
        FillScalarSlots();
    }

    __aicore__ inline void Process()
    {
        if (blockIdx_ >= tiling_->usedCoreNum) {
            return;
        }
        if (tiling_->tilingKey == LAMB_BRC_KEY_FLAT) {
            ProcessFlat();
        } else {
            ProcessBlock();
        }
    }

private:
    // 单元素输入是常量, 只铺一次, 后续分片不再重复搬运。
    __aicore__ inline void FillScalarSlots()
    {
        event_t e2s = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE2_S>());
        event_t s2v = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::S_V>());
        event_t v2m2 = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::V_MTE2>());
        for (uint32_t i = 0; i < NIN; i++) {
            if (tiling_->inKind[i] != LAMB_BRC_KIND_SCALAR) {
                continue;
            }
            DataCopyExtParams cp{1, static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
            DataCopyPadExtParams<T> pad{false, 0, 0, 0};
            DataCopyPad(slot_[TMP_SLOT], inGm_[i], cp, pad);
            SetFlag<HardEvent::MTE2_S>(e2s);
            WaitFlag<HardEvent::MTE2_S>(e2s);
            T v = slot_[TMP_SLOT].GetValue(0);
            SetFlag<HardEvent::S_V>(s2v);
            WaitFlag<HardEvent::S_V>(s2v);
            Duplicate(slot_[i], v, static_cast<int32_t>(tiling_->tileLen));
            // 暂存槽下一轮会被 MTE2 覆写, 需等本轮标量读取(S)与 Duplicate(V) 完成。
            SetFlag<HardEvent::V_MTE2>(v2m2);
            WaitFlag<HardEvent::V_MTE2>(v2m2);
        }
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_S>(e2s);
        GetTPipePtr()->ReleaseEventID<HardEvent::S_V>(s2v);
        GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE2>(v2m2);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ProcessFlat()
    {
        uint64_t total = tiling_->totalNum;
        uint64_t perCore = tiling_->perCoreElems;
        uint64_t begin = perCore * blockIdx_;
        uint64_t end = (begin + perCore < total) ? (begin + perCore) : total;
        for (uint64_t off = begin; off < end; off += tiling_->tileLen) {
            uint32_t len = static_cast<uint32_t>(((end - off) < tiling_->tileLen) ? (end - off) : tiling_->tileLen);
            for (uint32_t i = 0; i < NIN; i++) {
                if (tiling_->inKind[i] == LAMB_BRC_KIND_SAME) {
                    CopyInRun(i, off, len);
                }
            }
            ComputeAndOut(off, len);
        }
    }

    __aicore__ inline void ProcessBlock()
    {
        uint64_t rows = tiling_->totalRows;
        uint64_t perCore = tiling_->rowsPerCore;
        uint64_t begin = perCore * blockIdx_;
        uint64_t end = (begin + perCore < rows) ? (begin + perCore) : rows;
        uint32_t blockLen = tiling_->blockLen;
        uint32_t rowsPerTile = tiling_->rowsPerTile;

        for (uint64_t r0 = begin; r0 < end; r0 += rowsPerTile) {
            uint32_t batch = static_cast<uint32_t>(((end - r0) < rowsPerTile) ? (end - r0) : rowsPerTile);
            for (uint32_t i = 0; i < NIN; i++) {
                uint32_t kind = tiling_->inKind[i];
                if (kind == LAMB_BRC_KIND_SCALAR) {
                    continue; // 标量槽已整片铺好, 各行共用
                }
                if (kind == LAMB_BRC_KIND_SAME) {
                    // SAME 输入行 r 的 GM 偏移恒等于 r*blockLen(折叠后行维同形), 整批一次搬入,
                    // 不再逐行下发 blockLen*4 字节的小 DMA。rowsPerTile == 1 时即原逐行行为。
                    CopyInRun(i, r0 * blockLen, batch * blockLen);
                } else {
                    ExpandBrcInput(i, r0, batch);
                }
            }
            ComputeAndOut(r0 * blockLen, batch * blockLen);
        }
    }

    // 行索引按输出前导维分解, 再乘各输入的有效步长(广播轴步长为 0)。
    __aicore__ inline uint64_t RowSrcOffset(uint32_t i, uint64_t r)
    {
        uint64_t off = 0;
        uint64_t rem = r;
        if (tiling_->innerChunkCnt > 1) { // 行索引最低位是最内轴的段号
            uint64_t seg = rem % tiling_->innerChunkCnt;
            rem /= tiling_->innerChunkCnt;
            if (tiling_->inShape[i * LAMB_BRC_MAX_DIM + tiling_->collapsedRank - 1] != 1) {
                off += seg * tiling_->innerChunk;
            }
        }
        for (int32_t j = static_cast<int32_t>(tiling_->splitAxis) - 1; j >= 0; j--) {
            uint64_t d = tiling_->outShape[j];
            off += (rem % d) * tiling_->effStride[i * LAMB_BRC_MAX_DIM + j];
            rem /= d;
        }
        return off;
    }

    // 展开子批共用的小同步对: 装载前等上一子批的向量读让出暂存槽, 装载后等 MTE2 数据就绪。
    __aicore__ inline void WaitVToMte2()
    {
        event_t v2m2 = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::V_MTE2>());
        SetFlag<HardEvent::V_MTE2>(v2m2);
        WaitFlag<HardEvent::V_MTE2>(v2m2);
        GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE2>(v2m2);
    }

    __aicore__ inline void WaitMte2ToV()
    {
        event_t e2v = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE2_V>());
        SetFlag<HardEvent::MTE2_V>(e2v);
        WaitFlag<HardEvent::MTE2_V>(e2v);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_V>(e2v);
    }

    // 逐行线性段展开(brcSegRows == 1): kRows 行的源段在 GM 中连续, 一次装载到暂存槽,
    // 逐行尾轴放大成一行(d == 1 时装载区即行数据)再以非对齐拷贝落槽。所有向量写只落
    // 对齐的暂存区, 落槽侧由 vstus 承接任意行偏移 —— 规避 Broadcast 大块 gather 通道
    // (3510 上 dstSize 超过单向量寄存器时库内 Two 循环实测触发向量核错误 340)。
    __aicore__ inline bool BrcLinearSeg(uint32_t i, uint64_t r, uint32_t kRows, uint32_t dstOff)
    {
        uint32_t blockLen = tiling_->blockLen;
        uint32_t srcLen = static_cast<uint32_t>(tiling_->srcBlockLen[i]);
        uint32_t d = blockLen / srcLen;
        uint32_t loadLen = kRows * srcLen;
        uint32_t gmAlignElems = LAMB_BRC_GM_BLOCK_BYTES / sizeof(T);
        uint32_t bufOff = (loadLen + gmAlignElems - 1) / gmAlignElems * gmAlignElems;
        WaitVToMte2();
        DataCopyExtParams cp{1, static_cast<uint32_t>(loadLen * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> pad{false, 0, 0, 0};
        DataCopyPad(slot_[TMP_SLOT], inGm_[i][RowSrcOffset(i, r)], cp, pad);
        WaitMte2ToV();
        __local_mem__ T* tmp = (__local_mem__ T*)slot_[TMP_SLOT].GetPhyAddr();
        for (uint32_t t = 0; t < kRows; t++) {
            uint32_t rowOff = t * srcLen;
            if (d > 1) {
                uint32_t dst2[2] = {srcLen, d};
                uint32_t src2[2] = {srcLen, 1U};
                Broadcast<T, 2, 1>(slot_[TMP_SLOT][bufOff], slot_[TMP_SLOT][rowOff], dst2, src2);
                PipeBarrier<PIPE_V>(); // 同上: mask 寄存器状态隔离
                rowOff = bufOff;
            }
            UbCopyUnaligned<T>((__local_mem__ T*)slot_[i].GetPhyAddr() + static_cast<uint64_t>(dstOff + t) * blockLen,
                               tmp + rowOff, blockLen);
        }
        PipeBarrier<PIPE_V>();
        return true;
    }

    // 段重复展开(brcSegRows == 0 或 >= 2): 行源每 brcSegRows 行前移一个 srcLen 段, 段序列在
    // brcLinRows 内连续。m 段一次装载, 每段尾轴放大成一行后按行重复落槽(段内行共享展开,
    // 段间推进装载区)。同 BrcLinearSeg: 向量写只落对齐暂存区, 落槽走非对齐拷贝。
    __aicore__ inline bool BrcSpreadSeg(uint32_t i, uint64_t r, uint32_t kRows, uint32_t dstOff, uint64_t kk,
                                        bool resident = false, uint32_t bias = 0, uint32_t span = 0)
    {
        uint32_t blockLen = tiling_->blockLen;
        uint32_t srcLen = static_cast<uint32_t>(tiling_->srcBlockLen[i]);
        uint32_t d = blockLen / srcLen;
        uint32_t m = static_cast<uint32_t>(kRows / kk);
        uint32_t loadLen = m * srcLen;
        uint32_t gmAlignElems = LAMB_BRC_GM_BLOCK_BYTES / sizeof(T);
        // 驻留模式下暂存区前部是驻留源区, 展开缓冲必须排在其后, 防止踩源。
        uint32_t baseLen = resident ? span : loadLen;
        uint32_t bufOff = (baseLen + gmAlignElems - 1) / gmAlignElems * gmAlignElems;
        if (!resident) {
            WaitVToMte2();
            DataCopyExtParams cp{1, static_cast<uint32_t>(loadLen * sizeof(T)), 0, 0, 0};
            DataCopyPadExtParams<T> pad{false, 0, 0, 0};
            DataCopyPad(slot_[TMP_SLOT], inGm_[i][RowSrcOffset(i, r)], cp, pad);
            WaitMte2ToV();
        }
        __local_mem__ T* tmp = (__local_mem__ T*)slot_[TMP_SLOT].GetPhyAddr();
        for (uint32_t g = 0; g < m; g++) {
            uint32_t rowOff = g * srcLen + bias;
            if (d > 1) {
                uint32_t dst2[2] = {srcLen, d};
                uint32_t src2[2] = {srcLen, 1U};
                Broadcast<T, 2, 1>(slot_[TMP_SLOT][bufOff], slot_[TMP_SLOT][rowOff], dst2, src2);
                PipeBarrier<PIPE_V>(); // 同上: mask 寄存器状态隔离
                rowOff = bufOff;
            }
            uint32_t base = dstOff + static_cast<uint32_t>(g * kk);
            uint32_t buf2 = ((bufOff + blockLen + gmAlignElems - 1) / gmAlignElems) * gmAlignElems;
            UbRepeatRow<T>((__local_mem__ T*)slot_[i].GetPhyAddr() + static_cast<uint64_t>(base) * blockLen,
                           tmp + rowOff, blockLen, static_cast<uint32_t>(kk), tmp + buf2);
        }
        PipeBarrier<PIPE_V>();
        return true;
    }

    // 单行展开: 行批聚合不可用时替代逐行 CopyInBrc 的安全落槽路径。修复前逐行搬运用
    // rowsPerTile == 1、目的偏移恒 0, 落槽天然对齐; 行批聚合后逐行补齐的目的偏移
    // j*blockLen 非 32B 对齐, 直接 Broadcast 落槽会在单源段(BrcDuplicate/StoreAlign)上
    // 触发向量核对齐错误, 故一律先在对齐的暂存缓冲展开一行再用非对齐拷贝落槽。
    __aicore__ inline void BrcRowFallback(uint32_t i, uint64_t r, uint32_t dstOff)
    {
        uint32_t blockLen = tiling_->blockLen;
        uint32_t srcLen = static_cast<uint32_t>(tiling_->srcBlockLen[i]);
        uint32_t gmAlignElems = LAMB_BRC_GM_BLOCK_BYTES / sizeof(T);
        uint32_t bufOff = (srcLen + gmAlignElems - 1) / gmAlignElems * gmAlignElems;
        WaitVToMte2();
        DataCopyExtParams cp{1, static_cast<uint32_t>(srcLen * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> pad{false, 0, 0, 0};
        DataCopyPad(slot_[TMP_SLOT], inGm_[i][RowSrcOffset(i, r)], cp, pad);
        WaitMte2ToV();
        if (srcLen != blockLen) {
            uint32_t dst2[2] = {srcLen, blockLen / srcLen};
            uint32_t src2[2] = {srcLen, 1U};
            Broadcast<T, 2, 1>(slot_[TMP_SLOT][bufOff], slot_[TMP_SLOT], dst2, src2);
            PipeBarrier<PIPE_V>(); // Broadcast 改写 mask 寄存器, 后续向量访存前须隔离
        } else {
            bufOff = 0; // d == 1: 装载区即一行
        }
        UbCopyUnaligned<T>((__local_mem__ T*)slot_[i].GetPhyAddr() + static_cast<uint64_t>(dstOff) * blockLen,
                           (__local_mem__ T*)slot_[TMP_SLOT].GetPhyAddr() + bufOff, blockLen);
        PipeBarrier<PIPE_V>(); // 末尾 vstus 流式写与兄弟路径形态一致, 隔离 vector_align 状态
    }

    // 广播输入的行批聚合展开。host 按 LambBrcSrcAnalyze 下发行级源结构; 不满足聚合前提
    // (FALLBACK)时逐行补齐。拆分规则: 行区间 [r, r+k) 完整落在单个源段内时
    // 用 {1, k, srcLen} 单段展开(行号不必对齐段头, 段内偏移不改变数据); 从段头出发的整段
    // 序列截到线性段(brcLinRows)边界用 {m, segRows, srcLen} 多段展开。段内剩余 1 行时逐行,
    // 保持与修复前逐行路径完全一致的行为。
    __aicore__ inline void ExpandBrcInput(uint32_t i, uint64_t r0, uint32_t batch)
    {
        uint64_t segRows = tiling_->brcSegRows[i];
        uint32_t blockLen = tiling_->blockLen;
        if (segRows == LAMB_BRC_SEG_FALLBACK || batch <= 1) {
            for (uint32_t j = 0; j < batch; j++) {
                if (batch <= 1) {
                    CopyInBrc(i, RowSrcOffset(i, r0 + j), j * blockLen);
                } else {
                    BrcRowFallback(i, r0 + j, j);
                }
            }
            return;
        }
        if (segRows == 0) { // 行维全广播: 源全局恒定, 整 tile 一批
            if (!BrcSpreadSeg(i, r0, batch, 0, batch)) {
                for (uint32_t j = 0; j < batch; j++) {
                    BrcRowFallback(i, r0 + j, j);
                }
            }
            return;
        }
        uint64_t lin = tiling_->brcLinRows[i];
        bool per = tiling_->brcPeriodic[i] != 0 && segRows >= 2;
        bool perLoaded = false;
        uint32_t srcLenU = static_cast<uint32_t>(tiling_->srcBlockLen[i]);
        uint32_t j = 0;
        while (j < batch) {
            uint64_t r = r0 + j;
            if (segRows == 1) { // 每行一段且段序列连续: 整段聚合到线性段边界
                uint64_t k = lin - (r % lin);
                if (k > static_cast<uint64_t>(batch - j)) {
                    k = batch - j;
                }
                if (!BrcLinearSeg(i, r, static_cast<uint32_t>(k), j)) {
                    for (uint64_t t = 0; t < k; t++) {
                        BrcRowFallback(i, r + t, static_cast<uint32_t>(j + t));
                    }
                }
                j += static_cast<uint32_t>(k);
                continue;
            }
            uint64_t inSeg = segRows - (r % segRows); // 当前源段剩余行(含当前行)
            if (inSeg > static_cast<uint64_t>(batch - j)) {
                inSeg = batch - j;
            }
            bool headAligned = (r % segRows == 0);
            uint64_t k = 0;
            if (headAligned) { // 从段头出发: 截整数个源段, 不越过线性段边界
                k = lin - (r % lin);
                if (k > static_cast<uint64_t>(batch - j)) {
                    k = batch - j;
                }
                k = (k / segRows) * segRows;
            }
            if (headAligned && k >= segRows) {
                uint32_t bias = 0;
                // 周期跨度按 uint64 参与门槛比较, 防超 2^32 周期截断后误过门槛; 门槛通过后截断无损(≤ tileLen/2)
                uint64_t linSpanU = (lin / segRows) * srcLenU;
                uint32_t linSpan = static_cast<uint32_t>(linSpanU);
                if (per && !perLoaded && j + k < batch && linSpanU <= tiling_->tileLen / 2) {
                    // 周期驻留装载: 从线性段(周期)起点整周期一次装载, 后续子批(源周期回绕
                    // 到同一起点)按相位偏移复用驻留源, 消除逐线性段的小包装载。
                    // 周期跨度须整体落进暂存槽(与展开缓冲共用), 否则该输入退回逐子批装载。
                    // 不变量: perLoaded 置位后 k 恒为 segRows 倍数(子批必从段头出发),
                    // 非驻留装载仅出现在踩驻留区前的尾批。
                    uint64_t linStart = r - (r % lin);
                    WaitVToMte2();
                    DataCopyExtParams cp{1, static_cast<uint32_t>(linSpan * sizeof(T)), 0, 0, 0};
                    DataCopyPadExtParams<T> pad{false, 0, 0, 0};
                    DataCopyPad(slot_[TMP_SLOT], inGm_[i][RowSrcOffset(i, linStart)], cp, pad);
                    WaitMte2ToV();
                    perLoaded = true;
                }
                if (perLoaded) {
                    bias = static_cast<uint32_t>((r % lin) / segRows) * srcLenU;
                }
                bool ok = perLoaded ? BrcSpreadSeg(i, r, static_cast<uint32_t>(k), j, segRows, true, bias, linSpan) :
                                      BrcSpreadSeg(i, r, static_cast<uint32_t>(k), j, segRows, false, 0, 0);
                if (!ok) {
                    for (uint64_t t = 0; t < k; t++) {
                        BrcRowFallback(i, r + t, static_cast<uint32_t>(j + t));
                    }
                }
                j += static_cast<uint32_t>(k);
                continue;
            }
            if (inSeg >= 2) { // 行区间完整落在当前段内(含段尾): 单段展开
                if (!BrcSpreadSeg(i, r, static_cast<uint32_t>(inSeg), j, inSeg)) {
                    for (uint64_t t = 0; t < inSeg; t++) {
                        BrcRowFallback(i, r + t, static_cast<uint32_t>(j + t));
                    }
                }
                j += static_cast<uint32_t>(inSeg);
                continue;
            }
            BrcRowFallback(i, r, j); // 段内剩余 1 行: 逐行
            j += 1;
        }
    }

    __aicore__ inline void CopyInRun(uint32_t i, uint64_t srcOff, uint32_t len, uint32_t dstOff = 0)
    {
        DataCopyExtParams cp{1, static_cast<uint32_t>(len * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> pad{false, 0, 0, 0};
        DataCopyPad(slot_[i][dstOff], inGm_[i][srcOff], cp, pad);
    }

    // 块内只可能是"尾轴 1->n"广播(host 的 splitFloor 保证), 或完全不需要展开。
    __aicore__ inline void CopyInBrc(uint32_t i, uint64_t srcOff, uint32_t dstOff = 0)
    {
        uint32_t blockLen = tiling_->blockLen;
        uint32_t srcLen = static_cast<uint32_t>(tiling_->srcBlockLen[i]);
        if (srcLen == blockLen) { // 块内无广播: 直接搬入, 不经暂存
            CopyInRun(i, srcOff, blockLen, dstOff);
            return;
        }
        // 上一次(同一行的前一个广播输入, 或前一行)的 Broadcast 还在读 TMP_SLOT, 必须等它读完
        // 再往里搬下一份 —— 否则 MTE2 的写越过 V 的读(WAR), 结果随机少量出错。
        event_t v2m2 = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::V_MTE2>());
        SetFlag<HardEvent::V_MTE2>(v2m2);
        WaitFlag<HardEvent::V_MTE2>(v2m2);
        GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE2>(v2m2);

        DataCopyExtParams cp{1, static_cast<uint32_t>(srcLen * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> pad{false, 0, 0, 0};
        DataCopyPad(slot_[TMP_SLOT], inGm_[i][srcOff], cp, pad);

        event_t e2v = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE2_V>());
        SetFlag<HardEvent::MTE2_V>(e2v);
        WaitFlag<HardEvent::MTE2_V>(e2v);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_V>(e2v);

        // [srcLen, 1] -> [srcLen, d]: 尾轴放大 d 倍
        uint32_t d = blockLen / srcLen;
        uint32_t dstShape[2] = {srcLen, d};
        uint32_t srcShape[2] = {srcLen, 1};
        Broadcast<T, 2, 1>(slot_[i][dstOff], slot_[TMP_SLOT], dstShape, srcShape);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ComputeAndOut(uint64_t dstOff, uint32_t len)
    {
        event_t e2v = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE2_V>());
        SetFlag<HardEvent::MTE2_V>(e2v);
        WaitFlag<HardEvent::MTE2_V>(e2v);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_V>(e2v);

        __local_mem__ T* inPtr[NIN];
        __local_mem__ T* outPtr[NOUT];
        for (uint32_t i = 0; i < NIN; i++) {
            inPtr[i] = (__local_mem__ T*)slot_[i].GetPhyAddr();
        }
        for (uint32_t o = 0; o < NOUT; o++) {
            outPtr[o] = (__local_mem__ T*)slot_[NIN + o].GetPhyAddr();
        }
        // 暂存区按 tileLen 跨距切分: tileLen 已对齐到向量寄存器长度, 保证 Load/StoreAlign 的
        // 地址对齐要求; 若按当前分片长度 len 切分, len=1 这类用例会得到 4 字节偏移而触发对齐错误。
        __local_mem__ float* sc[4] = {scratch_, scratch_ + tiling_->tileLen, scratch_ + 2U * tiling_->tileLen,
                                      scratch_ + 3U * tiling_->tileLen};
        Compute::template Run<T>(inPtr, outPtr, sc, len);

        event_t v2m3 = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::V_MTE3>());
        SetFlag<HardEvent::V_MTE3>(v2m3);
        WaitFlag<HardEvent::V_MTE3>(v2m3);
        GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE3>(v2m3);

        DataCopyExtParams cp{1, static_cast<uint32_t>(len * sizeof(T)), 0, 0, 0};
        for (uint32_t o = 0; o < NOUT; o++) {
            DataCopyPad(outGm_[o][dstOff], slot_[NIN + o], cp);
        }

        // 搬出未完成前不得让下轮的 V/S 覆写输出槽(MTE3->MTE2 挡不住 V), 也不得让 MTE2 覆写输入槽。
        event_t m32v = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE3_V>());
        SetFlag<HardEvent::MTE3_V>(m32v);
        WaitFlag<HardEvent::MTE3_V>(m32v);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_V>(m32v);
        event_t m32m2 = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE3_MTE2>());
        SetFlag<HardEvent::MTE3_MTE2>(m32m2);
        WaitFlag<HardEvent::MTE3_MTE2>(m32m2);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_MTE2>(m32m2);
    }

    const Tiling* tiling_ = nullptr;
    uint32_t blockIdx_ = 0;
    GlobalTensor<T> inGm_[NIN];
    GlobalTensor<T> outGm_[NOUT];
    TBuf<TPosition::VECCALC> ubBuf_;
    LocalTensor<T> slot_[SLOT_NUM];
    __local_mem__ float* scratch_ = nullptr;
};
} // namespace LambBrc
#endif // LAMB_BRC_KERNEL_H
