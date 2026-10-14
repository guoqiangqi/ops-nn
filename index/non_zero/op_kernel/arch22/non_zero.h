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
 * \file non_zero.h
 * \brief
 */

#ifndef NON_ZERO_H
#define NON_ZERO_H

#include "kernel_operator.h"

namespace NonZero {
using namespace AscendC;

constexpr int32_t MAX_DIM = 8;
constexpr int32_t BLOCK_MAX = 512; // 单块最大元素数（UB 受限）
constexpr int32_t COUNTS_MAX = 64; // 每核计数缓冲容量（≥ 实际核数上限）
constexpr uint64_t OUTSHAPE_DIM_BASE = 0x80000002;

// ---- rank==1 向量快路径常量 ----
constexpr int32_t R1_BLOCK = 4096; // 快路径每块输入元素数（4B 时 16KB）
constexpr int32_t R1_GROUP = 64;   // 一个 256B 向量 repeat 覆盖的元素数（pulse 槽粒度）

// 用 DataCopyPad 统一搬运，避免 DataCopy 对 32 字节对齐的强制约束导致越界写坏相邻数据
template <typename T>
__aicore__ inline void GmToUb(LocalTensor<T> dst, GlobalTensor<T> src, uint32_t count)
{
    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = static_cast<uint32_t>(count * sizeof(T));
    params.srcStride = 0;
    params.dstStride = 0;
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(dst, src, params, padParams);
}

template <typename T>
__aicore__ inline void UbToGm(GlobalTensor<T> dst, LocalTensor<T> src, uint32_t count)
{
    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = static_cast<uint32_t>(count * sizeof(T));
    params.srcStride = 0;
    params.dstStride = 0;
    DataCopyPad(dst, src, params);
}

// 等待 MTE2 搬运完成后，标量再读取 UB（MTE2 → S）
__aicore__ inline void SyncMTE2ToS()
{
    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
    SetFlag<HardEvent::MTE2_S>(eventId);
    WaitFlag<HardEvent::MTE2_S>(eventId);
}

// 标量写 UB 完成后，MTE3 再搬运（S → MTE3）
__aicore__ inline void SyncSToMTE3()
{
    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
    SetFlag<HardEvent::S_MTE3>(eventId);
    WaitFlag<HardEvent::S_MTE3>(eventId);
}

// 标量写 UB 完成后，向量指令（如 Cast）再读 UB（S → V）
__aicore__ inline void SyncSToV()
{
    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(eventId);
    WaitFlag<HardEvent::S_V>(eventId);
}

// 向量写 UB 完成后，标量再读 UB（V → S）
__aicore__ inline void SyncVToS()
{
    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventId);
    WaitFlag<HardEvent::V_S>(eventId);
}

class NonZeroArch22 {
public:
    __aicore__ inline NonZeroArch22(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR outShape, GM_ADDR workspace,
                                const NonZeroTilingData* tilingData)
    {
        tilingData_ = tilingData;
        blockIdx_ = GetBlockIdx();
        numel_ = tilingData_->numel;
        rank_ = tilingData_->rank;
        realCoreNum_ = tilingData_->realCoreNum;
        numPerCore8_ = tilingData_->numPerCore8;
        tailNum_ = tilingData_->tailNum;
        transpose_ = tilingData_->transpose;
        elemSize_ = tilingData_->xElemSize;
        isBf16_ = tilingData_->xIsBf16;

        for (int32_t d = 0; d < MAX_DIM; d++) {
            shape_[d] = tilingData_->shape[d];
            mulInDimList_[d] = tilingData_->mulInDimList[d];
        }

        // x 统一按 uint8 字节流读取，按 elemSize 位模式判零
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(x),
                             static_cast<uint64_t>(numel_) * static_cast<uint64_t>(elemSize_));
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(y),
                             static_cast<uint64_t>(numel_) * static_cast<uint64_t>(rank_));
        outShapeGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(outShape), 9U * 8U);
        countsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace), static_cast<uint64_t>(COUNTS_MAX) * 8U);

        if (rank_ == 1) {
            InitRank1Buffers();
        } else {
            pipe_.InitBuffer(xQue_, 2, BLOCK_MAX * 4); // 输入块（最大 4B/元素，双缓冲）
            pipe_.InitBuffer(coordQue_, 1, BLOCK_MAX * MAX_DIM * sizeof(int32_t)); // transpose=true：分维坐标 [dim][t]
            pipe_.InitBuffer(tmpI64Que_, 1, BLOCK_MAX * sizeof(int64_t)); // transpose=true：分维 int32→int64
            // transpose=false：num-major 打包缓冲（坐标按 [k][dim] 连续，整块一次 Cast+DMA）
            pipe_.InitBuffer(packI32Que_, 1, BLOCK_MAX * MAX_DIM * sizeof(int32_t));
            pipe_.InitBuffer(packI64Que_, 1, BLOCK_MAX * MAX_DIM * sizeof(int64_t));
        }
        // 每核计数按 32B 槽位存放，缓冲需容纳 realCoreNum*8 个 int32（两条路径共用）
        pipe_.InitBuffer(countsQue_, 1, COUNTS_MAX * 8 * sizeof(int32_t));
        pipe_.InitBuffer(countsOutQue_, 1, 8 * sizeof(int32_t)); // WriteCount 独立缓冲（写每核 32B 计数槽）
        pipe_.InitBuffer(shapeQue_, 1, 9 * sizeof(int64_t));     // WriteOutShape 独立缓冲（int64 动态 shape）
    }

    __aicore__ inline void Process()
    {
        if (rank_ == 1) {
            // rank==1 向量快路径：向量 Compare 生成 pulse mask + GatherMask(counter) 硬件压缩，
            // 替代多维通用路径里的标量逐元素 GetValue/整数除法，详见 Pass1CountRank1 注释。
            Pass1CountRank1();
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::SyncAll();
            Pass2FillRank1();
            return;
        }
        // Pass1：各核只统计本段非零个数（整 32B 槽位写 workspace 计数）
        Pass1Count();
        // 核间汇聚：PipeBarrier<PIPE_ALL> 等待本核 MTE3 写计数落 GM，SyncAll 同步所有核
        // 到达；随后 Pass2 的 MTE2 读回全部计数（与 non_zero_count 的跨核汇聚范式一致）
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll();
        // Pass2：各核读回全部计数，本地算 total 与本核前缀，重扫本段直接把坐标写入 y
        Pass2Fill();
    }

private:
    // ===================== rank==1 向量快路径 =====================
    // 多维通用路径的 1D 瓶颈：标量逐元素 GetValue 判零 + 整数除法反解坐标 + 512 小块逐块
    // PIPE_ALL。rank1 时坐标就是线性下标，无需反解，改用：
    //   1) 向量 Compare 生成【位打包 pulse mask】（dst 为每元素 1bit，非 0/1 字节）；
    //   2) GatherMask(counter) 按 pulse mask 硬件压缩线性下标，rsvdCnt 直接给出非零计数；
    //   3) 4B 输入（fp32）按 2 个 half 做 EQ(==0) 判零，标量侧取反后把相邻脉冲 OR 压缩——对任意
    //      32 位位模式精确（含 fp32 -0.0 判零、NaN/±max 判非零），无需区分位模式含义；
    //   4) 块大小 4096，仅块末尾 Cast/DMA 一次，去掉逐块 PIPE_ALL。
    // 两遍扫描 / workspace 计数槽 / outShape 协议与多维路径完全一致。

    __aicore__ inline void InitRank1Buffers()
    {
        pipe_.InitBuffer(xQueR1_, 2, R1_BLOCK * 4);             // 最大 4B/元素，双缓冲
        pipe_.InitBuffer(cmpR1_, 128 * sizeof(float));          // Cast 后比较数据（≤128 个 float）
        pipe_.InitBuffer(cmpOutR1_, 32);                        // Compare pulse 对齐暂存（一个 256B repeat）
        pipe_.InitBuffer(zeroR1_, 128 * sizeof(float));         // 比较零点（float/half 共用清零内存）
        pipe_.InitBuffer(coordR1_, R1_BLOCK * sizeof(int32_t)); // 块内紧凑下标（Pass2）
        pipe_.InitBuffer(c64QueR1_, 1, R1_BLOCK * sizeof(int64_t)); // int32→int64 输出
        // 零点整块清零（512B 全 0，half/float 视图均为 0）
        Duplicate<float>(zeroR1_.Get<float>(), 0.0f, 128);
    }

    __aicore__ inline LocalTensor<uint8_t> CopyInBlockRank1(int64_t gmOff, int64_t elems)
    {
        LocalTensor<uint8_t> xb = xQueR1_.AllocTensor<uint8_t>();
        DataCopyExtParams params;
        params.blockCount = 1;
        params.blockLen = static_cast<uint32_t>(elems * elemSize_);
        params.srcStride = 0;
        params.dstStride = 0;
        DataCopyPadExtParams<uint8_t> padParams{false, 0, 0, 0};
        DataCopyPad(xb, xGm_[gmOff * elemSize_], params, padParams);
        xQueR1_.EnQue(xb);
        return xQueR1_.DeQue<uint8_t>();
    }

    // 把 64 个"相邻 2 位选 1"的偶数位压缩到低 32 位（用于 4B 输入两半脉冲合并）
    __aicore__ inline uint32_t PackEvenBits(uint64_t x)
    {
        x &= 0x5555555555555555ULL;
        x = (x | (x >> 1)) & 0x3333333333333333ULL;
        x = (x | (x >> 2)) & 0x0F0F0F0F0F0F0F0FULL;
        x = (x | (x >> 4)) & 0x00FF00FF00FF00FFULL;
        x = (x | (x >> 8)) & 0x0000FFFF0000FFFFULL;
        x = (x | (x >> 16)) & 0x00000000FFFFFFFFULL;
        return static_cast<uint32_t>(x);
    }

    // 扫描一个输入块：向量 Compare 产出 pulse（写 32B 对齐暂存 cmpOutR1_），标量侧按 64 元素
    // 槽处理 pulse：
    //   doFill=false（Pass1）：仅 popcount 计数；
    //   doFill=true （Pass2）：用 ctz 逐位置 1 的位把全局线性下标紧凑写入 coord（标量 SetValue
    //                          无 32B 对齐要求；无整数除法、无逐元素 GetValue 读数据停顿）。
    // 返回本块非零个数；doFill 时 *fillPos 累加写入 coord 的下标数（从块首 0 开始）。
    __aicore__ inline uint32_t Rank1ScanBlock(const LocalTensor<uint8_t>& xBlock, int64_t blockLinear,
                                              int64_t blockElems, bool doFill, const LocalTensor<int32_t>& coord,
                                              int64_t& fillPos)
    {
        LocalTensor<uint8_t> cmpOutU8 = cmpOutR1_.Get<uint8_t>();
        LocalTensor<uint32_t> cmpOutU32 = cmpOutR1_.Get<uint32_t>();
        LocalTensor<uint8_t> cmpU8 = cmpR1_.Get<uint8_t>();
        LocalTensor<uint8_t> zeroU8 = zeroR1_.Get<uint8_t>();

        const int64_t chunkIn = (elemSize_ == 4) ? 64 : 128;
        const int32_t slotsPerChunk = (elemSize_ == 4) ? 1 : 2;
        uint32_t blockCnt = 0;

        for (int64_t pos = 0; pos < blockElems; pos += chunkIn) {
            int64_t validChunk = blockElems - pos;
            if (validChunk > chunkIn) {
                validChunk = chunkIn;
            }
            LocalTensor<uint8_t> xSlice = xBlock[pos * elemSize_];

            // 关键：用 EQ(==0) + pulse 按位 NOT 实现"非零"，不能直接用 NE。
            // 向量 vcmp 的 NE 对 NaN 不置位（unordered 语义），会把 NaN 误判为 0；
            // EQ 对 NaN 为假，NOT 后即为 1，与 torch.nonzero/TBE(not(x==0)) 一致。
            if (elemSize_ == 1) {
                Cast<half, int8_t>(cmpU8.ReinterpretCast<half>(), xSlice.ReinterpretCast<int8_t>(),
                                   RoundMode::CAST_NONE, 128);
                Compare<half>(cmpOutU8, cmpU8.ReinterpretCast<half>(), zeroU8.ReinterpretCast<half>(), CMPMODE::EQ,
                              128);
            } else if (elemSize_ == 2) {
                if (isBf16_ == 1) {
                    Cast<float, bfloat16_t>(cmpU8.ReinterpretCast<float>(), xSlice.ReinterpretCast<bfloat16_t>(),
                                            RoundMode::CAST_NONE, 128);
                } else {
                    Cast<float, half>(cmpU8.ReinterpretCast<float>(), xSlice.ReinterpretCast<half>(),
                                      RoundMode::CAST_NONE, 128);
                }
                Compare<float>(cmpOutU8, cmpU8.ReinterpretCast<float>(), zeroU8.ReinterpretCast<float>(), CMPMODE::EQ,
                               128);
            } else {
                // 4B：128 个 half 分别 EQ 0（16B 半脉冲），NOT 后再合并两半为 64 个元素脉冲
                Compare<half>(cmpOutU8, xSlice.ReinterpretCast<half>(), zeroU8.ReinterpretCast<half>(), CMPMODE::EQ,
                              128);
            }

            // pulse 由标量侧读 EQ 结果后按位取反（不引入额外 V/S 往返；不用向量 vnot——
            // 其紧凑 pulse 缓冲上的 mask 语义与本排布不兼容）。
            // 等 Compare(V) 写 EQ pulse 完成，标量再读（V → S）
            SyncVToS();

            // 逐 64 元素槽取 pulse（EQ 取反=非零，NaN 正确），计数/提取
            if (elemSize_ == 4) {
                // 128 个 half 的 EQ 脉冲整体取反，再合并相邻两半为 64 个元素脉冲
                uint64_t eq0 = static_cast<uint64_t>(cmpOutU32.GetValue(0)) |
                               (static_cast<uint64_t>(cmpOutU32.GetValue(1)) << 32);
                uint64_t eq1 = static_cast<uint64_t>(cmpOutU32.GetValue(2)) |
                               (static_cast<uint64_t>(cmpOutU32.GetValue(3)) << 32);
                uint64_t ne0 = ~eq0;
                uint64_t ne1 = ~eq1;
                uint64_t w = static_cast<uint64_t>(PackEvenBits(ne0 | (ne0 >> 1))) |
                             (static_cast<uint64_t>(PackEvenBits(ne1 | (ne1 >> 1))) << 32);
                if (validChunk < R1_GROUP) {
                    w &= (1ULL << static_cast<uint32_t>(validChunk)) - 1ULL;
                }
                blockCnt += static_cast<uint32_t>(__builtin_popcountll(w));
                if (doFill) {
                    Rank1ExtractSlot(coord, fillPos, blockLinear + pos, w);
                }
            } else {
                for (int32_t s = 0; s < slotsPerChunk; s++) {
                    int64_t slotValid = validChunk - static_cast<int64_t>(s) * R1_GROUP;
                    uint64_t w = 0;
                    if (slotValid > 0) {
                        // EQ 脉冲按位取反得非零脉冲
                        uint64_t eq = static_cast<uint64_t>(cmpOutU32.GetValue(s * 2)) |
                                      (static_cast<uint64_t>(cmpOutU32.GetValue(s * 2 + 1)) << 32);
                        w = ~eq;
                        if (slotValid < R1_GROUP) {
                            w &= (1ULL << static_cast<uint32_t>(slotValid)) - 1ULL;
                        }
                    }
                    blockCnt += static_cast<uint32_t>(__builtin_popcountll(w));
                    if (doFill) {
                        Rank1ExtractSlot(coord, fillPos, blockLinear + pos + static_cast<int64_t>(s) * R1_GROUP, w);
                    }
                }
            }
            // 标量读完 cmpOut 后才允许下一 chunk 的 Compare(V) 覆盖（S → V）
            SyncSToV();
        }
        return blockCnt;
    }

    // 按 64 位 pulse 把置位位对应的全局线性下标紧凑写入 coord（标量，无对齐约束）
    __aicore__ inline void Rank1ExtractSlot(const LocalTensor<int32_t>& coord, int64_t& fillPos, int64_t slotLinear,
                                            uint64_t pulse)
    {
        while (pulse != 0) {
            int32_t bit = static_cast<int32_t>(__builtin_ctzll(pulse));
            coord.SetValue(fillPos, static_cast<int32_t>(slotLinear + bit));
            fillPos++;
            pulse &= pulse - 1;
        }
    }

    __aicore__ inline void Pass1CountRank1()
    {
        int64_t coreOff = SegmentBase();
        int64_t curNum = SegmentLen();
        if (curNum <= 0) {
            WriteCount(0);
            return;
        }
        uint32_t totalCnt = 0;
        int64_t processed = 0;
        LocalTensor<int32_t> dummyCoord = coordR1_.Get<int32_t>();
        int64_t dummyFill = 0;
        while (processed < curNum) {
            int64_t blockNum = (curNum - processed > R1_BLOCK) ? R1_BLOCK : (curNum - processed);
            LocalTensor<uint8_t> xIn = CopyInBlockRank1(coreOff + processed, blockNum);
            totalCnt += Rank1ScanBlock(xIn, coreOff + processed, blockNum, false, dummyCoord, dummyFill);
            xQueR1_.FreeTensor(xIn);
            processed += blockNum;
        }
        WriteCount(totalCnt);
    }

    __aicore__ inline void Pass2FillRank1()
    {
        int64_t total = 0;
        int64_t prefix = 0;

        LocalTensor<int32_t> countsUb = countsQue_.AllocTensor<int32_t>();
        GmToUb(countsUb, countsGm_[0], static_cast<uint32_t>(realCoreNum_ * 8));
        countsQue_.EnQue(countsUb);
        LocalTensor<int32_t> countsIn = countsQue_.DeQue<int32_t>();
        SyncMTE2ToS();
        for (int32_t i = 0; i < realCoreNum_; i++) {
            int64_t cnt = countsIn.GetValue(i * 8);
            if (i < blockIdx_) {
                prefix += cnt;
            }
            total += cnt;
        }
        countsQue_.FreeTensor(countsIn);

        if (blockIdx_ == 0) {
            WriteOutShape(total);
        }

        int64_t coreOff = SegmentBase();
        int64_t curNum = SegmentLen();
        if (curNum <= 0) {
            return;
        }

        LocalTensor<int32_t> coord = coordR1_.Get<int32_t>();
        int64_t processed = 0;
        int64_t outStart = 0; // 已输出的非零元素数（紧凑输出偏移，非输入偏移）
        while (processed < curNum) {
            int64_t blockNum = (curNum - processed > R1_BLOCK) ? R1_BLOCK : (curNum - processed);
            LocalTensor<uint8_t> xIn = CopyInBlockRank1(coreOff + processed, blockNum);
            int64_t fillPos = 0;
            uint32_t blkCnt = Rank1ScanBlock(xIn, coreOff + processed, blockNum, true, coord, fillPos);
            xQueR1_.FreeTensor(xIn);

            if (blkCnt > 0) {
                // coord 由标量(S)写、Cast(V)读，块末做一次 S→V 同步
                SyncSToV();
                LocalTensor<int64_t> c64 = c64QueR1_.AllocTensor<int64_t>();
                Cast<int64_t, int32_t>(c64, coord, RoundMode::CAST_NONE, blkCnt);
                c64QueR1_.EnQue(c64);
                LocalTensor<int64_t> c64Out = c64QueR1_.DeQue<int64_t>();
                UbToGm(yGm_[prefix + outStart], c64Out, blkCnt);
                c64QueR1_.FreeTensor(c64Out);
            }
            outStart += blkCnt;
            processed += blockNum;
        }
        // 确保末次 MTE3 写 y 落 GM 后再退出
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    // ===================== rank>1 通用标量路径（原有逻辑，保持不变） =====================
    // 输入元素段基址与本核段长（Pass1/Pass2 使用完全相同的分段）
    __aicore__ inline int64_t SegmentBase() const
    {
        return (blockIdx_ < realCoreNum_ - 1) ? blockIdx_ * numPerCore8_ : (realCoreNum_ - 1) * numPerCore8_;
    }

    __aicore__ inline int64_t SegmentLen() const { return (blockIdx_ < realCoreNum_ - 1) ? numPerCore8_ : tailNum_; }

    // 判断 xUb 中第 idx 个元素是否非零（按元素字节数位模式判零）
    __aicore__ inline bool IsNonZero(const LocalTensor<uint8_t>& xUb, int64_t idx)
    {
        if (elemSize_ == 4) {
            auto xU32 = xUb.ReinterpretCast<uint32_t>();
            return xU32.GetValue(idx) != 0U;
        } else if (elemSize_ == 2) {
            auto xU16 = xUb.ReinterpretCast<uint16_t>();
            return xU16.GetValue(idx) != 0U;
        }
        return xUb.GetValue(idx) != 0U;
    }

    // 把线性下标 linear 反解成各维坐标，写入 coordUb 的第 cnt 列（[dim][BLOCK_MAX + cnt]）
    __aicore__ inline void CollectCoord(LocalTensor<int32_t>& coordUb, uint32_t cnt, int64_t linear)
    {
        int64_t rem = linear;
        for (int32_t d = 0; d < rank_; d++) {
            int32_t coord = static_cast<int32_t>(rem / mulInDimList_[d]);
            rem = rem % mulInDimList_[d];
            coordUb.SetValue(static_cast<int64_t>(d) * BLOCK_MAX + cnt, coord);
        }
    }

    // Pass1：扫描本核元素段，统计非零个数并写 workspace 计数槽
    __aicore__ inline void Pass1Count()
    {
        int64_t coreOff = SegmentBase();
        int64_t curNum = SegmentLen();
        if (curNum <= 0) {
            WriteCount(0);
            return;
        }

        uint32_t totalCnt = 0;
        int64_t processed = 0;
        while (processed < curNum) {
            int64_t blockNum = (curNum - processed > BLOCK_MAX) ? BLOCK_MAX : (curNum - processed);

            // CopyIn：x 块搬入 UB
            LocalTensor<uint8_t> xUb = xQue_.AllocTensor<uint8_t>();
            DataCopyExtParams copyIn{1, static_cast<uint32_t>(blockNum * elemSize_), 0, 0, 0};
            DataCopyPadExtParams<uint8_t> padIn{false, 0, 0, 0};
            DataCopyPad(xUb, xGm_[(coreOff + processed) * elemSize_], copyIn, padIn);
            xQue_.EnQue(xUb);
            LocalTensor<uint8_t> xIn = xQue_.DeQue<uint8_t>();
            SyncMTE2ToS();

            // 标量扫描块内元素，仅计数
            for (int64_t i = 0; i < blockNum; i++) {
                if (IsNonZero(xIn, i)) {
                    totalCnt++;
                }
            }
            xQue_.FreeTensor(xIn);

            processed += blockNum;
        }
        WriteCount(totalCnt);
    }

    __aicore__ inline void WriteCount(uint32_t cnt)
    {
        // 使用独立队列 countsOutQue_，不复用其它队列缓冲
        LocalTensor<int32_t> cntUb = countsOutQue_.AllocTensor<int32_t>();
        cntUb.SetValue(0, static_cast<int32_t>(cnt));
        cntUb.SetValue(1, 0);
        cntUb.SetValue(2, 0);
        cntUb.SetValue(3, 0);
        cntUb.SetValue(4, 0);
        cntUb.SetValue(5, 0);
        cntUb.SetValue(6, 0);
        cntUb.SetValue(7, 0);
        SyncSToMTE3();
        countsOutQue_.EnQue(cntUb);
        LocalTensor<int32_t> cntOut = countsOutQue_.DeQue<int32_t>();
        // 每核计数按 32B 对齐槽位存放（countsGm_[blockIdx_*8]），整槽位写满：
        // DataCopyPad 一次写满 32B（8*int32），MTE3 整块写 + PipeBarrier<PIPE_ALL> + SyncAll
        // 即保证各核计数落 GM 后再被其它核 Pass2 的 MTE2 读回（与 non_zero_count 的 64B
        // 整槽位写范式一致）；避免 4B 部分写可能滞留 MTE3 写缓冲导致跨核读到陈旧/垃圾计数
        UbToGm(countsGm_[static_cast<int64_t>(blockIdx_) * 8], cntOut, 8);
        countsOutQue_.FreeTensor(cntOut);
    }

    // 核 0 写 outShape（int64 协议：[0x80000002, dim0, dim1]），框架执行后据此刷新 out 的 view shape
    __aicore__ inline void WriteOutShape(int64_t total)
    {
        LocalTensor<int64_t> shapeUb = shapeQue_.AllocTensor<int64_t>();
        shapeUb.SetValue(0, static_cast<int64_t>(OUTSHAPE_DIM_BASE));
        if (transpose_ == 1) {
            // V2：D × N
            shapeUb.SetValue(1, rank_);
            shapeUb.SetValue(2, total);
        } else {
            // V1：N × D
            shapeUb.SetValue(1, total);
            shapeUb.SetValue(2, rank_);
        }
        SyncSToMTE3();
        shapeQue_.EnQue(shapeUb);
        LocalTensor<int64_t> shapeOutL = shapeQue_.DeQue<int64_t>();
        UbToGm(outShapeGm_[0], shapeOutL, 3);
        shapeQue_.FreeTensor(shapeOutL);
    }

    // 扫描一个 x 块，收集块内非零元素的坐标到 coordUb（[dim][BLOCK_MAX + t]），返回块内非零个数
    __aicore__ inline uint32_t FillBlockCoord(const LocalTensor<uint8_t>& xIn, LocalTensor<int32_t>& coordUb,
                                              int64_t blockNum, int64_t baseOff)
    {
        uint32_t t = 0;
        for (int64_t i = 0; i < blockNum; i++) {
            if (IsNonZero(xIn, i)) {
                CollectCoord(coordUb, t, baseOff + i);
                t++;
            }
        }
        return t;
    }

    // transpose=false：扫描一个 x 块，把非零元素坐标按 num-major 紧凑打包到 packUb，
    // 布局 [k][dim]（packUb[t*rank + d]），与输出 y 的 [N, D] 物理布局一致；返回块内非零个数。
    __aicore__ inline uint32_t FillBlockCoordNumMajor(const LocalTensor<uint8_t>& xIn, LocalTensor<int32_t>& packUb,
                                                      int64_t blockNum, int64_t baseOff)
    {
        uint32_t t = 0;
        for (int64_t i = 0; i < blockNum; i++) {
            if (IsNonZero(xIn, i)) {
                int64_t rem = baseOff + i;
                for (int32_t d = 0; d < rank_; d++) {
                    int32_t coord = static_cast<int32_t>(rem / mulInDimList_[d]);
                    rem = rem % mulInDimList_[d];
                    packUb.SetValue(static_cast<int64_t>(t) * rank_ + d, coord);
                }
                t++;
            }
        }
        return t;
    }

    // transpose=false：把一块 [k][dim] 的 int32 坐标整体 Cast 成 int64，一次写到 y[dstBase*rank]
    __aicore__ inline void WriteBlockNumMajor(LocalTensor<int32_t>& packUb, uint32_t t, int64_t dstBase)
    {
        SyncSToV(); // 标量(S)打包完成后，向量(V) Cast 才能读
        LocalTensor<int64_t> p64 = packI64Que_.AllocTensor<int64_t>();
        Cast<int64_t, int32_t>(p64, packUb, RoundMode::CAST_NONE, static_cast<uint32_t>(t * rank_));
        packI64Que_.EnQue(p64);
        LocalTensor<int64_t> p64In = packI64Que_.DeQue<int64_t>();
        UbToGm(yGm_[dstBase * rank_], p64In, static_cast<uint32_t>(t) * static_cast<uint32_t>(rank_));
        // 等 MTE3 写 y 完成，避免下一非零块复用 packI64Que_ 缓冲时被 Cast 覆盖
        AscendC::PipeBarrier<PIPE_ALL>();
        packI64Que_.FreeTensor(p64In);
    }

    // Pass2：读回全部计数 → total/前缀；核 0 写 outShape；各核重扫本段直接把坐标写 y（dim-major）
    __aicore__ inline void Pass2Fill()
    {
        int64_t total = 0;
        int64_t prefix = 0;

        // 读回全部核的计数（每核 32B 槽位 countsGm_[i*8]，计数为槽位第 0 个 int32）
        LocalTensor<int32_t> countsUb = countsQue_.AllocTensor<int32_t>();
        GmToUb(countsUb, countsGm_[0], static_cast<uint32_t>(realCoreNum_ * 8));
        countsQue_.EnQue(countsUb);
        LocalTensor<int32_t> countsIn = countsQue_.DeQue<int32_t>();
        SyncMTE2ToS();
        for (int32_t i = 0; i < realCoreNum_; i++) {
            int64_t cnt = countsIn.GetValue(i * 8);
            if (i < blockIdx_) {
                prefix += cnt;
            }
            total += cnt;
        }
        countsQue_.FreeTensor(countsIn);

        // 动态 shape 只由核 0 写一次
        if (blockIdx_ == 0) {
            WriteOutShape(total);
        }

        int64_t coreOff = SegmentBase();
        int64_t curNum = SegmentLen();
        if (curNum <= 0) {
            return;
        }

        int64_t processed = 0;
        int64_t localBefore = 0; // 本核已写入的非零个数（前缀内的局部偏移）
        while (processed < curNum) {
            int64_t blockNum = (curNum - processed > BLOCK_MAX) ? BLOCK_MAX : (curNum - processed);

            // CopyIn：x 块搬入 UB（第二次读 x）
            LocalTensor<uint8_t> xUb = xQue_.AllocTensor<uint8_t>();
            DataCopyExtParams copyIn{1, static_cast<uint32_t>(blockNum * elemSize_), 0, 0, 0};
            DataCopyPadExtParams<uint8_t> padIn{false, 0, 0, 0};
            DataCopyPad(xUb, xGm_[(coreOff + processed) * elemSize_], copyIn, padIn);
            xQue_.EnQue(xUb);
            LocalTensor<uint8_t> xIn = xQue_.DeQue<uint8_t>();
            SyncMTE2ToS();

            // 收集块内非零元素坐标并写出：
            //  transpose=true  → dim-major [dim][t]，分维 Cast、分维 DMA（写 y[d*total+base]）
            //  transpose=false → num-major [k][dim] 打包，整块一次 Cast+DMA（写 y[base*rank]）
            uint32_t t = 0;
            if (transpose_ == 0) {
                LocalTensor<int32_t> packUb = packI32Que_.AllocTensor<int32_t>();
                t = FillBlockCoordNumMajor(xIn, packUb, blockNum, coreOff + processed);
                if (t > 0) {
                    int64_t dstBase = prefix + localBefore;
                    WriteBlockNumMajor(packUb, t, dstBase);
                }
                packI32Que_.FreeTensor(packUb);
            } else {
                // 收集块内非零元素坐标（标量写 coordUb）
                LocalTensor<int32_t> coordUb = coordQue_.AllocTensor<int32_t>();
                t = FillBlockCoord(xIn, coordUb, blockNum, coreOff + processed);
                if (t > 0) {
                    // 标量写完成后再让向量 Cast 读 coordUb
                    SyncSToV();
                    int64_t dstBase = prefix + localBefore; // 块内第 0 个非零元素的全局下标
                    for (int32_t d = 0; d < rank_; d++) {
                        // coordUb[d] 的 t 个 int32 → int64，再写到 y[d*total + dstBase .. +t)
                        LocalTensor<int64_t> t64 = tmpI64Que_.AllocTensor<int64_t>();
                        Cast(t64, coordUb[static_cast<int64_t>(d) * BLOCK_MAX], RoundMode::CAST_NONE, t);
                        tmpI64Que_.EnQue(t64);
                        LocalTensor<int64_t> t64In = tmpI64Que_.DeQue<int64_t>();
                        UbToGm(yGm_[static_cast<int64_t>(d) * total + dstBase], t64In, t);
                        // 等 MTE3 写 y 完成，避免下一次迭代复用 tmpI64Que_ 缓冲时 Cast 覆盖
                        AscendC::PipeBarrier<PIPE_ALL>();
                        tmpI64Que_.FreeTensor(t64In);
                    }
                }
                coordQue_.FreeTensor(coordUb);
            }
            xQue_.FreeTensor(xIn);

            localBefore += t;
            processed += blockNum;
        }
    }

private:
    const NonZeroTilingData* tilingData_ = nullptr;
    GlobalTensor<uint8_t> xGm_;
    GlobalTensor<int64_t> yGm_;
    GlobalTensor<int64_t> outShapeGm_;
    GlobalTensor<int32_t> countsGm_;

    TPipe pipe_;
    TQue<QuePosition::VECIN, 2> xQue_;
    TQue<QuePosition::VECOUT, 1> coordQue_;
    TQue<QuePosition::VECIN, 1> countsQue_;
    TQue<QuePosition::VECOUT, 1> countsOutQue_;
    TQue<QuePosition::VECOUT, 1> shapeQue_;
    TQue<QuePosition::VECOUT, 1> tmpI64Que_;
    // transpose=false（rank>1）num-major 打包：int32 坐标 [k][dim] → int64
    TQue<QuePosition::VECOUT, 1> packI32Que_;
    TQue<QuePosition::VECOUT, 1> packI64Que_;

    // rank==1 向量快路径专用缓冲（仅 rank_==1 时 InitBuffer）
    TQue<QuePosition::VECIN, 2> xQueR1_;
    TBuf<TPosition::VECCALC> cmpR1_;
    TBuf<TPosition::VECCALC> cmpOutR1_;
    TBuf<TPosition::VECCALC> zeroR1_;
    TBuf<TPosition::VECCALC> coordR1_;
    TQue<QuePosition::VECOUT, 1> c64QueR1_;

    uint32_t blockIdx_ = 0;
    int64_t numel_ = 0;
    int64_t rank_ = 0;
    int64_t realCoreNum_ = 0;
    int64_t numPerCore8_ = 0;
    int64_t tailNum_ = 0;
    int64_t transpose_ = 0;
    int64_t elemSize_ = 0;
    int64_t isBf16_ = 0;
    int64_t shape_[MAX_DIM] = {1, 1, 1, 1, 1, 1, 1, 1};
    int64_t mulInDimList_[MAX_DIM] = {1, 1, 1, 1, 1, 1, 1, 1};
};
} // namespace NonZero

#endif // NON_ZERO_H
