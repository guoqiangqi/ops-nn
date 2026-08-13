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
 * \file bn3d_training_reduce_dense_channel.h
 * \brief DENSE_CHANNEL 路线：通道独占，跨 R1 与 R0 归约。两种布局共用同一套搬运逻辑。
 *
 * 两种受支持布局的 GM 下标同为 idx(r1, a, r0) = r1 * (numC * numR0) + a * numR0 + r0，
 * 因此搬运（跨 R1 用 srcStride 跳过其他通道、单 (r1, a) 的 R0 元素连续）完全共用，
 * 仅收尾方式不同，由模板参数 C0_PACKED 在编译期分派：
 *
 *   * C0_PACKED == false（storage NCDHW / NCHW，TilingKey 100000）
 *       R1 = N，A = C，R0 = product(dim2:)；每通道收尾做一次水平 ReduceSum 得 1 个标量。
 *
 *   * C0_PACKED == true（storage NDC1HWC0 = [N,D,C1,H,W,C0]，TilingKey 200000）
 *       R1 = N * D，A = C1，R0 = H * W * C0；归约保留 C1 与 C0 两轴。
 *       因 numC0 整除 VL_FP32（Host 侧已校验），VL 宽累加器的 lane L 恒对应 c0 = L % numC0，
 *       故收尾不是水平全归约，而是把累加器按 numC0 折叠成 numC0 个标量。
 *       ⚠ 折叠的载入 / 写回偏移只按 numC0 递进（k * numC0、slot * numC0，单位 fp32），
 *       故还要求 numC0 * sizeof(float) 是 UB block 的整数倍，否则向量访存非对齐、真机
 *       直接 VEC_ERROR。这一条同样由 Host 侧校验（见 tiling_dense_channel 的 DoOpTiling），
 *       两条合起来把 numC0 限定为 {8, 16, 32, 64}。改动此处折叠逻辑时必须同步该校验。
 *
 * 与 INTrainingReduceV2 的结构差异：
 *   INTrainingReduceV2 输出 per-(n,c)，每行都要做一次水平 ReduceSum；
 *   本算子不保留 N，因此用一对 VL 宽的 fp32 向量累加器跨 R1 和 R0 累加，
 *   整个通道结束后才收尾一次。累加器跨 tile 存活在 UB（RegTensor 出了
 *   __VEC_SCOPE__ 就失效），进出 scope 用 DataCopy<float, DIST_NORM> 全宽读写。
 *
 * Σx 折叠原始 x，Σx² 先逐元素平方再折叠——(a+b)² ≠ a²+b²，两者必须各自持有独立累加器。
 * fp16 / bf16 输入先提升 fp32 再平方，禁止低精度下先平方。
 */
#ifndef BN3D_TRAINING_REDUCE_DENSE_CHANNEL_H_
#define BN3D_TRAINING_REDUCE_DENSE_CHANNEL_H_

#include "bn3d_training_reduce_common.h"

namespace BN3DTrainingReduceOps {
using namespace AscendC;

constexpr uint32_t ALIGN_32_FACTOR = 32;
// 累加器缓存：前 VL_FP32 个 fp32 存 Σx，后 VL_FP32 个存 Σx²，两段互不重叠。
constexpr uint32_t ACC_SLOT_NUM = 2;
// 实际申请的槽数比逻辑槽数多 1：C0 折叠要从 accUb + VL_FP32 + k * numC0 处全宽（VL_FP32）
// 载入，最远读到 3 * VL_FP32 - numC0，多留一个 VL 宽的保护槽以免越出 accBuf_。
// Host 侧 accBytes 按同一常量计算，两侧必须一致。
constexpr uint32_t ACC_BUF_SLOT_NUM = ACC_SLOT_NUM + 1;
// 二级累加的组大小：每累够 ACC_GROUP 个 chunk 就把寄存器里的局部累加器汇进 UB 累加器，
// 把线性依赖链从 rows*chunks 降到 max(ACC_GROUP, rows*chunks/ACC_GROUP)。取值依据见
// AccumulateRows 的注释（8 与 16 都能与竞品树形归约持平，32 起退化，故取 8）。
// 纯寄存器级，不占 UB，不影响 accBuf_ 的槽数。
constexpr uint16_t ACC_GROUP = 8;

template <typename T_X, bool C0_PACKED>
class BN3DTrainingReduceDenseChannel {
public:
    using T_SUM = float; // 两个输出恒 fp32

    __aicore__ inline explicit BN3DTrainingReduceDenseChannel(
        const BN3DTrainingReduceDenseChannelTilingData* tilingData)
    {
        blockIdx_ = GetBlockIdx();

        numN_ = tilingData->numN;
        numC_ = tilingData->numC;
        numR0_ = tilingData->numR0;
        r0Align_ = tilingData->r0Align;
        usedCoreNum_ = tilingData->usedCoreNum;
        cPerCore_ = tilingData->cPerCore;
        cRound_ = tilingData->cRound;
        nTile_ = static_cast<uint32_t>(tilingData->nTile);
        isSubR_ = tilingData->isSubR;
        r0Factor_ = static_cast<uint32_t>(tilingData->r0Factor);
        numChunks_ = static_cast<uint32_t>(tilingData->numChunks);
        tailLen_ = static_cast<uint32_t>(tilingData->tailLen);
        // 每通道产出的 fp32 个数：非 C0 打包恒为 1；C0 打包为 numC0。
        outPerChannel_ = C0_PACKED ? static_cast<uint32_t>(tilingData->numC0) : 1U;
    }

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR sum, GM_ADDR squareSum)
    {
        // C == 0 时 Host 已短路，此处不会有归约任务；仍做防御性返回。
        if (usedCoreNum_ == 0) {
            return;
        }

        const uint64_t gmLen = numN_ * numC_ * numR0_;
        // 输出元素数：非 C0 打包为 C（形状 [C]）；C0 打包为 C1 * C0（形状 [1,1,C1,1,1,C0]）。
        const uint64_t outLen = numC_ * outPerChannel_;
        xGm_.SetGlobalBuffer((__gm__ T_X*)x, gmLen);
        sumGm_.SetGlobalBuffer((__gm__ T_SUM*)sum, outLen);
        squareSumGm_.SetGlobalBuffer((__gm__ T_SUM*)squareSum, outLen);

        // 输入 tile：全载路径为 nTile 行 × r0Align；sub-R 路径为单行的一个 r0Factor 分块。
        const uint64_t inTileElems = (isSubR_ != 0) ? static_cast<uint64_t>(r0Factor_) : (nTile_ * r0Align_);
        pipe_.InitBuffer(inQueueX_, DOUBLE_BUFFER_NUM,
                         ops::CeilAlign(inTileElems * sizeof(T_X), static_cast<uint64_t>(BLOCK_SIZE)));
        const uint64_t outTileBytes = ops::CeilAlign(cRound_ * outPerChannel_ * sizeof(T_SUM),
                                                     static_cast<uint64_t>(BLOCK_SIZE));
        pipe_.InitBuffer(outQueueSum_, DOUBLE_BUFFER_NUM, outTileBytes);
        pipe_.InitBuffer(outQueueSquareSum_, DOUBLE_BUFFER_NUM, outTileBytes);
        pipe_.InitBuffer(accBuf_, ACC_BUF_SLOT_NUM * VL_FP32 * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        if (usedCoreNum_ == 0 || static_cast<uint64_t>(blockIdx_) >= usedCoreNum_) {
            return;
        }

        // 按通道分核：一个通道只由一个核负责，写回责任唯一，无跨核归并。
        const uint64_t cStart = static_cast<uint64_t>(blockIdx_) * cPerCore_;
        if (cStart >= numC_) {
            return;
        }
        const uint64_t cEnd = (cStart + cPerCore_ > numC_) ? numC_ : (cStart + cPerCore_);

        LocalTensor<float> accLocal = accBuf_.Get<float>();
        __local_mem__ float* accUb = (__local_mem__ float*)accLocal.GetPhyAddr();

        for (uint64_t cBase = cStart; cBase < cEnd; cBase += cRound_) {
            const uint32_t curRound = static_cast<uint32_t>(((cBase + cRound_) > cEnd) ? (cEnd - cBase) : cRound_);

            LocalTensor<T_SUM> sumLocal = outQueueSum_.AllocTensor<T_SUM>();
            LocalTensor<T_SUM> squareSumLocal = outQueueSquareSum_.AllocTensor<T_SUM>();
            __local_mem__ float* sumUb = (__local_mem__ float*)sumLocal.GetPhyAddr();
            __local_mem__ float* squareSumUb = (__local_mem__ float*)squareSumLocal.GetPhyAddr();

            for (uint32_t j = 0; j < curRound; ++j) {
                const uint64_t c = cBase + j;
                ResetAcc(accUb);
                if (isSubR_ != 0) {
                    AccumulateChannelSubR(c, accUb);
                } else {
                    AccumulateChannelFull(c, accUb);
                }
                if constexpr (C0_PACKED) {
                    FinalizeChannelC0(accUb, sumUb, squareSumUb, j);
                } else {
                    FinalizeChannel(accUb, sumUb, squareSumUb, j);
                }
            }

            outQueueSum_.EnQue<T_SUM>(sumLocal);
            outQueueSquareSum_.EnQue<T_SUM>(squareSumLocal);
            CopyOutSumSquareSum(cBase, curRound);
        }
    }

private:
    // ---------- R0 全载：一次 DataCopyPad 搬 cnt 个 n 行 ----------
    // 同一通道跨 N 的步长是 numC * numR0，用 srcStride 跳过其他通道，避免逐行发搬运。
    __aicore__ inline void CopyInRows(uint64_t c, uint64_t nBase, uint16_t cnt)
    {
        LocalTensor<T_X> xLocal = inQueueX_.AllocTensor<T_X>();
        const uint64_t offset = nBase * numC_ * numR0_ + c * numR0_;
        DataCopyExtParams extParams{
            cnt,                                                                        // blockCount
            static_cast<uint32_t>(numR0_ * sizeof(T_X)),                                // blockLen
            static_cast<uint32_t>((numC_ - 1) * numR0_ * sizeof(T_X)),                  // srcStride
            static_cast<uint32_t>((r0Align_ - numR0_) * sizeof(T_X) / ALIGN_32_FACTOR), // dstStride
            0                                                                           // rsv
        };
        DataCopyPadExtParams<T_X> padParams{false, static_cast<uint8_t>(0), static_cast<uint8_t>(0),
                                            static_cast<T_X>(0)};
        DataCopyPad(xLocal, xGm_[offset], extParams, padParams);
        inQueueX_.EnQue(xLocal);
    }

    __aicore__ inline void AccumulateChannelFull(uint64_t c, __local_mem__ float* accUb)
    {
        for (uint64_t nBase = 0; nBase < numN_; nBase += nTile_) {
            const uint16_t cnt = static_cast<uint16_t>(((nBase + nTile_) > numN_) ? (numN_ - nBase) : nTile_);
            CopyInRows(c, nBase, cnt);
            LocalTensor<T_X> xLocal = inQueueX_.DeQue<T_X>();
            __local_mem__ T_X* xUb = (__local_mem__ T_X*)xLocal.GetPhyAddr();
            AccumulateRows(xUb, accUb, cnt, static_cast<uint32_t>(r0Align_), static_cast<uint32_t>(numR0_));
            inQueueX_.FreeTensor(xLocal);
        }
    }

    // ---------- sub-R：单行 R0 超单次 UB 容量，按 r0Factor 分块搬入并累加 ----------
    __aicore__ inline void AccumulateChannelSubR(uint64_t c, __local_mem__ float* accUb)
    {
        for (uint64_t n = 0; n < numN_; ++n) {
            const uint64_t rowOffset = n * numC_ * numR0_ + c * numR0_;
            for (uint32_t k = 0; k < numChunks_; ++k) {
                const uint32_t curLen = (k == numChunks_ - 1) ? tailLen_ : r0Factor_;
                LocalTensor<T_X> xLocal = inQueueX_.AllocTensor<T_X>();
                DataCopyExtParams extParams{
                    1,                                           // blockCount
                    static_cast<uint32_t>(curLen * sizeof(T_X)), // blockLen
                    0,                                           // srcStride
                    0,                                           // dstStride
                    0                                            // rsv
                };
                DataCopyPadExtParams<T_X> padParams{false, static_cast<uint8_t>(0), static_cast<uint8_t>(0),
                                                    static_cast<T_X>(0)};
                DataCopyPad(xLocal, xGm_[rowOffset + static_cast<uint64_t>(k) * r0Factor_], extParams, padParams);
                inQueueX_.EnQue(xLocal);

                LocalTensor<T_X> xIn = inQueueX_.DeQue<T_X>();
                __local_mem__ T_X* xUb = (__local_mem__ T_X*)xIn.GetPhyAddr();
                AccumulateRows(xUb, accUb, 1, 0, curLen);
                inQueueX_.FreeTensor(xIn);
            }
        }
    }

    // ---------- VF：把 UB 中 rows 行、每行 validLen 个有效元素累进 UB 累加器 ----------
    //
    // ★二级累加★：不直接往 accSum / accSq 上累，先攒进寄存器里的 locSum / locSq，
    // 每 ACC_GROUP 次 chunk 汇一次。理由是数值而非性能：
    //
    //   单级累加时每个 lane 上是一条长度为 rows * chunks 的线性依赖链（典型 2048），
    //   fp32 全正序列线性累加的相对误差随链长线性增长；竞品 torch.sum 走的是树形
    //   归约，误差只随 log 增长。实测 (4,3,32768) / bf16 / 区间(0.01,0.1) 上
    //   cross_check 的 mare ratio 达 117（阈值 5.0），即我们比竞品差两个数量级。
    //
    //   二级累加把链长从 rows*chunks 降到 max(ACC_GROUP, rows*chunks/ACC_GROUP)。
    //   数值模型（同分布同链长）：ratio 117 → 1.0，与树形归约持平。ACC_GROUP 取 8
    //   即已收敛（16 同样是 1.0，32 退化到 11.7），故取 8 不再加大——加大只会
    //   让 loc 那一级自己变成长链。
    //
    //   代价是每 ACC_GROUP 次 chunk 多 2 次 Add + 2 次 Duplicate（约 +17% 向量指令）。
    //   本算子是访存瓶颈（一遍读 x、写回极小），这点开销被 MTE2 掩住。
    __aicore__ inline void AccumulateRows(__local_mem__ T_X* xUb, __local_mem__ float* accUb, uint16_t rows,
                                          uint32_t rowStride, uint32_t validLen)
    {
        const uint16_t chunks = static_cast<uint16_t>((validLen + VL_FP32 - 1) / VL_FP32);
        __VEC_SCOPE__
        {
            RegTensor<float> accSum;
            RegTensor<float> accSq;
            RegTensor<float> locSum;
            RegTensor<float> locSq;
            RegTensor<float> x;
            RegTensor<float> xSquare;
            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();

            DataCopy<float, LoadDist::DIST_NORM>(accSum, accUb);
            DataCopy<float, LoadDist::DIST_NORM>(accSq, accUb + VL_FP32);
            Duplicate(locSum, static_cast<float>(0.0), pregFull);
            Duplicate(locSq, static_cast<float>(0.0), pregFull);

            // 组计数器跨行连续，不在行边界重置：R0 很小时（chunks == 1）每行只有一个
            // chunk，若按行分组则二级累加退化为无效——链长仍等于 rows。
            uint16_t cnt = 0;
            for (uint16_t i = 0; i < rows; ++i) {
                const uint32_t baseOffset = i * rowStride;
                uint32_t width = validLen; // UpdateMask 按引用逐次消耗，故每行重置
                for (uint16_t k = 0; k < chunks; ++k) {
                    MaskReg preg = UpdateMask<float>(width);
                    LoadTensorForDtypeTIn<T_X>(xUb, x, preg, baseOffset + k * VL_FP32);
                    // 尾块无效 lane 先清零，再以全掩码累加。
                    // 不能直接用 preg 累加：ZEROING 语义会把累加器在无效 lane 上清掉。
                    ShiftLefts((RegTensor<uint32_t>&)x, (RegTensor<uint32_t>&)x, static_cast<int16_t>(0), preg);
                    Add(locSum, locSum, x, pregFull);
                    Mul(xSquare, x, x, pregFull); // 已清零的 lane 平方后仍为 0，不污染 Σx²
                    Add(locSq, locSq, xSquare, pregFull);
                    ++cnt;
                    if (cnt == ACC_GROUP) {
                        Add(accSum, accSum, locSum, pregFull);
                        Add(accSq, accSq, locSq, pregFull);
                        Duplicate(locSum, static_cast<float>(0.0), pregFull);
                        Duplicate(locSq, static_cast<float>(0.0), pregFull);
                        cnt = 0;
                    }
                }
            }
            // 收尾：最后一组不满 ACC_GROUP 也要汇进去（cnt == 0 时 loc 恒为 0，加了无害，
            // 不加分支可省一次标量判断）。
            Add(accSum, accSum, locSum, pregFull);
            Add(accSq, accSq, locSq, pregFull);

            DataCopy<float, StoreDist::DIST_NORM>(accUb, accSum, pregFull);
            DataCopy<float, StoreDist::DIST_NORM>(accUb + VL_FP32, accSq, pregFull);
        }
    }

    __aicore__ inline void ResetAcc(__local_mem__ float* accUb)
    {
        __VEC_SCOPE__
        {
            RegTensor<float> zero;
            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
            Duplicate(zero, static_cast<float>(0.0), pregFull);
            // 前两槽是 Σx / Σx² 累加器；第三槽是保护槽——C0 折叠会从
            // accUb + VL_FP32 + k * numC0 处整宽载入，最远读到 3 * VL_FP32 - numC0。
            // 那些高 lane 在 Add 时被 pregC0 掩掉、不参与结果，但"读未初始化 UB"本身
            // 会被内存检查工具判为非法读，故一并清零，代价是每通道多一次整宽 store。
            DataCopy<float, StoreDist::DIST_NORM>(accUb, zero, pregFull);
            DataCopy<float, StoreDist::DIST_NORM>(accUb + VL_FP32, zero, pregFull);
            DataCopy<float, StoreDist::DIST_NORM>(accUb + ACC_SLOT_NUM * VL_FP32, zero, pregFull);
        }
    }

    // 整个通道累加完毕后才做的唯一一次水平归约。
    __aicore__ inline void FinalizeChannel(__local_mem__ float* accUb, __local_mem__ float* sumUb,
                                           __local_mem__ float* squareSumUb, uint32_t slot)
    {
        __VEC_SCOPE__
        {
            RegTensor<float> accSum;
            RegTensor<float> accSq;
            RegTensor<float> vSum;
            RegTensor<float> vSquare;
            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
            MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();

            DataCopy<float, LoadDist::DIST_NORM>(accSum, accUb);
            DataCopy<float, LoadDist::DIST_NORM>(accSq, accUb + VL_FP32);
            ReduceSum(vSum, accSum, pregFull);
            ReduceSum(vSquare, accSq, pregFull);
            StoreOneFp32(sumUb, vSum, pregOne, slot);
            StoreOneFp32(squareSumUb, vSquare, pregOne, slot);
        }
    }

    // C0 打包收尾：累加器 lane L 对应 c0 = L % numC0，故按 numC0 折叠而非水平全归约。
    // out[c0] = Σ_{k} acc[k * numC0 + c0]，k ∈ [0, VL_FP32 / numC0)。
    __aicore__ inline void FinalizeChannelC0(__local_mem__ float* accUb, __local_mem__ float* sumUb,
                                             __local_mem__ float* squareSumUb, uint32_t slot)
    {
        const uint32_t c0 = outPerChannel_;
        // __VEC_SCOPE__ 内的循环归纳变量必须是 uint16_t，folds 因此也取 uint16_t。
        const uint16_t folds = static_cast<uint16_t>(VL_FP32 / c0); // numC0 整除 VL_FP32 由 Host 保证
        const uint32_t dstOffset = slot * c0;
        __VEC_SCOPE__
        {
            RegTensor<float> accSum;
            RegTensor<float> accSq;
            RegTensor<float> partSum;
            RegTensor<float> partSq;
            // 取前 c0 个 lane 的掩码。UpdateMask 按引用消耗 width，此处只取一次。
            uint32_t width = c0;
            MaskReg pregC0 = UpdateMask<float>(width);

            DataCopy<float, LoadDist::DIST_NORM>(accSum, accUb);
            DataCopy<float, LoadDist::DIST_NORM>(accSq, accUb + VL_FP32);
            // 每次全宽载入偏移 k * c0 处的数据，只把前 c0 个 lane 累进结果；
            // 掩码外的 lane 被 ZEROING 清零，不影响结果（后续只写回前 c0 个 lane）。
            for (uint16_t k = 1; k < folds; ++k) {
                const uint32_t foldOffset = static_cast<uint32_t>(k) * c0;
                DataCopy<float, LoadDist::DIST_NORM>(partSum, accUb + foldOffset);
                Add(accSum, accSum, partSum, pregC0);
                DataCopy<float, LoadDist::DIST_NORM>(partSq, accUb + VL_FP32 + foldOffset);
                Add(accSq, accSq, partSq, pregC0);
            }
            DataCopy<float, StoreDist::DIST_NORM>(sumUb + dstOffset, accSum, pregC0);
            DataCopy<float, StoreDist::DIST_NORM>(squareSumUb + dstOffset, accSq, pregC0);
        }
    }

    __aicore__ inline void CopyOutSumSquareSum(uint64_t cBase, uint32_t cnt)
    {
        LocalTensor<T_SUM> sumLocal = outQueueSum_.DeQue<T_SUM>();
        LocalTensor<T_SUM> squareSumLocal = outQueueSquareSum_.DeQue<T_SUM>();
        // C0 打包时每通道占 outPerChannel_ 个 fp32，且 GM 上 c1 连着 c0 排布
        // （[1,1,C1,1,1,C0] 的线性下标 = c1 * C0 + c0），故偏移与长度同比放大即可保持连续。
        const uint64_t gmOffset = cBase * outPerChannel_;
        const uint32_t elemCnt = cnt * outPerChannel_;
        DataCopyExtParams copyParams{
            1,                                              // blockCount
            static_cast<uint32_t>(elemCnt * sizeof(T_SUM)), // blockLen
            0,                                              // srcStride
            0,                                              // dstStride
            0                                               // rsv
        };
        // 两个输出地址完全独立，先后写回互不覆盖。
        DataCopyPad(sumGm_[gmOffset], sumLocal, copyParams);
        DataCopyPad(squareSumGm_[gmOffset], squareSumLocal, copyParams);
        outQueueSum_.FreeTensor(sumLocal);
        outQueueSquareSum_.FreeTensor(squareSumLocal);
    }

private:
    TPipe pipe_;
    GlobalTensor<T_X> xGm_;
    GlobalTensor<T_SUM> sumGm_;
    GlobalTensor<T_SUM> squareSumGm_;
    TQue<QuePosition::VECIN, 1> inQueueX_;
    TQue<QuePosition::VECOUT, 1> outQueueSum_;
    TQue<QuePosition::VECOUT, 1> outQueueSquareSum_;
    TBuf<TPosition::VECCALC> accBuf_;

    int64_t blockIdx_{0};
    uint64_t numN_{0};
    uint64_t numC_{0};
    uint64_t numR0_{0};
    uint64_t r0Align_{0};
    uint64_t usedCoreNum_{0};
    uint64_t cPerCore_{0};
    uint64_t cRound_{0};
    uint32_t nTile_{0};
    uint64_t isSubR_{0};
    uint32_t r0Factor_{0};
    uint32_t numChunks_{0};
    uint32_t tailLen_{0};
    uint32_t outPerChannel_{1};
};
} // namespace BN3DTrainingReduceOps
#endif // BN3D_TRAINING_REDUCE_DENSE_CHANNEL_H_
