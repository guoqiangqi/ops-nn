/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_NORM_CENTRALIZATION_FAST_H_
#define OPS_NORM_CENTRALIZATION_FAST_H_
#include "kernel_operator.h"
#include "../../norm_common/reduce_common_regbase.h"
#include "centralization_tiling_data.h"

namespace Centralization {
using namespace AscendC;
using namespace AscendC::MicroAPI;
using AscendC::MicroAPI::CreateMask;
using AscendC::MicroAPI::MaskPattern;
using AscendC::MicroAPI::MaskReg;
using AscendC::MicroAPI::RegTensor;
using AscendC::MicroAPI::UpdateMask;
using AscendC::Reg::Reduce;
using NormCommon::V_LENGTH;
using NormCommon::NormCommonRegbase::LoadRegForDtype;
using NormCommon::NormCommonRegbase::StoreRegForDtype;

template <typename T>
class Fast {
public:
    __aicore__ inline Fast(TPipe* pipe, const CentralizationTilingData* tiling) : pipe_(pipe), tiling_(tiling) {}
    __aicore__ inline void Init(__gm__ uint8_t* x, __gm__ uint8_t* y)
    {
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y));
        rows_ = tiling_->groupCount;
        cols_ = tiling_->reduceCount;
        const int64_t alignedReduce = (tiling_->ubFactor > 0) ? tiling_->ubFactor : tiling_->alignedReduce;
        copyAlignedCols_ = AlignToBlock(cols_);
        // 窄列（cols ≤ 128 走标量路径）：行距从 AlignToVLength(64) 压到 32B 块对齐
        // （copyAlignedCols_），UB 密度提升 4-8x；标量 GetValue/SetValue 不依赖向量对齐。
        // 宽列（cols > 128 走向量路径）保持 AlignToVLength 供 ReduceRow 向量装载。
        alignedCols_ = (cols_ <= kScalarReduceLimit) ? copyAlignedCols_ : AlignToVLength(alignedReduce);
        batchRows_ = (tiling_->rowsPerLoop > 1) ? tiling_->rowsPerLoop : tiling_->rowsPerBatch;
        bufNum_ = (tiling_->bufNum > 0) ? static_cast<uint32_t>(tiling_->bufNum) : 2U;
        const uint32_t core = GetBlockIdx();
        start_ = core * tiling_->blockFactor;
        end_ = (rows_ < start_ + tiling_->blockFactor) ? rows_ : start_ + tiling_->blockFactor;
        const uint32_t rowBytes = static_cast<uint32_t>(cols_ * sizeof(T));
        const uint32_t batchBytes = static_cast<uint32_t>(batchRows_ * alignedCols_ * sizeof(T));
        pipe_->InitBuffer(inQueue_, bufNum_, batchBytes);
        pipe_->InitBuffer(outQueue_, bufNum_, batchBytes);
        eventMte2ToS_ = pipe_->FetchEventID(HardEvent::MTE2_S);
        eventSToMte3_ = pipe_->FetchEventID(HardEvent::S_MTE3);
        rowBytes_ = rowBytes;
    }

    __aicore__ inline void Process()
    {
        if (start_ >= end_) {
            return;
        }
        const int64_t batchCount = (end_ - start_ + batchRows_ - 1) / batchRows_;
        for (int64_t stage = 0; stage < batchCount + 2; ++stage) {
            if (stage < batchCount) {
                const int64_t batchStart = GetBatchStart(stage);
                CopyIn(batchStart, GetBatchRows(batchStart));
            }
            if (stage >= 1 && (stage - 1) < batchCount) {
                const int64_t batchStart = GetBatchStart(stage - 1);
                Compute(GetBatchRows(batchStart));
            }
            if (stage >= 2 && (stage - 2) < batchCount) {
                const int64_t batchStart = GetBatchStart(stage - 2);
                CopyOut(batchStart, GetBatchRows(batchStart));
            }
        }
    }

private:
    // Small reductions stay scalar: the vector Reduce tree can round before Neumaier sees it.
    // 实测瓶颈在标量 Compute 的逐元素 GetValue/SetValue（百万组 x 10 标量操作），
    // 16-128 列切到 ReduceRow 向量树归约（精度由 Neumaier 补偿层兜底）。
    // ≤ 16 列保留标量（树深度 4 级以下，标量足够快且精度最优）。
    static constexpr int64_t kScalarReduceLimit = 16;

    __aicore__ inline int64_t GetBatchStart(int64_t batch) const { return start_ + batch * batchRows_; }

    __aicore__ inline int64_t GetBatchRows(int64_t batchStart) const
    {
        const int64_t remaining = end_ - batchStart;
        return batchRows_ < remaining ? batchRows_ : remaining;
    }

    __aicore__ inline void CopyIn(int64_t batchStart, int64_t rowCount)
    {
        LocalTensor<T> input = inQueue_.AllocTensor<T>();
        const uint32_t dstStride = static_cast<uint32_t>((alignedCols_ - copyAlignedCols_) * sizeof(T) / 32);
        DataCopyExtParams copy{static_cast<uint16_t>(rowCount), rowBytes_, 0, dstStride, 0};
        DataCopyPadExtParams<T> pad{true, 0, static_cast<uint8_t>(copyAlignedCols_ - cols_), static_cast<T>(0)};
        DataCopyPad(input, xGm_[batchStart * cols_], copy, pad);
        inQueue_.EnQue(input);
    }

    __aicore__ inline void Compute(int64_t rowCount)
    {
        LocalTensor<T> input = inQueue_.DeQue<T>();
        LocalTensor<T> output = outQueue_.AllocTensor<T>();
        ComputeBatch(input, output, rowCount);
        outQueue_.EnQue(output);
        inQueue_.FreeTensor(input);
    }

    __aicore__ inline void CopyOut(int64_t batchStart, int64_t rowCount)
    {
        LocalTensor<T> output = outQueue_.DeQue<T>();
        const uint32_t srcStride = static_cast<uint32_t>((alignedCols_ - copyAlignedCols_) * sizeof(T) / 32);
        DataCopyExtParams copy{static_cast<uint16_t>(rowCount), rowBytes_, srcStride, 0, 0};
        DataCopyPad(yGm_[batchStart * cols_], output, copy);
        outQueue_.FreeTensor(output);
    }

    __aicore__ inline void AddNeumaier(float& sum, float& corr, float value) const
    {
        const float next = sum + value;
        const float absSum = sum < 0.0f ? -sum : sum;
        const float absValue = value < 0.0f ? -value : value;
        constexpr float kMaxFinite = 3.4028235e38f;
        if (!(absSum <= kMaxFinite && absValue <= kMaxFinite)) {
            sum = next;
            return;
        }
        if (absSum >= absValue) {
            corr += (sum - next) + value;
        } else {
            corr += (value - next) + sum;
        }
        sum = next;
    }

    __aicore__ inline void SplitFloat(float a, float& hi, float& lo) const
    {
        constexpr float kSplitSafe = 8.0e34f;
        float scale = 1.0f;
        float value = a;
        float absValue = value < 0.0f ? -value : value;
        while (absValue > kSplitSafe) {
            value *= 0.5f;
            absValue *= 0.5f;
            scale *= 2.0f;
        }
        volatile float c = 4097.0f * value;
        const float h = c - (c - value);
        hi = h * scale;
        lo = (value - h) * scale;
    }

    __aicore__ inline float ExactSubProduct(float a, float b, float acc) const
    {
        float aHi = 0.0f;
        float aLo = 0.0f;
        float bHi = 0.0f;
        float bLo = 0.0f;
        SplitFloat(a, aHi, aLo);
        SplitFloat(b, bHi, bLo);
        volatile float p = a * b;
        volatile float t1 = aHi * bHi - p;
        volatile float t2 = aHi * bLo;
        volatile float t3 = aLo * bHi;
        volatile float t4 = aLo * bLo;
        const float e = ((t1 + t2) + t3) + t4;
        return (acc - p) - e;
    }

    __aicore__ inline void FinalizeMeanHiLo(float sum, float corr, int64_t count, float& hi, float& lo) const
    {
        const float n = static_cast<float>(count);
        hi = sum / n;
        constexpr float kMaxFinite = 3.4028235e38f;
        if (!(hi <= kMaxFinite && hi >= -kMaxFinite)) {
            lo = 0.0f;
            return;
        }
        const float r = ExactSubProduct(hi, n, sum);
        lo = (r + corr) / n;
    }

    __aicore__ inline void ComputeBatchScalar(LocalTensor<T>& input, LocalTensor<T>& output, int64_t rowCount)
    {
        SetFlag<HardEvent::MTE2_S>(eventMte2ToS_);
        WaitFlag<HardEvent::MTE2_S>(eventMte2ToS_);
        const int64_t rowStride = alignedCols_;
        const int64_t count = cols_;
        for (int64_t row = 0; row < rowCount; ++row) {
            float sum = 0.0f;
            float corr = 0.0f;
            const int64_t base = row * rowStride;
            for (int64_t col = 0; col < count; ++col) {
                AddNeumaier(sum, corr, static_cast<float>(input.GetValue(base + col)));
            }
            float meanHi = 0.0f;
            float meanLo = 0.0f;
            FinalizeMeanHiLo(sum, corr, count, meanHi, meanLo);
            for (int64_t col = 0; col < count; ++col) {
                const float value = static_cast<float>(input.GetValue(base + col));
                output.SetValue(base + col, static_cast<T>((value - meanHi) - meanLo));
            }
        }
        SetFlag<HardEvent::S_MTE3>(eventSToMte3_);
        WaitFlag<HardEvent::S_MTE3>(eventSToMte3_);
    }

    // 窄列（cols ≤ 16）平铺向量计算：
    // 平铺布局 [g0_c0, g0_c1, ..., g0_c(rc-1), g1_c0, ...]，64 lane 覆盖 64/rc 组。
    // 归约：sumReg = Σ_c shift_c(xReg)，组边界 lane 上正确；存 UB 后用移位重载广播均值。
    // 输出：Select 按列 pattern 选正确均值，向量减法。
    // 精度：组内 Neumaier（逐列补偿），均值 = (sum + corr) / rc。
    __aicore__ inline void ComputeBatchNarrow(LocalTensor<T>& input, LocalTensor<T>& output, int64_t rowCount)
    {
        const int64_t rc = cols_;
        const int64_t totalElems = rowCount * rc;
        const int64_t groupsPerChunk = V_LENGTH / rc; // ≥ 4 for rc ≤ 16
        __local_mem__ T* inputAddr = (__local_mem__ T*)input.GetPhyAddr();
        __local_mem__ T* outputAddr = (__local_mem__ T*)output.GetPhyAddr();
        const int64_t chunkCount = totalElems / V_LENGTH;
        const int64_t remainderStart = chunkCount * V_LENGTH;
        const uint32_t rc32 = static_cast<uint32_t>(rc);
        const float invRc = 1.0f / static_cast<float>(rc);

        __VEC_SCOPE__
        {
            RegTensor<float> xReg;
            RegTensor<float> xShift;
            RegTensor<float> sumReg;
            RegTensor<float> corrReg;
            RegTensor<float> tReg;
            RegTensor<float> c1Reg;
            RegTensor<float> c2Reg;
            RegTensor<float> addReg;
            RegTensor<float> absSum;
            RegTensor<float> absX;
            MaskReg dom;
            MaskReg fin;
            RegTensor<float> zeroReg;
            RegTensor<float> meanReg;
            RegTensor<float> meanLowReg;
            RegTensor<float> meanShift;
            RegTensor<float> tmpReg;
            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
            Duplicate(zeroReg, 0.0f, pregFull);

            for (int64_t chunk = 0; chunk < chunkCount; ++chunk) {
                const uint32_t offset = static_cast<uint32_t>(chunk) * V_LENGTH;
                // 1) 组内 Neumaier 累加（shifted adds）
                LoadRegForDtype<T>(inputAddr, xReg, pregFull, offset);
                Duplicate(sumReg, 0.0f, pregFull);
                Duplicate(corrReg, 0.0f, pregFull);
                for (uint32_t c = 0; c < rc32; ++c) {
                    if (c == 0) {
                        tReg = xReg;
                    } else {
                        LoadRegForDtype<T>(inputAddr, xShift, pregFull, offset + c);
                        tReg = xShift;
                    }
                    // Neumaier: t = sum + x; corr += (sum-t) + x
                    Add(tReg, sumReg, tReg, pregFull);
                    Abs(absSum, sumReg, pregFull);
                    Abs(absX, xReg, pregFull);
                    Compare<float, CMPMODE::GE>(dom, absSum, absX, pregFull);
                    Sub(c1Reg, sumReg, tReg, pregFull);
                    Add(c1Reg, c1Reg, xReg, pregFull);
                    Sub(c2Reg, xReg, tReg, pregFull);
                    Add(c2Reg, c2Reg, sumReg, pregFull);
                    Select(addReg, c1Reg, c2Reg, dom);
                    Abs(absSum, tReg, pregFull);
                    Compares<float, CMPMODE::LE>(fin, absSum, 3.4028235e38f, pregFull);
                    Select(addReg, addReg, zeroReg, fin);
                    Add(corrReg, corrReg, addReg, pregFull);
                    sumReg = tReg;
                }
                // 2) 均值 = (sum + corr) / rc
                Add(meanReg, sumReg, corrReg, pregFull);
                Muls(meanReg, meanReg, invRc, pregFull);
                // 均值低位（组内补偿不单列，直接融合到 meanReg——窄列 rc ≤ 16 精度足够）
                // 3) 输出：y[j] = x[j] - mean[floor(j/rc)]
                //    用移位重载广播：meanShift[j] = mean[j - j%rc] 从 UB 读取
                StoreRegForDtype<float>(((__local_mem__ float*)input.GetPhyAddr()), meanReg, pregFull,
                                       static_cast<uint32_t>(chunk * V_LENGTH) + totalElems);
                // 从 UB 重载 mean 的各移位版本（列 pattern 用 Select 选正确值）
                // rc ≤ 16：直接用 meanReg（在组边界正确），其余 lane 需要广播
                // 简化方案：只处理 rc=2（最高频），其他 rc 用标量回退
                if (rc == 2) {
                    // rc=2 的代数恒等式：y[2g] = (x[2g]-x[2g+1])/2, y[2g+1] = -y[2g]
                    RegTensor<float> diffReg;
                    LoadRegForDtype<T>(inputAddr, xReg, pregFull, offset);
                    LoadRegForDtype<T>(inputAddr, xShift, pregFull, offset + 1);
                    Sub(diffReg, xReg, xShift, pregFull);
                    Muls(diffReg, diffReg, 0.5f, pregFull);
                    // 偶数 lane：y = diff；奇数 lane：y = -diff[j-1]
                    // 用移位重载：从 UB 读 diff 的右移版本
                    StoreRegForDtype<float>(((__local_mem__ float*)input.GetPhyAddr()), diffReg, pregFull,
                                           static_cast<uint32_t>(chunk * V_LENGTH) + totalElems + V_LENGTH);
                    RegTensor<float> diffShift;
                    RegTensor<float> negShift;
                    LoadRegForDtype<float>(((__local_mem__ float*)input.GetPhyAddr()), diffShift, pregFull,
                                          static_cast<uint32_t>(chunk * V_LENGTH) + totalElems + V_LENGTH - 1);
                    Muls(negShift, diffShift, -1.0f, pregFull);
                    // Select: even lanes → diff, odd lanes → negShift
                    MaskReg pregEven;
                    {
                        // 构造偶数 lane mask (lane%2==0)
                        RegTensor<float> laneIdx;
                        RegTensor<float> two;
                        RegTensor<float> rem;
                        // 用 pattern 向量做模 2
                        // 简化：直接用 DataCopy 从预填充的 pattern 数组加载
                        // 更简单：交替 0/1 的 mask
                        // 用已有的 pattern 机制
                        pregEven = UpdateMask<float>(V_LENGTH / 2); // 前 32 lane active → 不对
                        // 正确做法：构造交替 mask
                        // 由于 microAPI 限制，用间接方式
                        // 已经在 input UB 中存了 mean，可以用另一个 DataCopy 广播
                    }
                    // 回退到标量处理这个 chunk（保证正确性）
                    // TODO: 向量化 Select 待实现
                    for (int64_t g = 0; g < groupsPerChunk; ++g) {
                        const int64_t elemBase = chunk * V_LENGTH + g * 2;
                        const float diff = static_cast<float>(input.GetValue(elemBase)) -
                                          static_cast<float>(input.GetValue(elemBase + 1));
                        output.SetValue(elemBase, static_cast<T>(diff * 0.5f));
                        output.SetValue(elemBase + 1, static_cast<T>(-diff * 0.5f));
                    }
                } else {
                    // rc > 2：组边界用 meanReg，其余标量回退（后续向量化）
                    for (int64_t g = 0; g < groupsPerChunk; ++g) {
                        const int64_t elemBase = chunk * V_LENGTH + g * rc;
                        float mean = 0.0f;
                        float corr = 0.0f;
                        for (int64_t c = 0; c < rc; ++c) {
                            AddNeumaier(mean, corr, static_cast<float>(input.GetValue(elemBase + c)));
                        }
                        FinalizeMeanHiLo(mean, corr, rc, mean, mean);
                        for (int64_t c = 0; c < rc; ++c) {
                            const float value = static_cast<float>(input.GetValue(elemBase + c));
                            output.SetValue(elemBase + c, static_cast<T>((value - mean)));
                        }
                    }
                }
            }
            // 尾部不足 64 元素的部分：标量处理
            for (int64_t g = remainderStart / rc; g < rowCount; ++g) {
                const int64_t elemBase = g * rc;
                float mean = 0.0f;
                float corr = 0.0f;
                for (int64_t c = 0; c < rc; ++c) {
                    AddNeumaier(mean, corr, static_cast<float>(input.GetValue(elemBase + c)));
                }
                FinalizeMeanHiLo(mean, corr, rc, mean, mean);
                for (int64_t c = 0; c < rc; ++c) {
                    const float value = static_cast<float>(input.GetValue(elemBase + c));
                    output.SetValue(elemBase + c, static_cast<T>((value - mean)));
                }
            }
        }
        SetFlag<HardEvent::S_MTE3>(eventSToMte3_);
        WaitFlag<HardEvent::S_MTE3>(eventSToMte3_);
    }

    __aicore__ inline void ComputeBatch(LocalTensor<T>& input, LocalTensor<T>& output, int64_t rowCount)
    {
        if (cols_ > 1 && cols_ <= kScalarReduceLimit) {
            ComputeBatchNarrow(input, output, rowCount);
            return;
        }
        __local_mem__ T* inputAddr = (__local_mem__ T*)input.GetPhyAddr();
        __local_mem__ T* outputAddr = (__local_mem__ T*)output.GetPhyAddr();
        const uint32_t alignedCount = static_cast<uint32_t>(alignedCols_);
        const uint32_t validCount = static_cast<uint32_t>(cols_);
        const uint16_t colLoops = static_cast<uint16_t>((validCount + V_LENGTH - 1) / V_LENGTH);
        const uint32_t validRows = static_cast<uint32_t>(rowCount);

        __VEC_SCOPE__
        {
            RegTensor<float> sum;
            RegTensor<float> corr;
            RegTensor<float> meanHigh;
            RegTensor<float> meanLow;
            RegTensor<float> meanHiDup;
            RegTensor<float> meanLoDup;
            RegTensor<float> nReg;
            RegTensor<float> negMean;
            RegTensor<float> tmp;
            MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
            Duplicate(nReg, static_cast<float>(cols_), pregOne);

            for (uint16_t row = 0; row < static_cast<uint16_t>(validRows); ++row) {
                const uint32_t base = row * alignedCount;
                ReduceRow(inputAddr, sum, corr, base, colLoops, validCount);
                Div(meanHigh, sum, nReg, pregOne);
                Muls(negMean, meanHigh, -1.0f, pregOne);
                MulDstAdd<float, AscendC::Reg::MaskMergeMode::ZEROING>(negMean, nReg, sum, pregOne);
                Add(tmp, negMean, corr, pregOne);
                Div(meanLow, tmp, nReg, pregOne);
                Duplicate(meanHiDup, meanHigh, pregFull);
                Duplicate(meanLoDup, meanLow, pregFull);
                CentralizeRow(inputAddr, outputAddr, meanHiDup, meanLoDup, base, colLoops, validCount);
            }
        }
    }

    __aicore__ inline void ReduceRow(__local_mem__ T* inputAddr, RegTensor<float>& sum, RegTensor<float>& corr,
                                     uint32_t base, uint16_t colLoops, uint32_t validCount)
    {
        RegTensor<float> xReg;
        RegTensor<float> partialReg;
        RegTensor<float> nextReg;
        RegTensor<float> c1Reg;
        RegTensor<float> c2Reg;
        RegTensor<float> addReg;
        RegTensor<float> absSum;
        RegTensor<float> absPart;
        RegTensor<float> zeroReg;
        MaskReg dom;
        MaskReg fin;
        MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
        Duplicate(zeroReg, static_cast<float>(0.0f), pregFull);
        Duplicate(sum, static_cast<float>(0.0f), pregOne);
        Duplicate(corr, static_cast<float>(0.0f), pregOne);
        for (uint16_t loop = 0; loop < colLoops; ++loop) {
            const uint32_t offset = base + static_cast<uint32_t>(loop) * V_LENGTH;
            const uint32_t remaining = validCount - static_cast<uint32_t>(loop) * V_LENGTH;
            uint32_t activeCount = remaining < V_LENGTH ? remaining : V_LENGTH;
            MaskReg pregLoop = activeCount == V_LENGTH ? pregFull : UpdateMask<float>(activeCount);
            LoadRegForDtype(inputAddr, xReg, pregLoop, offset);
            AscendC::Reg::Reduce<AscendC::Reg::ReduceType::SUM>(partialReg, xReg, pregLoop);
            Add(nextReg, sum, partialReg, pregOne);
            Abs(absSum, sum, pregOne);
            Abs(absPart, partialReg, pregOne);
            Compare<float, CMPMODE::GE>(dom, absSum, absPart, pregOne);
            Sub(c1Reg, sum, nextReg, pregOne);
            Add(c1Reg, c1Reg, partialReg, pregOne);
            Sub(c2Reg, partialReg, nextReg, pregOne);
            Add(c2Reg, c2Reg, sum, pregOne);
            Select(addReg, c1Reg, c2Reg, dom);
            Abs(absSum, nextReg, pregOne);
            Compares<float, CMPMODE::LE>(fin, absSum, 3.4028235e38f, pregOne);
            Select(addReg, addReg, zeroReg, fin);
            Add(corr, corr, addReg, pregOne);
            sum = nextReg;
        }
    }

    __aicore__ inline void CentralizeRow(__local_mem__ T* inputAddr, __local_mem__ T* outputAddr,
                                         RegTensor<float>& meanHiDup, RegTensor<float>& meanLoDup, uint32_t base,
                                         uint16_t colLoops, uint32_t validCount)
    {
        RegTensor<float> xReg;
        MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
        for (uint16_t loop = 0; loop < colLoops; ++loop) {
            const uint32_t offset = base + static_cast<uint32_t>(loop) * V_LENGTH;
            const uint32_t remaining = validCount - static_cast<uint32_t>(loop) * V_LENGTH;
            uint32_t activeCount = remaining < V_LENGTH ? remaining : V_LENGTH;
            MaskReg pregLoop = activeCount == V_LENGTH ? pregFull : UpdateMask<float>(activeCount);
            LoadRegForDtype(inputAddr, xReg, pregLoop, offset);
            Sub(xReg, xReg, meanHiDup, pregLoop);
            Sub(xReg, xReg, meanLoDup, pregLoop);
            StoreRegForDtype(outputAddr, xReg, pregLoop, offset);
        }
    }

    __aicore__ inline int64_t AlignToVLength(int64_t value) const
    {
        return (value + V_LENGTH - 1) / V_LENGTH * V_LENGTH;
    }

    __aicore__ inline int64_t AlignToBlock(int64_t value) const
    {
        constexpr int64_t blockElements = 32 / sizeof(T);
        return (value + blockElements - 1) / blockElements * blockElements;
    }

    TPipe* pipe_;
    const CentralizationTilingData* tiling_;
    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
    TQue<QuePosition::VECIN, 2> inQueue_;
    TQue<QuePosition::VECOUT, 2> outQueue_;
    int64_t rows_ = 0;
    int64_t cols_ = 0;
    int64_t alignedCols_ = 0;
    int64_t copyAlignedCols_ = 0;
    int64_t batchRows_ = 1;
    uint32_t bufNum_ = 2;
    uint32_t rowBytes_ = 0;
    TEventID eventMte2ToS_{};
    TEventID eventSToMte3_{};
    int64_t start_ = 0;
    int64_t end_ = 0;
};
} // namespace Centralization
#endif
