/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file modulate_grad.cpp
 * \brief
 */
#include "kernel_operator.h"
#include <acl/acl.h>
#include <type_traits>

namespace AscendC {
template <typename T>
class ModulateGradKernel {
private:
    static constexpr uint32_t UB_CAPACITY = 192 * 1024; // UB size
    static constexpr uint32_t MAX_TILE_LENGTH = 12 * 1024 / sizeof(T);
    static constexpr uint32_t COMPUTE_CHUNK = 2048;

    // GlobalTensor
    // input
    GlobalTensor<T> inputGm_, gradOutputGm_, scaleGm_;
    // output
    GlobalTensor<T> gradInputGm_, gradScaleGm_, gradShiftGm_;
    // LocalTensor
    LocalTensor<T> inputLocal, gradOutputLocal, scaleLocal;

    // QUEUE
    TPipe pipe;

    TQue<TPosition::VECIN, 1> inputQueue_;
    TQue<TPosition::VECIN, 1> gradOutputQueue_;
    TQue<TPosition::VECIN, 1> scaleQueue_;

    TQue<TPosition::VECOUT, 1> gradInputQueue_;

    // fp32 accumulators and cast scratch (dtype-aware addressing with
    // fp32 internal compute for 2-byte dtypes, matching the documented upcast semantics)
    TBuf<TPosition::VECCALC> accScaleF_;
    TBuf<TPosition::VECCALC> accShiftF_;
    TBuf<TPosition::VECCALC> scaleF_;
    TBuf<TPosition::VECCALC> gradOutF_;
    TBuf<TPosition::VECCALC> inputF_;
    TBuf<TPosition::VECCALC> prodF_;
    TBuf<TPosition::VECCALC> castOutScaleT_;
    TBuf<TPosition::VECCALC> castOutShiftT_;
    // 级联(成对)累加缓冲: 每累加器 cascK_ 层 fp32, 二进制计数器维护占用
    TBuf<TPosition::VECCALC> cascScaleF_;
    TBuf<TPosition::VECCALC> cascShiftF_;
    uint32_t cascCount_ = 0;
    uint32_t cascK_ = 1;

    // 分块参数
    uint64_t B_, L_, D_;
    uint32_t has_scale_, has_shift_;
    uint32_t splitByD_, coresPerB_, formerNum_, formerLength_;
    uint32_t tailNum_, tailLength_, maxRowsPerTile_;

    // 当前核心处理的相关参数
    uint32_t coreId_, b_index_, d_start_, totalD_, totalcutD_;
    uint32_t currentL_, currentD_, len_, num, cores_;
    // B较大时分块参数
    uint32_t b_start, tileNumB_, rowBytes, alignedRowBytes;
    uint8_t rowPadElements;
    bool isDOverflow;
    uint32_t tileLIndex = 0;
    uint32_t tileDIndex = 0;
    uint32_t tileBIndex = 0;
    // D分块参数
    uint32_t tileNumD_;
    uint32_t lastTileLengthD_;
    uint32_t d_size;
    // L分行参数
    uint32_t tileNumL_;
    uint32_t lastTileLengthL_;

public:
    __aicore__ inline ModulateGradKernel() {}

    __aicore__ inline void Init(const ModulateGradTiling& tiling, GM_ADDR inputGm, GM_ADDR gradOutputGm,
                                GM_ADDR gradInputGm, GM_ADDR scaleGm, GM_ADDR gradScaleGm, GM_ADDR gradShiftGm)
    {
        InitTilingParams(tiling);
        InitGlobalTensors(inputGm, gradOutputGm, gradInputGm, scaleGm, gradScaleGm, gradShiftGm);
        InitCoreSpecificParams(tiling);
        InitTileParams();
        InitPipeBuffers();
    }

    __aicore__ inline void CopyIn(uint32_t tileLIndex)
    {
        PipeBarrier<PIPE_ALL>();
        uint64_t allOffset, scaleOffset;
        uint32_t LenD, lenD;
        CalculateOffsets(tileLIndex, allOffset, scaleOffset, LenD, lenD);
        PipeBarrier<PIPE_ALL>();
        CopyInInput(allOffset, LenD, lenD);
        PipeBarrier<PIPE_ALL>();
        CopyInGradOutput(allOffset, LenD, lenD);
        PipeBarrier<PIPE_ALL>();
        if (has_scale_) {
            CopyInScale(scaleOffset, lenD);
        }
    }

    __aicore__ inline void Compute(uint32_t tileLIndex)
    {
        LocalTensor<T> computeinputLocal = inputQueue_.DeQue<T>();
        LocalTensor<T> computegradOutputLocal = gradOutputQueue_.DeQue<T>();
        LocalTensor<T> computescaleLocal;
        if (has_scale_) {
            computescaleLocal = scaleQueue_.DeQue<T>();
        }
        LocalTensor<T> computegradInputLocal = gradInputQueue_.AllocTensor<T>();
        computegradInputLocal.SetSize(currentL_ * currentD_);

        ComputeGradients(computeinputLocal, computegradOutputLocal, computescaleLocal, computegradInputLocal);
        PipeBarrier<PIPE_ALL>();
        inputQueue_.FreeTensor(computeinputLocal);
        gradOutputQueue_.FreeTensor(computegradOutputLocal);
        if (has_scale_) {
            scaleQueue_.FreeTensor(computescaleLocal);
        }
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void CopyOut(uint32_t tileIndex)
    {
        uint64_t allOffset, scaleOffset;
        uint32_t LenD, lenD;
        CalculateOffsets(tileLIndex, allOffset, scaleOffset, LenD, lenD);
        PipeBarrier<PIPE_ALL>();
        CopyOutGradInput(allOffset, LenD, lenD);
        PipeBarrier<PIPE_ALL>();
        if (tileLIndex == tileNumL_ - 1 && (has_scale_ || has_shift_)) {
            CopyOutScaleShift(scaleOffset);
        }
    }

    __aicore__ inline void Process()
    {
        if (coreId_ >= cores_)
            return;
        if (L_ == 0) {
            // L==0 leaves grad_scale/grad_shift ([B,D] sums over an empty L)
            // defined as zeros; grad_input ([B,0,D]) is empty and needs no write.
            if (B_ > 0 && D_ > 0 && coreId_ == 0) {
                ZeroFillScaleShift();
            }
            return;
        }
        for (tileBIndex = 0; tileBIndex < tileNumB_; ++tileBIndex) {
            for (tileDIndex = 0; tileDIndex < tileNumD_; ++tileDIndex) {
                UpdatetileParamsDsize();
                for (tileLIndex = 0; tileLIndex < tileNumL_; ++tileLIndex) {
                    CopyIn(tileLIndex);
                    PipeBarrier<PIPE_ALL>();
                    Compute(tileLIndex);
                    PipeBarrier<PIPE_ALL>();
                    CopyOut(tileLIndex);
                    PipeBarrier<PIPE_ALL>();
                }
            }
        }
    }

private:
    __aicore__ inline void InitGlobalTensors(GM_ADDR inputGm, GM_ADDR gradOutputGm, GM_ADDR gradInputGm,
                                             GM_ADDR scaleGm, GM_ADDR gradScaleGm, GM_ADDR gradShiftGm)
    {
        inputGm_.SetGlobalBuffer((__gm__ T*)inputGm);
        gradOutputGm_.SetGlobalBuffer((__gm__ T*)gradOutputGm);
        if (has_scale_) {
            scaleGm_.SetGlobalBuffer((__gm__ T*)scaleGm);
        }
        gradInputGm_.SetGlobalBuffer((__gm__ T*)gradInputGm);
        if (has_scale_) {
            gradScaleGm_.SetGlobalBuffer((__gm__ T*)gradScaleGm);
        }
        if (has_shift_) {
            gradShiftGm_.SetGlobalBuffer((__gm__ T*)gradShiftGm);
        }
    }

    __aicore__ inline void UpdatetileParamsDsize()
    {
        if (isDOverflow) {
            d_size = (tileDIndex == tileNumD_ - 1) ? lastTileLengthD_ : totalcutD_;
            rowBytes = d_size * sizeof(T);
            uint32_t rowPadBytes = (32 - (rowBytes % 32)) % 32;
            alignedRowBytes = rowBytes + rowPadBytes;
            currentD_ = alignedRowBytes / sizeof(T);
            rowPadElements = rowPadBytes / sizeof(T);
            len_ = currentL_ * alignedRowBytes;
        }
    }
    __aicore__ inline void InitTilingParams(const ModulateGradTiling& tiling)
    {
        has_scale_ = tiling.has_scale;
        has_shift_ = tiling.has_shift;
        B_ = tiling.B;
        L_ = tiling.L;
        D_ = tiling.D;

        splitByD_ = tiling.splitB;
        coresPerB_ = tiling.coresPerB;
        formerNum_ = tiling.formerNum;
        formerLength_ = tiling.formerLength;
        tailNum_ = tiling.tailNum;
        tailLength_ = tiling.tailLength;
    }
    __aicore__ inline void InitCoreSpecificParams(const ModulateGradTiling& tiling)
    {
        coreId_ = GetBlockIdx();
        if (splitByD_ != 0) {
            b_index_ = coreId_ / tiling.coresPerB;
            uint32_t groupId = coreId_ % tiling.coresPerB;
            tileNumB_ = 1;

            if (b_index_ >= tiling.usedCores) {
                totalD_ = 0;
                tileNumL_ = 0;
                return;
            }

            if (groupId < formerNum_) {
                d_start_ = groupId * formerLength_;
                totalD_ = formerLength_;
            } else {
                d_start_ = formerNum_ * formerLength_ + (groupId - formerNum_) * tailLength_;
                totalD_ = tailLength_;
            }
            cores_ = tiling.usedCores;
        } else {
            d_start_ = 0;
            if (coreId_ < formerNum_) {
                b_index_ = coreId_ * formerLength_;
                tileNumB_ = formerLength_;
            } else {
                b_index_ = formerNum_ * formerLength_ + (coreId_ - formerNum_) * tailLength_;
                tileNumB_ = tailLength_;
            }
            totalD_ = D_;
            cores_ = tiling.usedCores;
        }
    }

    __aicore__ inline void InitTileParams()
    {
        if (totalD_ == 0) {
            // No feature elements for this core (D==0 or an empty D-split share);
            // keep every derived parameter safe and skip all tile loops.
            isDOverflow = false;
            totalcutD_ = 0;
            tileNumD_ = 0;
            tileNumL_ = 0;
            d_size = 16;
            rowBytes = d_size * sizeof(T);
            uint32_t rowPadBytes = (32 - (rowBytes % 32)) % 32;
            alignedRowBytes = rowBytes + rowPadBytes;
            currentD_ = alignedRowBytes / sizeof(T);
            rowPadElements = rowPadBytes / sizeof(T);
            maxRowsPerTile_ = 1;
            currentL_ = 1;
            len_ = alignedRowBytes;
            return;
        }
        maxRowsPerTile_ = MAX_TILE_LENGTH / totalD_;
        isDOverflow = (maxRowsPerTile_ == 0);

        if (isDOverflow) {
            totalcutD_ = MAX_TILE_LENGTH;
            uint32_t standard_rowBytes = totalcutD_ * sizeof(T);
            uint32_t standard_rowPadBytes = (32 - (standard_rowBytes % 32)) % 32;
            uint32_t standard_alignedRowBytes = standard_rowBytes + standard_rowPadBytes;
            uint32_t standard_currentD = standard_alignedRowBytes / sizeof(T);

            tileNumD_ = (totalD_ + standard_currentD - 1) / standard_currentD;
            lastTileLengthD_ = totalD_ - (tileNumD_ - 1) * standard_currentD;

            d_size = (tileDIndex == tileNumD_ - 1) ? lastTileLengthD_ : totalcutD_;
            rowBytes = d_size * sizeof(T);
            uint32_t rowPadBytes = (32 - (rowBytes % 32)) % 32;
            alignedRowBytes = rowBytes + rowPadBytes;
            currentD_ = alignedRowBytes / sizeof(T);
            rowPadElements = rowPadBytes / sizeof(T);
            maxRowsPerTile_ = 1;
            currentL_ = 1;
            tileNumL_ = L_;
            len_ = currentL_ * alignedRowBytes;
        } else {
            d_size = totalD_;
            rowBytes = d_size * sizeof(T);
            uint32_t rowPadBytes = (32 - (rowBytes % 32)) % 32;
            alignedRowBytes = rowBytes + rowPadBytes;
            currentD_ = alignedRowBytes / sizeof(T);
            rowPadElements = rowPadBytes / sizeof(T);
            maxRowsPerTile_ = MAX_TILE_LENGTH / currentD_;
            tileNumD_ = 1;
            tileNumL_ = (L_ + maxRowsPerTile_ - 1) / maxRowsPerTile_;
            lastTileLengthL_ = L_ - (tileNumL_ - 1) * maxRowsPerTile_;
            currentL_ = (tileLIndex == tileNumL_ - 1) ? lastTileLengthL_ : maxRowsPerTile_;
            len_ = currentL_ * alignedRowBytes;
        }
    }
    __aicore__ inline void InitPipeBuffers()
    {
        pipe.InitBuffer(inputQueue_, 1, len_);
        pipe.InitBuffer(gradOutputQueue_, 1, len_);
        pipe.InitBuffer(scaleQueue_, 1, alignedRowBytes);
        pipe.InitBuffer(gradInputQueue_, 1, len_);
        // TBuf allocations are kept at 32-byte granularity to avoid sub-block
        // placement hazards for tiny rows.
        uint32_t accBytes = (d_size * sizeof(float) + 31u) & ~31u;
        uint32_t chunkBytes = (COMPUTE_CHUNK * sizeof(float) + 31u) & ~31u;
        uint32_t castElems = (d_size > COMPUTE_CHUNK) ? d_size : COMPUTE_CHUNK;
        uint32_t castBytes = (castElems * sizeof(T) + 31u) & ~31u;
        pipe.InitBuffer(accScaleF_, accBytes);
        pipe.InitBuffer(accShiftF_, accBytes);
        pipe.InitBuffer(castOutScaleT_, castBytes);
        pipe.InitBuffer(castOutShiftT_, castBytes);
        if (!std::is_same<T, float>::value) {
            pipe.InitBuffer(scaleF_, accBytes);
            pipe.InitBuffer(gradOutF_, chunkBytes);
            pipe.InitBuffer(inputF_, chunkBytes);
            pipe.InitBuffer(prodF_, chunkBytes);
        } else {
            pipe.InitBuffer(prodF_, accBytes);
            pipe.InitBuffer(gradOutF_, accBytes);
        }
        // 级联层数: 覆盖 L 的二进制位深, 受每累加器 ~40KB UB 预算约束
        // 上限 12 层: 既覆盖实际精度需求, 也保证 tiling 数据异常(如 DYN 参错位读到
        // 垃圾 L_)时循环有界, 不产生设备侧死循环
        // 级联仅对长归约启用(L > CASC_MIN_L): 短 L 的顺序累加精度已足够,
        // 且级联在 GE(ACLNN) 执行环境下触发 vector core exception(TTK 直连不受影响)
        uint32_t kFromL = 1;
        if (L_ > 16u) {
            while (kFromL < 12u && (1u << kFromL) <= L_) {
                kFromL++;
            }
        }
        uint32_t kBudget = (d_size > 0) ? (10240u / d_size) : 12u;
        cascK_ = kFromL < kBudget ? kFromL : kBudget;
        if (cascK_ < 1) {
            cascK_ = 1;
        }
        uint32_t cascBytes = ((cascK_ * d_size * sizeof(float) + 31u) & ~31u);
        pipe.InitBuffer(cascScaleF_, cascBytes);
        pipe.InitBuffer(cascShiftF_, cascBytes);
    }

    __aicore__ inline void CalculateOffsets(uint32_t tileLIndex, uint64_t& allOffset, uint64_t& scaleOffset,
                                            uint32_t& LenD, uint32_t& lenD)
    {
        LenD = D_;
        if (isDOverflow) {
            lenD = (tileDIndex == tileNumD_ - 1) ? lastTileLengthD_ : MAX_TILE_LENGTH;
            uint32_t d_block_offset;
            if (tileDIndex == 0) {
                d_block_offset = 0;
            } else {
                d_block_offset = tileDIndex * MAX_TILE_LENGTH;
                if (d_block_offset + lenD > totalD_) {
                    d_block_offset = totalD_ - lenD;
                }
            }
            uint64_t offset = tileLIndex;
            allOffset = (b_index_ + tileBIndex) * L_ * D_ + offset * D_ + d_start_ + d_block_offset;
            scaleOffset = (b_index_ + tileBIndex) * D_ + d_start_ + d_block_offset;
        } else {
            lenD = totalD_;
            uint64_t offset;
            if (tileLIndex == tileNumL_ - 1) {
                currentL_ = lastTileLengthL_;
                offset = L_ - lastTileLengthL_;
            } else {
                currentL_ = maxRowsPerTile_;
                offset = tileLIndex * maxRowsPerTile_;
            }
            allOffset = (b_index_ + tileBIndex) * L_ * D_ + offset * D_ + d_start_;
            scaleOffset = (b_index_ + tileBIndex) * D_ + d_start_;
        }
    }

    __aicore__ inline void CopyInInput(uint64_t allOffset, uint32_t LenD, uint32_t lenD)
    {
        LocalTensor<T> inputLocal = inputQueue_.AllocTensor<T>();

        DataCopyExtParams inputCopyParams{static_cast<uint16_t>(currentL_), static_cast<uint32_t>(rowBytes),
                                          static_cast<uint32_t>((LenD - lenD) * sizeof(T)), 0, 0};
        DataCopyPadExtParams<T> inputpadParams{true, 0, rowPadElements, static_cast<T>(0)};

        DataCopyPad(inputLocal[0], inputGm_[allOffset], inputCopyParams, inputpadParams);
        inputQueue_.EnQue(inputLocal);
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void CopyInGradOutput(uint64_t allOffset, uint32_t LenD, uint32_t lenD)
    {
        LocalTensor<T> gradOutputLocal = gradOutputQueue_.AllocTensor<T>();

        DataCopyExtParams gradOutputCopyParams{static_cast<uint16_t>(currentL_), static_cast<uint32_t>(rowBytes),
                                               static_cast<uint32_t>((LenD - lenD) * sizeof(T)), 0, 0};
        DataCopyPadExtParams<T> gradOutputCopypadParams{true, 0, rowPadElements, static_cast<T>(0)};

        DataCopyPad(gradOutputLocal[0], gradOutputGm_[allOffset], gradOutputCopyParams, gradOutputCopypadParams);
        gradOutputQueue_.EnQue(gradOutputLocal);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void CopyInScale(uint64_t scaleOffset, uint32_t lenD)
    {
        LocalTensor<T> scaleLocal = scaleQueue_.AllocTensor<T>();
        if (has_scale_) {
            DataCopyExtParams scaleParams{static_cast<uint16_t>(1), static_cast<uint32_t>(rowBytes), 0, 0, 0};
            DataCopyPadExtParams<T> scalePadParams{true, 0, rowPadElements, static_cast<T>(0)};
            DataCopyPad(scaleLocal, scaleGm_[scaleOffset], scaleParams, scalePadParams);
        }
        scaleQueue_.EnQue(scaleLocal);
        PipeBarrier<PIPE_ALL>();
    }

    // 级联(成对)累加: 二进制计数器, 行序号决定并入层。L≤2^K 时全成对(误差 O(log L·eps));
    // 超出时满额折叠进 acc 后重启(误差 O(K + L/2^K))。
    __aicore__ inline uint32_t CascLevel()
    {
        uint32_t level = 0;
        while ((cascCount_ & (1u << level)) != 0) {
            level++;
        }
        return level;
    }
    __aicore__ inline void CascPush(LocalTensor<float> levels, uint32_t level, LocalTensor<float> v, uint32_t off,
                                    uint32_t n)
    {
        for (uint32_t lv = 0; lv < level; ++lv) {
            Add(v, v, levels[lv * d_size + off], n);
            PipeBarrier<PIPE_V>();
        }
        Adds(levels[level * d_size + off], v, 0.0f, n);
        PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void CascFold(LocalTensor<float> levels, LocalTensor<float> acc)
    {
        for (uint32_t j = 0; j < cascK_; ++j) {
            if ((cascCount_ & (1u << j)) == 0) {
                continue;
            }
            for (uint32_t off = 0; off < d_size; off += COMPUTE_CHUNK) {
                uint32_t n = (d_size - off < COMPUTE_CHUNK) ? (d_size - off) : COMPUTE_CHUNK;
                Add(acc[off], acc[off], levels[j * d_size + off], n);
                PipeBarrier<PIPE_V>();
            }
        }
    }
    __aicore__ inline void CascRowEnd(uint32_t level)
    {
        cascCount_ = (cascCount_ | (1u << level)) & ~((1u << level) - 1u);
    }
    __aicore__ inline void CascRestartIfFull(LocalTensor<float> accScale, LocalTensor<float> accShift)
    {
        if (cascCount_ == ((1u << cascK_) - 1u)) {
            CascFold(cascScaleF_.Get<float>(), accScale);
            if (has_shift_) {
                CascFold(cascShiftF_.Get<float>(), accShift);
            }
            cascCount_ = 0;
        }
    }

    __aicore__ inline void ComputeGradients(LocalTensor<T>& computeinputLocal, LocalTensor<T>& computegradOutputLocal,
                                            LocalTensor<T>& computescaleLocal, LocalTensor<T>& computegradInputLocal)
    {
        if (!has_scale_ && !has_shift_) {
            DataCopy(computegradInputLocal[0], computegradOutputLocal[0], currentL_ * currentD_);
            gradInputQueue_.EnQue(computegradInputLocal);
            return;
        }
        LocalTensor<float> accScale = accScaleF_.Get<float>();
        LocalTensor<float> accShift = accShiftF_.Get<float>();
        if (tileLIndex == 0) {
            Duplicate<float>(accScale, 0.0f, d_size);
            Duplicate<float>(accShift, 0.0f, d_size);
            cascCount_ = 0;
            PipeBarrier<PIPE_V>();
        }
        if (!has_scale_) {
            // grad_input rows equal grad_output rows; copy the whole tile at once
            // (currentD_ is 32B-aligned in elements) and only accumulate grad_shift.
            DataCopy(computegradInputLocal[0], computegradOutputLocal[0], currentL_ * currentD_);
            LocalTensor<float> cascShift = cascShiftF_.Get<float>();
            for (uint32_t l = 0; l < currentL_; ++l) {
                uint32_t address = currentD_ * l;
                CascRestartIfFull(accScale, accShift);
                uint32_t level = CascLevel();
                if constexpr (std::is_same<T, float>::value) {
                    LocalTensor<float> gradOutF = gradOutF_.Get<float>();
                    Adds(gradOutF, computegradOutputLocal[address], 0.0f, d_size);
                    PipeBarrier<PIPE_V>();
                    CascPush(cascShift, level, gradOutF, 0, d_size);
                } else {
                    AccumulateShiftCast(computegradOutputLocal, address, accShift, level);
                }
                CascRowEnd(level);
                PipeBarrier<PIPE_V>();
            }
            gradInputQueue_.EnQue(computegradInputLocal);
            return;
        }
        if constexpr (std::is_same<T, float>::value) {
            LocalTensor<float> prod = prodF_.Get<float>();
            LocalTensor<float> cascScale = cascScaleF_.Get<float>();
            LocalTensor<float> cascShift = cascShiftF_.Get<float>();
            for (uint32_t l = 0; l < currentL_; ++l) {
                uint32_t address = currentD_ * l;
                CascRestartIfFull(accScale, accShift);
                uint32_t level = CascLevel();
                Mul(computegradInputLocal[address], computegradOutputLocal[address], computescaleLocal[0], d_size);
                PipeBarrier<PIPE_V>();
                Mul(prod, computeinputLocal[address], computegradOutputLocal[address], d_size);
                PipeBarrier<PIPE_V>();
                CascPush(cascScale, level, prod, 0, d_size);
                if (has_shift_) {
                    LocalTensor<float> gradOutF = gradOutF_.Get<float>();
                    Adds(gradOutF, computegradOutputLocal[address], 0.0f, d_size);
                    PipeBarrier<PIPE_V>();
                    CascPush(cascShift, level, gradOutF, 0, d_size);
                }
                CascRowEnd(level);
                PipeBarrier<PIPE_V>();
            }
        } else {
            LocalTensor<float> scaleF = scaleF_.Get<float>();
            LocalTensor<float> cascScale = cascScaleF_.Get<float>();
            LocalTensor<float> cascShift = cascShiftF_.Get<float>();
            Cast(scaleF, computescaleLocal[0], RoundMode::CAST_NONE, d_size);
            PipeBarrier<PIPE_V>();
            for (uint32_t l = 0; l < currentL_; ++l) {
                uint32_t address = currentD_ * l;
                CascRestartIfFull(accScale, accShift);
                uint32_t level = CascLevel();
                for (uint32_t off = 0; off < d_size; off += COMPUTE_CHUNK) {
                    uint32_t n = (d_size - off < COMPUTE_CHUNK) ? (d_size - off) : COMPUTE_CHUNK;
                    LocalTensor<float> gradOutF = gradOutF_.Get<float>();
                    LocalTensor<float> inputF = inputF_.Get<float>();
                    LocalTensor<float> prod = prodF_.Get<float>();
                    Cast(gradOutF, computegradOutputLocal[address + off], RoundMode::CAST_NONE, n);
                    PipeBarrier<PIPE_V>();
                    Cast(inputF, computeinputLocal[address + off], RoundMode::CAST_NONE, n);
                    PipeBarrier<PIPE_V>();
                    Mul(prod, gradOutF, scaleF[off], n);
                    PipeBarrier<PIPE_V>();
                    Cast(computegradInputLocal[address + off], prod, RoundMode::CAST_RINT, n);
                    PipeBarrier<PIPE_V>();
                    Mul(prod, inputF, gradOutF, n);
                    PipeBarrier<PIPE_V>();
                    CascPush(cascScale, level, prod, off, n);
                    if (has_shift_) {
                        CascPush(cascShift, level, gradOutF, off, n);
                    }
                }
                CascRowEnd(level);
                PipeBarrier<PIPE_V>();
            }
        }
        gradInputQueue_.EnQue(computegradInputLocal);
    }

    __aicore__ inline void AccumulateShiftCast(LocalTensor<T>& gradOutputLocal, uint32_t address,
                                               LocalTensor<float>& accShift, uint32_t level)
    {
        LocalTensor<float> cascShift = cascShiftF_.Get<float>();
        for (uint32_t off = 0; off < d_size; off += COMPUTE_CHUNK) {
            uint32_t n = (d_size - off < COMPUTE_CHUNK) ? (d_size - off) : COMPUTE_CHUNK;
            LocalTensor<float> gradOutF = gradOutF_.Get<float>();
            Cast(gradOutF, gradOutputLocal[address + off], RoundMode::CAST_NONE, n);
            PipeBarrier<PIPE_V>();
            CascPush(cascShift, level, gradOutF, off, n);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void ZeroFillScaleShift()
    {
        if (!has_scale_ && !has_shift_) {
            return;
        }
        uint64_t total = B_ * D_;
        uint32_t chunk = (d_size > COMPUTE_CHUNK) ? d_size : COMPUTE_CHUNK;
        LocalTensor<T> outScale = castOutScaleT_.Get<T>();
        LocalTensor<T> outShift = castOutShiftT_.Get<T>();
        for (uint64_t off = 0; off < total; off += chunk) {
            uint32_t n = (total - off < chunk) ? static_cast<uint32_t>(total - off) : chunk;
            DataCopyExtParams fillParams{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
            if (has_scale_) {
                Duplicate<T>(outScale, static_cast<T>(0), n);
                PipeBarrier<PIPE_V>();
                DataCopyPad(gradScaleGm_[off], outScale, fillParams);
            }
            if (has_shift_) {
                Duplicate<T>(outShift, static_cast<T>(0), n);
                PipeBarrier<PIPE_V>();
                DataCopyPad(gradShiftGm_[off], outShift, fillParams);
            }
            PipeBarrier<PIPE_ALL>();
        }
    }

    __aicore__ inline void CopyOutGradInput(uint64_t allOffset, uint32_t LenD, uint32_t lenD)
    {
        LocalTensor<T> gradInputLocalout = gradInputQueue_.DeQue<T>();

        DataCopyExtParams inputParams{static_cast<uint16_t>(currentL_), static_cast<uint32_t>(rowBytes), 0,
                                      static_cast<uint32_t>((LenD - lenD) * sizeof(T)), 0};
        DataCopyPad(gradInputGm_[allOffset], gradInputLocalout[0], inputParams);
        gradInputQueue_.FreeTensor(gradInputLocalout);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void CopyOutScaleShift(uint64_t ssOffset)
    {
        if (has_scale_) {
            // 折叠级联层到累加器后写出
            CascFold(cascScaleF_.Get<float>(), accScaleF_.Get<float>());
            PipeBarrier<PIPE_V>();
            DataCopyExtParams scaleParams{1, static_cast<uint32_t>(rowBytes), 0, 0, 0};
            if constexpr (std::is_same<T, float>::value) {
                DataCopyPad(gradScaleGm_[ssOffset], accScaleF_.Get<float>(), scaleParams);
            } else {
                LocalTensor<T> out = castOutScaleT_.Get<T>();
                Cast(out, accScaleF_.Get<float>(), RoundMode::CAST_RINT, d_size);
                PipeBarrier<PIPE_V>();
                DataCopyPad(gradScaleGm_[ssOffset], out, scaleParams);
            }
            PipeBarrier<PIPE_ALL>();
        }
        if (has_shift_) {
            CascFold(cascShiftF_.Get<float>(), accShiftF_.Get<float>());
            PipeBarrier<PIPE_V>();
            DataCopyExtParams shiftParams{1, static_cast<uint32_t>(rowBytes), 0, 0, 0};
            if constexpr (std::is_same<T, float>::value) {
                DataCopyPad(gradShiftGm_[ssOffset], accShiftF_.Get<float>(), shiftParams);
            } else {
                LocalTensor<T> out = castOutShiftT_.Get<T>();
                Cast(out, accShiftF_.Get<float>(), RoundMode::CAST_RINT, d_size);
                PipeBarrier<PIPE_V>();
                DataCopyPad(gradShiftGm_[ssOffset], out, shiftParams);
            }
            PipeBarrier<PIPE_ALL>();
        }
    }
};
} // namespace AscendC

extern "C" __global__ __aicore__ void modulate_grad(GM_ADDR grad_Output, GM_ADDR Input, GM_ADDR Scale, GM_ADDR Shift,
                                                    GM_ADDR grad_input, GM_ADDR grad_scale, GM_ADDR grad_shift,
                                                    GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tiling_data, tiling);
    using namespace AscendC;
#if (defined(DTYPE_GRAD_OUTPUT))
    ModulateGradKernel<DTYPE_GRAD_OUTPUT> kernel;
    PipeBarrier<PIPE_ALL>();
    kernel.Init(tiling_data, Input, grad_Output, grad_input, Scale, grad_scale, grad_shift);
    PipeBarrier<PIPE_ALL>();
    kernel.Process();
#endif
}
