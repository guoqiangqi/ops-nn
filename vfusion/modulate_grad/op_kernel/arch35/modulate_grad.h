/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MODULATE_GRAD_H_
#define MODULATE_GRAD_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "modulate_grad_tiling_data.h"

namespace AscendC {
// Kernel is instantiated as ModulateGradKernel<DTYPE_GRAD_OUTPUT> where DTYPE_GRAD_OUTPUT
// is injected by the compile system based on CSV dtype (float/half/bfloat16_t).
// Input/output GM buffers use T; internal computation uses float32 for precision.
template <typename T>
class ModulateGradKernel {
private:
    static constexpr uint32_t UB_CAPACITY = 192 * 1024; // UB size
    static constexpr uint32_t MAX_TILE_LENGTH = 12 * 1024 / sizeof(float);

    // GlobalTensor (GM dtype = T)
    GlobalTensor<T> inputGm_, gradOutputGm_, scaleGm_;
    GlobalTensor<T> gradInputGm_, gradScaleGm_, gradShiftGm_;

    // QUEUE
    TPipe pipe;

    // Input queues: T (match GM for DataCopy)
    TQue<TPosition::VECIN, 1> inputQueue_;
    TQue<TPosition::VECIN, 1> gradOutputQueue_;
    TQue<TPosition::VECIN, 1> scaleQueue_;

    // Compute buffers: float (high-precision accumulation)
    TBuf<TPosition::VECCALC> inputFloatBuf_;
    TBuf<TPosition::VECCALC> gradOutputFloatBuf_;
    TBuf<TPosition::VECCALC> scaleFloatBuf_;
    TBuf<TPosition::VECCALC> gradInputFloatBuf_;

    TBuf<TPosition::VECCALC> tileGradShiftBuf_;
    TBuf<TPosition::VECCALC> tileGradScaleBuf_;
    TBuf<TPosition::VECCALC> currenttileGradScaleBuf_;
    TBuf<TPosition::VECCALC> kahanScaleCompBuf_;
    TBuf<TPosition::VECCALC> kahanScaleTempBuf_;
    TBuf<TPosition::VECCALC> kahanShiftCompBuf_;
    TBuf<TPosition::VECCALC> kahanShiftTempBuf_;
    TBuf<TPosition::VECCALC> gradScaleFloatBuf_;
    TBuf<TPosition::VECCALC> gradShiftFloatBuf_;

    // Output queues: T (match GM for DataCopy)
    TQue<TPosition::VECOUT, 1> gradInputQueue_;
    TQue<TPosition::VECOUT, 1> gradShiftLocalQueue_;
    TQue<TPosition::VECOUT, 1> gradScaleLocalQueue_;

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
    // float buffer sizes (in bytes, based on sizeof(float))
    // floatAlignedRowBytes must hold currentD_ float elements (= currentD_ * sizeof(float))
    // because Cast converts currentD_ T-elements to currentD_ float-elements
    uint32_t floatRowBytes, floatAlignedRowBytes, floatLen;

public:
    __aicore__ inline ModulateGradKernel() {}

    __aicore__ inline void Init(const ModulateGradTiling& tiling, GM_ADDR inputGm, GM_ADDR gradOutputGm,
                                GM_ADDR gradInputGm, GM_ADDR scaleGm, GM_ADDR gradScaleGm, GM_ADDR gradShiftGm)
    {
        InitGlobalTensors(inputGm, gradOutputGm, gradInputGm, scaleGm, gradScaleGm, gradShiftGm);
        InitTilingParams(tiling);
        if (scaleGm == 0) {
            has_scale_ = 0;
        }
        if (gradScaleGm == 0) {
            has_scale_ = 0;
        }
        if (gradShiftGm == 0) {
            has_shift_ = 0;
        }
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
    template <typename U = T>
    __aicore__ inline typename std::enable_if<sizeof(U) == sizeof(float), void>::type ComputeImpl(
        uint32_t tileLIndex, LocalTensor<T>& computeinputLocal, LocalTensor<T>& computegradOutputLocal,
        LocalTensor<T>& computescaleLocal)
    {
        // T == float: no Cast needed, compute directly in T (which is float)
        LocalTensor<float> inputFloat = computeinputLocal;
        LocalTensor<float> gradOutputFloat = computegradOutputLocal;
        LocalTensor<float> scaleFloat = computescaleLocal;
        LocalTensor<float> gradInputFloat = gradInputQueue_.AllocTensor<float>();
        LocalTensor<float> gradScaleFloat;
        LocalTensor<float> gradShiftFloat;
        ComputeGradients(inputFloat, gradOutputFloat, scaleFloat, gradInputFloat, gradScaleFloat, gradShiftFloat);
        gradInputQueue_.EnQue(gradInputFloat);
        // ComputeGradients already AllocTensor'd gradScale/gradShift from queues when T==float
        if (tileLIndex == tileNumL_ - 1) {
            if (has_scale_) {
                gradScaleLocalQueue_.EnQue(gradScaleFloat);
            }
            if (has_shift_) {
                gradShiftLocalQueue_.EnQue(gradShiftFloat);
            }
        }
    }

    template <typename U = T>
    __aicore__ inline typename std::enable_if<sizeof(U) != sizeof(float), void>::type ComputeImpl(
        uint32_t tileLIndex, LocalTensor<T>& computeinputLocal, LocalTensor<T>& computegradOutputLocal,
        LocalTensor<T>& computescaleLocal)
    {
        // T != float: Cast T -> float for high-precision computation
        LocalTensor<float> inputFloat = inputFloatBuf_.Get<float>();
        LocalTensor<float> gradOutputFloat = gradOutputFloatBuf_.Get<float>();
        uint32_t totalElems = currentL_ * currentD_;
        CastToFloat(inputFloat, computeinputLocal, totalElems);
        CastToFloat(gradOutputFloat, computegradOutputLocal, totalElems);

        LocalTensor<float> scaleFloat;
        if (has_scale_) {
            scaleFloat = scaleFloatBuf_.Get<float>();
            CastToFloat(scaleFloat, computescaleLocal, currentD_);
        }

        // Compute gradients in float
        LocalTensor<float> gradInputFloat = gradInputFloatBuf_.Get<float>();
        LocalTensor<float> gradScaleFloat;
        LocalTensor<float> gradShiftFloat;
        ComputeGradients(inputFloat, gradOutputFloat, scaleFloat, gradInputFloat, gradScaleFloat, gradShiftFloat);

        // Cast float -> T for output
        LocalTensor<T> computegradInputLocal = gradInputQueue_.AllocTensor<T>();
        CastFromFloat(computegradInputLocal, gradInputFloat, totalElems);
        gradInputQueue_.EnQue(computegradInputLocal);

        // Only Cast and EnQue grad_scale/grad_shift on the last L tile
        // (they accumulate across tiles in float buffers)
        if (tileLIndex == tileNumL_ - 1) {
            if (has_scale_) {
                LocalTensor<T> gradScaleOut = gradScaleLocalQueue_.AllocTensor<T>();
                CastFromFloat(gradScaleOut, gradScaleFloat, d_size);
                gradScaleLocalQueue_.EnQue(gradScaleOut);
            }
            if (has_shift_) {
                LocalTensor<T> gradShiftOut = gradShiftLocalQueue_.AllocTensor<T>();
                CastFromFloat(gradShiftOut, gradShiftFloat, d_size);
                gradShiftLocalQueue_.EnQue(gradShiftOut);
            }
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

        ComputeImpl(tileLIndex, computeinputLocal, computegradOutputLocal, computescaleLocal);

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
        CalculateOffsets(tileIndex, allOffset, scaleOffset, LenD, lenD);
        PipeBarrier<PIPE_ALL>();
        CopyOutGradInput(allOffset, LenD, lenD);
        PipeBarrier<PIPE_ALL>();
        if (tileIndex == tileNumL_ - 1 && (has_scale_ || has_shift_)) {
            CopyOutScaleShift(scaleOffset, lenD);
        }
    }

    __aicore__ inline void Process()
    {
        if (coreId_ >= cores_)
            return;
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
    template <typename U = T>
    __aicore__ inline typename std::enable_if<sizeof(U) == sizeof(float), void>::type CastToFloat(
        LocalTensor<float>& dst, LocalTensor<T>& src, uint32_t n)
    {
        Adds(dst, src, 0.0f, n);
    }

    template <typename U = T>
    __aicore__ inline typename std::enable_if<sizeof(U) != sizeof(float), void>::type CastToFloat(
        LocalTensor<float>& dst, LocalTensor<T>& src, uint32_t n)
    {
        Cast(dst, src, RoundMode::CAST_NONE, n);
    }

    template <typename U = T>
    __aicore__ inline typename std::enable_if<sizeof(U) == sizeof(float), void>::type CastFromFloat(
        LocalTensor<T>& dst, LocalTensor<float>& src, uint32_t n)
    {
        Adds(dst, src, 0.0f, n);
    }

    template <typename U = T>
    __aicore__ inline typename std::enable_if<sizeof(U) != sizeof(float), void>::type CastFromFloat(
        LocalTensor<T>& dst, LocalTensor<float>& src, uint32_t n)
    {
        Cast(dst, src, RoundMode::CAST_RINT, n);
    }

    template <typename U = T>
    __aicore__ inline typename std::enable_if<sizeof(U) == sizeof(float), void>::type AllocGradScaleShiftBuffers(
        LocalTensor<float>& scaleOut, LocalTensor<float>& shiftOut)
    {
        scaleOut = gradScaleLocalQueue_.AllocTensor<float>();
        shiftOut = gradShiftLocalQueue_.AllocTensor<float>();
    }

    template <typename U = T>
    __aicore__ inline typename std::enable_if<sizeof(U) != sizeof(float), void>::type AllocGradScaleShiftBuffers(
        LocalTensor<float>& scaleOut, LocalTensor<float>& shiftOut)
    {
        scaleOut = gradScaleFloatBuf_.Get<float>();
        shiftOut = gradShiftFloatBuf_.Get<float>();
    }

    template <typename U = T>
    __aicore__ inline typename std::enable_if<sizeof(U) == sizeof(float), void>::type AllocGradShiftBuffer(
        LocalTensor<float>& shiftOut)
    {
        shiftOut = gradShiftLocalQueue_.AllocTensor<float>();
    }

    template <typename U = T>
    __aicore__ inline typename std::enable_if<sizeof(U) != sizeof(float), void>::type AllocGradShiftBuffer(
        LocalTensor<float>& shiftOut)
    {
        shiftOut = gradShiftFloatBuf_.Get<float>();
    }

    __aicore__ inline void InitGlobalTensors(GM_ADDR inputGm, GM_ADDR gradOutputGm, GM_ADDR gradInputGm,
                                             GM_ADDR scaleGm, GM_ADDR gradScaleGm, GM_ADDR gradShiftGm)
    {
        inputGm_.SetGlobalBuffer((__gm__ T*)inputGm);
        gradOutputGm_.SetGlobalBuffer((__gm__ T*)gradOutputGm);
        if (scaleGm != 0) {
            scaleGm_.SetGlobalBuffer((__gm__ T*)scaleGm);
        }
        gradInputGm_.SetGlobalBuffer((__gm__ T*)gradInputGm);
        if (gradShiftGm != 0) {
            gradShiftGm_.SetGlobalBuffer((__gm__ T*)gradShiftGm);
        }
        if (gradScaleGm != 0) {
            gradScaleGm_.SetGlobalBuffer((__gm__ T*)gradScaleGm);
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
            floatRowBytes = currentD_ * sizeof(float);
            uint32_t floatRowPadBytes = (32 - (floatRowBytes % 32)) % 32;
            floatAlignedRowBytes = floatRowBytes + floatRowPadBytes;
            floatLen = currentL_ * floatAlignedRowBytes;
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

            if (coreId_ >= tiling.usedCores) {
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
            tileNumL_ = 0;
            tileNumD_ = 0;
            return;
        }
        maxRowsPerTile_ = MAX_TILE_LENGTH / totalD_;
        isDOverflow = (maxRowsPerTile_ == 0);

        if (isDOverflow) {
            totalcutD_ = MAX_TILE_LENGTH;
            uint32_t standard_rowBytes = totalcutD_ * sizeof(float);
            uint32_t standard_rowPadBytes = (32 - (standard_rowBytes % 32)) % 32;
            uint32_t standard_alignedRowBytes = standard_rowBytes + standard_rowPadBytes;
            uint32_t standard_currentD = standard_alignedRowBytes / sizeof(float);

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
            floatRowBytes = currentD_ * sizeof(float);
            uint32_t floatRowPadBytes = (32 - (floatRowBytes % 32)) % 32;
            floatAlignedRowBytes = floatRowBytes + floatRowPadBytes;
            floatLen = currentL_ * floatAlignedRowBytes;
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
            floatRowBytes = currentD_ * sizeof(float);
            uint32_t floatRowPadBytes = (32 - (floatRowBytes % 32)) % 32;
            floatAlignedRowBytes = floatRowBytes + floatRowPadBytes;
            floatLen = currentL_ * floatAlignedRowBytes;
        }
    }

    template <typename U = T>
    __aicore__ inline typename std::enable_if<sizeof(U) != sizeof(float), void>::type InitFloatBuffers()
    {
        pipe.InitBuffer(inputFloatBuf_, floatLen);
        pipe.InitBuffer(gradOutputFloatBuf_, floatLen);
        pipe.InitBuffer(gradInputFloatBuf_, floatLen);
        pipe.InitBuffer(scaleFloatBuf_, floatAlignedRowBytes);
    }

    template <typename U = T>
    __aicore__ inline typename std::enable_if<sizeof(U) == sizeof(float), void>::type InitFloatBuffers()
    {
        // T == float: skip large float buffers to save UB
    }

    __aicore__ inline void InitPipeBuffers()
    {
        // Input/output queues: sizeof(T) buffers
        pipe.InitBuffer(inputQueue_, 1, len_);
        pipe.InitBuffer(gradOutputQueue_, 1, len_);
        pipe.InitBuffer(scaleQueue_, 1, alignedRowBytes);
        pipe.InitBuffer(gradInputQueue_, 1, len_);
        pipe.InitBuffer(gradShiftLocalQueue_, 1, alignedRowBytes);
        pipe.InitBuffer(gradScaleLocalQueue_, 1, alignedRowBytes);

        // Large float buffers: only when T != float
        InitFloatBuffers();

        // Kahan buffers always needed
        pipe.InitBuffer(tileGradShiftBuf_, floatAlignedRowBytes);
        pipe.InitBuffer(tileGradScaleBuf_, floatAlignedRowBytes);
        pipe.InitBuffer(currenttileGradScaleBuf_, floatAlignedRowBytes);
        pipe.InitBuffer(kahanScaleCompBuf_, floatAlignedRowBytes);
        pipe.InitBuffer(kahanScaleTempBuf_, floatAlignedRowBytes);
        pipe.InitBuffer(kahanShiftCompBuf_, floatAlignedRowBytes);
        pipe.InitBuffer(kahanShiftTempBuf_, floatAlignedRowBytes);

        // gradScale/gradShift float buffers: only when T != float
        InitGradScaleShiftFloatBuffers();
    }

    template <typename U = T>
    __aicore__ inline typename std::enable_if<sizeof(U) != sizeof(float), void>::type InitGradScaleShiftFloatBuffers()
    {
        pipe.InitBuffer(gradScaleFloatBuf_, floatAlignedRowBytes);
        pipe.InitBuffer(gradShiftFloatBuf_, floatAlignedRowBytes);
    }

    template <typename U = T>
    __aicore__ inline typename std::enable_if<sizeof(U) == sizeof(float), void>::type InitGradScaleShiftFloatBuffers()
    {
        // T == float: skip to save UB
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
        DataCopyExtParams scaleParams{static_cast<uint16_t>(1), static_cast<uint32_t>(rowBytes), 0, 0, 0};

        DataCopyPadExtParams<T> scalePadParams{true, 0, rowPadElements, static_cast<T>(0)};

        DataCopyPad(scaleLocal, scaleGm_[scaleOffset], scaleParams, scalePadParams);
        scaleQueue_.EnQue(scaleLocal);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void ComputeGradients(LocalTensor<float>& computeinputLocal,
                                            LocalTensor<float>& computegradOutputLocal,
                                            LocalTensor<float>& computescaleLocal,
                                            LocalTensor<float>& computegradInputLocal,
                                            LocalTensor<float>& computegradScaleLocal_,
                                            LocalTensor<float>& computegradShiftLocal_)
    {
        if (!has_scale_ && !has_shift_) {
            Adds(computegradInputLocal[0], computegradOutputLocal[0], 0.0f, currentL_ * currentD_);
            return;
        }
        LocalTensor<float> tileGradShift = tileGradShiftBuf_.Get<float>();
        Duplicate<float>(tileGradShift, 0.0f, d_size);
        tileGradShift.SetSize(d_size);
        LocalTensor<float> kahanShiftComp = kahanShiftCompBuf_.Get<float>();
        Duplicate<float>(kahanShiftComp, 0.0f, d_size);
        LocalTensor<float> kahanShiftTemp = kahanShiftTempBuf_.Get<float>();
        if (has_scale_) {
            LocalTensor<float> tileGradScale = tileGradScaleBuf_.Get<float>();
            Duplicate<float>(tileGradScale, 0.0f, d_size);
            tileGradScale.SetSize(d_size);
            LocalTensor<float> currenttileGradScale = currenttileGradScaleBuf_.Get<float>();
            Duplicate<float>(currenttileGradScale, 0.0f, d_size);
            currenttileGradScale.SetSize(d_size);
            LocalTensor<float> kahanScaleComp = kahanScaleCompBuf_.Get<float>();
            Duplicate<float>(kahanScaleComp, 0.0f, d_size);
            LocalTensor<float> kahanScaleTemp = kahanScaleTempBuf_.Get<float>();
            AllocGradScaleShiftBuffers(computegradScaleLocal_, computegradShiftLocal_);
            if (tileLIndex == 0) {
                Duplicate<float>(computegradShiftLocal_, 0.0f, d_size);
                Duplicate<float>(computegradScaleLocal_, 0.0f, d_size);
            }
            PipeBarrier<PIPE_ALL>();
            for (uint32_t l = 0; l < currentL_; ++l) {
                uint32_t address = currentD_ * l;
                Mul(computegradInputLocal[address], computegradOutputLocal[address], computescaleLocal[0], d_size);
                PipeBarrier<PIPE_V>();
                Mul(currenttileGradScale[0], computeinputLocal[address], computegradOutputLocal[address], d_size);
                PipeBarrier<PIPE_V>();
                Sub(currenttileGradScale[0], currenttileGradScale[0], kahanScaleComp[0], d_size);
                PipeBarrier<PIPE_V>();
                Add(kahanScaleTemp[0], tileGradScale[0], currenttileGradScale[0], d_size);
                PipeBarrier<PIPE_V>();
                Sub(kahanScaleComp[0], kahanScaleTemp[0], tileGradScale[0], d_size);
                PipeBarrier<PIPE_V>();
                Sub(kahanScaleComp[0], kahanScaleComp[0], currenttileGradScale[0], d_size);
                PipeBarrier<PIPE_V>();
                Adds(tileGradScale[0], kahanScaleTemp[0], 0.0f, d_size);
                PipeBarrier<PIPE_V>();
                if (has_shift_) {
                    Sub(computegradOutputLocal[address], computegradOutputLocal[address], kahanShiftComp[0], d_size);
                    PipeBarrier<PIPE_V>();
                    Add(kahanShiftTemp[0], tileGradShift[0], computegradOutputLocal[address], d_size);
                    PipeBarrier<PIPE_V>();
                    Sub(kahanShiftComp[0], kahanShiftTemp[0], tileGradShift[0], d_size);
                    PipeBarrier<PIPE_V>();
                    Sub(kahanShiftComp[0], kahanShiftComp[0], computegradOutputLocal[address], d_size);
                    PipeBarrier<PIPE_V>();
                    Adds(tileGradShift[0], kahanShiftTemp[0], 0.0f, d_size);
                    PipeBarrier<PIPE_V>();
                }
            }
            Add(computegradScaleLocal_, computegradScaleLocal_, tileGradScale, d_size);
            PipeBarrier<PIPE_V>();
            if (has_shift_) {
                Add(computegradShiftLocal_, computegradShiftLocal_, tileGradShift, d_size);
                PipeBarrier<PIPE_V>();
            }
            PipeBarrier<PIPE_ALL>();
            return;
        }
        // shift-only path (has_shift_ && !has_scale_)
        AllocGradShiftBuffer(computegradShiftLocal_);
        if (tileLIndex == 0) {
            Duplicate<float>(computegradShiftLocal_, 0.0f, d_size);
        }
        PipeBarrier<PIPE_ALL>();
        for (uint32_t l = 0; l < currentL_; ++l) {
            uint32_t address = currentD_ * l;
            Adds(computegradInputLocal[address], computegradOutputLocal[address], 0.0f, d_size);
            PipeBarrier<PIPE_V>();
            Add(tileGradShift[0], tileGradShift[0], computegradOutputLocal[address], d_size);
            PipeBarrier<PIPE_V>();
        }
        Add(computegradShiftLocal_, computegradShiftLocal_, tileGradShift, d_size);
        PipeBarrier<PIPE_V>();
        PipeBarrier<PIPE_ALL>();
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

    __aicore__ inline void CopyOutScaleShift(uint64_t ssOffset, uint32_t lenD)
    {
        if (has_scale_) {
            LocalTensor<T> gradScaleLocalout = gradScaleLocalQueue_.DeQue<T>();
            DataCopyExtParams scaleParams{1, static_cast<uint32_t>(rowBytes), 0, 0, 0};
            DataCopyPad(gradScaleGm_[ssOffset], gradScaleLocalout[0], scaleParams);
            gradScaleLocalQueue_.FreeTensor(gradScaleLocalout);
            PipeBarrier<PIPE_ALL>();
        }
        if (has_shift_) {
            LocalTensor<T> gradShiftLocalout = gradShiftLocalQueue_.DeQue<T>();
            DataCopyExtParams shiftParams{1, static_cast<uint32_t>(rowBytes), 0, 0, 0};
            DataCopyPad(gradShiftGm_[ssOffset], gradShiftLocalout[0], shiftParams);
            gradShiftLocalQueue_.FreeTensor(gradShiftLocalout);
            PipeBarrier<PIPE_ALL>();
        }
    }
};

} // namespace AscendC

#endif // MODULATE_GRAD_H_
