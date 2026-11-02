/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file modulate_grad.cpp
 * \brief Gradient kernel for Modulate: y = x * (1 + scale) + shift.
 *
 * Mathematical contract (matches docs/aclnnModulateGrad.md and the forward kernel):
 *   forward:   y = x * (1 + scale) + shift        (scale/shift broadcast over L, shape [B, D])
 *   backward:  grad_input  = grad_output * (1 + scale)
 *              grad_scale  = sum_L(grad_output * x)
 *              grad_shift  = sum_L(grad_output)
 *
 * The kernel is templated on T (fp16 / bf16 / fp32 as declared in the op def). All vector
 * arithmetic is carried out in fp32 (AccType) for numerical fidelity; results are cast back
 * to T before being written to global memory. Accumulators for grad_scale / grad_shift live
 * in fp32 for the whole (b, d-range) owned by the current core.
 */
#include "kernel_operator.h"
#include <acl/acl.h>

namespace AscendC {

constexpr uint32_t MODULATE_GRAD_UB_CAPACITY = 192 * 1024;      // UB size in bytes
constexpr uint32_t MODULATE_GRAD_MAX_TILE_ELEMS = 12 * 1024;    // max elements per tile row (fp32 budget)
constexpr uint32_t MODULATE_GRAD_BLOCK_ALIGN = 32;              // DataCopyPad alignment in bytes

template <typename T>
class ModulateGradKernel {
private:
    using AccType = float; // accumulation precision

    static constexpr uint32_t UB_CAPACITY = MODULATE_GRAD_UB_CAPACITY;
    // element budget per row tile: bounded by the smallest element size so that the
    // fp32 scratch buffers for one row always fit into the same budget
    static constexpr uint32_t MAX_TILE_LENGTH = MODULATE_GRAD_MAX_TILE_ELEMS / sizeof(T);

    // GlobalTensor
    // input
    GlobalTensor<T> inputGm_, gradOutputGm_, scaleGm_;
    // output
    GlobalTensor<T> gradInputGm_, gradScaleGm_, gradShiftGm_;

    // QUEUE
    TPipe pipe;

    TQue<TPosition::VECIN, 1> inputQueue_;
    TQue<TPosition::VECIN, 1> gradOutputQueue_;
    TQue<TPosition::VECIN, 1> scaleQueue_;

    // fp32 scratch queues (one row of d_size elements each)
    TQue<TPosition::VECIN, 1> f32GradRowQueue_;
    TQue<TPosition::VECIN, 1> f32InputRowQueue_;
    TQue<TPosition::VECIN, 1> f32ScaleRowQueue_;
    TQue<TPosition::VECIN, 1> tileGradShiftQueue_;
    TQue<TPosition::VECIN, 1> tileGradScaleQueue_;
    TQue<TPosition::VECIN, 1> currenttileGradScaleQueue_;

    TQue<TPosition::VECOUT, 1> gradInputQueue_;
    TQue<TPosition::VECOUT, 1> gradShiftCastQueue_;
    TQue<TPosition::VECOUT, 1> gradScaleCastQueue_;
    // fp32 accumulators (persist across L tiles of one (b, d-range))
    TQue<TPosition::VECOUT, 1> gradShiftAccQueue_;
    TQue<TPosition::VECOUT, 1> gradScaleAccQueue_;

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
    bool emptyInput_;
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
        if (!emptyInput_) {
            InitPipeBuffers();
        }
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
            CopyOutScaleShift(scaleOffset, lenD);
        }
    }

    __aicore__ inline void Process()
    {
        if (coreId_ >= cores_) {
            return;
        }
        if (emptyInput_) {
            // Empty L (or empty D) for the shapes this core owns: grad_input is empty as well,
            // but the OPTIONAL outputs grad_scale / grad_shift must still be written — their
            // mathematical value over a zero-length reduction axis is exactly zero. Without this
            // the output buffers kept whatever uninitialized bytes the allocator handed out.
            WriteZeroScaleShift();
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
            uint32_t rowPadBytes = (MODULATE_GRAD_BLOCK_ALIGN - (rowBytes % MODULATE_GRAD_BLOCK_ALIGN)) %
                                   MODULATE_GRAD_BLOCK_ALIGN;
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
        D_ = tiling.D_;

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
                emptyInput_ = true;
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
        emptyInput_ = (totalD_ == 0) || (L_ == 0);
    }

    // InitTileParams: 分块初始化。原实现存在两个缺陷：
    //   1) totalD_==0（如 B*D==0 的空张量，或 B < 核数时 coreId 越界组）时
    //      MAX_TILE_LENGTH / totalD_ 直接整数除零；
    //   2) L_==0 时 tileNumL_ = (0 + m - 1)/m = 0，Process 的累加循环不执行，
    //      而 grad_scale/grad_shift 仍被 CopyOutScaleShift 在错误路径下触碰。
    // 现统一以 emptyInput_ 标记空输入，Process 中走 WriteZeroScaleShift 兜底写零。
    __aicore__ inline void InitTileParams()
    {
        if (emptyInput_) {
            maxRowsPerTile_ = 0;
            tileNumD_ = 0;
            tileNumL_ = 0;
            len_ = 0;
            alignedRowBytes = 0;
            rowBytes = 0;
            return;
        }
        maxRowsPerTile_ = MAX_TILE_LENGTH / totalD_;
        isDOverflow = (maxRowsPerTile_ == 0);

        if (isDOverflow) {
            totalcutD_ = MAX_TILE_LENGTH;
            uint32_t standard_rowBytes = totalcutD_ * sizeof(T);
            uint32_t standard_rowPadBytes = (MODULATE_GRAD_BLOCK_ALIGN - (standard_rowBytes % MODULATE_GRAD_BLOCK_ALIGN)) %
                                            MODULATE_GRAD_BLOCK_ALIGN;
            uint32_t standard_alignedRowBytes = standard_rowBytes + standard_rowPadBytes;
            uint32_t standard_currentD = standard_alignedRowBytes / sizeof(T);

            tileNumD_ = (totalD_ + standard_currentD - 1) / standard_currentD;
            lastTileLengthD_ = totalD_ - (tileNumD_ - 1) * standard_currentD;

            d_size = (tileDIndex == tileNumD_ - 1) ? lastTileLengthD_ : totalcutD_;
            rowBytes = d_size * sizeof(T);
            uint32_t rowPadBytes = (MODULATE_GRAD_BLOCK_ALIGN - (rowBytes % MODULATE_GRAD_BLOCK_ALIGN)) %
                                   MODULATE_GRAD_BLOCK_ALIGN;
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
            uint32_t rowPadBytes = (MODULATE_GRAD_BLOCK_ALIGN - (rowBytes % MODULATE_GRAD_BLOCK_ALIGN)) %
                                   MODULATE_GRAD_BLOCK_ALIGN;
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
        // T typed row buffers: one row (alignedRowBytes bytes) each
        pipe.InitBuffer(inputQueue_, 1, len_);
        pipe.InitBuffer(gradOutputQueue_, 1, len_);
        pipe.InitBuffer(scaleQueue_, 1, alignedRowBytes);
        pipe.InitBuffer(gradInputQueue_, 1, len_);

        // fp32 scratch: a row of d_size fp32 elements. For fp16/bf16 inputs this is twice
        // the byte footprint of the T-typed row, hence the *2 factor relative to alignedRowBytes
        // (for fp32 inputs the factor is a conservative upper bound that still fits UB because
        // MAX_TILE_LENGTH already halves with sizeof(T)).
        uint32_t f32RowBytes = d_size * sizeof(AccType);
        uint32_t f32RowPad = (MODULATE_GRAD_BLOCK_ALIGN - (f32RowBytes % MODULATE_GRAD_BLOCK_ALIGN)) %
                             MODULATE_GRAD_BLOCK_ALIGN;
        uint32_t f32RowAligned = f32RowBytes + f32RowPad;
        pipe.InitBuffer(f32GradRowQueue_, 1, f32RowAligned);
        pipe.InitBuffer(f32InputRowQueue_, 1, f32RowAligned);
        pipe.InitBuffer(f32ScaleRowQueue_, 1, f32RowAligned);
        pipe.InitBuffer(tileGradShiftQueue_, 1, f32RowAligned);
        pipe.InitBuffer(tileGradScaleQueue_, 1, f32RowAligned);
        pipe.InitBuffer(currenttileGradScaleQueue_, 1, f32RowAligned);

        // fp32 accumulators persisting across L tiles for the (b, d-range) of this core
        pipe.InitBuffer(gradShiftAccQueue_, 1, f32RowAligned);
        pipe.InitBuffer(gradScaleAccQueue_, 1, f32RowAligned);
        // T-typed staging buffers used to cast the fp32 accumulators before the final
        // DataCopyPad into the (T typed) grad_scale / grad_shift outputs
        pipe.InitBuffer(gradShiftCastQueue_, 1, alignedRowBytes);
        pipe.InitBuffer(gradScaleCastQueue_, 1, alignedRowBytes);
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

    // ComputeGradients — 修复说明：
    //   原实现 grad_input = grad_output * scale，遗漏了链式法则中的 "+grad_output" 项。
    //   forward 为 y = x*(1+scale)+shift，故 dL/dx = grad_output * (1 + scale)。
    //   同时原实现全部按 float（4 字节）计算与搬运，而 op def 声明支持 fp16/bf16，
    //   对半精度输入会以错误步长读写 GM。现改为：
    //     * GM/UB 行缓冲按 T 类型组织（sizeof(T) 步长）；
    //     * 数值计算统一提升到 fp32（AccType），累加器全程 fp32，最终 Cast 回 T；
    //     * grad_input = grad_output + grad_output * scale，在 fp32 域内完成。
    __aicore__ inline void ComputeGradients(LocalTensor<T>& computeinputLocal, LocalTensor<T>& computegradOutputLocal,
                                            LocalTensor<T>& computescaleLocal, LocalTensor<T>& computegradInputLocal)
    {
        if (!has_scale_ && !has_shift_) {
            // Neither optional input present: forward degenerated to y = x, so the full
            // gradient simply passes through.
            DataCopy(computegradInputLocal[0], computegradOutputLocal[0], currentL_ * currentD_);
            gradInputQueue_.EnQue(computegradInputLocal);
            return;
        }

        // one-row fp32 scratch
        LocalTensor<AccType> f32GradRow = f32GradRowQueue_.AllocTensor<AccType>();
        f32GradRow.SetSize(d_size);
        LocalTensor<AccType> f32InputRow = f32InputRowQueue_.AllocTensor<AccType>();
        f32InputRow.SetSize(d_size);

        // per-L-tile reduction accumulators (fp32)
        LocalTensor<AccType> tileGradShift;
        LocalTensor<AccType> tileGradScale;
        LocalTensor<AccType> currenttileGradScale;
        if (has_shift_) {
            tileGradShift = tileGradShiftQueue_.AllocTensor<AccType>();
            Duplicate<AccType>(tileGradShift, static_cast<AccType>(0), d_size);
            tileGradShift.SetSize(d_size);
        }
        if (has_scale_) {
            tileGradScale = tileGradScaleQueue_.AllocTensor<AccType>();
            Duplicate<AccType>(tileGradScale, static_cast<AccType>(0), d_size);
            tileGradScale.SetSize(d_size);
            currenttileGradScale = currenttileGradScaleQueue_.AllocTensor<AccType>();
            Duplicate<AccType>(currenttileGradScale, static_cast<AccType>(0), d_size);
            currenttileGradScale.SetSize(d_size);
        }

        // persistent (per core, per (b, d-range)) accumulators, initialized once at tileLIndex == 0
        LocalTensor<AccType> computegradShiftLocal_;
        LocalTensor<AccType> computegradScaleLocal_;
        if (tileLIndex == 0) {
            if (has_shift_) {
                computegradShiftLocal_ = gradShiftAccQueue_.AllocTensor<AccType>();
                Duplicate<AccType>(computegradShiftLocal_, static_cast<AccType>(0), d_size);
                computegradShiftLocal_.SetSize(d_size);
                gradShiftAccQueue_.EnQue(computegradShiftLocal_);
            }
            if (has_scale_) {
                computegradScaleLocal_ = gradScaleAccQueue_.AllocTensor<AccType>();
                Duplicate<AccType>(computegradScaleLocal_, static_cast<AccType>(0), d_size);
                computegradScaleLocal_.SetSize(d_size);
                gradScaleAccQueue_.EnQue(computegradScaleLocal_);
            }
        }
        if (has_shift_) {
            computegradShiftLocal_ = gradShiftAccQueue_.DeQue<AccType>();
        }
        if (has_scale_) {
            computegradScaleLocal_ = gradScaleAccQueue_.DeQue<AccType>();
        }

        // scale row is a single [d_size] vector reused by every row of this L tile: upcast once
        LocalTensor<AccType> f32ScaleRow;
        if (has_scale_) {
            f32ScaleRow = f32ScaleRowQueue_.AllocTensor<AccType>();
            f32ScaleRow.SetSize(d_size);
            Cast(f32ScaleRow, computescaleLocal[0], RoundMode::CAST_NONE, d_size);
            PipeBarrier<PIPE_V>();
        }

        PipeBarrier<PIPE_ALL>();
        if (has_scale_ || has_shift_) {
            for (uint32_t l = 0; l < currentL_; ++l) {
                uint32_t address = currentD_ * l;
                // upcast grad_output row once; reused by every branch below
                Cast(f32GradRow, computegradOutputLocal[address], RoundMode::CAST_NONE, d_size);
                PipeBarrier<PIPE_V>();
                if (has_shift_) {
                    // grad_shift += sum_L grad_output
                    Add(tileGradShift[0], tileGradShift[0], f32GradRow[0], d_size);
                    PipeBarrier<PIPE_V>();
                }
                if (has_scale_) {
                    // upcast input row once per row iteration
                    Cast(f32InputRow, computeinputLocal[address], RoundMode::CAST_NONE, d_size);
                    PipeBarrier<PIPE_V>();
                    // grad_input row = grad_output + grad_output * scale  (fp32 domain)
                    Mul(computegradInputLocal[address], f32GradRow[0], f32ScaleRow[0], d_size);
                    PipeBarrier<PIPE_V>();
                    Add(computegradInputLocal[address], computegradInputLocal[address], f32GradRow[0], d_size);
                    PipeBarrier<PIPE_V>();
                    // grad_scale += sum_L grad_output * x
                    Mul(currenttileGradScale[0], f32GradRow[0], f32InputRow[0], d_size);
                    PipeBarrier<PIPE_V>();
                    Add(tileGradScale[0], tileGradScale[0], currenttileGradScale[0], d_size);
                    PipeBarrier<PIPE_V>();
                } else {
                    // only shift present: forward is y = x + shift(broadcast over L),
                    // so dL/dx = grad_output — pass the row through unchanged.
                    DataCopy(computegradInputLocal[address], computegradOutputLocal[address], d_size);
                }
            }
        }
        PipeBarrier<PIPE_V>();
        if (has_scale_) {
            Add(computegradScaleLocal_, computegradScaleLocal_, tileGradScale, d_size);
            PipeBarrier<PIPE_V>();
            gradScaleAccQueue_.EnQue(computegradScaleLocal_);
        }
        if (has_shift_) {
            Add(computegradShiftLocal_, computegradShiftLocal_, tileGradShift, d_size);
            PipeBarrier<PIPE_V>();
            gradShiftAccQueue_.EnQue(computegradShiftLocal_);
        }
        gradInputQueue_.EnQue(computegradInputLocal);
        f32GradRowQueue_.FreeTensor(f32GradRow);
        f32InputRowQueue_.FreeTensor(f32InputRow);
        if (has_scale_) {
            f32ScaleRowQueue_.FreeTensor(f32ScaleRow);
            tileGradScaleQueue_.FreeTensor(tileGradScale);
            currenttileGradScaleQueue_.FreeTensor(currenttileGradScale);
        }
        if (has_shift_) {
            tileGradShiftQueue_.FreeTensor(tileGradShift);
        }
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

    // CopyOutScaleShift — 修复说明：
    //   1) 累加器现位于 fp32 队列（gradScaleAccQueue_/gradShiftAccQueue_），拷出前需 Cast 回 T；
    //   2) 原实现 has_scale_ 为假时仍从空的 gradScaleLocalQueue_ DeQue（队列从未 EnQue，
    //      属未定义行为），现移除该死代码；
    //   3) 空输入路径（L==0 或 D==0）改由 WriteZeroScaleShift 统一写零。
    __aicore__ inline void CopyOutScaleShift(uint64_t ssOffset, uint32_t lenD)
    {
        if (has_scale_) {
            LocalTensor<AccType> gradScaleAcc = gradScaleAccQueue_.DeQue<AccType>();
            LocalTensor<T> gradScaleCast = gradScaleCastQueue_.AllocTensor<T>();
            gradScaleCast.SetSize(d_size);
            Cast(gradScaleCast, gradScaleAcc, RoundMode::CAST_RINT, d_size);
            PipeBarrier<PIPE_V>();
            DataCopyExtParams scaleParams{1, static_cast<uint32_t>(rowBytes), 0, 0, 0};
            DataCopyPad(gradScaleGm_[ssOffset], gradScaleCast[0], scaleParams);
            gradScaleCastQueue_.FreeTensor(gradScaleCast);
            gradScaleAccQueue_.FreeTensor(gradScaleAcc);
            PipeBarrier<PIPE_ALL>();
        }
        if (has_shift_) {
            LocalTensor<AccType> gradShiftAcc = gradShiftAccQueue_.DeQue<AccType>();
            LocalTensor<T> gradShiftCast = gradShiftCastQueue_.AllocTensor<T>();
            gradShiftCast.SetSize(d_size);
            Cast(gradShiftCast, gradShiftAcc, RoundMode::CAST_RINT, d_size);
            PipeBarrier<PIPE_V>();
            DataCopyExtParams shiftParams{1, static_cast<uint32_t>(rowBytes), 0, 0, 0};
            DataCopyPad(gradShiftGm_[ssOffset], gradShiftCast[0], shiftParams);
            gradShiftCastQueue_.FreeTensor(gradShiftCast);
            gradShiftAccQueue_.FreeTensor(gradShiftAcc);
            PipeBarrier<PIPE_ALL>();
        }
        // keep the accumulator queues balanced across B tiles of this core: after the final
        // copy-out of one (b, d-range) the next B tile re-initializes them at tileLIndex == 0.
    }

    // 空输入兜底：L==0（或本核分到的 D==0）时 grad_scale/grad_shift 数学上恒为 0，
    // 必须显式写零而不是把未初始化的 GM 内容留给用户。
    __aicore__ inline void WriteZeroScaleShift()
    {
        if (!has_scale_ && !has_shift_) {
            return;
        }
        // grad_input is empty ([B,0,D] has zero elements) — nothing to write there.
        // For scale/shift, every (b, d) owned by this core gets a zero row. Iterate B tiles
        // to cover the full [B, D] extent this core is responsible for.
        for (tileBIndex = 0; tileBIndex < tileNumB_; ++tileBIndex) {
            tileDIndex = 0;
            tileLIndex = 0;
            uint64_t scaleOffset = (b_index_ + tileBIndex) * D_ + d_start_;
            if (has_scale_) {
                LocalTensor<T> zeroScale = gradScaleCastQueue_.AllocTensor<T>();
                zeroScale.SetSize(totalD_);
                Duplicate<T>(zeroScale, static_cast<T>(0), totalD_);
                PipeBarrier<PIPE_V>();
                DataCopyExtParams scaleParams{1, static_cast<uint32_t>(totalD_ * sizeof(T)), 0, 0, 0};
                DataCopyPad(gradScaleGm_[scaleOffset], zeroScale[0], scaleParams);
                gradScaleCastQueue_.FreeTensor(zeroScale);
                PipeBarrier<PIPE_ALL>();
            }
            if (has_shift_) {
                LocalTensor<T> zeroShift = gradShiftCastQueue_.AllocTensor<T>();
                zeroShift.SetSize(totalD_);
                Duplicate<T>(zeroShift, static_cast<T>(0), totalD_);
                PipeBarrier<PIPE_V>();
                DataCopyExtParams shiftParams{1, static_cast<uint32_t>(totalD_ * sizeof(T)), 0, 0, 0};
                DataCopyPad(gradShiftGm_[scaleOffset], zeroShift[0], shiftParams);
                gradShiftCastQueue_.FreeTensor(zeroShift);
                PipeBarrier<PIPE_ALL>();
            }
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
    PipeBarrier<PIPE_ALL>();
    // 原实现无条件实例化 ModulateGradKernel<float>，而 op def 允许 fp16/bf16 输入；
    // 编译期按 DTYPE_GRAD_OUTPUT 选择正确的元素类型，消除半精度按 4 字节步长读写的数据错乱。
#if (defined(DTYPE_GRAD_OUTPUT))
    AscendC::ModulateGradKernel<DTYPE_GRAD_OUTPUT> kernel;
    kernel.Init(tiling_data, Input, grad_Output, grad_input, Scale, grad_scale, grad_shift);
    PipeBarrier<PIPE_ALL>();
    kernel.Process();
#endif
}
