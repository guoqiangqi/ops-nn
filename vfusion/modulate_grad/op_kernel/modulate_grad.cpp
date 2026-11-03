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
 * Mathematical contract (matches docs/aclnnModulate.md, forward kernel, and PyTorch modulate backward):
 *   forward:   y = x * (1 + scale) + shift        (scale/shift broadcast over L, shape [B, D])
 *   backward:  grad_input  = grad_output * (1 + scale)
 *              grad_scale  = sum_L(grad_output * x)
 *              grad_shift  = sum_L(grad_output)
 *
 * The kernel is templated on T (fp16 / bf16 / fp32 as declared in the op def).
 *
 * dtype policy:
 *   - grad_input is computed directly in the T domain (Mul + Add on T tensors) — no cross-precision
 *     vector API mixing (dst T / src float is not a supported AscendC combination, and a half-typed
 *     dst silently bypassing CAST_RINT rounding would violate the fp32 pipeline contract).
 *   - grad_scale / grad_shift are reductions over L: rows are upcast to fp32 (AccType), accumulated
 *     in fp32 for the whole (b, d-range) owned by the current core, and Cast back to T
 *     (CAST_RINT) before the final DataCopyPad.
 *
 * UB budget (worst case per row of d_size elements, s = sizeof(T)):
 *   T-typed buffers   : input/gradOutput/gradInput rows (len_ = currentL_ * alignedRowBytes,
 *                       with maxRowsPerTile_ = 1 in the worst case → 3 * alignedRowBytes)
 *                       + scaleQueue + gradScaleCast + gradShiftCast = 6 * alignedRowBytes ≈ 6*s*d
 *   fp32 scratch      : f32GradRow + f32InputRow + gradScaleAcc + gradShiftAcc = 4 * 4*d = 16*d
 *   fp16/bf16 (s = 2) : 28*d bytes → d ≤ 4096 gives ≤ 114,688 bytes
 *   fp32     (s = 4)  : 40*d bytes → d ≤ 3072 gives ≤ 122,880 bytes
 *   Both are well below MODULATE_GRAD_UB_CAPACITY (192 KiB), with MAX_TILE_LENGTH derived from
 *   MODULATE_GRAD_MAX_TILE_ELEMS = 4096. Larger D is handled by the isDOverflow D-tiling branch,
 *   whose d_size is also capped at MAX_TILE_LENGTH.
 */
#include "kernel_operator.h"
#include <acl/acl.h>

namespace AscendC {

constexpr uint32_t MODULATE_GRAD_UB_CAPACITY = 192 * 1024;  // UB size in bytes
constexpr uint32_t MODULATE_GRAD_MAX_TILE_ELEMS = 4 * 1024; // max elements per D-row tile (see UB budget above)
constexpr uint32_t MODULATE_GRAD_BLOCK_ALIGN = 32;          // DataCopyPad alignment in bytes
constexpr uint32_t MODULATE_GRAD_MIN_BUFFER_BYTES = 32;     // minimal queue allocation

template <typename T>
class ModulateGradKernel {
private:
    using AccType = float; // accumulation precision for the L-reductions

    static constexpr uint32_t UB_CAPACITY = MODULATE_GRAD_UB_CAPACITY;
    static constexpr uint32_t MAX_TILE_LENGTH = MODULATE_GRAD_MAX_TILE_ELEMS;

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

    // fp32 scratch (one row of d_size elements each; only used on the non-empty path)
    TQue<TPosition::VECIN, 1> f32GradRowQueue_;
    TQue<TPosition::VECIN, 1> f32InputRowQueue_;
    // fp32 accumulators (persist across L tiles of one (b, d-range))
    TQue<TPosition::VECOUT, 1> gradShiftAccQueue_;
    TQue<TPosition::VECOUT, 1> gradScaleAccQueue_;

    TQue<TPosition::VECOUT, 1> gradInputQueue_;
    // T-typed staging buffers used to cast the fp32 accumulators before the final
    // DataCopyPad into the (T typed) grad_scale / grad_shift outputs; also reused by the
    // empty-input zero-fill path (buffers are always initialized — see InitTileParams).
    TQue<TPosition::VECOUT, 1> gradShiftCastQueue_;
    TQue<TPosition::VECOUT, 1> gradScaleCastQueue_;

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
        // 无条件初始化队列：空输入路径的 WriteZeroScaleShift 仍需从 gradScaleCastQueue_ /
        // gradShiftCastQueue_ 分配缓冲写零；InitTileParams 已保证此时 alignedRowBytes /
        // len_ 覆盖 totalD_ 行宽，分配量不会超过非空路径的预算。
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
            CopyOutScaleShift(scaleOffset, lenD);
        }
    }

    __aicore__ inline void Process()
    {
        if (coreId_ >= cores_) {
            return;
        }
        if (emptyInput_) {
            // 空输入（L==0 或本核分到的 D==0）时 grad_input 为空，但可选输出
            // grad_scale / grad_shift 数学上恒为 0，必须显式写零而不是把未初始化
            // 的 GM 内容留给用户。tileNumB_ == 0 的核（B==0 或越界核）不写任何 GM。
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
                // 越界核：不拥有任何 (b, d-range)。tileNumB_ 必须置 0，
                // 使 Process/WriteZeroScaleShift 的 B 循环不执行、不写任何 GM。
                totalD_ = 0;
                tileNumL_ = 0;
                tileNumB_ = 0;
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

    // InitTileParams：分块初始化。
    //   * emptyInput_ 分支不除零（totalD_==0 时 MAX_TILE_LENGTH/totalD_ 会整数除零），
    //     但仍给出覆盖 totalD_ 行宽的 alignedRowBytes / len_，保证 InitPipeBuffers
    //     在空输入路径也能分配出可用于 WriteZeroScaleShift 的有效缓冲；
    //   * L_==0 时 tileNumL_ = 0，Process 走 WriteZeroScaleShift 兜底写零。
    __aicore__ inline void InitTileParams()
    {
        if (emptyInput_) {
            maxRowsPerTile_ = 0;
            tileNumD_ = 0;
            tileNumL_ = 0;
            // 为写零缓冲提供有效行宽（roundup 到 32B）；totalD_==0 时给最小分配。
            d_size = totalD_;
            uint32_t zeroRowBytes = totalD_ * sizeof(T);
            alignedRowBytes = (zeroRowBytes > 0) ? zeroRowBytes + (MODULATE_GRAD_BLOCK_ALIGN -
                                                                   (zeroRowBytes % MODULATE_GRAD_BLOCK_ALIGN)) %
                                                                      MODULATE_GRAD_BLOCK_ALIGN :
                                                   MODULATE_GRAD_MIN_BUFFER_BYTES;
            rowBytes = zeroRowBytes;
            currentD_ = alignedRowBytes / sizeof(T);
            len_ = alignedRowBytes;
            return;
        }
        maxRowsPerTile_ = MAX_TILE_LENGTH / totalD_;
        isDOverflow = (maxRowsPerTile_ == 0);

        if (isDOverflow) {
            totalcutD_ = MAX_TILE_LENGTH;
            uint32_t standard_rowBytes = totalcutD_ * sizeof(T);
            uint32_t standard_rowPadBytes = (MODULATE_GRAD_BLOCK_ALIGN -
                                             (standard_rowBytes % MODULATE_GRAD_BLOCK_ALIGN)) %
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
        // T typed row buffers
        pipe.InitBuffer(inputQueue_, 1, len_);
        pipe.InitBuffer(gradOutputQueue_, 1, len_);
        pipe.InitBuffer(scaleQueue_, 1, alignedRowBytes);
        pipe.InitBuffer(gradInputQueue_, 1, len_);
        pipe.InitBuffer(gradShiftCastQueue_, 1, alignedRowBytes);
        pipe.InitBuffer(gradScaleCastQueue_, 1, alignedRowBytes);

        // fp32 scratch: one row of d_size fp32 elements. The queue set was deliberately kept
        // at 4 buffers (f32GradRow / f32InputRow / gradScaleAcc / gradShiftAcc) so that the
        // total stays within the UB budget derived in the file header — do not add buffers
        // here without re-deriving MODULATE_GRAD_MAX_TILE_ELEMS.
        uint32_t f32RowBytes = (d_size > 0 ? d_size : 1) * sizeof(AccType);
        uint32_t f32RowPad = (MODULATE_GRAD_BLOCK_ALIGN - (f32RowBytes % MODULATE_GRAD_BLOCK_ALIGN)) %
                             MODULATE_GRAD_BLOCK_ALIGN;
        uint32_t f32RowAligned = f32RowBytes + f32RowPad;
        pipe.InitBuffer(f32GradRowQueue_, 1, f32RowAligned);
        pipe.InitBuffer(f32InputRowQueue_, 1, f32RowAligned);
        pipe.InitBuffer(gradShiftAccQueue_, 1, f32RowAligned);
        pipe.InitBuffer(gradScaleAccQueue_, 1, f32RowAligned);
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

    // ComputeGradients：
    //   * grad_input 在 T 域直接计算：grad_output*(1+scale) = Mul + Add，避免
    //     AscendC 不支持的「dst=T / src=float」跨精度向量组合，也与 fp32→T 的
    //     CAST_RINT 契约保持一致；
    //   * grad_scale / grad_shift 为 L 维 reduction：行 upcast 到 fp32，直接累加进
    //     persistent fp32 累加器（省去 per-tile 中间缓冲），最终 CopyOutScaleShift
    //     中 Cast(CAST_RINT) 回 T；
    //   * 缓冲集共 4 个 fp32 行队列 + 6 个 T 行队列，UB 预算见文件头注释。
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

        // persistent (per core, per (b, d-range)) fp32 accumulators, initialized at tileLIndex == 0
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

        // one-row fp32 scratch
        LocalTensor<AccType> f32GradRow = f32GradRowQueue_.AllocTensor<AccType>();
        f32GradRow.SetSize(d_size);
        LocalTensor<AccType> f32InputRow = f32InputRowQueue_.AllocTensor<AccType>();
        f32InputRow.SetSize(d_size);

        PipeBarrier<PIPE_ALL>();
        for (uint32_t l = 0; l < currentL_; ++l) {
            uint32_t address = currentD_ * l;
            if (has_scale_) {
                // grad_input row = grad_output * (1 + scale). Computed in fp32 and cast back:
                // this CANN's Level-2 Mul/Add does not accept bfloat16_t, and fp32 math avoids
                // any cross-precision issue.
                Cast(f32InputRow, computegradOutputLocal[address], RoundMode::CAST_NONE, d_size);
                PipeBarrier<PIPE_V>();
                Cast(f32GradRow, computescaleLocal[0], RoundMode::CAST_NONE, d_size);
                PipeBarrier<PIPE_V>();
                Mul(f32GradRow, f32InputRow, f32GradRow, d_size);
                PipeBarrier<PIPE_V>();
                Add(f32GradRow, f32GradRow, f32InputRow, d_size);
                PipeBarrier<PIPE_V>();
                Cast(computegradInputLocal[address], f32GradRow, RoundMode::CAST_RINT, d_size);
                PipeBarrier<PIPE_V>();
            } else {
                // only shift present: forward is y = x + shift (broadcast over L),
                // so dL/dx = grad_output — pass the row through unchanged.
                DataCopy(computegradInputLocal[address], computegradOutputLocal[address], d_size);
            }
            if (has_shift_) {
                // grad_shift += grad_output (fp32 accumulation)
                Cast(f32GradRow, computegradOutputLocal[address], RoundMode::CAST_NONE, d_size);
                PipeBarrier<PIPE_V>();
                Add(computegradShiftLocal_, computegradShiftLocal_, f32GradRow, d_size);
                PipeBarrier<PIPE_V>();
            }
            if (has_scale_) {
                // grad_scale += grad_output * x (fp32 accumulation);
                // f32InputRow doubles as the upcast target and the product temp.
                Cast(f32GradRow, computegradOutputLocal[address], RoundMode::CAST_NONE, d_size);
                PipeBarrier<PIPE_V>();
                Cast(f32InputRow, computeinputLocal[address], RoundMode::CAST_NONE, d_size);
                PipeBarrier<PIPE_V>();
                Mul(f32InputRow, f32GradRow, f32InputRow, d_size);
                PipeBarrier<PIPE_V>();
                Add(computegradScaleLocal_, computegradScaleLocal_, f32InputRow, d_size);
                PipeBarrier<PIPE_V>();
            }
        }
        if (has_scale_) {
            gradScaleAccQueue_.EnQue(computegradScaleLocal_);
        }
        if (has_shift_) {
            gradShiftAccQueue_.EnQue(computegradShiftLocal_);
        }
        gradInputQueue_.EnQue(computegradInputLocal);
        f32GradRowQueue_.FreeTensor(f32GradRow);
        f32InputRowQueue_.FreeTensor(f32InputRow);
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

    // CopyOutScaleShift：fp32 累加器 Cast(CAST_RINT) 回 T 后拷出。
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
        // the next B tile re-initializes the accumulators at its tileLIndex == 0.
    }

    // 空输入兜底：L==0（或本核分到的 D==0）时 grad_scale/grad_shift 数学上恒为 0，
    // 显式写零而不是把未初始化的 GM 内容留给用户。tileNumB_==0 的核（B==0 / 越界核）
    // 循环体不执行，不写任何 GM（此时 grad_scale 形状为 [0,D]，本就为空）。
    // 所用 gradScaleCastQueue_ / gradShiftCastQueue_ 在 Init 中无条件初始化，
    // alignedRowBytes 由 InitTileParams 空分支按 totalD_ 行宽给出。
    __aicore__ inline void WriteZeroScaleShift()
    {
        if ((!has_scale_ && !has_shift_) || totalD_ == 0 || tileNumB_ == 0) {
            return;
        }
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
    // 按 DTYPE_GRAD_OUTPUT 编译期选择元素类型（op def 支持 fp16/bf16/fp32），
    // 消除旧实现半精度按 4 字节步长读写 GM 的数据错乱。
#if (defined(DTYPE_GRAD_OUTPUT))
    // 正式构建：编译期宏决定元素类型（单 dtype 单二进制）
    AscendC::ModulateGradKernel<DTYPE_GRAD_OUTPUT> kernel;
    kernel.Init(tiling_data, Input, grad_Output, grad_input, Scale, grad_scale, grad_shift);
    PipeBarrier<PIPE_ALL>();
    kernel.Process();
#else
    // UT 构建（AddOpTestCase 不注入 DTYPE_* 宏）：按 tiling.dataType 运行期分发，
    // 与 op def 的 FP16/BF16/FP32 支持一致。0=DT_FLOAT16、1=DT_BF16、2=DT_FLOAT。
    if (tiling_data.dataType == 2) {
        AscendC::ModulateGradKernel<float> kernel;
        kernel.Init(tiling_data, Input, grad_Output, grad_input, Scale, grad_scale, grad_shift);
        PipeBarrier<PIPE_ALL>();
        kernel.Process();
    } else if (tiling_data.dataType == 1) {
        AscendC::ModulateGradKernel<bfloat16_t> kernel;
        kernel.Init(tiling_data, Input, grad_Output, grad_input, Scale, grad_scale, grad_shift);
        PipeBarrier<PIPE_ALL>();
        kernel.Process();
    } else {
        AscendC::ModulateGradKernel<half> kernel;
        kernel.Init(tiling_data, Input, grad_Output, grad_input, Scale, grad_scale, grad_shift);
        PipeBarrier<PIPE_ALL>();
        kernel.Process();
    }
#endif
}
