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
 * \file apply_adagrad_dad.cpp
 * \brief ApplyAdagradDAD kernel — COMPLETE implementation in entry file.
 *
 * ALL computation logic is inlined here because the OPC tool does not
 * reliably pick up changes in header files during incremental builds.
 *
 * CACHE-SAFE DESIGN: Scalar values (lr, l1, l2, global_step) are read
 * directly from GM_ADDR (device memory) at runtime, NOT from TilingData.
 * This avoids tiling data cache issues where the NPU runtime may reuse
 * cached tiling data from a previous invocation.
 *
 * PIPEBARRIER STRATEGY: This implementation uses PipeBarrier<PIPE_ALL>()
 * after nearly every API call. While more granular barriers (PIPE_MTE2,
 * PIPE_V, PIPE_MTE3) could theoretically allow MTE/Vector overlap, the
 * DAV_3510 architecture has WAR hazards when stageBuf is reused across
 * Cast operations in the fp16/bf16 path. Debugging on real hardware
 * confirmed that PIPE_ALL is necessary for correctness on the current
 * CANN version. Performance optimization with finer barriers can be
 * revisited after CANN runtime improvements. See review-report.md §4.1.
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "apply_adagrad_dad_tiling_data.h"
#include "apply_adagrad_dad_tiling_key.h"

using namespace AscendC;

static constexpr int32_t BUFFER_NUM = 1;

// === Read scalar values (lr, l1, l2, global_step) from GM_ADDR (device memory) ===
// CACHE-SAFE: Scalars are NOT in TilingData; read from GM at runtime.
// Dedicated scalar queue (queSc) is local to this function: it is only used for
// scalar reads and the UB it allocates on `pipe` is retained for the kernel
// lifetime (same behaviour as the original monolithic implementation).
template <typename T>
__aicore__ inline void ReadScalarsFromGM(
    TPipe& pipe, GM_ADDR lr, GM_ADDR l1, GM_ADDR l2, GM_ADDR global_step,
    uint8_t gsDtype, float& lrVal, float& l1Val, float& l2Val, float& globalStepVal)
{
    // Dedicated queue for scalar reads (64 bytes buffer, enough for any type)
    TQue<QuePosition::VECIN, 1> queSc;
    pipe.InitBuffer(queSc, 1, 64);

    DataCopyParams cpSc;
    cpSc.blockCount = 1;
    cpSc.blockLen = 32;  // MTE2 minimum block size on dav-3510
    cpSc.srcStride = 0;
    cpSc.dstStride = 0;

    // Read lr, l1, l2 (same dtype as T)
    if constexpr (std::is_same_v<T, float>) {
        LocalTensor<float> scBuf = queSc.template AllocTensor<float>();

        // Use GlobalTensor wrappers for DataCopyPad (requires GlobalTensor, not raw ptr)
        GlobalTensor<float> lrGM, l1GM, l2GM;
        lrGM.SetGlobalBuffer((__gm__ float*)lr, 1);
        l1GM.SetGlobalBuffer((__gm__ float*)l1, 1);
        l2GM.SetGlobalBuffer((__gm__ float*)l2, 1);

        DataCopyPad(scBuf, lrGM[0], cpSc, {false, 0, 0, 0});
        PipeBarrier<PIPE_ALL>();
        lrVal = scBuf.GetValue(0);

        DataCopyPad(scBuf, l1GM[0], cpSc, {false, 0, 0, 0});
        PipeBarrier<PIPE_ALL>();
        l1Val = scBuf.GetValue(0);

        DataCopyPad(scBuf, l2GM[0], cpSc, {false, 0, 0, 0});
        PipeBarrier<PIPE_ALL>();
        l2Val = scBuf.GetValue(0);

        queSc.FreeTensor(scBuf);
    } else {
        // fp16/bf16: read as T, cast to float
        TQue<QuePosition::VECOUT, 1> queScFloat;
        pipe.InitBuffer(queScFloat, 1, 32);

        LocalTensor<T> scBufT = queSc.template AllocTensor<T>();
        LocalTensor<float> scBufF = queScFloat.template AllocTensor<float>();

        // Use GlobalTensor wrappers
        GlobalTensor<T> lrGM, l1GM, l2GM;
        lrGM.SetGlobalBuffer((__gm__ T*)lr, 1);
        l1GM.SetGlobalBuffer((__gm__ T*)l1, 1);
        l2GM.SetGlobalBuffer((__gm__ T*)l2, 1);

        // lr
        DataCopyPad(scBufT, lrGM[0], cpSc, {false, 0, 0, 0});
        PipeBarrier<PIPE_ALL>();
        Cast(scBufF, scBufT, RoundMode::CAST_NONE, 1);
        PipeBarrier<PIPE_ALL>();
        lrVal = scBufF.GetValue(0);

        // l1
        DataCopyPad(scBufT, l1GM[0], cpSc, {false, 0, 0, 0});
        PipeBarrier<PIPE_ALL>();
        Cast(scBufF, scBufT, RoundMode::CAST_NONE, 1);
        PipeBarrier<PIPE_ALL>();
        l1Val = scBufF.GetValue(0);

        // l2
        DataCopyPad(scBufT, l2GM[0], cpSc, {false, 0, 0, 0});
        PipeBarrier<PIPE_ALL>();
        Cast(scBufF, scBufT, RoundMode::CAST_NONE, 1);
        PipeBarrier<PIPE_ALL>();
        l2Val = scBufF.GetValue(0);

        queSc.FreeTensor(scBufT);
        queScFloat.FreeTensor(scBufF);
    }

    // Read global_step (int32 or int64 based on globalStepDtype)
    if (gsDtype == 0) {
        // int32
        LocalTensor<int32_t> scBufI = queSc.template AllocTensor<int32_t>();
        GlobalTensor<int32_t> gsGM;
        gsGM.SetGlobalBuffer((__gm__ int32_t*)global_step, 1);
        DataCopyPad(scBufI, gsGM[0], cpSc, {false, 0, 0, 0});
        PipeBarrier<PIPE_ALL>();
        globalStepVal = static_cast<float>(scBufI.GetValue(0));
        queSc.FreeTensor(scBufI);
    } else {
        // int64
        LocalTensor<int64_t> scBufL = queSc.template AllocTensor<int64_t>();
        GlobalTensor<int64_t> gsGM;
        gsGM.SetGlobalBuffer((__gm__ int64_t*)global_step, 1);
        DataCopyPad(scBufL, gsGM[0], cpSc, {false, 0, 0, 0});
        PipeBarrier<PIPE_ALL>();
        globalStepVal = static_cast<float>(scBufL.GetValue(0));
        queSc.FreeTensor(scBufL);
    }
}

// === CopyIn + Compute for a single chunk ===
// Per-chunk global tensors are set up here with the absolute element offset
// (startIdx + ci*chunkSize); the original monolithic code set them up once with
// only startIdx and indexed with [ci*chunkSize]. Both address the identical GM
// region, only SetGlobalBuffer is invoked per-chunk instead of once.
template <typename T>
__aicore__ inline void CopyInAndCompute(
    LocalTensor<float>& buf0, LocalTensor<float>& buf1,
    LocalTensor<float>& buf2, LocalTensor<float>& buf3,
    TQue<QuePosition::VECIN, BUFFER_NUM>& queStage,
    GM_ADDR gAcc, GM_ADDR ggAcc, GM_ADDR grad,
    int64_t offset, uint32_t currentChunk,
    uint8_t l1IsZero, float l1T, float l2Tlr, float lrVal)
{
    // Set up global tensors for read
    GlobalTensor<T> gAccGM, ggAccGM, gradGM;
    gAccGM.SetGlobalBuffer((__gm__ T*)gAcc + offset, currentChunk);
    ggAccGM.SetGlobalBuffer((__gm__ T*)ggAcc + offset, currentChunk);
    gradGM.SetGlobalBuffer((__gm__ T*)grad + offset, currentChunk);

    // === CopyIn: GM -> UB ===
    if constexpr (std::is_same_v<T, float>) {
        DataCopyParams cpIn;
        cpIn.blockCount = 1;
        cpIn.blockLen = currentChunk * sizeof(float);
        cpIn.srcStride = 0;
        cpIn.dstStride = 0;

        DataCopyPad(buf0, gAccGM[0], cpIn, {false, 0, 0, 0});
        DataCopyPad(buf1, ggAccGM[0], cpIn, {false, 0, 0, 0});
        DataCopyPad(buf2, gradGM[0], cpIn, {false, 0, 0, 0});
    } else {
        DataCopyParams cpHalf;
        cpHalf.blockCount = 1;
        cpHalf.blockLen = currentChunk * sizeof(T);
        cpHalf.srcStride = 0;
        cpHalf.dstStride = 0;

        LocalTensor<T> stageBuf = queStage.template AllocTensor<T>();

        // Load g_acc (fp16/bf16) -> cast to buf0 (fp32)
        DataCopyPad(stageBuf, gAccGM[0], cpHalf, {false, 0, 0, 0});
        PipeBarrier<PIPE_ALL>();
        Cast(buf0, stageBuf, RoundMode::CAST_NONE, currentChunk);
        PipeBarrier<PIPE_ALL>();

        // Load gg_acc (fp16/bf16) -> cast to buf1 (fp32)
        DataCopyPad(stageBuf, ggAccGM[0], cpHalf, {false, 0, 0, 0});
        PipeBarrier<PIPE_ALL>();
        Cast(buf1, stageBuf, RoundMode::CAST_NONE, currentChunk);
        PipeBarrier<PIPE_ALL>();

        // Load grad (fp16/bf16) -> cast to buf2 (fp32)
        DataCopyPad(stageBuf, gradGM[0], cpHalf, {false, 0, 0, 0});
        PipeBarrier<PIPE_ALL>();
        Cast(buf2, stageBuf, RoundMode::CAST_NONE, currentChunk);
        PipeBarrier<PIPE_ALL>();

        queStage.FreeTensor(stageBuf);
    }

    PipeBarrier<PIPE_ALL>();

    // === Compute in fp32 ===
    // Step 1: Gradient accumulation
    Add(buf0, buf0, buf2, currentChunk);       // g_acc_out = g_acc + grad
    PipeBarrier<PIPE_ALL>();
    Mul(buf3, buf2, buf2, currentChunk);       // grad_sq = grad * grad
    PipeBarrier<PIPE_ALL>();
    Add(buf1, buf1, buf3, currentChunk);       // gg_acc_out = gg_acc + grad_sq
    PipeBarrier<PIPE_ALL>();

    // Step 2+3: Sparsity truncation + parameter update
    // NOTE (epsilon): No epsilon protection on the denominator.
    // denom = l2*T*lr + sqrt(gg_acc_out). If l2=0 AND gg_acc_out=0, denom=0.
    // This matches TensorFlow ApplyAdagradDA behavior (no epsilon).
    // Relies on gg_acc initial value > 0 (default 0.1 in TF framework).
    // See DESIGN.md §5.2 and spec.yaml numerical_stability notes.
    if (l1IsZero) {
        // l1 == 0: tmp_val = g_acc_out
        Muls(buf2, buf0, -lrVal, currentChunk);
        PipeBarrier<PIPE_ALL>();
        Sqrt(buf3, buf1, currentChunk);
        PipeBarrier<PIPE_ALL>();
        Adds(buf3, buf3, l2Tlr, currentChunk);
        PipeBarrier<PIPE_ALL>();
        Div(buf2, buf2, buf3, currentChunk);
    } else {
        // l1 > 0: Relu-based sign replacement
        Adds(buf2, buf0, -l1T, currentChunk);
        PipeBarrier<PIPE_ALL>();
        Relu(buf2, buf2, currentChunk);
        PipeBarrier<PIPE_ALL>();
        Muls(buf3, buf0, -1.0f, currentChunk);
        PipeBarrier<PIPE_ALL>();
        Adds(buf3, buf3, -l1T, currentChunk);
        PipeBarrier<PIPE_ALL>();
        Relu(buf3, buf3, currentChunk);
        PipeBarrier<PIPE_ALL>();
        Sub(buf2, buf2, buf3, currentChunk);
        PipeBarrier<PIPE_ALL>();

        Sqrt(buf3, buf1, currentChunk);
        PipeBarrier<PIPE_ALL>();
        Adds(buf3, buf3, l2Tlr, currentChunk);
        PipeBarrier<PIPE_ALL>();
        Muls(buf2, buf2, -lrVal, currentChunk);
        PipeBarrier<PIPE_ALL>();
        Div(buf2, buf2, buf3, currentChunk);
    }

    PipeBarrier<PIPE_ALL>();
}

// === CopyOut for a single chunk ===
// Writes results to the kernel output GM_ADDR params and dual-writes to the
// input GM_ADDR (in-place safety). Per-chunk global tensors are set up with the
// absolute element offset, identical to the original monolithic addressing.
template <typename T>
__aicore__ inline void CopyOut(
    LocalTensor<float>& buf0, LocalTensor<float>& buf1, LocalTensor<float>& buf2,
    TQue<QuePosition::VECIN, BUFFER_NUM>& queStage,
    GM_ADDR varOut, GM_ADDR gAccOut, GM_ADDR ggAccOut,
    GM_ADDR var, GM_ADDR gAcc, GM_ADDR ggAcc,
    int64_t offset, uint32_t currentChunk)
{
    // Output write paths (kernel output GM_ADDR params)
    GlobalTensor<T> varOutGM, gAccOutGM, ggAccOutGM;
    varOutGM.SetGlobalBuffer((__gm__ T*)varOut + offset, currentChunk);
    gAccOutGM.SetGlobalBuffer((__gm__ T*)gAccOut + offset, currentChunk);
    ggAccOutGM.SetGlobalBuffer((__gm__ T*)ggAccOut + offset, currentChunk);

    // DUAL-WRITE: Also write to input GM_ADDR.
    // The framework's in-place aliasing (OP_OUTPUT using Ref tensors) may not
    // reliably map all output GM_ADDR to the corresponding input GM_ADDR.
    // Empirically, var_out aliasing works but g_acc_out/gg_acc_out do not.
    // Dual-write ensures results reach the input addresses that TTK reads from.
    // This is safe because:
    // 1. TTK passes original host data to golden (host tensors are unaffected
    //    by NPU device memory writes)
    // 2. The input addresses are not read again after CopyIn (all computation
    //    uses UB buffers), so overwriting them is safe
    GlobalTensor<T> varInGM, gAccInGM, ggAccInGM;
    varInGM.SetGlobalBuffer((__gm__ T*)var + offset, currentChunk);
    gAccInGM.SetGlobalBuffer((__gm__ T*)gAcc + offset, currentChunk);
    ggAccInGM.SetGlobalBuffer((__gm__ T*)ggAcc + offset, currentChunk);

    // === CopyOut: UB -> GM ===
    if constexpr (std::is_same_v<T, float>) {
        DataCopyParams cpOut;
        cpOut.blockCount = 1;
        cpOut.blockLen = currentChunk * sizeof(float);
        cpOut.srcStride = 0;
        cpOut.dstStride = 0;

        DataCopyPad(varOutGM[0], buf2, cpOut);
        DataCopyPad(gAccOutGM[0], buf0, cpOut);
        DataCopyPad(ggAccOutGM[0], buf1, cpOut);
        // Dual-write to input addresses (in-place safety)
        DataCopyPad(varInGM[0], buf2, cpOut);
        DataCopyPad(gAccInGM[0], buf0, cpOut);
        DataCopyPad(ggAccInGM[0], buf1, cpOut);
        // Ensure MTE3 (CopyOut) completes before FreeTensor reclaims UB
        PipeBarrier<PIPE_ALL>();
    } else {
        DataCopyParams cpHalf;
        cpHalf.blockCount = 1;
        cpHalf.blockLen = currentChunk * sizeof(T);
        cpHalf.srcStride = 0;
        cpHalf.dstStride = 0;

        LocalTensor<T> stageBuf = queStage.template AllocTensor<T>();

        // Cast g_acc_out (fp32) -> stageBuf (fp16/bf16) -> GM
        PipeBarrier<PIPE_ALL>();
        Cast(stageBuf, buf0, RoundMode::CAST_ROUND, currentChunk);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(gAccOutGM[0], stageBuf, cpHalf);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(gAccInGM[0], stageBuf, cpHalf);
        PipeBarrier<PIPE_ALL>();

        // Cast gg_acc_out (fp32) -> stageBuf (fp16/bf16) -> GM
        Cast(stageBuf, buf1, RoundMode::CAST_ROUND, currentChunk);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(ggAccOutGM[0], stageBuf, cpHalf);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(ggAccInGM[0], stageBuf, cpHalf);
        PipeBarrier<PIPE_ALL>();

        // Cast var_out (fp32) -> stageBuf (fp16/bf16) -> GM
        Cast(stageBuf, buf2, RoundMode::CAST_ROUND, currentChunk);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(varOutGM[0], stageBuf, cpHalf);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(varInGM[0], stageBuf, cpHalf);
        PipeBarrier<PIPE_ALL>();

        queStage.FreeTensor(stageBuf);
    }
}

// Main scheduling entry: reads tiling, reads scalars, partitions across cores,
// allocates UB buffers and drives the per-chunk CopyInAndCompute / CopyOut loop.
template <typename T>
__aicore__ inline void RunAdagradDAD(
    GM_ADDR var, GM_ADDR gAcc, GM_ADDR ggAcc, GM_ADDR grad,
    GM_ADDR lr, GM_ADDR l1, GM_ADDR l2, GM_ADDR global_step,
    GM_ADDR varOut, GM_ADDR gAccOut, GM_ADDR ggAccOut,
    const ApplyAdagradDADTilingData* tilingData)
{
    uint32_t totalElements = tilingData->totalElements;
    uint32_t chunkSize = tilingData->chunkSize;
    uint8_t gsDtype = tilingData->globalStepDtype;  // 0=int32, 1=int64

    TPipe pipe;
    float lrVal = 0.0f, l1Val = 0.0f, l2Val = 0.0f, globalStepVal = 0.0f;
    ReadScalarsFromGM<T>(pipe, lr, l1, l2, global_step, gsDtype, lrVal, l1Val, l2Val, globalStepVal);

    // Compute derived scalar values
    uint8_t l1IsZero = (l1Val == 0.0f) ? 1 : 0;
    float l1T = (l1IsZero) ? 0.0f : (l1Val * globalStepVal);
    float l2Tlr = l2Val * globalStepVal * lrVal;

    int64_t coreCount = static_cast<int64_t>(GetBlockNum());
    int64_t coreIdx = static_cast<int64_t>(GetBlockIdx());
    int64_t elementsPerCore = (static_cast<int64_t>(totalElements) + coreCount - 1) / coreCount;
    int64_t startIdx = coreIdx * elementsPerCore;
    int64_t remainderLength = static_cast<int64_t>(totalElements) - startIdx;
    int64_t blockLength = (remainderLength > elementsPerCore) ? elementsPerCore : remainderLength;
    if (startIdx >= static_cast<int64_t>(totalElements)) return;

    // Allocate UB buffers for main computation
    TQue<QuePosition::VECIN, BUFFER_NUM> que0, que1, que2, que3, queStage;
    pipe.InitBuffer(que0, BUFFER_NUM, chunkSize * sizeof(float));
    pipe.InitBuffer(que1, BUFFER_NUM, chunkSize * sizeof(float));
    pipe.InitBuffer(que2, BUFFER_NUM, chunkSize * sizeof(float));
    pipe.InitBuffer(que3, BUFFER_NUM, chunkSize * sizeof(float));
    if constexpr (!std::is_same_v<T, float>) {
        pipe.InitBuffer(queStage, BUFFER_NUM, chunkSize * sizeof(T));
    }

    // Chunk loop
    int64_t loopCount = (blockLength + static_cast<int64_t>(chunkSize) - 1) / static_cast<int64_t>(chunkSize);
    for (int64_t ci = 0; ci < loopCount; ci++) {
        uint32_t currentChunk = static_cast<uint32_t>(
            (ci == (loopCount - 1)) ? (blockLength - static_cast<int64_t>(chunkSize) * ci) : chunkSize);
        int64_t offset = startIdx + static_cast<int64_t>(chunkSize) * ci;

        LocalTensor<float> buf0 = que0.template AllocTensor<float>();
        LocalTensor<float> buf1 = que1.template AllocTensor<float>();
        LocalTensor<float> buf2 = que2.template AllocTensor<float>();
        LocalTensor<float> buf3 = que3.template AllocTensor<float>();

        CopyInAndCompute<T>(buf0, buf1, buf2, buf3, queStage, gAcc, ggAcc, grad,
                            offset, currentChunk, l1IsZero, l1T, l2Tlr, lrVal);
        CopyOut<T>(buf0, buf1, buf2, queStage, varOut, gAccOut, ggAccOut,
                   var, gAcc, ggAcc, offset, currentChunk);

        que0.FreeTensor(buf0);
        que1.FreeTensor(buf1);
        que2.FreeTensor(buf2);
        que3.FreeTensor(buf3);
    }
}

template <typename D_T_VAR>
__global__ __aicore__ void apply_adagrad_dad(
    GM_ADDR var,
    GM_ADDR gradient_accumulator,
    GM_ADDR gradient_squared_accumulator,
    GM_ADDR grad,
    GM_ADDR lr,
    GM_ADDR l1,
    GM_ADDR l2,
    GM_ADDR global_step,
    GM_ADDR var_out,
    GM_ADDR gradient_accumulator_out,
    GM_ADDR gradient_squared_accumulator_out,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ApplyAdagradDADTilingData);
    GET_TILING_DATA_WITH_STRUCT(ApplyAdagradDADTilingData, tilingData, tiling);

    RunAdagradDAD<D_T_VAR>(var, gradient_accumulator, gradient_squared_accumulator, grad,
                           lr, l1, l2, global_step,
                           var_out, gradient_accumulator_out, gradient_squared_accumulator_out,
                           &tilingData);
}
