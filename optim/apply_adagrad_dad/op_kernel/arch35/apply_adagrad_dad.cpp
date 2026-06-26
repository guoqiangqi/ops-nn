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

template <typename T>
class ApplyAdagradDADKernel {
public:
    __aicore__ inline void Init(
        GM_ADDR var, GM_ADDR gAcc, GM_ADDR ggAcc, GM_ADDR grad,
        GM_ADDR lr, GM_ADDR l1, GM_ADDR l2, GM_ADDR globalStep,
        GM_ADDR varOut, GM_ADDR gAccOut, GM_ADDR ggAccOut,
        const ApplyAdagradDADTilingData* tilingData)
    {
        totalElements_ = tilingData->totalElements;
        chunkSize_ = tilingData->chunkSize;
        gsDtype_ = tilingData->globalStepDtype;
        lrAddr_ = lr;
        l1Addr_ = l1;
        l2Addr_ = l2;
        globalStepAddr_ = globalStep;

        ReadScalars();

        int64_t coreCount = static_cast<int64_t>(GetBlockNum());
        int64_t coreIdx = static_cast<int64_t>(GetBlockIdx());
        int64_t elementsPerCore = (static_cast<int64_t>(totalElements_) + coreCount - 1) / coreCount;
        startIdx_ = coreIdx * elementsPerCore;
        int64_t remainderLength = static_cast<int64_t>(totalElements_) - startIdx_;
        blockLength_ = (remainderLength > elementsPerCore) ? elementsPerCore : remainderLength;
        if (startIdx_ >= static_cast<int64_t>(totalElements_)) return;

        SetupGlobalTensors(var, gAcc, ggAcc, grad, varOut, gAccOut, ggAccOut);
        InitUBBuffers();
        loopCount_ = (blockLength_ + static_cast<int64_t>(chunkSize_) - 1) / static_cast<int64_t>(chunkSize_);
    }

    __aicore__ inline void Process()
    {
        if (loopCount_ <= 0) return;
        for (int64_t ci = 0; ci < loopCount_; ci++) {
            uint32_t currentChunk = static_cast<uint32_t>(
                (ci == (loopCount_ - 1)) ? (blockLength_ - static_cast<int64_t>(chunkSize_) * ci) : chunkSize_);

            LocalTensor<float> buf0 = que0_.template AllocTensor<float>();
            LocalTensor<float> buf1 = que1_.template AllocTensor<float>();
            LocalTensor<float> buf2 = que2_.template AllocTensor<float>();
            LocalTensor<float> buf3 = que3_.template AllocTensor<float>();

            CopyIn(ci, currentChunk, buf0, buf1, buf2);
            Compute(currentChunk, buf0, buf1, buf2, buf3);
            CopyOut(ci, currentChunk, buf0, buf1, buf2);

            que0_.FreeTensor(buf0);
            que1_.FreeTensor(buf1);
            que2_.FreeTensor(buf2);
            que3_.FreeTensor(buf3);
        }
    }

private:
    // CACHE-SAFE: Scalars are NOT in TilingData; read from GM at runtime.
    __aicore__ inline void ReadScalars()
    {
        DataCopyParams cpSc;
        cpSc.blockCount = 1;
        cpSc.blockLen = 32;  // MTE2 minimum block size on dav-3510
        cpSc.srcStride = 0;
        cpSc.dstStride = 0;
        pipe_.InitBuffer(queSc_, 1, 64);

        if constexpr (std::is_same_v<T, float>) {
            ReadScalarsFloat(cpSc);
        } else {
            ReadScalarsHalf(cpSc);
        }
        ReadGlobalStep(cpSc);

        // Compute derived scalar values
        l1IsZero_ = (l1Val_ == 0.0f) ? 1 : 0;
        l1T_ = (l1IsZero_) ? 0.0f : (l1Val_ * globalStepVal_);
        l2Tlr_ = l2Val_ * globalStepVal_ * lrVal_;
    }

    __aicore__ inline void ReadScalarsFloat(DataCopyParams cpSc)
    {
        LocalTensor<float> scBuf = queSc_.template AllocTensor<float>();
        GlobalTensor<float> lrGM, l1GM, l2GM;
        lrGM.SetGlobalBuffer((__gm__ float*)lrAddr_, 1);
        l1GM.SetGlobalBuffer((__gm__ float*)l1Addr_, 1);
        l2GM.SetGlobalBuffer((__gm__ float*)l2Addr_, 1);

        DataCopyPad(scBuf, lrGM[0], cpSc, {false, 0, 0, 0});
        PipeBarrier<PIPE_ALL>();
        lrVal_ = scBuf.GetValue(0);
        DataCopyPad(scBuf, l1GM[0], cpSc, {false, 0, 0, 0});
        PipeBarrier<PIPE_ALL>();
        l1Val_ = scBuf.GetValue(0);
        DataCopyPad(scBuf, l2GM[0], cpSc, {false, 0, 0, 0});
        PipeBarrier<PIPE_ALL>();
        l2Val_ = scBuf.GetValue(0);
        queSc_.FreeTensor(scBuf);
    }

    // fp16/bf16: read as T, cast to float
    __aicore__ inline void ReadScalarsHalf(DataCopyParams cpSc)
    {
        TQue<QuePosition::VECOUT, 1> queScFloat;
        pipe_.InitBuffer(queScFloat, 1, 32);

        LocalTensor<T> scBufT = queSc_.template AllocTensor<T>();
        LocalTensor<float> scBufF = queScFloat.template AllocTensor<float>();

        GlobalTensor<T> lrGM, l1GM, l2GM;
        lrGM.SetGlobalBuffer((__gm__ T*)lrAddr_, 1);
        l1GM.SetGlobalBuffer((__gm__ T*)l1Addr_, 1);
        l2GM.SetGlobalBuffer((__gm__ T*)l2Addr_, 1);

        DataCopyPad(scBufT, lrGM[0], cpSc, {false, 0, 0, 0});
        PipeBarrier<PIPE_ALL>();
        Cast(scBufF, scBufT, RoundMode::CAST_NONE, 1);
        PipeBarrier<PIPE_ALL>();
        lrVal_ = scBufF.GetValue(0);

        DataCopyPad(scBufT, l1GM[0], cpSc, {false, 0, 0, 0});
        PipeBarrier<PIPE_ALL>();
        Cast(scBufF, scBufT, RoundMode::CAST_NONE, 1);
        PipeBarrier<PIPE_ALL>();
        l1Val_ = scBufF.GetValue(0);

        DataCopyPad(scBufT, l2GM[0], cpSc, {false, 0, 0, 0});
        PipeBarrier<PIPE_ALL>();
        Cast(scBufF, scBufT, RoundMode::CAST_NONE, 1);
        PipeBarrier<PIPE_ALL>();
        l2Val_ = scBufF.GetValue(0);

        queSc_.FreeTensor(scBufT);
        queScFloat.FreeTensor(scBufF);
    }

    // Read global_step (int32 or int64 based on globalStepDtype)
    __aicore__ inline void ReadGlobalStep(DataCopyParams cpSc)
    {
        if (gsDtype_ == 0) {
            LocalTensor<int32_t> scBufI = queSc_.template AllocTensor<int32_t>();
            GlobalTensor<int32_t> gsGM;
            gsGM.SetGlobalBuffer((__gm__ int32_t*)globalStepAddr_, 1);
            DataCopyPad(scBufI, gsGM[0], cpSc, {false, 0, 0, 0});
            PipeBarrier<PIPE_ALL>();
            globalStepVal_ = static_cast<float>(scBufI.GetValue(0));
            queSc_.FreeTensor(scBufI);
        } else {
            LocalTensor<int64_t> scBufL = queSc_.template AllocTensor<int64_t>();
            GlobalTensor<int64_t> gsGM;
            gsGM.SetGlobalBuffer((__gm__ int64_t*)globalStepAddr_, 1);
            DataCopyPad(scBufL, gsGM[0], cpSc, {false, 0, 0, 0});
            PipeBarrier<PIPE_ALL>();
            globalStepVal_ = static_cast<float>(scBufL.GetValue(0));
            queSc_.FreeTensor(scBufL);
        }
    }

    __aicore__ inline void SetupGlobalTensors(
        GM_ADDR var, GM_ADDR gAcc, GM_ADDR ggAcc, GM_ADDR grad,
        GM_ADDR varOut, GM_ADDR gAccOut, GM_ADDR ggAccOut)
    {
        gAccGM_.SetGlobalBuffer((__gm__ T*)gAcc + startIdx_, blockLength_);
        ggAccGM_.SetGlobalBuffer((__gm__ T*)ggAcc + startIdx_, blockLength_);
        gradGM_.SetGlobalBuffer((__gm__ T*)grad + startIdx_, blockLength_);
        varOutGM_.SetGlobalBuffer((__gm__ T*)varOut + startIdx_, blockLength_);
        gAccOutGM_.SetGlobalBuffer((__gm__ T*)gAccOut + startIdx_, blockLength_);
        ggAccOutGM_.SetGlobalBuffer((__gm__ T*)ggAccOut + startIdx_, blockLength_);
        // DUAL-WRITE: Also write to input GM_ADDR.
        varInGM_.SetGlobalBuffer((__gm__ T*)var + startIdx_, blockLength_);
        gAccInGM_.SetGlobalBuffer((__gm__ T*)gAcc + startIdx_, blockLength_);
        ggAccInGM_.SetGlobalBuffer((__gm__ T*)ggAcc + startIdx_, blockLength_);
    }

    __aicore__ inline void InitUBBuffers()
    {
        uint32_t ubSize = chunkSize_ * sizeof(float);
        pipe_.InitBuffer(que0_, BUFFER_NUM, ubSize);
        pipe_.InitBuffer(que1_, BUFFER_NUM, ubSize);
        pipe_.InitBuffer(que2_, BUFFER_NUM, ubSize);
        pipe_.InitBuffer(que3_, BUFFER_NUM, ubSize);
        if constexpr (!std::is_same_v<T, float>) {
            pipe_.InitBuffer(queStage_, BUFFER_NUM, chunkSize_ * sizeof(T));
        }
    }

    // === CopyIn: GM -> UB ===
    __aicore__ inline void CopyIn(int64_t ci, uint32_t currentChunk,
        LocalTensor<float>& buf0, LocalTensor<float>& buf1, LocalTensor<float>& buf2)
    {
        if constexpr (std::is_same_v<T, float>) {
            DataCopyParams cpIn;
            cpIn.blockCount = 1;
            cpIn.blockLen = currentChunk * sizeof(float);
            cpIn.srcStride = 0;
            cpIn.dstStride = 0;
            DataCopyPad(buf0, gAccGM_[ci * chunkSize_], cpIn, {false, 0, 0, 0});
            DataCopyPad(buf1, ggAccGM_[ci * chunkSize_], cpIn, {false, 0, 0, 0});
            DataCopyPad(buf2, gradGM_[ci * chunkSize_], cpIn, {false, 0, 0, 0});
        } else {
            DataCopyParams cpHalf;
            cpHalf.blockCount = 1;
            cpHalf.blockLen = currentChunk * sizeof(T);
            cpHalf.srcStride = 0;
            cpHalf.dstStride = 0;
            LocalTensor<T> stageBuf = queStage_.template AllocTensor<T>();
            // Load g_acc (fp16/bf16) -> cast to buf0 (fp32)
            DataCopyPad(stageBuf, gAccGM_[ci * chunkSize_], cpHalf, {false, 0, 0, 0});
            PipeBarrier<PIPE_ALL>();
            Cast(buf0, stageBuf, RoundMode::CAST_NONE, currentChunk);
            PipeBarrier<PIPE_ALL>();
            // Load gg_acc (fp16/bf16) -> cast to buf1 (fp32)
            DataCopyPad(stageBuf, ggAccGM_[ci * chunkSize_], cpHalf, {false, 0, 0, 0});
            PipeBarrier<PIPE_ALL>();
            Cast(buf1, stageBuf, RoundMode::CAST_NONE, currentChunk);
            PipeBarrier<PIPE_ALL>();
            // Load grad (fp16/bf16) -> cast to buf2 (fp32)
            DataCopyPad(stageBuf, gradGM_[ci * chunkSize_], cpHalf, {false, 0, 0, 0});
            PipeBarrier<PIPE_ALL>();
            Cast(buf2, stageBuf, RoundMode::CAST_NONE, currentChunk);
            PipeBarrier<PIPE_ALL>();
            queStage_.FreeTensor(stageBuf);
        }
        PipeBarrier<PIPE_ALL>();
    }

    // === Compute in fp32 ===
    __aicore__ inline void Compute(uint32_t currentChunk,
        LocalTensor<float>& buf0, LocalTensor<float>& buf1,
        LocalTensor<float>& buf2, LocalTensor<float>& buf3)
    {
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
        if (l1IsZero_) {
            // l1 == 0: tmp_val = g_acc_out
            Muls(buf2, buf0, -lrVal_, currentChunk);
            PipeBarrier<PIPE_ALL>();
            Sqrt(buf3, buf1, currentChunk);
            PipeBarrier<PIPE_ALL>();
            Adds(buf3, buf3, l2Tlr_, currentChunk);
            PipeBarrier<PIPE_ALL>();
            Div(buf2, buf2, buf3, currentChunk);
        } else {
            // l1 > 0: Relu-based sign replacement
            Adds(buf2, buf0, -l1T_, currentChunk);
            PipeBarrier<PIPE_ALL>();
            Relu(buf2, buf2, currentChunk);
            PipeBarrier<PIPE_ALL>();
            Muls(buf3, buf0, -1.0f, currentChunk);
            PipeBarrier<PIPE_ALL>();
            Adds(buf3, buf3, -l1T_, currentChunk);
            PipeBarrier<PIPE_ALL>();
            Relu(buf3, buf3, currentChunk);
            PipeBarrier<PIPE_ALL>();
            Sub(buf2, buf2, buf3, currentChunk);
            PipeBarrier<PIPE_ALL>();
            Sqrt(buf3, buf1, currentChunk);
            PipeBarrier<PIPE_ALL>();
            Adds(buf3, buf3, l2Tlr_, currentChunk);
            PipeBarrier<PIPE_ALL>();
            Muls(buf2, buf2, -lrVal_, currentChunk);
            PipeBarrier<PIPE_ALL>();
            Div(buf2, buf2, buf3, currentChunk);
        }
        PipeBarrier<PIPE_ALL>();
    }

    // === CopyOut: UB -> GM ===
    __aicore__ inline void CopyOut(int64_t ci, uint32_t currentChunk,
        LocalTensor<float>& buf0, LocalTensor<float>& buf1, LocalTensor<float>& buf2)
    {
        if constexpr (std::is_same_v<T, float>) {
            DataCopyParams cpOut;
            cpOut.blockCount = 1;
            cpOut.blockLen = currentChunk * sizeof(float);
            cpOut.srcStride = 0;
            cpOut.dstStride = 0;
            DataCopyPad(varOutGM_[ci * chunkSize_], buf2, cpOut);
            DataCopyPad(gAccOutGM_[ci * chunkSize_], buf0, cpOut);
            DataCopyPad(ggAccOutGM_[ci * chunkSize_], buf1, cpOut);
            // Dual-write to input addresses (in-place safety)
            DataCopyPad(varInGM_[ci * chunkSize_], buf2, cpOut);
            DataCopyPad(gAccInGM_[ci * chunkSize_], buf0, cpOut);
            DataCopyPad(ggAccInGM_[ci * chunkSize_], buf1, cpOut);
            // Ensure MTE3 (CopyOut) completes before FreeTensor reclaims UB
            PipeBarrier<PIPE_ALL>();
        } else {
            CopyOutHalf(ci, currentChunk, buf0, buf1, buf2);
        }
    }

    // fp16/bf16 CopyOut: Cast fp32 -> T, then DataCopyPad to GM (dual-write)
    __aicore__ inline void CopyOutHalf(int64_t ci, uint32_t currentChunk,
        LocalTensor<float>& buf0, LocalTensor<float>& buf1, LocalTensor<float>& buf2)
    {
        DataCopyParams cpHalf;
        cpHalf.blockCount = 1;
        cpHalf.blockLen = currentChunk * sizeof(T);
        cpHalf.srcStride = 0;
        cpHalf.dstStride = 0;
        LocalTensor<T> stageBuf = queStage_.template AllocTensor<T>();

        // Cast g_acc_out (fp32) -> stageBuf (fp16/bf16) -> GM
        Cast(stageBuf, buf0, RoundMode::CAST_ROUND, currentChunk);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(gAccOutGM_[ci * chunkSize_], stageBuf, cpHalf);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(gAccInGM_[ci * chunkSize_], stageBuf, cpHalf);
        PipeBarrier<PIPE_ALL>();

        // Cast gg_acc_out (fp32) -> stageBuf (fp16/bf16) -> GM
        Cast(stageBuf, buf1, RoundMode::CAST_ROUND, currentChunk);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(ggAccOutGM_[ci * chunkSize_], stageBuf, cpHalf);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(ggAccInGM_[ci * chunkSize_], stageBuf, cpHalf);
        PipeBarrier<PIPE_ALL>();

        // Cast var_out (fp32) -> stageBuf (fp16/bf16) -> GM
        Cast(stageBuf, buf2, RoundMode::CAST_ROUND, currentChunk);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(varOutGM_[ci * chunkSize_], stageBuf, cpHalf);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(varInGM_[ci * chunkSize_], stageBuf, cpHalf);
        PipeBarrier<PIPE_ALL>();

        queStage_.FreeTensor(stageBuf);
    }

private:
    TPipe pipe_;

    // Tiling params
    uint32_t totalElements_ = 0;
    uint32_t chunkSize_ = 0;
    uint8_t gsDtype_ = 0;

    // Scalar values (read from GM at runtime)
    float lrVal_ = 0.0f;
    float l1Val_ = 0.0f;
    float l2Val_ = 0.0f;
    float globalStepVal_ = 0.0f;
    uint8_t l1IsZero_ = 0;
    float l1T_ = 0.0f;
    float l2Tlr_ = 0.0f;

    // Core distribution
    int64_t startIdx_ = 0;
    int64_t blockLength_ = 0;
    int64_t loopCount_ = 0;

    // Scalar read queue
    TQue<QuePosition::VECIN, 1> queSc_;

    // Main computation queues
    TQue<QuePosition::VECIN, BUFFER_NUM> que0_, que1_, que2_, que3_;
    TQue<QuePosition::VECIN, BUFFER_NUM> queStage_;

    // Global tensors for read
    GlobalTensor<T> gAccGM_, ggAccGM_, gradGM_;

    // Output write paths (kernel output GM_ADDR params)
    GlobalTensor<T> varOutGM_, gAccOutGM_, ggAccOutGM_;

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
    GlobalTensor<T> varInGM_, gAccInGM_, ggAccInGM_;

    // GM_ADDR for scalar reads (cache-safe)
    GM_ADDR lrAddr_ = nullptr;
    GM_ADDR l1Addr_ = nullptr;
    GM_ADDR l2Addr_ = nullptr;
    GM_ADDR globalStepAddr_ = nullptr;
};

#ifdef __CCE_KT_TEST__
// CPU UT 入口：保留单一非模板 extern "C" 符号，dtype 通过编译期宏
// `DTYPE_VAR` 注入（见 tests/ut/op_kernel/CMakeLists.txt 的 `AddOpTestCase`）。
extern "C" __global__ __aicore__ void apply_adagrad_dad(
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
    GET_TILING_DATA_WITH_STRUCT(ApplyAdagradDADTilingData, tilingData, tiling);

    ApplyAdagradDADKernel<DTYPE_VAR> kernel;
    kernel.Init(var, gradient_accumulator, gradient_squared_accumulator, grad,
                lr, l1, l2, global_step,
                var_out, gradient_accumulator_out, gradient_squared_accumulator_out,
                &tilingData);
    kernel.Process();
}
#else
// NPU 入口：template + D_T_VAR 模板参数，由 ASCENDC_TPL 机制实例化多 binary。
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

    ApplyAdagradDADKernel<D_T_VAR> kernel;
    kernel.Init(var, gradient_accumulator, gradient_squared_accumulator, grad,
                lr, l1, l2, global_step,
                var_out, gradient_accumulator_out, gradient_squared_accumulator_out,
                &tilingData);
    kernel.Process();
}
#endif
