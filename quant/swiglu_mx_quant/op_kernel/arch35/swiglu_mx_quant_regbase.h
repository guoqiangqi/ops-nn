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
 * \file swiglu_mx_quant_regbase.h
 * \brief Regbase implementation for SwiGLU + MX quantization (activate_dim=-1, axis=-1)
 */

#ifndef SWIGLU_MX_QUANT_REGBASE_H
#define SWIGLU_MX_QUANT_REGBASE_H

#include "swiglu_mx_quant_common.h"
#include "kernel_operator.h"

namespace SwigluMxQuant {

// Regbase class for SwiGLU + MX Quantization
// T: Input data type (half, bfloat16_t)
// ComputeT: Computation data type (float)
// QuantT: Quantized output type (fp8_e4m3fn_t, fp8_e5m2_t, etc.)
// IsTailAxis: Whether axis is the last axis (true for axis=-1)
template <typename T, typename ComputeT, typename QuantT, bool IsTailAxis>
class SwigluMxQuantRegbase {
public:
    __aicore__ inline SwigluMxQuantRegbase() = default;
    __aicore__ inline ~SwigluMxQuantRegbase() = default;

    __aicore__ inline void Init(GM_ADDR x_gm, GM_ADDR group_index_gm, GM_ADDR y_gm, GM_ADDR mxscale_gm,
                                GM_ADDR workspace_gm, const SwigluMxQuantTilingData* tiling,
                                AscendC::TPipe* pipe)
    {
        x_gm_.SetGlobalBuffer((__gm__ T*)x_gm);
        group_index_gm_.SetGlobalBuffer((__gm__ int32_t*)group_index_gm);  // Reserved for future use
        y_gm_.SetGlobalBuffer((__gm__ QuantT*)y_gm);
        mxscale_gm_.SetGlobalBuffer((__gm__ float*)mxscale_gm);
        tiling_ = tiling;
        pipe_ = pipe;

        // Initialize pipe buffers
        pipe_->InitBuffer(in_queue_x_, 1, tiling_->get_maxBasicNumUbDimY() * tiling_->get_maxBasicNumUbDimX() * BASIC_X * 2 * sizeof(T));
        pipe_->InitBuffer(out_queue_y_, 1, tiling_->get_maxBasicNumUbDimY() * tiling_->get_maxBasicNumUbDimX() * BASIC_X * sizeof(QuantT));
        pipe_->InitBuffer(out_queue_mxscale_, 1, tiling_->get_maxBasicNumUbDimY() * tiling_->get_maxBasicNumUbDimX() * BASIC_X / BLOCK_SIZE * sizeof(float));

        // Initialize tmp buffers according to new UB allocation scheme
        // group_reserve: 32 bytes (fixed size, pre-reserved for future group input)
        // TODO: group input is reserved for future use, currently not processed
        pipe_->InitBuffer(group_reserve_queue_, 1, 32);

        // reciprocal_scale: 8 × sizeof(half) = 16 bytes (8 quantization blocks, stored as FP16)
        pipe_->InitBuffer(reciprocal_scale_queue_, 1, 8 * sizeof(half));

        // max_exp: 8 × sizeof(int16_t) = 16 bytes (max exponent for OCP algorithm)
        pipe_->InitBuffer(max_exp_queue_, 1, 8 * sizeof(int16_t));
    }

    __aicore__ inline void Process()
    {
        int64_t total_elements = tiling_->get_inputDimX() * tiling_->get_inputDimY() * 2;
        int64_t processed = 0;

        // while (processed < total_elements) {
        //     // Calculate how many elements to process this iteration
        //     int64_t basic_per_iter = tiling_->get_maxBasicNumUbDimY() * tiling_->get_maxBasicNumUbDimX() * BASIC_X * 2;
        //     int64_t elements_this_iter = std::min(basic_per_iter, total_elements - processed);

        //     CopyIn(processed, elements_this_iter);
        //     Compute(elements_this_iter);
        //     CopyOut(processed, elements_this_iter);

        //     processed += elements_this_iter;
        // }
        return;
    }

private:
    __aicore__ inline void CopyIn(int64_t offset, int64_t count)
    {
        LocalTensor<T> x_local = in_queue_x_.AllocTensor<T>();
        DataCopy(x_local, x_gm_[offset], count);
        in_queue_x_.EnQue(x_local);
    }

    __aicore__ inline void Compute(int64_t count)
    {
        LocalTensor<T> x_local = in_queue_x_.DeQue<T>();
        LocalTensor<QuantT> y_local = out_queue_y_.AllocTensor<QuantT>();
        LocalTensor<float> mxscale_local = out_queue_mxscale_.AllocTensor<float>();
        LocalTensor<half> reciprocal_scale_local = reciprocal_scale_queue_.AllocTensor<half>();
        LocalTensor<int16_t> max_exp_local = max_exp_queue_.AllocTensor<int16_t>();

        // Allocate intermediate buffer for SwiGLU output (FP16, not FP32)
        LocalTensor<T> act_local = pipe_->AllocTensor<T>();
        act_local.SetAlignedBuffer(count / 2);

        // Split input into gate and hidden (half each along activate_dim=-1)
        // Use pointer arithmetic on raw pointers instead of LocalTensor[]
        __ubuf__ T* x_addr = (__ubuf__ T*)x_local.GetPhyAddr();
        __ubuf__ T* gate_addr = x_addr;
        __ubuf__ T* hidden_addr = x_addr + count / 2;
        __ubuf__ T* act_addr = (__ubuf__ T*)act_local.GetPhyAddr();

        // Step 1: Compute SwiGLU activation
        ComputeSwigluKernel(gate_addr, hidden_addr, act_addr, count / 2);

        // Step 2: Quantize the result
        int64_t output_count = count / 2;
        QuantizeCompute(act_local, y_local, mxscale_local, reciprocal_scale_local, max_exp_local, output_count);

        // Free intermediate buffer
        pipe_->FreeTensor(act_local);

        out_queue_y_.EnQue<QuantT>(y_local);
        out_queue_mxscale_.EnQue<float>(mxscale_local);
        max_exp_queue_.FreeTensor(max_exp_local);
        reciprocal_scale_queue_.FreeTensor(reciprocal_scale_local);

        in_queue_x_.FreeTensor(x_local);
    }

    __aicore__ inline void ComputeSwiglu(LocalTensor<T> gate, LocalTensor<T> hidden,
                                         LocalTensor<T> out, int64_t count)
    {
        // Call the kernel implementation defined in common.h
        ComputeSwigluKernel<T>(gate.GetDataPtr(), hidden.GetDataPtr(), out.GetDataPtr(), count);
    }

    __aicore__ inline void QuantizeCompute(LocalTensor<T> input, LocalTensor<QuantT> output,
                                          LocalTensor<float> mxscale, LocalTensor<half> reciprocal_scale,
                                          LocalTensor<int16_t> max_exp,
                                          int64_t axisSize)
    {
        // Get round mode from tiling
        AscendC::RoundMode roundMode = GetRoundMode(tiling_->get_roundMode());

        // Get scale algorithm from tiling
        uint32_t scaleAlg = tiling_->get_scaleAlg();

        // Branch based on scale algorithm
        // scaleAlg: 0 = OCP/cuBLAS (not implemented yet), 1 = Max Only (default)
        if (scaleAlg == 0) {
            // OCP/cuBLAS algorithm (placeholder - not implemented)
            ComputeMxQuantKernelOCP<T, QuantT, roundMode>(
                input.GetDataPtr(),
                output.GetDataPtr(),
                mxscale.GetDataPtr(),
                reciprocal_scale.GetDataPtr(),
                axisSize,
                tiling_->get_blockSize()
            );
        } else {
            // Max Only algorithm (current implementation)
            ComputeMxQuantKernelMax<T, QuantT, roundMode>(
                input.GetDataPtr(),
                output.GetDataPtr(),
                mxscale.GetDataPtr(),
                reciprocal_scale.GetDataPtr(),
                axisSize,
                tiling_->get_blockSize()
            );
        }
    }

    __aicore__ inline void CopyOut(int64_t offset, int64_t count)
    {
        LocalTensor<QuantT> y_local = out_queue_y_.DeQue<QuantT>();
        LocalTensor<float> mxscale_local = out_queue_mxscale_.DeQue<float>();

        // Copy output y
        int64_t output_offset = offset / 2;  // SwiGLU halves the dimension
        DataCopy(y_gm_[output_offset], y_local, count / 2);

        // Copy output mxscale
        int64_t mxscale_offset = offset / 2 / BLOCK_SIZE;
        int64_t mxscale_count = (count / 2 + BLOCK_SIZE - 1) / BLOCK_SIZE;
        DataCopy(mxscale_gm_[mxscale_offset], mxscale_local, mxscale_count);

        out_queue_y_.FreeTensor(y_local);
        out_queue_mxscale_.FreeTensor(mxscale_local);
    }

private:
    GlobalTensor<T> x_gm_;
    GlobalTensor<int32_t> group_index_gm_;  // Reserved for future use
    GlobalTensor<QuantT> y_gm_;
    GlobalTensor<float> mxscale_gm_;
    const SwigluMxQuantTilingData* tiling_;
    AscendC::TPipe* pipe_;

    AscendC::TQue<AscendC::QuePosition::VECIN, 1> in_queue_x_;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> out_queue_y_;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> out_queue_mxscale_;

    // Tmp buffers for UB allocation
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> group_reserve_queue_;   // 32 bytes, reserved for future inputs
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> reciprocal_scale_queue_; // 8 × half (FP16), reciprocal of scale
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> max_exp_queue_;         // 8 × int16_t, max exponent for OCP
};

} // namespace SwigluMxQuant
#endif // SWIGLU_MX_QUANT_REGBASE_H
