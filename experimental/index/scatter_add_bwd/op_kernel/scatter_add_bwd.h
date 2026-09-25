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
 * \file scatter_add_bwd.h
 * \brief
 */
#ifndef _SCATTER_ADD_BWD_H_
#define _SCATTER_ADD_BWD_H_

#include "kernel_operator.h"

using namespace AscendC;

namespace ScatterAddBwdKernel {

template <typename DataType>
class ScatterAddBwd {
public:
    template <typename TilingDataType>
    __aicore__ ScatterAddBwd(const TilingDataType& tiling, GM_ADDR y_grad, GM_ADDR x, GM_ADDR s, GM_ADDR indices,
                             GM_ADDR x_grad, GM_ADDR s_grad, GM_ADDR workspace)
    {
        // Init tiling fields
        rows_per_core_ = tiling.rowsPerCore;
        total_rows_ = tiling.totalRows;
        hidden_state_ = tiling.hiddenState;
        align_hidden_state_ = tiling.alignHiddenState;
        use_core_num_ = tiling.usedCoreNum;

        // init global tensor
        y_grad_gm_.SetGlobalBuffer((__gm__ DataType*)(y_grad));
        x_gm_.SetGlobalBuffer((__gm__ DataType*)(x));
        s_gm_.SetGlobalBuffer((__gm__ DataType*)(s));
        indices_gm_.SetGlobalBuffer((__gm__ int32_t*)(indices));
        x_grad_gm_.SetGlobalBuffer((__gm__ DataType*)x_grad);
        s_grad_gm_.SetGlobalBuffer((__gm__ DataType*)(s_grad));

        // init ub
        pipe_.InitBuffer(y_grad_buf_, sizeof(DataType) * align_hidden_state_);
        pipe_.InitBuffer(x_buf_, sizeof(DataType) * align_hidden_state_);
        pipe_.InitBuffer(y_grad_fp32_buf_, sizeof(float) * align_hidden_state_);
        pipe_.InitBuffer(x_fp32_buf_, sizeof(float) * align_hidden_state_);
        pipe_.InitBuffer(x_grad_fp32_buf_, sizeof(float) * align_hidden_state_);
        pipe_.InitBuffer(s_grad_fp32_buf_, sizeof(float) * align_hidden_state_);
        pipe_.InitBuffer(x_grad_buf_, sizeof(DataType) * align_hidden_state_);
        pipe_.InitBuffer(s_grad_buf_, sizeof(DataType) * align_hidden_state_);
        pipe_.InitBuffer(work_local_buf_, 32);
    }

    __aicore__ void ProcessTask(int32_t start_row, int32_t end_row)
    {
        // process [start_row, end_row)
        if (start_row >= end_row) {
            return;
        }

        for (int32_t i = start_row; i < end_row; ++i) {
            if (i > start_row) {
                WaitFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
            }

            const auto x_idx = i;
            const auto s_idx = x_idx;
            const auto y_idx = indices_gm_.GetValue(i);

            // copy y_grad & x to ub
            y_grad_local_ = y_grad_buf_.Get<DataType>(align_hidden_state_);
            DataCopyPad(y_grad_local_, y_grad_gm_[y_idx * hidden_state_],
                        {static_cast<uint16_t>(1), static_cast<uint32_t>(hidden_state_ * sizeof(DataType)), 0, 0, 0},
                        {false, 0, 0, 0});
            x_local_ = x_buf_.Get<DataType>(align_hidden_state_);
            DataCopyPad(x_local_, x_gm_[x_idx * hidden_state_],
                        {static_cast<uint16_t>(1), static_cast<uint32_t>(hidden_state_ * sizeof(DataType)), 0, 0, 0},
                        {false, 0, 0, 0});

            float s_fp32 = 0.;
            if constexpr (std::is_same<DataType, bfloat16_t>::value) {
                s_fp32 = ToFloat(s_gm_[s_idx].GetValue(0));
            } else {
                s_fp32 = static_cast<float>(s_gm_[s_idx].GetValue(0));
            }

            WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
            SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);

            y_grad_fp32_local_ = y_grad_fp32_buf_.Get<float>(align_hidden_state_);
            x_fp32_local_ = x_fp32_buf_.Get<float>(align_hidden_state_);
            Cast(y_grad_fp32_local_, y_grad_local_, RoundMode::CAST_NONE, align_hidden_state_);
            Cast(x_fp32_local_, x_local_, RoundMode::CAST_NONE, align_hidden_state_);
            PipeBarrier<PIPE_V>();

            // compute s_grad_fp32
            Mul(x_fp32_local_, x_fp32_local_, y_grad_fp32_local_, align_hidden_state_);
            PipeBarrier<PIPE_V>();

            s_grad_fp32_local_ = s_grad_fp32_buf_.Get<float>(align_hidden_state_);
            work_local_ = work_local_buf_.Get<float>(1);
            // ReduceSum 的结果落在 s_grad_fp32_local_ 的第 0 个元素
            ReduceSum(s_grad_fp32_local_, x_fp32_local_, work_local_, hidden_state_);
            PipeBarrier<PIPE_V>();

            // compute x_grad_fp32
            x_grad_fp32_local_ = x_grad_fp32_buf_.Get<float>(align_hidden_state_);
            Muls(x_grad_fp32_local_, y_grad_fp32_local_, s_fp32, hidden_state_);
            PipeBarrier<PIPE_V>();

            // cast
            x_grad_local_ = x_grad_buf_.Get<DataType>(align_hidden_state_);
            s_grad_local_ = s_grad_buf_.Get<DataType>(align_hidden_state_);
            Cast(x_grad_local_, x_grad_fp32_local_, RoundMode::CAST_RINT, align_hidden_state_);
            Cast(s_grad_local_, s_grad_fp32_local_, RoundMode::CAST_RINT, 1);
            PipeBarrier<PIPE_V>();

            SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
            WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);

            // write to gm
            DataCopyPad(x_grad_gm_[x_idx * hidden_state_], x_grad_local_,
                        {static_cast<uint16_t>(1), static_cast<uint32_t>(hidden_state_ * sizeof(DataType)),
                         static_cast<uint32_t>((align_hidden_state_ - hidden_state_) * sizeof(DataType) / 32), 0, 0});
            DataCopyPad(s_grad_gm_[s_idx], s_grad_local_,
                        {static_cast<uint16_t>(1), static_cast<uint32_t>(1 * sizeof(DataType)), 0, 0, 0});

            if (i < end_row - 1) {
                SetFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
            }
        }
    }

    __aicore__ void Process()
    {
        if ASCEND_IS_AIV {
            int32_t start_row = static_cast<int32_t>(GetBlockIdx()) * static_cast<int32_t>(rows_per_core_);
            int32_t end_row = start_row + static_cast<int32_t>(rows_per_core_);
            if (end_row > static_cast<int32_t>(total_rows_)) {
                end_row = static_cast<int32_t>(total_rows_);
            }
            ProcessTask(start_row, end_row);
        }
    }

private:
    TPipe pipe_;

    // gm tensor
    GlobalTensor<DataType> y_grad_gm_;
    GlobalTensor<DataType> x_gm_;
    GlobalTensor<DataType> s_gm_;
    GlobalTensor<int32_t> indices_gm_;
    GlobalTensor<DataType> x_grad_gm_;
    GlobalTensor<DataType> s_grad_gm_;

    // ub tensor
    TBuf<> y_grad_buf_;
    TBuf<> x_buf_;
    TBuf<> y_grad_fp32_buf_; // bf16/fp16 cast to fp32 buffer
    TBuf<> x_fp32_buf_;
    TBuf<> x_grad_fp32_buf_;
    TBuf<> s_grad_fp32_buf_;
    TBuf<> x_grad_buf_;
    TBuf<> s_grad_buf_;
    TBuf<> work_local_buf_; // 910B为Atlas A2训练产品

    // local tensor
    LocalTensor<DataType> y_grad_local_;
    LocalTensor<DataType> x_local_;
    LocalTensor<float> y_grad_fp32_local_;
    LocalTensor<float> x_fp32_local_;
    LocalTensor<float> x_grad_fp32_local_;
    LocalTensor<float> s_grad_fp32_local_;
    LocalTensor<DataType> x_grad_local_;
    LocalTensor<DataType> s_grad_local_;
    LocalTensor<float> work_local_;

    uint32_t rows_per_core_;
    uint32_t total_rows_;
    uint32_t hidden_state_;
    uint32_t align_hidden_state_;
    uint32_t use_core_num_;

    // sync events
    event_t eventIdMte2ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::MTE2_S>());
    event_t eventIdMte2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::MTE2_V>());
    event_t eventIdVToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::V_MTE3>());
    event_t eventIdMte3ToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::MTE3_MTE2>());
    event_t eventIdSToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::S_MTE3>());
    event_t eventIdMte3ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::MTE3_S>());
};

} // namespace ScatterAddBwdKernel

#endif // _SCATTER_ADD_BWD_H_
