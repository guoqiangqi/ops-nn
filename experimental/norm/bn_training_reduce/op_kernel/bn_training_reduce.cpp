/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * See LICENSE in the root of the software repository for details.
 */

#include "bn_training_reduce_tiling_data.h"
#include "kernel_operator.h"
#include "bn_training_reduce_tiling_key.h"

using namespace AscendC;

namespace
{

constexpr uint32_t FORMAT_ID_ND = 0;
constexpr uint32_t FORMAT_ID_NCHW = 1;
constexpr uint32_t FORMAT_ID_NHWC = 2;
constexpr uint32_t FORMAT_ID_NCDHW = 3;
constexpr uint32_t FORMAT_ID_NC1HWC0 = 4;
constexpr uint32_t FORMAT_ID_NDC1HWC0 = 5;

constexpr uint32_t BUFFER_NUM = 2;

template <typename T>
__aicore__ inline float ToFloat(T val)
{
    return static_cast<float>(val);
}

template <>
__aicore__ inline float ToFloat<bfloat16_t>(bfloat16_t val)
{
    return static_cast<float>(val);
}

} // namespace

template <typename T>
class KernelBnTrainingReduce
{
public:
    __aicore__ inline KernelBnTrainingReduce() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR sum, GM_ADDR squareSum,
                               uint32_t block_idx,
                               const BnTrainingReduceTilingData &tiling_data)
    {
        core_num_ = tiling_data.core_num;
        channels_ = tiling_data.channels;
        reduce_dim_ = tiling_data.reduce_dim;
        reduce_tile_ = tiling_data.reduce_tile;
        reduce_tile_num_ = tiling_data.reduce_tile_num;
        use_double_buffer_ = tiling_data.use_double_buffer;
        channel_block_ = tiling_data.channel_block;

        format_id_ = tiling_data.format_id;

        n_ = tiling_data.n_dim;
        c_ = tiling_data.c_dim;
        d_ = tiling_data.d_dim;
        h_ = tiling_data.h_dim;
        w_ = tiling_data.w_dim;
        c0_ = tiling_data.c0_dim;

        uint32_t block_count = (block_idx < tiling_data.tail_chan)
                                   ? tiling_data.core_data
                                   : tiling_data.core_tail;

        uint32_t block_start = (block_idx < tiling_data.tail_chan)
                                   ? (block_idx * tiling_data.core_data)
                                   : (tiling_data.tail_chan * tiling_data.core_data +
                                      (block_idx - tiling_data.tail_chan) * tiling_data.core_tail);

        chan_begin_ = block_start * channel_block_;
        chan_end_ = chan_begin_ + block_count * channel_block_;
        if (chan_end_ > channels_)
        {
            chan_end_ = channels_;
        }

        x_gm_.SetGlobalBuffer((__gm__ T *)x, channels_ * reduce_dim_);
        sum_gm_.SetGlobalBuffer((__gm__ float *)sum, channels_);
        square_sum_gm_.SetGlobalBuffer((__gm__ float *)squareSum, channels_);

        reduce_tile_ = (reduce_tile_ == 0) ? (reduce_dim_ == 0 ? 1 : reduce_dim_) : reduce_tile_;
        reduce_tile_num_ = (reduce_tile_num_ == 0) ? 1 : reduce_tile_num_;

        pipe_.InitBuffer(out_buf_sum_, channel_block_ * sizeof(float));
        pipe_.InitBuffer(out_buf_square_sum_, channel_block_ * sizeof(float));
        pipe_.InitBuffer(in_buf_x_, reduce_tile_ * sizeof(T));
        pipe_.InitBuffer(in_queue_x_,
                         (use_double_buffer_ != 0U) ? BUFFER_NUM : 1,
                         reduce_tile_ * sizeof(T));
    }

    __aicore__ inline void Process()
    {
        if (core_num_ == 0 || channels_ == 0 || reduce_dim_ == 0 || chan_begin_ >= chan_end_)
        {
            return;
        }

        constexpr uint32_t WRITE_BLOCK = 8;

        for (uint32_t blk_begin = chan_begin_; blk_begin < chan_end_; blk_begin += channel_block_)
        {
            uint32_t valid_ch = chan_end_ - blk_begin;
            valid_ch = (valid_ch > channel_block_) ? channel_block_ : valid_ch;

            LocalTensor<float> out_sum = out_buf_sum_.Get<float>();
            LocalTensor<float> out_square_sum = out_buf_square_sum_.Get<float>();

            for (uint32_t i = 0; i < valid_ch; ++i)
            {
                uint32_t cidx = blk_begin + i;
                float sum_val = 0.0f;
                float square_sum_val = 0.0f;

                ReduceChannel(cidx, sum_val, square_sum_val);

                out_sum.SetValue(i, sum_val);
                out_square_sum.SetValue(i, square_sum_val);
            }

            if (valid_ch == WRITE_BLOCK)
            {
                DataCopy(sum_gm_[blk_begin], out_sum, WRITE_BLOCK);
                DataCopy(square_sum_gm_[blk_begin], out_square_sum, WRITE_BLOCK);
            }
            else
            {
                for (uint32_t i = 0; i < valid_ch; ++i)
                {
                    sum_gm_.SetValue(blk_begin + i, out_sum.GetValue(i));
                    square_sum_gm_.SetValue(blk_begin + i, out_square_sum.GetValue(i));
                }
            }
        }
    }

private:

    __aicore__ inline void AccumulateLocal(LocalTensor<T> &x_proc,
                                           uint32_t process_num,
                                           float &sum_val,
                                           float &square_sum_val)
    {
        float local_sum = 0.0f;
        float local_sq = 0.0f;

        for (uint32_t i = 0; i < process_num; ++i)
        {
            float v = ToFloat(x_proc.GetValue(i));
            local_sum += v;
            local_sq += v * v;
        }

        sum_val += local_sum;
        square_sum_val += local_sq;
    }

    __aicore__ inline void ReduceChannel(uint32_t cidx,
                                         float &sum_val,
                                         float &square_sum_val)
    {
        if (format_id_ == FORMAT_ID_ND ||
            format_id_ == FORMAT_ID_NCHW ||
            format_id_ == FORMAT_ID_NCDHW)
        {
            ReduceChannelContiguous(cidx, sum_val, square_sum_val);
            return;
        }

        if (format_id_ == FORMAT_ID_NHWC)
        {
            ReduceChannelNHWC(cidx, sum_val, square_sum_val);
            return;
        }

        if (format_id_ == FORMAT_ID_NC1HWC0)
        {
            ReduceChannelNC1HWC0(cidx, sum_val, square_sum_val);
            return;
        }

        if (format_id_ == FORMAT_ID_NDC1HWC0)
        {
            ReduceChannelNDC1HWC0(cidx, sum_val, square_sum_val);
            return;
        }
    }

    // ==================== 四个 Reduce 实现 ====================

    // ND / NCHW / NCDHW：通道在中间，数据连续
    __aicore__ inline void ReduceChannelContiguous(uint32_t cidx, float &sum_val, float &square_sum_val)
    {
        uint32_t base_offset = cidx * reduce_dim_;
        for (uint32_t i = 0; i < reduce_dim_; ++i)
        {
            float v = ToFloat(x_gm_.GetValue(base_offset + i));
            sum_val += v;
            square_sum_val += v * v;
        }
    }

    // NHWC：通道在最后，内存按 N-H-W-C 排列
    __aicore__ inline void ReduceChannelNHWC(uint32_t cidx, float &sum_val, float &square_sum_val)
    {
        uint32_t stride_n = h_ * w_ * channels_;
        uint32_t stride_h = w_ * channels_;
        uint32_t stride_w = channels_;

        for (uint32_t n = 0; n < n_; ++n)
        {
            uint32_t n_off = n * stride_n;
            for (uint32_t h = 0; h < h_; ++h)
            {
                uint32_t h_off = n_off + h * stride_h;
                for (uint32_t w = 0; w < w_; ++w)
                {
                    uint32_t offset = h_off + w * stride_w + cidx;
                    float v = ToFloat(x_gm_.GetValue(offset));
                    sum_val += v;
                    square_sum_val += v * v;
                }
            }
        }
    }

    // NC1HWC0 (5HD)：C被拆分，内存按 N-C1-H-W-C0 排列
    __aicore__ inline void ReduceChannelNC1HWC0(uint32_t cidx, float &sum_val, float &square_sum_val)
    {
        uint32_t c1 = cidx / c0_;
        uint32_t c_inner = cidx % c0_;

        uint32_t stride_n = c_ * h_ * w_ * c0_;
        uint32_t stride_c1 = h_ * w_ * c0_;
        uint32_t stride_h = w_ * c0_;
        uint32_t stride_w = c0_;

        for (uint32_t n = 0; n < n_; ++n)
        {
            for (uint32_t h = 0; h < h_; ++h)
            {
                for (uint32_t w = 0; w < w_; ++w)
                {
                    uint32_t offset = n * stride_n + c1 * stride_c1 + h * stride_h + w * stride_w + c_inner;
                    float v = ToFloat(x_gm_.GetValue(offset));
                    sum_val += v;
                    square_sum_val += v * v;
                }
            }
        }
    }

    // NDC1HWC0 (6HD)：C被拆分，内存按 N-D-C1-H-W-C0 排列
    __aicore__ inline void ReduceChannelNDC1HWC0(uint32_t cidx, float &sum_val, float &square_sum_val)
    {
        uint32_t c1 = cidx / c0_;
        uint32_t c_inner = cidx % c0_;

        uint32_t stride_n = d_ * c_ * h_ * w_ * c0_;
        uint32_t stride_d = c_ * h_ * w_ * c0_;
        uint32_t stride_c1 = h_ * w_ * c0_;
        uint32_t stride_h = w_ * c0_;
        uint32_t stride_w = c0_;

        for (uint32_t n = 0; n < n_; ++n)
        {
            for (uint32_t d = 0; d < d_; ++d)
            {
                for (uint32_t h = 0; h < h_; ++h)
                {
                    for (uint32_t w = 0; w < w_; ++w)
                    {
                        uint32_t offset = n * stride_n + d * stride_d + c1 * stride_c1 + h * stride_h + w * stride_w + c_inner;
                        float v = ToFloat(x_gm_.GetValue(offset));
                        sum_val += v;
                        square_sum_val += v * v;
                    }
                }
            }
        }
    }

    // ==================== 成员变量 ====================

    GlobalTensor<T> x_gm_;
    GlobalTensor<float> sum_gm_;
    GlobalTensor<float> square_sum_gm_;

    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> in_queue_x_;
    TBuf<TPosition::VECCALC> out_buf_sum_;
    TBuf<TPosition::VECCALC> out_buf_square_sum_;
    TBuf<TPosition::VECCALC> in_buf_x_;

    uint32_t core_num_ = 1;
    uint32_t channels_ = 0;
    uint32_t reduce_dim_ = 0;

    uint32_t reduce_tile_ = 1;
    uint32_t reduce_tile_num_ = 1;
    uint32_t use_double_buffer_ = 0;

    uint32_t channel_block_ = 8;
    uint32_t chan_begin_ = 0;
    uint32_t chan_end_ = 0;

    uint32_t format_id_ = FORMAT_ID_ND;

    uint32_t n_ = 1;
    uint32_t c_ = 1;
    uint32_t d_ = 1;
    uint32_t h_ = 1;
    uint32_t w_ = 1;
    uint32_t c0_ = 1;
};

extern "C" __global__ __aicore__ void bn_training_reduce(
    GM_ADDR x, GM_ADDR sum, GM_ADDR squareSum,
    GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tiling_data, tiling);
    uint32_t block_idx = GetBlockIdx();

    if (tiling_data.dtype_id == BNTR_DTYPE_FP16)
    {
        KernelBnTrainingReduce<half> op;
        op.Init(x, sum, squareSum, block_idx, tiling_data);
        op.Process();
        return;
    }

    if (tiling_data.dtype_id == BNTR_DTYPE_BF16)
    {
        KernelBnTrainingReduce<bfloat16_t> op;
        op.Init(x, sum, squareSum, block_idx, tiling_data);
        op.Process();
        return;
    }

    KernelBnTrainingReduce<float> op;
    op.Init(x, sum, squareSum, block_idx, tiling_data);
    op.Process();
}
