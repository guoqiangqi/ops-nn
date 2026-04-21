#include "bn_training_reduce_tiling_data.h"
#include "kernel_operator.h"
#include "bn_training_reduce_tiling_key.h"

using namespace AscendC;

namespace {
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
    uint16_t bf16bits = *(reinterpret_cast<uint16_t *>(&val));
    uint32_t bits = static_cast<uint32_t>(bf16bits) << 16;
    float result = *(reinterpret_cast<float *>(&bits));
    return result;
}
}

template <typename T>
class KernelBnTrainingReduce {
public:
    __aicore__ inline KernelBnTrainingReduce() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR sum, GM_ADDR squareSum, uint32_t block_idx,
                                const BnTrainingReduceTilingData &tiling_data)
    {
        core_num_ = tiling_data.core_num;
        channels_ = tiling_data.channels;
        reduce_dim_ = tiling_data.reduceDim;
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

        uint32_t block_count = (block_idx < tiling_data.tail_chan) ? tiling_data.core_data : tiling_data.core_tail;
        uint32_t block_start = (block_idx < tiling_data.tail_chan)
            ? (block_idx * tiling_data.core_data)
            : (tiling_data.tail_chan * tiling_data.core_data + (block_idx - tiling_data.tail_chan) * tiling_data.core_tail);

        chan_begin_ = block_start * channel_block_;
        chan_end_ = chan_begin_ + block_count * channel_block_;
        if (chan_end_ > channels_) {
            chan_end_ = channels_;
        }

        x_gm_.SetGlobalBuffer((__gm__ T *)x, channels_ * reduce_dim_);
        sum_gm_.SetGlobalBuffer((__gm__ float *)sum, channels_);
        square_sum_gm_.SetGlobalBuffer((__gm__ float *)squareSum, channels_);

        if (reduce_tile_ == 0) {
            reduce_tile_ = reduce_dim_ == 0 ? 1 : reduce_dim_;
        }
        if (reduce_tile_num_ == 0) {
            reduce_tile_num_ = 1;
        }

        pipe_.InitBuffer(out_buf_sum_, channel_block_ * sizeof(float));
        pipe_.InitBuffer(out_buf_square_sum_, channel_block_ * sizeof(float));
        pipe_.InitBuffer(in_buf_x_, reduce_tile_ * sizeof(T));
        pipe_.InitBuffer(in_queue_x_, (use_double_buffer_ != 0U) ? BUFFER_NUM : 1, reduce_tile_ * sizeof(T));
    }

    __aicore__ inline void Process()
    {
        if (core_num_ == 0 || channels_ == 0 || reduce_dim_ == 0 || chan_begin_ >= chan_end_) {
            return;
        }

        constexpr uint32_t WRITE_BLOCK = 8;
        for (uint32_t blk_begin = chan_begin_; blk_begin < chan_end_; blk_begin += channel_block_) {
            uint32_t valid_ch = chan_end_ - blk_begin;
            if (valid_ch > channel_block_) {
                valid_ch = channel_block_;
            }

            LocalTensor<float> out_sum = out_buf_sum_.Get<float>();
            LocalTensor<float> out_square_sum = out_buf_square_sum_.Get<float>();

            for (uint32_t i = 0; i < valid_ch; ++i) {
                uint32_t cidx = blk_begin + i;
                float sum_val = 0.0f;
                float square_sum_val = 0.0f;
                ReduceChannel(cidx, sum_val, square_sum_val);
                out_sum.SetValue(i, sum_val);
                out_square_sum.SetValue(i, square_sum_val);
            }

            if (valid_ch == WRITE_BLOCK) {
                DataCopy(sum_gm_[blk_begin], out_sum, WRITE_BLOCK);
                DataCopy(square_sum_gm_[blk_begin], out_square_sum, WRITE_BLOCK);
            } else {
                // 尾块只会被当前核处理，逐点写避免越界
                for (uint32_t i = 0; i < valid_ch; ++i) {
                    sum_gm_.SetValue(blk_begin + i, out_sum.GetValue(i));
                    square_sum_gm_.SetValue(blk_begin + i, out_square_sum.GetValue(i));
                }
            }
        }
    }

private:
    __aicore__ inline void AccumulateLocal(LocalTensor<T> &x_proc, uint32_t process_num,
                                           float &sum_val, float &square_sum_val)
    {
        float local_sum0 = 0.0f;
        float local_sum1 = 0.0f;
        float local_sq0 = 0.0f;
        float local_sq1 = 0.0f;
        uint32_t i = 0;
        for (; i + 7 < process_num; i += 8) {
            float v0 = ToFloat(x_proc.GetValue(i));
            float v1 = ToFloat(x_proc.GetValue(i + 1));
            float v2 = ToFloat(x_proc.GetValue(i + 2));
            float v3 = ToFloat(x_proc.GetValue(i + 3));
            float v4 = ToFloat(x_proc.GetValue(i + 4));
            float v5 = ToFloat(x_proc.GetValue(i + 5));
            float v6 = ToFloat(x_proc.GetValue(i + 6));
            float v7 = ToFloat(x_proc.GetValue(i + 7));
            local_sum0 += (v0 + v1) + (v2 + v3);
            local_sum1 += (v4 + v5) + (v6 + v7);
            local_sq0 += (v0 * v0 + v1 * v1) + (v2 * v2 + v3 * v3);
            local_sq1 += (v4 * v4 + v5 * v5) + (v6 * v6 + v7 * v7);
        }
        for (; i + 3 < process_num; i += 4) {
            float v0 = ToFloat(x_proc.GetValue(i));
            float v1 = ToFloat(x_proc.GetValue(i + 1));
            float v2 = ToFloat(x_proc.GetValue(i + 2));
            float v3 = ToFloat(x_proc.GetValue(i + 3));
            local_sum0 += (v0 + v1) + (v2 + v3);
            local_sq0 += (v0 * v0 + v1 * v1) + (v2 * v2 + v3 * v3);
        }
        for (; i < process_num; ++i) {
            float v = ToFloat(x_proc.GetValue(i));
            local_sum0 += v;
            local_sq0 += v * v;
        }
        sum_val += local_sum0 + local_sum1;
        square_sum_val += local_sq0 + local_sq1;
    }

    __aicore__ inline void ReduceChannel(uint32_t cidx, float &sum_val, float &square_sum_val)
    {
        if (format_id_ == FORMAT_ID_ND || format_id_ == FORMAT_ID_NCHW || format_id_ == FORMAT_ID_NCDHW) {
            ReduceChannelContiguous(cidx, sum_val, square_sum_val);
            return;
        }

        if (format_id_ == FORMAT_ID_NHWC) {
            ReduceChannelNHWC(cidx, sum_val, square_sum_val);
            return;
        }

        if (format_id_ == FORMAT_ID_NC1HWC0) {
            ReduceChannelNC1HWC0(cidx, sum_val, square_sum_val);
            return;
        }

        if (format_id_ == FORMAT_ID_NDC1HWC0) {
            ReduceChannelNDC1HWC0(cidx, sum_val, square_sum_val);
            return;
        }

        for (uint32_t ridx = 0; ridx < reduce_dim_; ++ridx) {
            uint64_t gm_idx = ComputeOffset(cidx, ridx);
            float v = ToFloat(x_gm_.GetValue(gm_idx));
            sum_val += v;
            square_sum_val += v * v;
        }
    }

    __aicore__ inline void ReduceChannelContiguous(uint32_t cidx, float &sum_val, float &square_sum_val)
    {
        uint32_t n_count = 1;
        uint32_t inner = reduce_dim_;
        if (format_id_ == FORMAT_ID_NCHW) {
            n_count = n_;
            inner = h_ * w_;
        } else if (format_id_ == FORMAT_ID_NCDHW) {
            n_count = n_;
            inner = d_ * h_ * w_;
        }

        for (uint32_t n_idx = 0; n_idx < n_count; ++n_idx) {
            uint64_t base = (static_cast<uint64_t>(n_idx) * c_ + cidx) * inner;

            if (use_double_buffer_ == 0U) {
                LocalTensor<T> x_local = in_buf_x_.Get<T>();
                uint32_t copied = 0;
                uint32_t remain = inner;
                while (remain > 0) {
                    uint32_t cur_num = (remain > reduce_tile_) ? reduce_tile_ : remain;
                    DataCopy(x_local, x_gm_[base + copied], cur_num);
                    AccumulateLocal(x_local, cur_num, sum_val, square_sum_val);
                    copied += cur_num;
                    remain -= cur_num;
                }
                continue;
            }

            uint32_t copied = 0;
            uint32_t remain = inner;
            uint32_t cur_num = 0;

            if (remain > 0) {
                cur_num = (remain > reduce_tile_) ? reduce_tile_ : remain;
                LocalTensor<T> x_local = in_queue_x_.AllocTensor<T>();
                DataCopy(x_local, x_gm_[base], cur_num);
                in_queue_x_.EnQue(x_local);
                copied = cur_num;
                remain -= cur_num;
            }

            while (remain > 0) {
                uint32_t next_num = (remain > reduce_tile_) ? reduce_tile_ : remain;
                LocalTensor<T> next_local = in_queue_x_.AllocTensor<T>();
                DataCopy(next_local, x_gm_[base + copied], next_num);
                in_queue_x_.EnQue(next_local);

                LocalTensor<T> cur_local = in_queue_x_.DeQue<T>();
                AccumulateLocal(cur_local, cur_num, sum_val, square_sum_val);
                in_queue_x_.FreeTensor(cur_local);

                copied += next_num;
                remain -= next_num;
                cur_num = next_num;
            }

            if (cur_num > 0) {
                LocalTensor<T> last_local = in_queue_x_.DeQue<T>();
                AccumulateLocal(last_local, cur_num, sum_val, square_sum_val);
                in_queue_x_.FreeTensor(last_local);
            }
        }
    }

    __aicore__ inline void ReduceChannelNHWC(uint32_t cidx, float &sum_val, float &square_sum_val)
    {
        for (uint32_t n_idx = 0; n_idx < n_; ++n_idx) {
            for (uint32_t h_idx = 0; h_idx < h_; ++h_idx) {
                uint64_t base_hw = ((static_cast<uint64_t>(n_idx) * h_ + h_idx) * w_) * c_;
                uint64_t ptr = base_hw + cidx;
                uint32_t w_idx = 0;
                for (; w_idx + 3 < w_; w_idx += 4) {
                    float v0 = ToFloat(x_gm_.GetValue(ptr));
                    float v1 = ToFloat(x_gm_.GetValue(ptr + c_));
                    float v2 = ToFloat(x_gm_.GetValue(ptr + static_cast<uint64_t>(2) * c_));
                    float v3 = ToFloat(x_gm_.GetValue(ptr + static_cast<uint64_t>(3) * c_));
                    sum_val += (v0 + v1) + (v2 + v3);
                    square_sum_val += (v0 * v0 + v1 * v1) + (v2 * v2 + v3 * v3);
                    ptr += static_cast<uint64_t>(4) * c_;
                }
                for (; w_idx < w_; ++w_idx) {
                    float v = ToFloat(x_gm_.GetValue(ptr));
                    sum_val += v;
                    square_sum_val += v * v;
                    ptr += c_;
                }
            }
        }
    }

    __aicore__ inline void ReduceChannelNC1HWC0(uint32_t cidx, float &sum_val, float &square_sum_val)
    {
        uint32_t c1_idx = (c0_ == 0) ? 0 : (cidx / c0_);
        uint32_t c0_idx = (c0_ == 0) ? 0 : (cidx % c0_);
        for (uint32_t n_idx = 0; n_idx < n_; ++n_idx) {
            for (uint32_t h_idx = 0; h_idx < h_; ++h_idx) {
                uint64_t base_hw = (((static_cast<uint64_t>(n_idx) * c_ + c1_idx) * h_ + h_idx) * w_) * c0_;
                uint64_t ptr = base_hw + c0_idx;
                uint32_t w_idx = 0;
                for (; w_idx + 3 < w_; w_idx += 4) {
                    float v0 = ToFloat(x_gm_.GetValue(ptr));
                    float v1 = ToFloat(x_gm_.GetValue(ptr + c0_));
                    float v2 = ToFloat(x_gm_.GetValue(ptr + static_cast<uint64_t>(2) * c0_));
                    float v3 = ToFloat(x_gm_.GetValue(ptr + static_cast<uint64_t>(3) * c0_));
                    sum_val += (v0 + v1) + (v2 + v3);
                    square_sum_val += (v0 * v0 + v1 * v1) + (v2 * v2 + v3 * v3);
                    ptr += static_cast<uint64_t>(4) * c0_;
                }
                for (; w_idx < w_; ++w_idx) {
                    float v = ToFloat(x_gm_.GetValue(ptr));
                    sum_val += v;
                    square_sum_val += v * v;
                    ptr += c0_;
                }
            }
        }
    }

    __aicore__ inline void ReduceChannelNDC1HWC0(uint32_t cidx, float &sum_val, float &square_sum_val)
    {
        uint32_t c1_idx = (c0_ == 0) ? 0 : (cidx / c0_);
        uint32_t c0_idx = (c0_ == 0) ? 0 : (cidx % c0_);
        for (uint32_t n_idx = 0; n_idx < n_; ++n_idx) {
            for (uint32_t d_idx = 0; d_idx < d_; ++d_idx) {
                for (uint32_t h_idx = 0; h_idx < h_; ++h_idx) {
                    uint64_t base_h = ((((static_cast<uint64_t>(n_idx) * d_ + d_idx) * c_ + c1_idx) * h_ + h_idx) * w_) * c0_;
                    uint64_t ptr = base_h + c0_idx;
                    uint32_t w_idx = 0;
                    for (; w_idx + 3 < w_; w_idx += 4) {
                        float v0 = ToFloat(x_gm_.GetValue(ptr));
                        float v1 = ToFloat(x_gm_.GetValue(ptr + c0_));
                        float v2 = ToFloat(x_gm_.GetValue(ptr + static_cast<uint64_t>(2) * c0_));
                        float v3 = ToFloat(x_gm_.GetValue(ptr + static_cast<uint64_t>(3) * c0_));
                        sum_val += (v0 + v1) + (v2 + v3);
                        square_sum_val += (v0 * v0 + v1 * v1) + (v2 * v2 + v3 * v3);
                        ptr += static_cast<uint64_t>(4) * c0_;
                    }
                    for (; w_idx < w_; ++w_idx) {
                        float v = ToFloat(x_gm_.GetValue(ptr));
                        sum_val += v;
                        square_sum_val += v * v;
                        ptr += c0_;
                    }
                }
            }
        }
    }

    __aicore__ inline uint64_t ComputeOffset(uint32_t cidx, uint32_t ridx) const
    {
        if (format_id_ == FORMAT_ID_NCHW) {
            uint32_t hw = h_ * w_;
            uint32_t n_idx = (hw == 0) ? 0 : (ridx / hw);
            uint32_t hw_idx = (hw == 0) ? 0 : (ridx % hw);
            uint32_t h_idx = (w_ == 0) ? 0 : (hw_idx / w_);
            uint32_t w_idx = (w_ == 0) ? 0 : (hw_idx % w_);
            return ((((uint64_t)n_idx * c_ + cidx) * h_ + h_idx) * w_ + w_idx);
        }

        if (format_id_ == FORMAT_ID_NHWC) {
            uint32_t hw = h_ * w_;
            uint32_t n_idx = (hw == 0) ? 0 : (ridx / hw);
            uint32_t hw_idx = (hw == 0) ? 0 : (ridx % hw);
            uint32_t h_idx = (w_ == 0) ? 0 : (hw_idx / w_);
            uint32_t w_idx = (w_ == 0) ? 0 : (hw_idx % w_);
            return ((((uint64_t)n_idx * h_ + h_idx) * w_ + w_idx) * c_ + cidx);
        }

        if (format_id_ == FORMAT_ID_NCDHW) {
            uint32_t dhw = d_ * h_ * w_;
            uint32_t n_idx = (dhw == 0) ? 0 : (ridx / dhw);
            uint32_t inner = (dhw == 0) ? 0 : (ridx % dhw);
            uint32_t hw = h_ * w_;
            uint32_t d_idx = (hw == 0) ? 0 : (inner / hw);
            uint32_t hw_idx = (hw == 0) ? 0 : (inner % hw);
            uint32_t h_idx = (w_ == 0) ? 0 : (hw_idx / w_);
            uint32_t w_idx = (w_ == 0) ? 0 : (hw_idx % w_);
            return (((((uint64_t)n_idx * c_ + cidx) * d_ + d_idx) * h_ + h_idx) * w_ + w_idx);
        }

        if (format_id_ == FORMAT_ID_NC1HWC0) {
            uint32_t c1_idx = (c0_ == 0) ? 0 : (cidx / c0_);
            uint32_t c0_idx = (c0_ == 0) ? 0 : (cidx % c0_);
            uint32_t hw = h_ * w_;
            uint32_t n_idx = (hw == 0) ? 0 : (ridx / hw);
            uint32_t hw_idx = (hw == 0) ? 0 : (ridx % hw);
            uint32_t h_idx = (w_ == 0) ? 0 : (hw_idx / w_);
            uint32_t w_idx = (w_ == 0) ? 0 : (hw_idx % w_);
            return (((((uint64_t)n_idx * c_ + c1_idx) * h_ + h_idx) * w_ + w_idx) * c0_ + c0_idx);
        }

        if (format_id_ == FORMAT_ID_NDC1HWC0) {
            uint32_t c1_idx = (c0_ == 0) ? 0 : (cidx / c0_);
            uint32_t c0_idx = (c0_ == 0) ? 0 : (cidx % c0_);
            uint32_t dhw = d_ * h_ * w_;
            uint32_t n_idx = (dhw == 0) ? 0 : (ridx / dhw);
            uint32_t inner = (dhw == 0) ? 0 : (ridx % dhw);
            uint32_t hw = h_ * w_;
            uint32_t d_idx = (hw == 0) ? 0 : (inner / hw);
            uint32_t hw_idx = (hw == 0) ? 0 : (inner % hw);
            uint32_t h_idx = (w_ == 0) ? 0 : (hw_idx / w_);
            uint32_t w_idx = (w_ == 0) ? 0 : (hw_idx % w_);
            return ((((((uint64_t)n_idx * d_ + d_idx) * c_ + c1_idx) * h_ + h_idx) * w_ + w_idx) * c0_ + c0_idx);
        }

        // ND兜底: channel连续存放
        return static_cast<uint64_t>(cidx) * reduce_dim_ + ridx;
    }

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
    GM_ADDR workspace, GM_ADDR tiling) {
    
    GET_TILING_DATA(tiling_data, tiling);
    uint32_t block_idx = GetBlockIdx();

    if (tiling_data.dtype_id == BNTR_DTYPE_FP16) {
        KernelBnTrainingReduce<half> op;
        op.Init(x, sum, squareSum, block_idx, tiling_data);
        op.Process();
        return;
    }

    if (tiling_data.dtype_id == BNTR_DTYPE_BF16) {
        KernelBnTrainingReduce<bfloat16_t> op;
        op.Init(x, sum, squareSum, block_idx, tiling_data);
        op.Process();
        return;
    }

    KernelBnTrainingReduce<float> op;
    op.Init(x, sum, squareSum, block_idx, tiling_data);
    op.Process();
}
