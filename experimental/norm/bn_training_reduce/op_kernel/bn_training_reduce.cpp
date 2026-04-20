#include "kernel_operator.h"
#include "bn_training_reduce_tiling_data.h"
#include "bn_training_reduce_tiling_key.h"

using namespace AscendC;

namespace {
constexpr uint32_t FORMAT_ID_ND = 0;
constexpr uint32_t FORMAT_ID_NCHW = 1;
constexpr uint32_t FORMAT_ID_NHWC = 2;
constexpr uint32_t FORMAT_ID_NCDHW = 3;
constexpr uint32_t FORMAT_ID_NC1HWC0 = 4;
constexpr uint32_t FORMAT_ID_NDC1HWC0 = 5;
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

        pipe_.InitBuffer(out_buf_sum_, channel_block_ * sizeof(float));
        pipe_.InitBuffer(out_buf_square_sum_, channel_block_ * sizeof(float));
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
            float v = static_cast<float>(x_gm_.GetValue(gm_idx));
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
            uint32_t r = 0;
            for (; r + 3 < inner; r += 4) {
                float v0 = static_cast<float>(x_gm_.GetValue(base + r));
                float v1 = static_cast<float>(x_gm_.GetValue(base + r + 1));
                float v2 = static_cast<float>(x_gm_.GetValue(base + r + 2));
                float v3 = static_cast<float>(x_gm_.GetValue(base + r + 3));
                sum_val += (v0 + v1) + (v2 + v3);
                square_sum_val += (v0 * v0 + v1 * v1) + (v2 * v2 + v3 * v3);
            }
            for (; r < inner; ++r) {
                float v = static_cast<float>(x_gm_.GetValue(base + r));
                sum_val += v;
                square_sum_val += v * v;
            }
        }
    }

    __aicore__ inline void ReduceChannelNHWC(uint32_t cidx, float &sum_val, float &square_sum_val)
    {
        for (uint32_t n_idx = 0; n_idx < n_; ++n_idx) {
            for (uint32_t h_idx = 0; h_idx < h_; ++h_idx) {
                uint64_t base_hw = ((static_cast<uint64_t>(n_idx) * h_ + h_idx) * w_) * c_;
                uint32_t w_idx = 0;
                for (; w_idx + 3 < w_; w_idx += 4) {
                    float v0 = static_cast<float>(x_gm_.GetValue(base_hw + static_cast<uint64_t>(w_idx) * c_ + cidx));
                    float v1 = static_cast<float>(x_gm_.GetValue(base_hw + static_cast<uint64_t>(w_idx + 1) * c_ + cidx));
                    float v2 = static_cast<float>(x_gm_.GetValue(base_hw + static_cast<uint64_t>(w_idx + 2) * c_ + cidx));
                    float v3 = static_cast<float>(x_gm_.GetValue(base_hw + static_cast<uint64_t>(w_idx + 3) * c_ + cidx));
                    sum_val += (v0 + v1) + (v2 + v3);
                    square_sum_val += (v0 * v0 + v1 * v1) + (v2 * v2 + v3 * v3);
                }
                for (; w_idx < w_; ++w_idx) {
                    float v = static_cast<float>(x_gm_.GetValue(base_hw + static_cast<uint64_t>(w_idx) * c_ + cidx));
                    sum_val += v;
                    square_sum_val += v * v;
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
                uint32_t w_idx = 0;
                for (; w_idx + 3 < w_; w_idx += 4) {
                    float v0 = static_cast<float>(x_gm_.GetValue(base_hw + static_cast<uint64_t>(w_idx) * c0_ + c0_idx));
                    float v1 = static_cast<float>(x_gm_.GetValue(base_hw + static_cast<uint64_t>(w_idx + 1) * c0_ + c0_idx));
                    float v2 = static_cast<float>(x_gm_.GetValue(base_hw + static_cast<uint64_t>(w_idx + 2) * c0_ + c0_idx));
                    float v3 = static_cast<float>(x_gm_.GetValue(base_hw + static_cast<uint64_t>(w_idx + 3) * c0_ + c0_idx));
                    sum_val += (v0 + v1) + (v2 + v3);
                    square_sum_val += (v0 * v0 + v1 * v1) + (v2 * v2 + v3 * v3);
                }
                for (; w_idx < w_; ++w_idx) {
                    float v = static_cast<float>(x_gm_.GetValue(base_hw + static_cast<uint64_t>(w_idx) * c0_ + c0_idx));
                    sum_val += v;
                    square_sum_val += v * v;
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
                    uint32_t w_idx = 0;
                    for (; w_idx + 3 < w_; w_idx += 4) {
                        float v0 = static_cast<float>(x_gm_.GetValue(base_h + static_cast<uint64_t>(w_idx) * c0_ + c0_idx));
                        float v1 = static_cast<float>(x_gm_.GetValue(base_h + static_cast<uint64_t>(w_idx + 1) * c0_ + c0_idx));
                        float v2 = static_cast<float>(x_gm_.GetValue(base_h + static_cast<uint64_t>(w_idx + 2) * c0_ + c0_idx));
                        float v3 = static_cast<float>(x_gm_.GetValue(base_h + static_cast<uint64_t>(w_idx + 3) * c0_ + c0_idx));
                        sum_val += (v0 + v1) + (v2 + v3);
                        square_sum_val += (v0 * v0 + v1 * v1) + (v2 * v2 + v3 * v3);
                    }
                    for (; w_idx < w_; ++w_idx) {
                        float v = static_cast<float>(x_gm_.GetValue(base_h + static_cast<uint64_t>(w_idx) * c0_ + c0_idx));
                        sum_val += v;
                        square_sum_val += v * v;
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
    TBuf<TPosition::VECCALC> out_buf_sum_;
    TBuf<TPosition::VECCALC> out_buf_square_sum_;

    uint32_t core_num_ = 1;
    uint32_t channels_ = 0;
    uint32_t reduce_dim_ = 0;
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
        KernelBnTrainingReduce<bfloat16> op;
        op.Init(x, sum, squareSum, block_idx, tiling_data);
        op.Process();
        return;
    }

    KernelBnTrainingReduce<float> op;
    op.Init(x, sum, squareSum, block_idx, tiling_data);
    op.Process();
}
