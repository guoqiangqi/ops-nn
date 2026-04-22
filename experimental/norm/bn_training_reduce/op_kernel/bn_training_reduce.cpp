/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the CANN Open Software License Agreement Version 2.0.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "bn_training_reduce_tiling_data.h"
#include "kernel_operator.h"
#include "bn_training_reduce_tiling_key.h"

using namespace AscendC;

namespace {
// 格式 ID，与 tiling 侧 formatId 一一对应
constexpr uint32_t FORMAT_ID_ND = 0;
constexpr uint32_t FORMAT_ID_NCHW = 1;
constexpr uint32_t FORMAT_ID_NHWC = 2;
constexpr uint32_t FORMAT_ID_NCDHW = 3;
constexpr uint32_t FORMAT_ID_NC1HWC0 = 4;
constexpr uint32_t FORMAT_ID_NDC1HWC0 = 5;

// 向量归约 chunk 大小：256 个 float 元素 = 1024 字节，满足 32B 对齐
constexpr uint32_t REDUCE_CHUNK = 256;
// 写回对齐块大小
constexpr uint32_t WRITE_BLOCK = 8;
} // namespace

template <typename T>
class KernelBnTrainingReduce {
public:
    __aicore__ inline KernelBnTrainingReduce() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR sum, GM_ADDR squareSum,
                                uint32_t block_idx, const BnTrainingReduceTilingData &td)
    {
        core_num_ = td.core_num;
        channels_ = td.channels;
        reduce_dim_ = td.reduce_dim;
        channel_block_ = td.channel_block;
        format_id_ = td.format_id;
        n_ = td.n_dim;
        c_ = td.c_dim;
        d_ = td.d_dim;
        h_ = td.h_dim;
        w_ = td.w_dim;
        c0_ = td.c0_dim;

        // 本核负责的通道块范围
        uint32_t block_count = (block_idx < td.tail_chan) ? td.core_data : td.core_tail;
        uint32_t block_start = (block_idx < td.tail_chan)
            ? (block_idx * td.core_data)
            : (td.tail_chan * td.core_data + (block_idx - td.tail_chan) * td.core_tail);
        chan_begin_ = block_start * channel_block_;
        chan_end_ = chan_begin_ + block_count * channel_block_;
        if (chan_end_ > channels_) {
            chan_end_ = channels_;
        }

        // 设置 GM 地址
        uint64_t total_elements = static_cast<uint64_t>(channels_) * reduce_dim_;
        x_gm_.SetGlobalBuffer((__gm__ T *)x, total_elements);
        sum_gm_.SetGlobalBuffer((__gm__ float *)sum, channels_);
        sqsum_gm_.SetGlobalBuffer((__gm__ float *)squareSum, channels_);

        InitUB();
    }

    __aicore__ inline void Process()
    {
        if (core_num_ == 0 || channels_ == 0 || reduce_dim_ == 0 || chan_begin_ >= chan_end_) {
            return;
        }
        switch (format_id_) {
            case FORMAT_ID_NHWC:
                ProcessNHWC();
                break;
            case FORMAT_ID_NC1HWC0:
                ProcessNC1HWC0();
                break;
            case FORMAT_ID_NDC1HWC0:
                ProcessNDC1HWC0();
                break;
            case FORMAT_ID_NCHW:
            case FORMAT_ID_NCDHW:
            default:
                ProcessContiguous();
                break;
        }
    }

private:
    // ==================== UB 缓冲区初始化 ====================
    __aicore__ inline void InitUB()
    {
        // 6 个 fp32 缓冲区，每个 256 元素 = 1024 字节，共 6KB
        // 路径复用：contiguous / NHWC / blocked 共用这些缓冲区
        uint32_t fp32_bytes = REDUCE_CHUNK * sizeof(float);
        pipe_.InitBuffer(ub_fp32_, fp32_bytes);       // 输入 fp32 数据
        pipe_.InitBuffer(ub_sq_, fp32_bytes);          // x*x 临时
        pipe_.InitBuffer(ub_acc_sum_, fp32_bytes);     // sum 累加器
        pipe_.InitBuffer(ub_acc_sq_, fp32_bytes);      // squareSum 累加器
        pipe_.InitBuffer(ub_reduce_a_, fp32_bytes);    // 对折归约临时 A
        pipe_.InitBuffer(ub_reduce_b_, fp32_bytes);    // 对折归约临时 B
        // fp16/bf16 专用原始数据缓冲区
        if constexpr (!std::is_same_v<T, float>) {
            pipe_.InitBuffer(ub_raw_, REDUCE_CHUNK * sizeof(T));
        }
        // 输出缓冲区
        pipe_.InitBuffer(out_sum_, channel_block_ * sizeof(float));
        pipe_.InitBuffer(out_sqsum_, channel_block_ * sizeof(float));
    }

    // ==================== 对折归约：LocalTensor → 标量 ====================
    // 使用双缓冲交替 Add，保证无读写冒险
    __aicore__ inline float PairwiseReduce(LocalTensor<float> &src, uint32_t len)
    {
        if (len == 0) {
            return 0.0f;
        }
        if (len == 1) {
            return src.GetValue(0);
        }
        LocalTensor<float> a = ub_reduce_a_.Get<float>();
        LocalTensor<float> b = ub_reduce_b_.Get<float>();
        DataCopy(a, src, len);

        uint32_t cur = len;
        bool use_a = true;
        while (cur > 1) {
            uint32_t half = cur >> 1;
            if (use_a) {
                Add(b, a, a[half], half);
            } else {
                Add(a, b, b[half], half);
            }
            if (cur & 1) {
                // 奇数长度：末尾多出一个元素，追加到 half 位置
                if (use_a) {
                    b.SetValue(half, a.GetValue(cur - 1));
                } else {
                    a.SetValue(half, b.GetValue(cur - 1));
                }
                cur = half + 1;
            } else {
                cur = half;
            }
            use_a = !use_a;
        }
        return use_a ? a.GetValue(0) : b.GetValue(0);
    }

    // ==================== CopyIn：GM → UB(fp32) ====================
    // fp32 直拷；fp16/bf16 先拷原始再 Cast
    __aicore__ inline void CopyInToFP32(LocalTensor<float> &dst,
                                         GlobalTensor<T> &gm_src,
                                         uint64_t offset, uint32_t len)
    {
        if constexpr (std::is_same_v<T, float>) {
            DataCopy(dst, gm_src[offset], len);
        } else {
            LocalTensor<T> raw = ub_raw_.Get<T>();
            DataCopy(raw, gm_src[offset], len);
            Cast(dst, raw, RoundMode::CAST_RINT, len);
        }
    }

    // ==================== CopyOut：UB → GM ====================
    __aicore__ inline void WriteOut(uint32_t blk_begin, uint32_t valid_ch,
                                     LocalTensor<float> &sum_buf,
                                     LocalTensor<float> &sqsum_buf)
    {
        if (valid_ch >= WRITE_BLOCK && (blk_begin + WRITE_BLOCK <= channels_)) {
            DataCopy(sum_gm_[blk_begin], sum_buf, WRITE_BLOCK);
            DataCopy(sqsum_gm_[blk_begin], sqsum_buf, WRITE_BLOCK);
        } else {
            for (uint32_t i = 0; i < valid_ch; ++i) {
                sum_gm_.SetValue(blk_begin + i, sum_buf.GetValue(i));
                sqsum_gm_.SetValue(blk_begin + i, sqsum_buf.GetValue(i));
            }
        }
    }

    // ==================== 连续格式：NCHW / NCDHW / ND ====================
    // 通道数据在 GM 中连续，按通道逐个处理，每个通道内按 REDUCE_CHUNK 分块
    __aicore__ inline void ProcessContiguous()
    {
        LocalTensor<float> fp32 = ub_fp32_.Get<float>();
        LocalTensor<float> sq = ub_sq_.Get<float>();
        LocalTensor<float> acc_s = ub_acc_sum_.Get<float>();
        LocalTensor<float> acc_sq = ub_acc_sq_.Get<float>();
        // 归约长度上限：累加器有 REDUCE_CHUNK 个槽位，
        // reduce_len = min(reduce_dim_, REDUCE_CHUNK) 即为实际需要归约的槽位数
        uint32_t reduce_len = (reduce_dim_ > REDUCE_CHUNK) ? REDUCE_CHUNK : reduce_dim_;

        for (uint32_t blk = chan_begin_; blk < chan_end_; blk += channel_block_) {
            uint32_t valid_ch = chan_end_ - blk;
            if (valid_ch > channel_block_) {
                valid_ch = channel_block_;
            }
            LocalTensor<float> o_sum = out_sum_.Get<float>();
            LocalTensor<float> o_sqsum = out_sqsum_.Get<float>();

            for (uint32_t i = 0; i < valid_ch; ++i) {
                uint32_t cidx = blk + i;
                uint64_t base = static_cast<uint64_t>(cidx) * reduce_dim_;

                // 清零累加器
                Duplicate(acc_s, 0.0f, REDUCE_CHUNK);
                Duplicate(acc_sq, 0.0f, REDUCE_CHUNK);

                // 分块 CopyIn + Compute
                uint32_t remaining = reduce_dim_;
                uint64_t offset = 0;
                while (remaining > 0) {
                    uint32_t cur = (remaining > REDUCE_CHUNK) ? REDUCE_CHUNK : remaining;

                    // CopyIn：GM → UB(fp32)
                    CopyInToFP32(fp32, x_gm_, base + offset, cur);

                    // Compute：x*x，双路累加
                    Mul(sq, fp32, fp32, cur);
                    Add(acc_s, acc_s, fp32, cur);
                    Add(acc_sq, acc_sq, sq, cur);

                    offset += cur;
                    remaining -= cur;
                }

                // 对折归约累加器 → 标量
                o_sum.SetValue(i, PairwiseReduce(acc_s, reduce_len));
                o_sqsum.SetValue(i, PairwiseReduce(acc_sq, reduce_len));
            }

            // CopyOut
            WriteOut(blk, valid_ch, o_sum, o_sqsum);
        }
    }

    // ==================== NHWC ====================
    // 通道在最后一维，同一空间位置的 channel_block 个元素在 GM 中连续
    // 外层按通道块，内层按空间位置，每次 DataCopy channel_block 个元素
    __aicore__ inline void ProcessNHWC()
    {
        uint32_t spatial = n_ * h_ * w_;
        uint32_t stride_c = channels_;

        LocalTensor<float> fp32 = ub_fp32_.Get<float>();
        LocalTensor<float> sq = ub_sq_.Get<float>();
        LocalTensor<float> acc_s = ub_acc_sum_.Get<float>();
        LocalTensor<float> acc_sq = ub_acc_sq_.Get<float>();

        for (uint32_t blk = chan_begin_; blk < chan_end_; blk += channel_block_) {
            uint32_t valid_ch = chan_end_ - blk;
            if (valid_ch > channel_block_) {
                valid_ch = channel_block_;
            }
            LocalTensor<float> o_sum = out_sum_.Get<float>();
            LocalTensor<float> o_sqsum = out_sqsum_.Get<float>();

            // 清零 per-channel 累加器
            Duplicate(acc_s, 0.0f, valid_ch);
            Duplicate(acc_sq, 0.0f, valid_ch);

            for (uint32_t s = 0; s < spatial; ++s) {
                uint64_t base = static_cast<uint64_t>(s) * stride_c + blk;

                // CopyIn：channel_block 个元素连续
                CopyInToFP32(fp32, x_gm_, base, valid_ch);

                // Compute
                Mul(sq, fp32, fp32, valid_ch);
                Add(acc_s, acc_s, fp32, valid_ch);
                Add(acc_sq, acc_sq, sq, valid_ch);
            }

            // 累加器已经是 per-channel 标量，直接拷贝
            for (uint32_t i = 0; i < valid_ch; ++i) {
                o_sum.SetValue(i, acc_s.GetValue(i));
                o_sqsum.SetValue(i, acc_sq.GetValue(i));
            }

            WriteOut(blk, valid_ch, o_sum, o_sqsum);
        }
    }

    // ==================== NC1HWC0 (5HD) ====================
    // 逻辑通道 cidx = c1 * c0 + c_inner，同一 (n,c1,h,w) 的 C0 个元素连续
    // 由于通道块 ≤ C0(16)，可按 c0 块批量读取后按 c_inner 提取
    __aicore__ inline void ProcessNC1HWC0()
    {
        uint32_t spatial_nhw = n_ * h_ * w_;
        uint32_t stride_n = c_ * h_ * w_ * c0_;
        uint32_t stride_c1 = h_ * w_ * c0_;
        uint32_t stride_h = w_ * c0_;

        LocalTensor<float> fp32 = ub_fp32_.Get<float>();
        LocalTensor<float> sq = ub_sq_.Get<float>();
        LocalTensor<float> acc_s = ub_acc_sum_.Get<float>();
        LocalTensor<float> acc_sq = ub_acc_sq_.Get<float>();

        for (uint32_t blk = chan_begin_; blk < chan_end_; blk += channel_block_) {
            uint32_t valid_ch = chan_end_ - blk;
            if (valid_ch > channel_block_) {
                valid_ch = channel_block_;
            }
            LocalTensor<float> o_sum = out_sum_.Get<float>();
            LocalTensor<float> o_sqsum = out_sqsum_.Get<float>();

            Duplicate(acc_s, 0.0f, valid_ch);
            Duplicate(acc_sq, 0.0f, valid_ch);

            for (uint32_t s = 0; s < spatial_nhw; ++s) {
                uint32_t n_pos = s / (h_ * w_);
                uint32_t hw = s % (h_ * w_);
                uint32_t h_pos = hw / w_;
                uint32_t w_pos = hw % w_;

                // 判断当前 block 是否跨 C1 边界
                // c0_ 通常为 16，channel_block_ 为 8，大多数情况不跨
                uint32_t c1_first = blk / c0_;
                uint32_t c1_last = (blk + valid_ch - 1) / c0_;

                if (c1_first == c1_last) {
                    // 不跨 C1：一次 DataCopy 读 C0 个元素，提取 valid_ch 个
                    uint64_t base = static_cast<uint64_t>(n_pos) * stride_n
                                  + static_cast<uint64_t>(c1_first) * stride_c1
                                  + static_cast<uint64_t>(h_pos) * stride_h
                                  + static_cast<uint64_t>(w_pos) * c0_;
                    CopyInToFP32(fp32, x_gm_, base, c0_);

                    uint32_t c_inner_start = blk % c0_;
                    for (uint32_t i = 0; i < valid_ch; ++i) {
                        float v = fp32.GetValue(c_inner_start + i);
                        acc_s.SetValue(i, acc_s.GetValue(i) + v);
                        acc_sq.SetValue(i, acc_sq.GetValue(i) + v * v);
                    }
                } else {
                    // 跨 C1 边界：分两段读取
                    uint32_t c_inner_first = blk % c0_;
                    uint32_t first_len = c0_ - c_inner_first;
                    uint32_t second_len = valid_ch - first_len;

                    // 第一段
                    uint64_t base1 = static_cast<uint64_t>(n_pos) * stride_n
                                   + static_cast<uint64_t>(c1_first) * stride_c1
                                   + static_cast<uint64_t>(h_pos) * stride_h
                                   + static_cast<uint64_t>(w_pos) * c0_;
                    CopyInToFP32(fp32, x_gm_, base1, c0_);
                    for (uint32_t i = 0; i < first_len; ++i) {
                        float v = fp32.GetValue(c_inner_first + i);
                        acc_s.SetValue(i, acc_s.GetValue(i) + v);
                        acc_sq.SetValue(i, acc_sq.GetValue(i) + v * v);
                    }

                    // 第二段
                    uint64_t base2 = static_cast<uint64_t>(n_pos) * stride_n
                                   + static_cast<uint64_t>(c1_last) * stride_c1
                                   + static_cast<uint64_t>(h_pos) * stride_h
                                   + static_cast<uint64_t>(w_pos) * c0_;
                    CopyInToFP32(fp32, x_gm_, base2, c0_);
                    for (uint32_t i = 0; i < second_len; ++i) {
                        float v = fp32.GetValue(i);
                        acc_s.SetValue(first_len + i, acc_s.GetValue(first_len + i) + v);
                        acc_sq.SetValue(first_len + i, acc_sq.GetValue(first_len + i) + v * v);
                    }
                }
            }

            for (uint32_t i = 0; i < valid_ch; ++i) {
                o_sum.SetValue(i, acc_s.GetValue(i));
                o_sqsum.SetValue(i, acc_sq.GetValue(i));
            }
            WriteOut(blk, valid_ch, o_sum, o_sqsum);
        }
    }

    // ==================== NDC1HWC0 (6HD) ====================
    __aicore__ inline void ProcessNDC1HWC0()
    {
        uint32_t spatial_ndhw = n_ * d_ * h_ * w_;
        uint32_t stride_n = d_ * c_ * h_ * w_ * c0_;
        uint32_t stride_d = c_ * h_ * w_ * c0_;
        uint32_t stride_c1 = h_ * w_ * c0_;
        uint32_t stride_h = w_ * c0_;

        LocalTensor<float> fp32 = ub_fp32_.Get<float>();
        LocalTensor<float> sq = ub_sq_.Get<float>();
        LocalTensor<float> acc_s = ub_acc_sum_.Get<float>();
        LocalTensor<float> acc_sq = ub_acc_sq_.Get<float>();

        for (uint32_t blk = chan_begin_; blk < chan_end_; blk += channel_block_) {
            uint32_t valid_ch = chan_end_ - blk;
            if (valid_ch > channel_block_) {
                valid_ch = channel_block_;
            }
            LocalTensor<float> o_sum = out_sum_.Get<float>();
            LocalTensor<float> o_sqsum = out_sqsum_.Get<float>();

            Duplicate(acc_s, 0.0f, valid_ch);
            Duplicate(acc_sq, 0.0f, valid_ch);

            for (uint32_t s = 0; s < spatial_ndhw; ++s) {
                uint32_t tmp = s;
                uint32_t n_pos = tmp / (d_ * h_ * w_);
                tmp %= (d_ * h_ * w_);
                uint32_t d_pos = tmp / (h_ * w_);
                tmp %= (h_ * w_);
                uint32_t h_pos = tmp / w_;
                uint32_t w_pos = tmp % w_;

                uint32_t c1_first = blk / c0_;
                uint32_t c1_last = (blk + valid_ch - 1) / c0_;

                if (c1_first == c1_last) {
                    uint64_t base = static_cast<uint64_t>(n_pos) * stride_n
                                  + static_cast<uint64_t>(d_pos) * stride_d
                                  + static_cast<uint64_t>(c1_first) * stride_c1
                                  + static_cast<uint64_t>(h_pos) * stride_h
                                  + static_cast<uint64_t>(w_pos) * c0_;
                    CopyInToFP32(fp32, x_gm_, base, c0_);

                    uint32_t c_inner_start = blk % c0_;
                    for (uint32_t i = 0; i < valid_ch; ++i) {
                        float v = fp32.GetValue(c_inner_start + i);
                        acc_s.SetValue(i, acc_s.GetValue(i) + v);
                        acc_sq.SetValue(i, acc_sq.GetValue(i) + v * v);
                    }
                } else {
                    uint32_t c_inner_first = blk % c0_;
                    uint32_t first_len = c0_ - c_inner_first;
                    uint32_t second_len = valid_ch - first_len;

                    uint64_t base1 = static_cast<uint64_t>(n_pos) * stride_n
                                   + static_cast<uint64_t>(d_pos) * stride_d
                                   + static_cast<uint64_t>(c1_first) * stride_c1
                                   + static_cast<uint64_t>(h_pos) * stride_h
                                   + static_cast<uint64_t>(w_pos) * c0_;
                    CopyInToFP32(fp32, x_gm_, base1, c0_);
                    for (uint32_t i = 0; i < first_len; ++i) {
                        float v = fp32.GetValue(c_inner_first + i);
                        acc_s.SetValue(i, acc_s.GetValue(i) + v);
                        acc_sq.SetValue(i, acc_sq.GetValue(i) + v * v);
                    }

                    uint64_t base2 = static_cast<uint64_t>(n_pos) * stride_n
                                   + static_cast<uint64_t>(d_pos) * stride_d
                                   + static_cast<uint64_t>(c1_last) * stride_c1
                                   + static_cast<uint64_t>(h_pos) * stride_h
                                   + static_cast<uint64_t>(w_pos) * c0_;
                    CopyInToFP32(fp32, x_gm_, base2, c0_);
                    for (uint32_t i = 0; i < second_len; ++i) {
                        float v = fp32.GetValue(i);
                        acc_s.SetValue(first_len + i, acc_s.GetValue(first_len + i) + v);
                        acc_sq.SetValue(first_len + i, acc_sq.GetValue(first_len + i) + v * v);
                    }
                }
            }

            for (uint32_t i = 0; i < valid_ch; ++i) {
                o_sum.SetValue(i, acc_s.GetValue(i));
                o_sqsum.SetValue(i, acc_sq.GetValue(i));
            }
            WriteOut(blk, valid_ch, o_sum, o_sqsum);
        }
    }

    // ==================== 成员变量 ====================
    GlobalTensor<T> x_gm_;
    GlobalTensor<float> sum_gm_;
    GlobalTensor<float> sqsum_gm_;
    TPipe pipe_;

    // UB 缓冲区（所有格式路径复用）
    TBuf<TPosition::VECCALC> ub_fp32_;
    TBuf<TPosition::VECCALC> ub_sq_;
    TBuf<TPosition::VECCALC> ub_acc_sum_;
    TBuf<TPosition::VECCALC> ub_acc_sq_;
    TBuf<TPosition::VECCALC> ub_reduce_a_;
    TBuf<TPosition::VECCALC> ub_reduce_b_;
    TBuf<TPosition::VECCALC> ub_raw_;          // 仅 fp16/bf16 使用
    TBuf<TPosition::VECCALC> out_sum_;
    TBuf<TPosition::VECCALC> out_sqsum_;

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
    GM_ADDR x, GM_ADDR sum, GM_ADDR squareSum, GM_ADDR workspace, GM_ADDR tiling)
{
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
