/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the CANN Open Software License Agreement Version 2.0.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BN_TRAINING_REDUCE_H_
#define BN_TRAINING_REDUCE_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "bn_training_reduce_tiling_data.h"
#include "bn_training_reduce_tiling_key.h"

using namespace AscendC;

namespace NsBnTrainingReduce {

constexpr uint32_t FORMAT_ID_ND = 0;
constexpr uint32_t FORMAT_ID_NCHW = 1;
constexpr uint32_t FORMAT_ID_NHWC = 2;
constexpr uint32_t FORMAT_ID_NCDHW = 3;
constexpr uint32_t FORMAT_ID_NC1HWC0 = 4;
constexpr uint32_t FORMAT_ID_NDC1HWC0 = 5;

constexpr uint32_t REDUCE_CHUNK = 256;
constexpr uint32_t WRITE_BLOCK = 8;

__aicore__ inline uint32_t AlignUp32(uint32_t x)
{
    return (x + 31U) & (~31U);
}

template <typename T>
class KernelBnTrainingReduce {
public:
    __aicore__ inline KernelBnTrainingReduce() {}

    __aicore__ inline void Init(GM_ADDR x,
                                GM_ADDR sum,
                                GM_ADDR squareSum,
                                uint32_t blockIdx,
                                const BnTrainingReduceTilingData *td)
    {
        core_num_ = td->core_num;
        channels_ = td->channels;
        reduce_dim_ = td->reduce_dim;

        reduce_tile_ = td->reduce_tile;
        reduce_tile_num_ = td->reduce_tile_num;
        reduce_tail_ = td->reduce_tail;
        use_double_buffer_ = td->use_double_buffer;

        channel_block_ = td->channel_block;
        format_id_ = td->format_id;

        n_ = td->n_dim;
        c_ = td->c_dim;
        d_ = td->d_dim;
        h_ = td->h_dim;
        w_ = td->w_dim;
        c0_ = td->c0_dim;

        uint32_t blockCount = (blockIdx < td->tail_chan) ? td->core_data : td->core_tail;
        uint32_t blockStart = (blockIdx < td->tail_chan)
            ? (blockIdx * td->core_data)
            : (td->tail_chan * td->core_data + (blockIdx - td->tail_chan) * td->core_tail);

        chan_begin_ = blockStart * channel_block_;
        chan_end_ = chan_begin_ + blockCount * channel_block_;
        if (chan_end_ > channels_) {
            chan_end_ = channels_;
        }

        uint64_t totalElements = static_cast<uint64_t>(channels_) * reduce_dim_;
        x_gm_.SetGlobalBuffer((__gm__ T *)x, totalElements);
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
            case FORMAT_ID_NCHW:
                ProcessNCx(h_ * w_);
                break;
            case FORMAT_ID_NCDHW:
                ProcessNCx(d_ * h_ * w_);
                break;
            case FORMAT_ID_NHWC:
                ProcessNHWC();
                break;
            case FORMAT_ID_NC1HWC0:
                ProcessNC1HWC0();
                break;
            case FORMAT_ID_NDC1HWC0:
                ProcessNDC1HWC0();
                break;
            case FORMAT_ID_ND:
            default:
                ProcessContiguous();
                break;
        }
    }

private:
    __aicore__ inline void InitUB()
    {
        uint32_t fp32Bytes = AlignUp32(REDUCE_CHUNK * sizeof(float));
        pipe_.InitBuffer(ub_fp32_, fp32Bytes);
        pipe_.InitBuffer(ub_sq_, fp32Bytes);
        pipe_.InitBuffer(ub_acc_sum_, fp32Bytes);
        pipe_.InitBuffer(ub_acc_sq_, fp32Bytes);
        pipe_.InitBuffer(ub_reduce_a_, fp32Bytes);
        pipe_.InitBuffer(ub_reduce_b_, fp32Bytes);

        if constexpr (!std::is_same_v<T, float>) {
            pipe_.InitBuffer(ub_raw_, AlignUp32(REDUCE_CHUNK * sizeof(T)));
        }

        pipe_.InitBuffer(out_sum_, AlignUp32(channel_block_ * sizeof(float)));
        pipe_.InitBuffer(out_sqsum_, AlignUp32(channel_block_ * sizeof(float)));
    }

    __aicore__ inline float PairwiseReduce(LocalTensor<float> &src, uint32_t len)
    {
        if (len == 0U) {
            return 0.0f;
        }
        if (len == 1U) {
            return src.GetValue(0);
        }

        LocalTensor<float> a = ub_reduce_a_.Get<float>();
        LocalTensor<float> b = ub_reduce_b_.Get<float>();
        DataCopy(a, src, len);

        uint32_t cur = len;
        bool useA = true;
        while (cur > 1U) {
            uint32_t half = cur >> 1U;
            if (useA) {
                Add(b, a, a[half], half);
            } else {
                Add(a, b, b[half], half);
            }

            if ((cur & 1U) != 0U) {
                if (useA) {
                    b.SetValue(half, a.GetValue(cur - 1U));
                } else {
                    a.SetValue(half, b.GetValue(cur - 1U));
                }
                cur = half + 1U;
            } else {
                cur = half;
            }
            useA = !useA;
        }

        return useA ? a.GetValue(0) : b.GetValue(0);
    }

    __aicore__ inline void CopyInToFP32(LocalTensor<float> &dst,
                                        GlobalTensor<T> &gmSrc,
                                        uint64_t offset,
                                        uint32_t len)
    {
        if constexpr (std::is_same_v<T, float>) {
            DataCopy(dst, gmSrc[offset], len);
        } else if constexpr (std::is_same_v<T, half>) {
            LocalTensor<T> raw = ub_raw_.Get<T>();
            DataCopy(raw, gmSrc[offset], len);
            for (uint32_t i = 0; i < len; ++i) {
                dst.SetValue(i, static_cast<float>(raw.GetValue(i)));
            }
        } else {
            LocalTensor<T> raw = ub_raw_.Get<T>();
            DataCopy(raw, gmSrc[offset], len);
            Cast(dst, raw, RoundMode::CAST_RINT, len);
        }
    }

    __aicore__ inline void CopyNHWCBlockToFP32(LocalTensor<float> &dst,
                                               uint64_t base,
                                               uint32_t len)
    {
        if constexpr (std::is_same_v<T, float>) {
            for (uint32_t i = 0; i < len; ++i) {
                dst.SetValue(i, x_gm_.GetValue(base + i));
            }
        } else if constexpr (std::is_same_v<T, half>) {
            for (uint32_t i = 0; i < len; ++i) {
                dst.SetValue(i, static_cast<float>(x_gm_.GetValue(base + i)));
            }
        } else {
            LocalTensor<T> raw = ub_raw_.Get<T>();
            LocalTensor<float> tmp = ub_fp32_.Get<float>();
            for (uint32_t i = 0; i < len; ++i) {
                DataCopy(raw, x_gm_[base + i], 1);
                Cast(tmp, raw, RoundMode::CAST_RINT, 1);
                dst.SetValue(i, tmp.GetValue(0));
            }
        }
    }

    __aicore__ inline void ComputeSquare(LocalTensor<float> &dst,
                                         LocalTensor<float> &src,
                                         uint32_t len)
    {
        Mul(dst, src, src, len);
    }

    __aicore__ inline void ReduceTile(LocalTensor<float> &src,
                                      LocalTensor<float> &sq,
                                      uint32_t len,
                                      float &sumVal,
                                      float &sqsumVal)
    {
        sumVal += PairwiseReduce(src, len);
        sqsumVal += PairwiseReduce(sq, len);
    }

    __aicore__ inline void WriteOut(uint32_t blkBegin,
                                    uint32_t validCh,
                                    LocalTensor<float> &sumBuf,
                                    LocalTensor<float> &sqsumBuf)
    {
        for (uint32_t i = 0; i < validCh; ++i) {
            sum_gm_.SetValue(blkBegin + i, sumBuf.GetValue(i));
            sqsum_gm_.SetValue(blkBegin + i, sqsumBuf.GetValue(i));
        }
    }

    __aicore__ inline void ProcessContiguous()
    {
        LocalTensor<float> fp32 = ub_fp32_.Get<float>();
        LocalTensor<float> sqBuf = ub_sq_.Get<float>();

        uint32_t tile = reduce_tile_;
        if (tile == 0U || tile > REDUCE_CHUNK) {
            tile = REDUCE_CHUNK;
        }

        for (uint32_t blk = chan_begin_; blk < chan_end_; blk += channel_block_) {
            uint32_t validCh = chan_end_ - blk;
            if (validCh > channel_block_) {
                validCh = channel_block_;
            }

            LocalTensor<float> oSum = out_sum_.Get<float>();
            LocalTensor<float> oSqsum = out_sqsum_.Get<float>();

            for (uint32_t i = 0; i < validCh; ++i) {
                uint32_t cidx = blk + i;
                uint64_t base = static_cast<uint64_t>(cidx) * reduce_dim_;

                float sumVal = 0.0f;
                float sqsumVal = 0.0f;

                uint32_t remaining = reduce_dim_;
                uint64_t offset = 0U;
                while (remaining > 0U) {
                    uint32_t cur = (remaining > tile) ? tile : remaining;

                    CopyInToFP32(fp32, x_gm_, base + offset, cur);
                    ComputeSquare(sqBuf, fp32, cur);
                    ReduceTile(fp32, sqBuf, cur, sumVal, sqsumVal);

                    offset += cur;
                    remaining -= cur;
                }

                oSum.SetValue(i, sumVal);
                oSqsum.SetValue(i, sqsumVal);
            }

            WriteOut(blk, validCh, oSum, oSqsum);
        }
    }

    __aicore__ inline void ProcessNCx(uint32_t spatial)
    {
        LocalTensor<float> fp32 = ub_fp32_.Get<float>();
        LocalTensor<float> sqBuf = ub_sq_.Get<float>();

        uint32_t tile = reduce_tile_;
        if (tile == 0U || tile > REDUCE_CHUNK) {
            tile = REDUCE_CHUNK;
        }
        if (tile > spatial) {
            tile = spatial;
        }

        for (uint32_t blk = chan_begin_; blk < chan_end_; blk += channel_block_) {
            uint32_t validCh = chan_end_ - blk;
            if (validCh > channel_block_) {
                validCh = channel_block_;
            }

            LocalTensor<float> oSum = out_sum_.Get<float>();
            LocalTensor<float> oSqsum = out_sqsum_.Get<float>();

            for (uint32_t i = 0; i < validCh; ++i) {
                uint32_t cidx = blk + i;
                float sumVal = 0.0f;
                float sqsumVal = 0.0f;

                for (uint32_t nIdx = 0; nIdx < n_; ++nIdx) {
                    uint64_t channelBase =
                        (static_cast<uint64_t>(nIdx) * c_ + cidx) * spatial;

                    uint32_t remaining = spatial;
                    uint64_t offset = 0U;
                    while (remaining > 0U) {
                        uint32_t cur = (remaining > tile) ? tile : remaining;

                        CopyInToFP32(fp32, x_gm_, channelBase + offset, cur);
                        ComputeSquare(sqBuf, fp32, cur);
                        ReduceTile(fp32, sqBuf, cur, sumVal, sqsumVal);

                        offset += cur;
                        remaining -= cur;
                    }
                }

                oSum.SetValue(i, sumVal);
                oSqsum.SetValue(i, sqsumVal);
            }

            WriteOut(blk, validCh, oSum, oSqsum);
        }
    }

    __aicore__ inline void ProcessNHWC()
    {
        uint32_t spatial = n_ * h_ * w_;
        uint32_t strideC = channels_;

        LocalTensor<float> fp32 = ub_fp32_.Get<float>();
        LocalTensor<float> sqBuf = ub_sq_.Get<float>();
        LocalTensor<float> accS = ub_acc_sum_.Get<float>();
        LocalTensor<float> accSq = ub_acc_sq_.Get<float>();

        for (uint32_t blk = chan_begin_; blk < chan_end_; blk += channel_block_) {
            uint32_t validCh = chan_end_ - blk;
            if (validCh > channel_block_) {
                validCh = channel_block_;
            }

            LocalTensor<float> oSum = out_sum_.Get<float>();
            LocalTensor<float> oSqsum = out_sqsum_.Get<float>();

            Duplicate(accS, 0.0f, validCh);
            Duplicate(accSq, 0.0f, validCh);

            for (uint32_t s = 0; s < spatial; ++s) {
                uint64_t base = static_cast<uint64_t>(s) * strideC + blk;

                CopyNHWCBlockToFP32(fp32, base, validCh);
                ComputeSquare(sqBuf, fp32, validCh);

                Add(accS, accS, fp32, validCh);
                Add(accSq, accSq, sqBuf, validCh);
            }

            for (uint32_t i = 0; i < validCh; ++i) {
                oSum.SetValue(i, accS.GetValue(i));
                oSqsum.SetValue(i, accSq.GetValue(i));
            }

            WriteOut(blk, validCh, oSum, oSqsum);
        }
    }

    __aicore__ inline void ProcessNC1HWC0()
    {
        LocalTensor<float> fp32 = ub_fp32_.Get<float>();
        LocalTensor<float> sqBuf = ub_sq_.Get<float>();
        LocalTensor<float> accS = ub_acc_sum_.Get<float>();
        LocalTensor<float> accSq = ub_acc_sq_.Get<float>();

        for (uint32_t blk = chan_begin_; blk < chan_end_; blk += channel_block_) {
            uint32_t validCh = chan_end_ - blk;
            if (validCh > channel_block_) {
                validCh = channel_block_;
            }

            LocalTensor<float> oSum = out_sum_.Get<float>();
            LocalTensor<float> oSqsum = out_sqsum_.Get<float>();

            Duplicate(accS, 0.0f, validCh);
            Duplicate(accSq, 0.0f, validCh);

            uint32_t c1Idx = blk / c0_;
            uint32_t laneBegin = blk % c0_;

            for (uint32_t nIdx = 0; nIdx < n_; ++nIdx) {
                for (uint32_t hIdx = 0; hIdx < h_; ++hIdx) {
                    for (uint32_t wIdx = 0; wIdx < w_; ++wIdx) {
                        uint64_t base =
                            static_cast<uint64_t>(nIdx) * c_ * h_ * w_ * c0_ +
                            static_cast<uint64_t>(c1Idx) * h_ * w_ * c0_ +
                            static_cast<uint64_t>(hIdx) * w_ * c0_ +
                            static_cast<uint64_t>(wIdx) * c0_;

                        CopyInToFP32(fp32, x_gm_, base, c0_);
                        ComputeSquare(sqBuf, fp32, c0_);

                        Add(accS, accS, fp32[laneBegin], validCh);
                        Add(accSq, accSq, sqBuf[laneBegin], validCh);
                    }
                }
            }

            for (uint32_t i = 0; i < validCh; ++i) {
                oSum.SetValue(i, accS.GetValue(i));
                oSqsum.SetValue(i, accSq.GetValue(i));
            }

            WriteOut(blk, validCh, oSum, oSqsum);
        }
    }

    __aicore__ inline void ProcessNDC1HWC0()
    {
        LocalTensor<float> fp32 = ub_fp32_.Get<float>();
        LocalTensor<float> sqBuf = ub_sq_.Get<float>();
        LocalTensor<float> accS = ub_acc_sum_.Get<float>();
        LocalTensor<float> accSq = ub_acc_sq_.Get<float>();

        for (uint32_t blk = chan_begin_; blk < chan_end_; blk += channel_block_) {
            uint32_t validCh = chan_end_ - blk;
            if (validCh > channel_block_) {
                validCh = channel_block_;
            }

            LocalTensor<float> oSum = out_sum_.Get<float>();
            LocalTensor<float> oSqsum = out_sqsum_.Get<float>();

            Duplicate(accS, 0.0f, validCh);
            Duplicate(accSq, 0.0f, validCh);

            uint32_t c1Idx = blk / c0_;
            uint32_t laneBegin = blk % c0_;

            for (uint32_t nIdx = 0; nIdx < n_; ++nIdx) {
                for (uint32_t dIdx = 0; dIdx < d_; ++dIdx) {
                    for (uint32_t hIdx = 0; hIdx < h_; ++hIdx) {
                        for (uint32_t wIdx = 0; wIdx < w_; ++wIdx) {
                            uint64_t base =
                                static_cast<uint64_t>(nIdx) * d_ * c_ * h_ * w_ * c0_ +
                                static_cast<uint64_t>(dIdx) * c_ * h_ * w_ * c0_ +
                                static_cast<uint64_t>(c1Idx) * h_ * w_ * c0_ +
                                static_cast<uint64_t>(hIdx) * w_ * c0_ +
                                static_cast<uint64_t>(wIdx) * c0_;

                            CopyInToFP32(fp32, x_gm_, base, c0_);
                            ComputeSquare(sqBuf, fp32, c0_);

                            Add(accS, accS, fp32[laneBegin], validCh);
                            Add(accSq, accSq, sqBuf[laneBegin], validCh);
                        }
                    }
                }
            }

            for (uint32_t i = 0; i < validCh; ++i) {
                oSum.SetValue(i, accS.GetValue(i));
                oSqsum.SetValue(i, accSq.GetValue(i));
            }

            WriteOut(blk, validCh, oSum, oSqsum);
        }
    }

private:
    GlobalTensor<T> x_gm_;
    GlobalTensor<float> sum_gm_;
    GlobalTensor<float> sqsum_gm_;

    TPipe pipe_;

    TBuf<TPosition::VECCALC> ub_fp32_;
    TBuf<TPosition::VECCALC> ub_sq_;
    TBuf<TPosition::VECCALC> ub_acc_sum_;
    TBuf<TPosition::VECCALC> ub_acc_sq_;
    TBuf<TPosition::VECCALC> ub_reduce_a_;
    TBuf<TPosition::VECCALC> ub_reduce_b_;
    TBuf<TPosition::VECCALC> ub_raw_;
    TBuf<TPosition::VECCALC> out_sum_;
    TBuf<TPosition::VECCALC> out_sqsum_;

    uint32_t core_num_ = 1;
    uint32_t channels_ = 0;
    uint32_t reduce_dim_ = 0;

    uint32_t reduce_tile_ = 0;
    uint32_t reduce_tile_num_ = 0;
    uint32_t reduce_tail_ = 0;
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

}  // namespace NsBnTrainingReduce

#endif  // BN_TRAINING_REDUCE_H_