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

constexpr uint32_t FORMAT_ID_ND = 0U;
constexpr uint32_t FORMAT_ID_NCHW = 1U;
constexpr uint32_t FORMAT_ID_NHWC = 2U;
constexpr uint32_t FORMAT_ID_NCDHW = 3U;
constexpr uint32_t FORMAT_ID_NC1HWC0 = 4U;
constexpr uint32_t FORMAT_ID_NDC1HWC0 = 5U;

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
        tiling_key_ = td->tiling_key;
        core_num_ = td->core_num;
        used_core_num_ = td->used_core_num;
        channels_ = td->channels;
        reduce_dim_ = td->reduce_dim;

        reduce_tile_ = td->reduce_tile;
        reduce_tile_num_ = td->reduce_tile_num;
        reduce_tail_ = td->reduce_tail;

        spatial_tile_ = td->spatial_tile;
        spatial_tile_num_ = td->spatial_tile_num;
        spatial_tail_ = td->spatial_tail;

        use_double_buffer_ = td->use_double_buffer;
        vector_block_ = td->vector_block;

        channel_block_ = td->channel_block;
        channel_block_num_ = td->channel_block_num;

        format_id_ = td->format_id;

        n_ = td->n_dim;
        c_ = td->c_dim;
        d_ = td->d_dim;
        h_ = td->h_dim;
        w_ = td->w_dim;
        c0_ = td->c0_dim;

        const uint32_t blockCount = (blockIdx < td->tail_chan) ? td->core_data : td->core_tail;
        const uint32_t blockStart = (blockIdx < td->tail_chan)
            ? (blockIdx * td->core_data)
            : (td->tail_chan * td->core_data + (blockIdx - td->tail_chan) * td->core_tail);

        chan_begin_ = blockStart * channel_block_;
        chan_end_ = chan_begin_ + blockCount * channel_block_;
        if (chan_end_ > channels_) {
            chan_end_ = channels_;
        }

        const uint64_t totalElements = static_cast<uint64_t>(channels_) * static_cast<uint64_t>(reduce_dim_);
        x_gm_.SetGlobalBuffer((__gm__ T *)x, totalElements);
        sum_gm_.SetGlobalBuffer((__gm__ float *)sum, channels_);
        sqsum_gm_.SetGlobalBuffer((__gm__ float *)squareSum, channels_);

        InitUB();
    }

    __aicore__ inline void Process()
    {
        if (used_core_num_ == 0U || channels_ == 0U || reduce_dim_ == 0U || chan_begin_ >= chan_end_) {
            return;
        }

        switch (tiling_key_) {
            case BNTR_KEY_NCX_SMALL:
            case BNTR_KEY_NCX_LARGE:
                if (format_id_ == FORMAT_ID_NCDHW) {
                    ProcessNCX(d_ * h_ * w_);
                } else {
                    ProcessNCX(h_ * w_);
                }
                break;

            case BNTR_KEY_NHWC_SMALL:
            case BNTR_KEY_NHWC_LARGE:
                ProcessNHWC();
                break;

            case BNTR_KEY_BLOCKED_SMALL:
            case BNTR_KEY_BLOCKED_LARGE:
                if (format_id_ == FORMAT_ID_NDC1HWC0) {
                    ProcessNDC1HWC0();
                } else {
                    ProcessNC1HWC0();
                }
                break;

            case BNTR_KEY_FALLBACK:
            default:
                ProcessFallback();
                break;
        }
    }

private:
    __aicore__ inline void InitUB()
    {
        uint32_t maxIoElem = reduce_tile_;
        if (spatial_tile_ * channel_block_ > maxIoElem) {
            maxIoElem = spatial_tile_ * channel_block_;
        }
        if (maxIoElem == 0U) {
            maxIoElem = channel_block_;
        }
        if (maxIoElem == 0U) {
            maxIoElem = 1U;
        }

        pipe_.InitBuffer(ub_raw_, maxIoElem * sizeof(T));
        pipe_.InitBuffer(ub_fp32_, maxIoElem * sizeof(float));
        pipe_.InitBuffer(ub_sq_, maxIoElem * sizeof(float));
        pipe_.InitBuffer(ub_red_, maxIoElem * sizeof(float));

        pipe_.InitBuffer(ub_acc_sum_, channel_block_ * sizeof(float));
        pipe_.InitBuffer(ub_acc_sq_, channel_block_ * sizeof(float));

        pipe_.InitBuffer(out_sum_, channel_block_ * sizeof(float));
        pipe_.InitBuffer(out_sqsum_, channel_block_ * sizeof(float));
    }

    __aicore__ inline void CopyInToFP32(LocalTensor<float> &dst,
                                        uint64_t offset,
                                        uint32_t len)
    {
        if constexpr (std::is_same_v<T, float>) {
            DataCopy(dst, x_gm_[offset], len);
        } else {
            LocalTensor<T> raw = ub_raw_.Get<T>();
            DataCopy(raw, x_gm_[offset], len);
            if constexpr (std::is_same_v<T, half>) {
                Cast(dst, raw, RoundMode::CAST_NONE, len);
            } else {
                Cast(dst, raw, RoundMode::CAST_RINT, len);
            }
        }
    }

    __aicore__ inline void ComputeSquare(LocalTensor<float> &dst,
                                         LocalTensor<float> &src,
                                         uint32_t len)
    {
        Mul(dst, src, src, len);
    }

    __aicore__ inline float ReduceWhole(LocalTensor<float> &src,
                                        uint32_t len,
                                        LocalTensor<float> &tmp)
    {
        if (len == 0U) {
            return 0.0f;
        }

        const uint32_t repeatTimes = (len + 63U) / 64U;
        const uint32_t paddedLen = repeatTimes * 64U;

        for (uint32_t i = len; i < paddedLen; ++i) {
            src.SetValue(i, 0.0f);
        }

        WholeReduceSum<float>(tmp, src, 64, repeatTimes, 1, 1, 8);

        float sum = 0.0f;
        for (uint32_t i = 0U; i < repeatTimes; ++i) {
            sum += tmp.GetValue(i);
        }
        return sum;
    }

    __aicore__ inline void GatherSubRange(LocalTensor<float> &dst,
                                          LocalTensor<float> &src,
                                          uint32_t start,
                                          uint32_t len)
    {
        for (uint32_t i = 0U; i < len; ++i) {
            dst.SetValue(i, src.GetValue(start + i));
        }
    }

    __aicore__ inline void WriteOutBlock(uint32_t blkBegin,
                                         uint32_t validCh,
                                         LocalTensor<float> &sumBuf,
                                         LocalTensor<float> &sqsumBuf)
    {
        for (uint32_t i = 0U; i < validCh; ++i) {
            sum_gm_.SetValue(blkBegin + i, sumBuf.GetValue(i));
            sqsum_gm_.SetValue(blkBegin + i, sqsumBuf.GetValue(i));
        }
    }

    __aicore__ inline void ProcessNCX(uint32_t spatialPerBatch)
    {
        LocalTensor<float> fp32 = ub_fp32_.Get<float>();
        LocalTensor<float> sqBuf = ub_sq_.Get<float>();
        LocalTensor<float> redTmp = ub_red_.Get<float>();
        LocalTensor<float> oSum = out_sum_.Get<float>();
        LocalTensor<float> oSq = out_sqsum_.Get<float>();

        uint32_t tile = reduce_tile_;
        if (tile == 0U || tile > spatialPerBatch) {
            tile = spatialPerBatch;
        }

        for (uint32_t blk = chan_begin_; blk < chan_end_; blk += channel_block_) {
            uint32_t validCh = chan_end_ - blk;
            if (validCh > channel_block_) {
                validCh = channel_block_;
            }

            for (uint32_t i = 0U; i < validCh; ++i) {
                const uint32_t cidx = blk + i;
                float sumVal = 0.0f;
                float sqVal = 0.0f;

                for (uint32_t nIdx = 0U; nIdx < n_; ++nIdx) {
                    const uint64_t channelBase =
                        (static_cast<uint64_t>(nIdx) * c_ + cidx) *
                        static_cast<uint64_t>(spatialPerBatch);

                    uint32_t offset = 0U;
                    while (offset < spatialPerBatch) {
                        const uint32_t cur =
                            ((spatialPerBatch - offset) > tile) ? tile : (spatialPerBatch - offset);

                        CopyInToFP32(fp32, channelBase + offset, cur);
                        ComputeSquare(sqBuf, fp32, cur);

                        sumVal += ReduceWhole(fp32, cur, redTmp);
                        sqVal += ReduceWhole(sqBuf, cur, redTmp);

                        offset += cur;
                    }
                }

                oSum.SetValue(i, sumVal);
                oSq.SetValue(i, sqVal);
            }

            WriteOutBlock(blk, validCh, oSum, oSq);
        }
    }
    __aicore__ inline void ProcessNHWC()
    {
        LocalTensor<float> fp32 = ub_fp32_.Get<float>();
        LocalTensor<float> sqBuf = ub_sq_.Get<float>();
        LocalTensor<float> accS = ub_acc_sum_.Get<float>();
        LocalTensor<float> accSq = ub_acc_sq_.Get<float>();

        const uint32_t spatial = reduce_dim_;
        const uint32_t tile = (spatial_tile_ == 0U) ? spatial : spatial_tile_;

        for (uint32_t blk = chan_begin_; blk < chan_end_; blk += channel_block_) {
            uint32_t validCh = chan_end_ - blk;
            if (validCh > channel_block_) {
                validCh = channel_block_;
            }

            Duplicate(accS, 0.0f, validCh);
            Duplicate(accSq, 0.0f, validCh);

            uint32_t spBase = 0U;
            while (spBase < spatial) {
                uint32_t curSp = spatial - spBase;
                if (curSp > tile) {
                    curSp = tile;
                }

                // 这里不是一次 DataCopy 全 tile，因为你当前工程的 CopyInToFP32
                // 还是按连续段实现。为了先对齐工程、减少编译风险，这里保留
                // “逐 row 搬入，但 tile 提大”的结构。
                for (uint32_t s = 0U; s < curSp; ++s) {
                    const uint64_t gmBase =
                        static_cast<uint64_t>(spBase + s) *
                        static_cast<uint64_t>(channels_) + blk;

                    CopyInToFP32(fp32, gmBase, validCh);
                    ComputeSquare(sqBuf, fp32, validCh);

                    // 注意：这里维持你之前那版能打出 8ms profile 的写法
                    Add(accS, accS, fp32, validCh);
                    Add(accSq, accSq, sqBuf, validCh);
                }

                spBase += curSp;
            }

            WriteOutBlock(blk, validCh, accS, accSq);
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

            Duplicate(accS, 0.0f, validCh);
            Duplicate(accSq, 0.0f, validCh);

            const uint32_t c1Idx = blk / c0_;
            const uint32_t laneBegin = blk % c0_;

            for (uint32_t nIdx = 0U; nIdx < n_; ++nIdx) {
                for (uint32_t hIdx = 0U; hIdx < h_; ++hIdx) {
                    for (uint32_t wIdx = 0U; wIdx < w_; ++wIdx) {
                        const uint64_t base =
                            static_cast<uint64_t>(nIdx) * c_ * h_ * w_ * c0_ +
                            static_cast<uint64_t>(c1Idx) * h_ * w_ * c0_ +
                            static_cast<uint64_t>(hIdx) * w_ * c0_ +
                            static_cast<uint64_t>(wIdx) * c0_;

                        CopyInToFP32(fp32, base, c0_);
                        ComputeSquare(sqBuf, fp32, c0_);

                        for (uint32_t i = 0U; i < validCh; ++i) {
                            const float sumVal = accS.GetValue(i) + fp32.GetValue(laneBegin + i);
                            const float sqVal = accSq.GetValue(i) + sqBuf.GetValue(laneBegin + i);
                            accS.SetValue(i, sumVal);
                            accSq.SetValue(i, sqVal);
                        }
                    }
                }
            }

            WriteOutBlock(blk, validCh, accS, accSq);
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

            Duplicate(accS, 0.0f, validCh);
            Duplicate(accSq, 0.0f, validCh);

            const uint32_t c1Idx = blk / c0_;
            const uint32_t laneBegin = blk % c0_;

            for (uint32_t nIdx = 0U; nIdx < n_; ++nIdx) {
                for (uint32_t dIdx = 0U; dIdx < d_; ++dIdx) {
                    for (uint32_t hIdx = 0U; hIdx < h_; ++hIdx) {
                        for (uint32_t wIdx = 0U; wIdx < w_; ++wIdx) {
                            const uint64_t base =
                                static_cast<uint64_t>(nIdx) * d_ * c_ * h_ * w_ * c0_ +
                                static_cast<uint64_t>(dIdx) * c_ * h_ * w_ * c0_ +
                                static_cast<uint64_t>(c1Idx) * h_ * w_ * c0_ +
                                static_cast<uint64_t>(hIdx) * w_ * c0_ +
                                static_cast<uint64_t>(wIdx) * c0_;

                            CopyInToFP32(fp32, base, c0_);
                            ComputeSquare(sqBuf, fp32, c0_);

                            for (uint32_t i = 0U; i < validCh; ++i) {
                                const float sumVal = accS.GetValue(i) + fp32.GetValue(laneBegin + i);
                                const float sqVal = accSq.GetValue(i) + sqBuf.GetValue(laneBegin + i);
                                accS.SetValue(i, sumVal);
                                accSq.SetValue(i, sqVal);
                            }
                        }
                    }
                }
            }

            WriteOutBlock(blk, validCh, accS, accSq);
        }
    }

    __aicore__ inline void ProcessFallback()
    {
        LocalTensor<float> fp32 = ub_fp32_.Get<float>();
        LocalTensor<float> sqBuf = ub_sq_.Get<float>();
        LocalTensor<float> redTmp = ub_red_.Get<float>();
        LocalTensor<float> oSum = out_sum_.Get<float>();
        LocalTensor<float> oSq = out_sqsum_.Get<float>();

        uint32_t tile = reduce_tile_;
        if (tile == 0U) {
            tile = reduce_dim_;
        }
        if (tile > reduce_dim_) {
            tile = reduce_dim_;
        }

        for (uint32_t blk = chan_begin_; blk < chan_end_; blk += channel_block_) {
            uint32_t validCh = chan_end_ - blk;
            if (validCh > channel_block_) {
                validCh = channel_block_;
            }

            for (uint32_t i = 0U; i < validCh; ++i) {
                const uint32_t cidx = blk + i;
                const uint64_t base = static_cast<uint64_t>(cidx) * static_cast<uint64_t>(reduce_dim_);

                float sumVal = 0.0f;
                float sqVal = 0.0f;

                uint32_t remaining = reduce_dim_;
                uint64_t offset = 0U;
                while (remaining > 0U) {
                    uint32_t cur = (remaining > tile) ? tile : remaining;
                    CopyInToFP32(fp32, base + offset, cur);
                    ComputeSquare(sqBuf, fp32, cur);
                    sumVal += ReduceWhole(fp32, cur, redTmp);
                    sqVal += ReduceWhole(sqBuf, cur, redTmp);
                    remaining -= cur;
                    offset += cur;
                }

                oSum.SetValue(i, sumVal);
                oSq.SetValue(i, sqVal);
            }

            WriteOutBlock(blk, validCh, oSum, oSq);
        }
    }

private:
    GlobalTensor<T> x_gm_;
    GlobalTensor<float> sum_gm_;
    GlobalTensor<float> sqsum_gm_;

    TPipe pipe_;
    TBuf<TPosition::VECCALC> ub_raw_;
    TBuf<TPosition::VECCALC> ub_fp32_;
    TBuf<TPosition::VECCALC> ub_sq_;
    TBuf<TPosition::VECCALC> ub_red_;
    TBuf<TPosition::VECCALC> ub_acc_sum_;
    TBuf<TPosition::VECCALC> ub_acc_sq_;
    TBuf<TPosition::VECCALC> out_sum_;
    TBuf<TPosition::VECCALC> out_sqsum_;

    uint32_t tiling_key_ = BNTR_KEY_FALLBACK;
    uint32_t core_num_ = 1U;
    uint32_t used_core_num_ = 1U;
    uint32_t channels_ = 0U;
    uint32_t reduce_dim_ = 0U;

    uint32_t reduce_tile_ = 0U;
    uint32_t reduce_tile_num_ = 0U;
    uint32_t reduce_tail_ = 0U;

    uint32_t spatial_tile_ = 0U;
    uint32_t spatial_tile_num_ = 0U;
    uint32_t spatial_tail_ = 0U;

    uint32_t use_double_buffer_ = 0U;
    uint32_t vector_block_ = 1U;

    uint32_t channel_block_ = 1U;
    uint32_t channel_block_num_ = 1U;

    uint32_t chan_begin_ = 0U;
    uint32_t chan_end_ = 0U;
    uint32_t format_id_ = FORMAT_ID_ND;

    uint32_t n_ = 1U;
    uint32_t c_ = 1U;
    uint32_t d_ = 1U;
    uint32_t h_ = 1U;
    uint32_t w_ = 1U;
    uint32_t c0_ = 1U;
};

}  // namespace NsBnTrainingReduce

#endif  // BN_TRAINING_REDUCE_H_