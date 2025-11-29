// op_kernel/log_softmax_grad.h
#ifndef LOG_SOFTMAX_GRAD_KERNEL_H_
#define LOG_SOFTMAX_GRAD_KERNEL_H_

#include "kernel_operator.h"
#include "log_softmax_grad_tiling_data.h"

#include <algorithm>
#include <cstdint>

// ================== 关键补丁：给模板编译生成的 kernel_meta 提供 matmul::clearWorkspace ==================
// 一些高性能模板（包括你现在这个 flow）在生成的 kernel_meta_*.cpp 里会统一调用
//   matmul::clearWorkspace(workspace);
// 对于 LogSoftmaxGrad 这种非 matmul 算子，我们提供一个空实现即可，避免 undefined symbol。
namespace matmul {
__aicore__ inline void clearWorkspace(__gm__ uint8_t *workspace)
{
    // LogSoftmaxGrad 不用 cube/matmul 的 GM workspace，这里啥也不用干
}
} // namespace matmul
// ============================================================================

namespace NsLogSoftmaxGrad {

using namespace AscendC;

static constexpr int32_t UB_BYTES_MAX   = 192 * 1024;
static constexpr int32_t MTE_BLOCK_SIZE = 32;

__aicore__ inline int32_t AlignUpBlock(int32_t elems, int32_t elemBytes)
{
    const int32_t perBlk = MTE_BLOCK_SIZE / elemBytes;
    return ((elems + perBlk - 1) / perBlk) * perBlk;
}

// 这里沿用你原来 Kernel<T> 的逻辑，只是类名改为 LogSoftmaxGrad<T>
template <typename T>
class LogSoftmaxGrad {
public:
    __aicore__ inline void Init(GM_ADDR y, GM_ADDR gy, GM_ADDR gx,
                                GM_ADDR /*workspace*/,
                                const LogSoftmaxGradTilingData *td)
    {
        yGm_.SetGlobalBuffer((__gm__ T*)y);
        gyGm_.SetGlobalBuffer((__gm__ T*)gy);
        gxGm_.SetGlobalBuffer((__gm__ T*)gx);

        outerSize_  = td->outerSize;
        axisSize_   = td->axisSize;
        innerSize_  = td->innerSize;
        totalElems_ = td->totalElems;
        coreNum_    = (uint32_t)td->needCoreNum;
        tileSize_   = (int32_t)td->tileSize;
        if (tileSize_ <= 0) {
            tileSize_ = 4096;
        }

        contiguous_ = (innerSize_ == 1);

        // UB 大小约束：每个元素需要 2*T + 2*fp32
        const int32_t needPerElem = 2 * (int32_t)sizeof(T) + 2 * (int32_t)sizeof(float);
        const int32_t ubMaxCount  = UB_BYTES_MAX / needPerElem;
        if (tileSize_ > ubMaxCount) {
            tileSize_ = ubMaxCount;
        }

        tileSize_ = AlignUpBlock(tileSize_, (int32_t)sizeof(T));
        tileSize_ = AlignUpBlock(tileSize_, (int32_t)sizeof(float));

        pipe_.InitBuffer(ubBuf_, UB_BYTES_MAX);
        ubRaw_ = ubBuf_.Get<uint8_t>();
    }

    __aicore__ inline void Process()
    {
        const int64_t totalSlices = outerSize_ * innerSize_;
        const uint32_t bid = GetBlockIdx();
        if (coreNum_ == 0 || bid >= coreNum_) {
            return;
        }

        const int64_t per = (totalSlices + coreNum_ - 1) / coreNum_;
        int64_t sliceBeg = static_cast<int64_t>(bid) * per;
        int64_t sliceEnd = sliceBeg + per;
        if (sliceEnd > totalSlices) {
            sliceEnd = totalSlices;
        }
        if (sliceBeg >= sliceEnd) {
            return;
        }

        for (int64_t s = sliceBeg; s < sliceEnd; ++s) {
            int64_t outerIdx = s / innerSize_;
            int64_t innerIdx = s % innerSize_;
            RunOneSlice(outerIdx, innerIdx);
        }
    }

private:
    struct TileView {
        LocalTensor<T>      gyT;
        LocalTensor<T>      yT;
        LocalTensor<T>      gxT;
        LocalTensor<float>  gyF;
        LocalTensor<float>  yF;
    };

    __aicore__ inline TileView MakeTile(LocalTensor<uint8_t> base, int32_t count)
    {
        TileView tv{};
        int32_t bT = count * (int32_t)sizeof(T);
        int32_t bF = count * (int32_t)sizeof(float);
        tv.gyT = base[0].ReinterpretCast<T>();
        tv.yT  = base[bT].ReinterpretCast<T>();
        tv.gyF = base[2 * bT].ReinterpretCast<float>();
        tv.yF  = base[2 * bT + bF].ReinterpretCast<float>();
        tv.gxT = tv.gyT;
        return tv;
    }

    template <typename U>
    __aicore__ inline void DataCopyStrided(LocalTensor<U> &dst,
                                           GlobalTensor<U> &srcBase,
                                           int64_t start,
                                           int64_t stride,
                                           int32_t count)
    {
#if defined(HAVE_DATACOPY_REPEAT_STRIDE)
        DataCopyParams p;
        p.blockLen       = sizeof(U);
        p.blockCount     = count;
        p.srcStride      = (uint32_t)((stride - 1) * sizeof(U));
        p.dstStride      = 0;
        p.srcStrideBlock = 0;
        DataCopyPadExtParams<U> pad{false, 0, 0, 0};
        DataCopyPad(dst, srcBase[start], p, pad);
#else
        for (int32_t i = 0; i < count; ++i) {
            DataCopy(dst[i], srcBase[start + (int64_t)i * stride], 1);
        }
#endif
    }

    __aicore__ inline float PassReduceSum(int64_t base, int64_t axisSize, int64_t innerStride)
    {
        float s = 0.0f;
        int64_t left = axisSize;
        int64_t k    = 0;

        // 第 0 个 tile
        {
            int32_t cnt0 = (left > tileSize_) ? tileSize_ : (int32_t)left;
            ping_ = MakeTile(ubRaw_, cnt0);
            if (contiguous_) {
                DataCopy(ping_.gyT, gyGm_[base], cnt0);
            } else {
                DataCopyStrided(ping_.gyT, gyGm_, base, innerStride, cnt0);
            }
            PipeBarrier<PIPE_MTE2>();
        }

        while (left > 0) {
            int32_t cnt = (left > tileSize_) ? tileSize_ : (int32_t)left;

            int32_t nextCnt = 0;
            if (left > cnt) {
                nextCnt = ((left - cnt) > tileSize_) ? tileSize_ : (int32_t)(left - cnt);
                pong_   = MakeTile(ubRaw_, nextCnt);
                int64_t off = (k + cnt) * innerStride;
                if (contiguous_) {
                    DataCopy(pong_.gyT, gyGm_[base + off], nextCnt);
                } else {
                    DataCopyStrided(pong_.gyT, gyGm_, base + off, innerStride, nextCnt);
                }
                PipeBarrier<PIPE_MTE2>();
            }

            Cast(ping_.gyF, ping_.gyT, RoundMode::CAST_NONE, cnt);
            PipeBarrier<PIPE_V>();

            int32_t aligned = AlignUpBlock(cnt, (int32_t)sizeof(float));
            for (int32_t i = 0; i < aligned; ++i) {
                if (i < cnt) {
                    s += ping_.gyF.GetValue(i);
                }
            }

            if (left > cnt) {
                ping_ = pong_;
            }

            k    += cnt;
            left -= cnt;
        }

        return s;
    }

    __aicore__ inline void PassGradOut(int64_t base, int64_t axisSize, int64_t innerStride, float s)
    {
        int64_t left = axisSize;
        int64_t k    = 0;

        {
            int32_t cnt0 = (left > tileSize_) ? tileSize_ : (int32_t)left;
            ping_ = MakeTile(ubRaw_, cnt0);
            if (contiguous_) {
                DataCopy(ping_.gyT, gyGm_[base], cnt0);
                DataCopy(ping_.yT,  yGm_[base],  cnt0);
            } else {
                DataCopyStrided(ping_.gyT, gyGm_, base, innerStride, cnt0);
                DataCopyStrided(ping_.yT,  yGm_,  base, innerStride, cnt0);
            }
            PipeBarrier<PIPE_MTE2>();
        }

        while (left > 0) {
            int32_t cnt = (left > tileSize_) ? tileSize_ : (int32_t)left;

            int32_t nextCnt = 0;
            if (left > cnt) {
                nextCnt = ((left - cnt) > tileSize_) ? tileSize_ : (int32_t)(left - cnt);
                pong_   = MakeTile(ubRaw_, nextCnt);
                int64_t off = (k + cnt) * innerStride;
                if (contiguous_) {
                    DataCopy(pong_.gyT, gyGm_[base + off], nextCnt);
                    DataCopy(pong_.yT,  yGm_[base + off],  nextCnt);
                } else {
                    DataCopyStrided(pong_.gyT, gyGm_, base + off, innerStride, nextCnt);
                    DataCopyStrided(pong_.yT,  yGm_,  base + off,  innerStride, nextCnt);
                }
                PipeBarrier<PIPE_MTE2>();
            }

            Cast(ping_.gyF, ping_.gyT, RoundMode::CAST_NONE, cnt);
            Cast(ping_.yF,  ping_.yT,  RoundMode::CAST_NONE, cnt);
            PipeBarrier<PIPE_V>();

            Exp (ping_.yF, ping_.yF, cnt);
            Muls(ping_.yF, ping_.yF, s,   cnt);
            Sub (ping_.gyF, ping_.gyF, ping_.yF, cnt);
            PipeBarrier<PIPE_V>();

            Cast(ping_.gxT,
                 ping_.gyF,
                 std::is_same<T, bfloat16_t>::value ? RoundMode::CAST_RINT
                                                    : RoundMode::CAST_NONE,
                 cnt);
            PipeBarrier<PIPE_V>();

            if (contiguous_) {
                DataCopy(gxGm_[base + k * innerStride], ping_.gxT, cnt);
            } else {
                for (int32_t i = 0; i < cnt; ++i) {
                    DataCopy(gxGm_[base + (k + i) * innerStride], ping_.gxT[i], 1);
                }
            }
            PipeBarrier<PIPE_MTE3>();

            if (left > cnt) {
                ping_ = pong_;
            }

            k    += cnt;
            left -= cnt;
        }
    }

    __aicore__ inline void RunOneSlice(int64_t outerIdx, int64_t innerIdx)
    {
        int64_t base   = (outerIdx * axisSize_ * innerSize_) + innerIdx;
        int64_t stride = innerSize_;

        float s = PassReduceSum(base, axisSize_, stride);
        PassGradOut(base, axisSize_, stride, s);
    }

private:
    GlobalTensor<T> yGm_;
    GlobalTensor<T> gyGm_;
    GlobalTensor<T> gxGm_;

    TPipe                        pipe_;
    TBuf<QuePosition::VECCALC>   ubBuf_;
    LocalTensor<uint8_t>         ubRaw_;

    TileView ping_;
    TileView pong_;

    int64_t  outerSize_{0};
    int64_t  axisSize_{0};
    int64_t  innerSize_{0};
    int64_t  totalElems_{0};
    uint32_t coreNum_{1};
    int32_t  tileSize_{1024};
    bool     contiguous_{false};
};

}  // namespace NsLogSoftmaxGrad

#endif  // LOG_SOFTMAX_GRAD_KERNEL_H_
