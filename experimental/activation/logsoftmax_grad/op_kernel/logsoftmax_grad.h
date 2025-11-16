#ifndef LOGSOFTMAX_GRAD_KERNEL_H_
#define LOGSOFTMAX_GRAD_KERNEL_H_

#include "kernel_operator.h"
#include "tiling/tiling_api.h"

// 与 host 侧对齐的 forward 声明
namespace optiling { struct LogSoftmaxGradTilingData; }

namespace logsoftmax_grad_k {

using namespace AscendC;

// ===== 常量 =====
static constexpr int32_t UB_BYTES_MAX   = 192 * 1024; // 910B/C 常见 UB 尺寸
static constexpr int32_t MTE_BLOCK_SIZE = 32;

// 向上对齐到 32B 的元素数
__aicore__ inline int32_t AlignUpBlock(int32_t elems, int32_t elemBytes) {
    const int32_t perBlk = MTE_BLOCK_SIZE / elemBytes;
    return ((elems + perBlk - 1) / perBlk) * perBlk;
}

// 尝试用 stride copy；不支持则回退逐块 copy
template <typename T>
__aicore__ inline void DataCopyStrided(LocalTensor<T> &dst,
                                       GlobalTensor<T> &srcBase,
                                       int64_t start,
                                       int64_t stride, // 以“元素”为单位
                                       int32_t count) {
#if defined(HAVE_DATACOPY_REPEAT_STRIDE) // 你们仓里若有此宏就直接走 MTE2 repeat
    DataCopyParams p;
    p.blockLen       = sizeof(T);
    p.blockCount     = count;
    p.srcStride      = static_cast<uint32_t>((stride - 1) * sizeof(T));
    p.dstStride      = 0;
    p.srcStrideBlock = 0;
    DataCopyPadExtParams<T> pad{false, 0, 0, 0};
    DataCopyPad(dst, srcBase[start], p, pad);
#else
    // Fallback：逐元素搬（比 repeat 慢，但安全）
    for (int32_t i = 0; i < count; ++i) {
        DataCopy(dst[i], srcBase[start + static_cast<int64_t>(i) * stride], 1);
    }
#endif
}

// ============ AICore 主核 ============
template <typename T>
class Kernel {
public:
    __aicore__ inline void Init(GM_ADDR y, GM_ADDR gy, GM_ADDR gx,
                                GM_ADDR /*workspace*/,
                                const optiling::LogSoftmaxGradTilingData* td);

    __aicore__ inline void Process();

private:
    // 一条 slice = 固定 outerIdx/innerIdx 上，沿 axis 的长度 axisSize
    __aicore__ inline void RunOneSlice(int64_t outerIdx, int64_t innerIdx);

    // Pass1：累加 s = sum(gy)（向量归约），UB ping/pong
    __aicore__ inline float PassReduceSum(int64_t base, int64_t axisSize, int64_t innerStride);

    // Pass2：gx = gy - exp(y) * s，UB ping/pong
    __aicore__ inline void PassGradOut(int64_t base, int64_t axisSize, int64_t innerStride, float s);

    // GM/UB 成员
    GlobalTensor<T> yGm_, gyGm_, gxGm_;
    TPipe pipe_;
    TBuf<QuePosition::VECCALC> ubBuf_;
    LocalTensor<uint8_t> ubRaw_;

    // ping/pong 缓冲视图（每轮重映射）
    struct TileView {
        LocalTensor<T>      gyT;   // T
        LocalTensor<T>      yT;    // T
        LocalTensor<T>      gxT;   // T (复用 gyT 区域写回)
        LocalTensor<float>  gyF;   // fp32
        LocalTensor<float>  yF;    // fp32
    } ping_, pong_;

    // tiling 参数
    int64_t outerSize_{0}, axisSize_{0}, innerSize_{0}, totalElems_{0};
    uint32_t coreNum_{1};
    int32_t tileSize_{1024};

    // 当前核负责的 slice 区间
    int64_t sliceBeg_{0}, sliceEnd_{0};
    bool contiguous_{false}; // innerSize == 1
};

// ============ 实现 ============

template <typename T>
__aicore__ inline void Kernel<T>::Init(GM_ADDR y, GM_ADDR gy, GM_ADDR gx,
                                       GM_ADDR, const optiling::LogSoftmaxGradTilingData* td) {
    yGm_.SetGlobalBuffer((__gm__ T*)y);
    gyGm_.SetGlobalBuffer((__gm__ T*)gy);
    gxGm_.SetGlobalBuffer((__gm__ T*)gx);

    outerSize_  = td->get_outerSize();
    axisSize_   = td->get_axisSize();
    innerSize_  = td->get_innerSize();
    totalElems_ = td->get_totalElems();
    coreNum_    = td->get_needCoreNum();
    tileSize_   = static_cast<int32_t>(td->get_tileSize());
    if (tileSize_ <= 0) tileSize_ = 4096;

    contiguous_ = (innerSize_ == 1);

    // UB 容量约束：每 tile 需要 2*T + 2*fp32
    const int32_t needPerElem = 2 * (int32_t)sizeof(T) + 2 * (int32_t)sizeof(float);
    const int32_t ubMaxCount  = UB_BYTES_MAX / needPerElem;
    if (tileSize_ > ubMaxCount) tileSize_ = ubMaxCount;

    // 对齐到 32B
    tileSize_ = AlignUpBlock(tileSize_, (int32_t)sizeof(T));
    tileSize_ = AlignUpBlock(tileSize_, (int32_t)sizeof(float));

    pipe_.InitBuffer(ubBuf_, UB_BYTES_MAX);
    ubRaw_ = ubBuf_.Get<uint8_t>();
}

template <typename T>
__aicore__ inline void Kernel<T>::Process() {
    const int64_t totalSlices = outerSize_ * innerSize_;
    const uint32_t bid = GetBlockIdx();
    if (coreNum_ == 0 || bid >= coreNum_) return;

    const int64_t per = (totalSlices + coreNum_ - 1) / coreNum_;
    sliceBeg_ = (int64_t)bid * per;
    sliceEnd_ = Min(sliceBeg_ + per, totalSlices);
    if (sliceBeg_ >= sliceEnd_) return;

    for (int64_t s = sliceBeg_; s < sliceEnd_; ++s) {
        const int64_t outerIdx = s / innerSize_;
        const int64_t innerIdx = s % innerSize_;
        RunOneSlice(outerIdx, innerIdx);
    }
}

// 将 ubRaw_ 分片映射成一套 TileView
template <typename T>
__aicore__ inline TileView MakeTile(LocalTensor<uint8_t> base, int32_t count) {
    TileView tv{};
    const int32_t bT = count * (int32_t)sizeof(T);
    const int32_t bF = count * (int32_t)sizeof(float);
    tv.gyT = base[0].ReinterpretCast<T>();
    tv.yT  = base[bT].ReinterpretCast<T>();
    tv.gyF = base[2 * bT].ReinterpretCast<float>();
    tv.yF  = base[2 * bT + bF].ReinterpretCast<float>();
    tv.gxT = tv.gyT; // 复用
    return tv;
}

template <typename T>
__aicore__ inline float Kernel<T>::PassReduceSum(int64_t base, int64_t axisSize, int64_t innerStride) {
    float s = 0.0f;

    int64_t left = axisSize;
    int64_t k    = 0;

    // 预取第 0 个 tile 到 ping
    {
        const int32_t cnt0 = (left > tileSize_) ? tileSize_ : (int32_t)left;
        ping_ = MakeTile<T>(ubRaw_, cnt0);
        if (contiguous_) {
            DataCopy(ping_.gyT, gyGm_[base], cnt0);
        } else {
            DataCopyStrided(ping_.gyT, gyGm_, base, innerStride, cnt0);
        }
        PipeBarrier<PIPE_MTE2>();
    }

    while (left > 0) {
        const int32_t cnt = (left > tileSize_) ? tileSize_ : (int32_t)left;

        // 预取下一 tile -> pong
        int32_t nextCnt = 0;
        if (left > cnt) {
            nextCnt = ((left - cnt) > tileSize_) ? tileSize_ : (int32_t)(left - cnt);
            pong_ = MakeTile<T>(ubRaw_, nextCnt); // 重用同一片 UB；此处为了易懂，用相同起点说明
            // 为避免覆盖，这里采用简单顺序：先算/再搬。若你们有双缓冲区管理器，可把 pong 映射到另一半 UB。
        }

        // cast & reduce
        Cast(ping_.gyF, ping_.gyT, RoundMode::CAST_NONE, cnt);
        PipeBarrier<PIPE_V>();
#if defined(HAVE_VECTOR_REDUCESUM)
        LocalTensor<float> scalar = ping_.yF; // 临时 1 元素
        ReduceSum(ping_.gyF, scalar, cnt);
        PipeBarrier<PIPE_V>();
        s += scalar.GetValue(0);
#else
        const int32_t aligned = AlignUpBlock(cnt, (int32_t)sizeof(float));
        for (int32_t i = 0; i < aligned; ++i) {
            if (i < cnt) s += ping_.gyF.GetValue(i);
        }
#endif

        // 搬下一 tile（与上面“算”阶段重叠更好，这里简洁起见：算完再搬）
        if (left > cnt) {
            const int64_t off = (k + cnt) * innerStride;
            if (contiguous_) {
                DataCopy(pong_.gyT, gyGm_[base + off], nextCnt);
            } else {
                DataCopyStrided(pong_.gyT, gyGm_, base + off, innerStride, nextCnt);
            }
            PipeBarrier<PIPE_MTE2>();
            ping_ = pong_; // 交换
        }

        k    += cnt;
        left -= cnt;
    }

    return s;
}

template <typename T>
__aicore__ inline void Kernel<T>::PassGradOut(int64_t base, int64_t axisSize, int64_t innerStride, float s) {
    int64_t left = axisSize;
    int64_t k    = 0;

    // 预取第 0 tile：gy & y
    {
        const int32_t cnt0 = (left > tileSize_) ? tileSize_ : (int32_t)left;
        ping_ = MakeTile<T>(ubRaw_, cnt0);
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
        const int32_t cnt = (left > tileSize_) ? tileSize_ : (int32_t)left;

        // 预取下一 tile
        int32_t nextCnt = 0;
        if (left > cnt) {
            nextCnt = ((left - cnt) > tileSize_) ? tileSize_ : (int32_t)(left - cnt);
            pong_ = MakeTile<T>(ubRaw_, nextCnt);
            const int64_t off = (k + cnt) * innerStride;
            if (contiguous_) {
                DataCopy(pong_.gyT, gyGm_[base + off], nextCnt);
                DataCopy(pong_.yT,  yGm_[base + off],  nextCnt);
            } else {
                DataCopyStrided(pong_.gyT, gyGm_, base + off, innerStride, nextCnt);
                DataCopyStrided(pong_.yT,  yGm_,  base + off, innerStride, nextCnt);
            }
        }

        // 计算：gx = gy - exp(y) * s
        Cast(ping_.gyF, ping_.gyT, RoundMode::CAST_NONE, cnt);
        Cast(ping_.yF,  ping_.yT,  RoundMode::CAST_NONE, cnt);
        PipeBarrier<PIPE_V>();

        Exp(ping_.yF, ping_.yF, cnt);               // yF = exp(y)
        Muls(ping_.yF, ping_.yF, s,   cnt);         // yF = exp(y) * s
        Sub (ping_.gyF, ping_.gyF, ping_.yF, cnt);  // gyF = gy - exp(y)*s
        PipeBarrier<PIPE_V>();

        Cast(ping_.gxT, ping_.gyF,
             std::is_same<T, bfloat16_t>::value ? RoundMode::CAST_RINT
                                                : RoundMode::CAST_NONE,
             cnt);
        PipeBarrier<PIPE_V>();

        // 写回
        if (contiguous_) {
            DataCopy(gxGm_[base + k * innerStride], ping_.gxT, cnt);
        } else {
            // 逐元素回写（或用 stride store，如果你们仓库支持 MTE3 stride）
            for (int32_t i = 0; i < cnt; ++i) {
                DataCopy(gxGm_[base + (k + i) * innerStride], ping_.gxT[i], 1);
            }
        }
        PipeBarrier<PIPE_MTE3>();

        // 交换缓冲
        if (left > cnt) {
            PipeBarrier<PIPE_MTE2>();
            ping_ = pong_;
        }

        k    += cnt;
        left -= cnt;
    }
}

template <typename T>
__aicore__ inline void Kernel<T>::RunOneSlice(int64_t outerIdx, int64_t innerIdx) {
    // base = (outerIdx * axisSize * innerSize) + innerIdx
    const int64_t base = (outerIdx * axisSize_ * innerSize_) + innerIdx;
    const int64_t stride = innerSize_; // 沿 axis 步长（元素）

    // Pass1：向量归约
    const float s = PassReduceSum(base, axisSize_, stride);

    // Pass2：流水线计算写回
    PassGradOut(base, axisSize_, stride, s);
}

} // namespace logsoftmax_grad_k

#endif // LOGSOFTMAX_GRAD_KERNEL_H_
