#ifndef QUANT_MAX_H
#define QUANT_MAX_H

#include "kernel_operator.h"
#include "quant_max_tiling_data.h"

namespace NsQuantMax {
using namespace AscendC;

template <int DST_TYPE>
struct Fp8TypeMap;
template <> struct Fp8TypeMap<0> { using Type = hifloat8_t; };
template <> struct Fp8TypeMap<1> { using Type = fp8_e5m2_t; };
template <> struct Fp8TypeMap<2> { using Type = fp8_e4m3fn_t; };

template <typename T_IN, int DST_TYPE>
class QuantMax {
    using T_FP8 = typename Fp8TypeMap<DST_TYPE>::Type;
    static constexpr bool kNeedCast = !std::is_same_v<T_IN, float>;
    static constexpr uint32_t BUFFER_NUM = 2;

public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR scale, GM_ADDR y, GM_ADDR amax,
                                GM_ADDR workspace, QuantMaxTilingData* td);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(uint64_t gmOffset, uint32_t count);
    __aicore__ inline void Compute(uint32_t count);
    __aicore__ inline void CopyOut(uint64_t gmOffset, uint32_t count);
    __aicore__ inline void WriteAmaxToWorkspace();
    __aicore__ inline void MergeAmax();

    // ---- GM tensors ----
    GlobalTensor<T_IN> gmX_;
    GlobalTensor<T_FP8> gmY_;
    GlobalTensor<T_IN> gmAmax_;
    GlobalTensor<float> gmWorkspace_;
    GlobalTensor<uint32_t> gmCounter_;

    // ---- Double buffer queues ----
    // inQueue: 双缓冲输入（T_IN 类型: fp16/bf16/fp32）
    // outQueue: 双缓冲输出（T_FP8 类型: 1B/elem）
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueue_;

    // ---- 单份计算中间 buffer ----
    // fp32Buf: Cast/Abs/Muls 中间结果（FP16/BF16 模式）或 Abs/Muls（FP32 模式）
    // reduceTmpBuf: ReduceMax workspace
    // scalarBuf: 标量结果
    TBuf<TPosition::VECCALC> workBuf_;
    LocalTensor<float> fp32Buf_;
    LocalTensor<float> reduceTmpBuf_;
    LocalTensor<float> scalarBuf_;

    TPipe pipe_;

    // ---- Tiling ----
    uint64_t blockLength_;
    uint32_t ubFactor_;
    uint32_t coreNum_;
    uint32_t roundMode_;
    float scaleValue_;
    float localAmax_;
};

// ================================================================
// Init
// ================================================================
template <typename T_IN, int DST_TYPE>
__aicore__ inline void QuantMax<T_IN, DST_TYPE>::Init(
    GM_ADDR x, GM_ADDR scale, GM_ADDR y, GM_ADDR amax,
    GM_ADDR workspace, QuantMaxTilingData* td)
{
    uint64_t totalLength = td->totalLength;
    ubFactor_ = static_cast<uint32_t>(td->ubFactor);
    coreNum_ = td->coreNum;
    roundMode_ = td->roundMode;
    localAmax_ = 0.0f;

    uint64_t blockFactor = td->blockFactor;
    uint64_t blockOffset = GetBlockIdx() * blockFactor;
    blockLength_ = (blockOffset + blockFactor <= totalLength)
                   ? blockFactor
                   : (totalLength > blockOffset ? totalLength - blockOffset : 0);

    // GM
    gmX_.SetGlobalBuffer(reinterpret_cast<__gm__ T_IN*>(x) + blockOffset);
    gmY_.SetGlobalBuffer(reinterpret_cast<__gm__ T_FP8*>(y) + blockOffset);
    gmAmax_.SetGlobalBuffer(reinterpret_cast<__gm__ T_IN*>(amax));
    gmWorkspace_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace));
    gmCounter_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(workspace) + coreNum_);

    // UB 分配
    constexpr uint32_t REDUCE_TMP_SIZE = 4096;
    constexpr uint32_t SCALAR_BUF_SIZE = 256;

    // ubFactor_ is capped by Tiling MAX_UB_FACTOR(16376), so max product is 16376*4=65504 < UINT32_MAX
    uint32_t inElemSize = sizeof(T_IN);              // FP32: 4B, FP16/BF16: 2B
    uint32_t outElemSize = sizeof(T_FP8);            // FP8: 1B
    uint32_t inBufSize = ((ubFactor_ * inElemSize + 31) & ~31u);   // 32B 对齐
    uint32_t outBufSize = ((ubFactor_ * outElemSize + 31) & ~31u); // 32B 对齐
    uint32_t fp32Size = ubFactor_ * sizeof(float);                 // 计算 scratch

    // 双缓冲 I/O queues
    pipe_.InitBuffer(inQueue_, BUFFER_NUM, inBufSize);
    pipe_.InitBuffer(outQueue_, BUFFER_NUM, outBufSize);

    // 单份计算 scratch: fp32Buf + reduceTmpBuf + scalarBuf
    uint32_t workSize = fp32Size + REDUCE_TMP_SIZE + SCALAR_BUF_SIZE;
    pipe_.InitBuffer(workBuf_, workSize);

    uint32_t off = 0;
    fp32Buf_ = workBuf_.template Get<float>(off);      off += fp32Size;
    reduceTmpBuf_ = workBuf_.template Get<float>(off);  off += REDUCE_TMP_SIZE;
    scalarBuf_ = workBuf_.template Get<float>(off);

    // 读取 scale (GM → UB → 标量)
    GlobalTensor<float> gmScale;
    gmScale.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale));
    DataCopyParams scaleCP{1, static_cast<uint16_t>(sizeof(float)), 0, 0};
    DataCopyPadParams scalePad{false, 0, 0, 0};
    DataCopyPad(scalarBuf_, gmScale[0], scaleCP, scalePad);
    PipeBarrier<PIPE_ALL>();
    scaleValue_ = scalarBuf_.GetValue(0);
}

// ================================================================
// Process: 双缓冲流水线
// ================================================================
template <typename T_IN, int DST_TYPE>
__aicore__ inline void QuantMax<T_IN, DST_TYPE>::Process()
{
    if (blockLength_ == 0) return;
    uint64_t loopCount = (blockLength_ + ubFactor_ - 1) / ubFactor_;
    for (uint64_t t = 0; t < loopCount; t++) {
        uint32_t curCount = (t < loopCount - 1)
                            ? ubFactor_
                            : static_cast<uint32_t>(blockLength_ - (uint64_t)t * ubFactor_);
        CopyIn((uint64_t)t * ubFactor_, curCount);
        Compute(curCount);
        CopyOut((uint64_t)t * ubFactor_, curCount);
    }
    // 等待最后一次 CopyOut 完成
    PipeBarrier<PIPE_ALL>();
    WriteAmaxToWorkspace();
    MergeAmax();
}

// ================================================================
// CopyIn: AllocTensor → DataCopyPad → EnQue
// ================================================================
template <typename T_IN, int DST_TYPE>
__aicore__ inline void QuantMax<T_IN, DST_TYPE>::CopyIn(uint64_t gmOffset, uint32_t count)
{
    LocalTensor<T_IN> inLocal = inQueue_.template AllocTensor<T_IN>();
    DataCopyParams cp{1, static_cast<uint16_t>(count * sizeof(T_IN)), 0, 0};
    DataCopyPadParams pad{false, 0, 0, 0};
    DataCopyPad(inLocal, gmX_[gmOffset], cp, pad);
    inQueue_.EnQue(inLocal);
}

// ================================================================
// Compute: DeQue(in) → 计算 → AllocTensor(out) → EnQue(out) → FreeTensor(in)
//
// FP16/BF16 模式 (kNeedCast=true):
//   inLocal(fp16) → Cast→fp32Buf → Abs→ReduceMax→amax
//   inLocal(fp16) → Cast→fp32Buf → Muls→Cast→outLocal(fp8)
//
// FP32 模式 (kNeedCast=false):
//   inLocal(fp32) → Abs→fp32Buf→ReduceMax→amax
//   inLocal(fp32) → Muls→fp32Buf→Cast→outLocal(fp8)
// ================================================================
template <typename T_IN, int DST_TYPE>
__aicore__ inline void QuantMax<T_IN, DST_TYPE>::Compute(uint32_t count)
{
    LocalTensor<T_IN> inLocal = inQueue_.template DeQue<T_IN>();
    LocalTensor<T_FP8> outLocal = outQueue_.template AllocTensor<T_FP8>();

    if constexpr (kNeedCast) {
        // amax 路径: Cast→Abs→ReduceMax
        Cast(fp32Buf_, inLocal, RoundMode::CAST_NONE, count);
        Abs(fp32Buf_, fp32Buf_, count);
        ReduceMax(scalarBuf_, fp32Buf_, reduceTmpBuf_, count);
        PipeBarrier<PIPE_V>();
        float tileMax = scalarBuf_.GetValue(0);
        localAmax_ = (tileMax > localAmax_) ? tileMax : localAmax_;

        // 量化路径: 从 inLocal 重新 Cast→Muls→Cast(fp8)
        Cast(fp32Buf_, inLocal, RoundMode::CAST_NONE, count);
        Muls(fp32Buf_, fp32Buf_, scaleValue_, count);
        Cast(outLocal, fp32Buf_, static_cast<RoundMode>(roundMode_), count);
    } else {
        // amax 路径: Abs→ReduceMax (fp32Buf_ 做 scratch，inLocal 只读)
        Abs(fp32Buf_, inLocal, count);
        ReduceMax(scalarBuf_, fp32Buf_, reduceTmpBuf_, count);
        PipeBarrier<PIPE_V>();
        float tileMax = scalarBuf_.GetValue(0);
        localAmax_ = (tileMax > localAmax_) ? tileMax : localAmax_;

        // 量化路径: Muls→Cast(fp8) (fp32Buf_ 复用，Abs 结果已消费)
        Muls(fp32Buf_, inLocal, scaleValue_, count);
        Cast(outLocal, fp32Buf_, static_cast<RoundMode>(roundMode_), count);
    }

    outQueue_.EnQue(outLocal);
    inQueue_.FreeTensor(inLocal);
}

// ================================================================
// CopyOut: DeQue(out) → DataCopyPad → FreeTensor
// ================================================================
template <typename T_IN, int DST_TYPE>
__aicore__ inline void QuantMax<T_IN, DST_TYPE>::CopyOut(uint64_t gmOffset, uint32_t count)
{
    LocalTensor<T_FP8> outLocal = outQueue_.template DeQue<T_FP8>();
    DataCopyParams cp{1, static_cast<uint16_t>(count * sizeof(T_FP8)), 0, 0};
    DataCopyPad(gmY_[gmOffset], outLocal, cp);
    outQueue_.FreeTensor(outLocal);
}

// ================================================================
// WriteAmaxToWorkspace: 局部 amax → workspace[blockIdx]
// ================================================================
template <typename T_IN, int DST_TYPE>
__aicore__ inline void QuantMax<T_IN, DST_TYPE>::WriteAmaxToWorkspace()
{
    scalarBuf_.SetValue(0, localAmax_);
    PipeBarrier<PIPE_ALL>();
    DataCopyParams cp{1, static_cast<uint16_t>(sizeof(float)), 0, 0};
    DataCopyPad(gmWorkspace_[GetBlockIdx()], scalarBuf_, cp);
    PipeBarrier<PIPE_MTE3>();
}

// ================================================================
// MergeAmax: AtomicCas 票据 → 最后一个核 reduce → 写全局 amax
// ================================================================
template <typename T_IN, int DST_TYPE>
__aicore__ inline void QuantMax<T_IN, DST_TYPE>::MergeAmax()
{
    __gm__ uint32_t* counterAddr = (__gm__ uint32_t*)gmCounter_.GetPhyAddr();
    uint32_t expected = 0;
    uint32_t ticket;
    while (true) {
        ticket = AtomicCas(counterAddr, expected, expected + 1);
        if (ticket == expected) break;
        expected = ticket;
    }

    if (ticket != coreNum_ - 1) return;

    // 最后一个核: reduce 所有局部 amax
    float globalAmax = 0.0f;
    DataCopyParams readCp{1, static_cast<uint16_t>(sizeof(float)), 0, 0};
    DataCopyPadParams readPad{false, 0, 0, 0};
    for (uint32_t i = 0; i < coreNum_; i++) {
        DataCopyPad(scalarBuf_, gmWorkspace_[i], readCp, readPad);
        PipeBarrier<PIPE_MTE2>();
        float val = scalarBuf_.GetValue(0);
        globalAmax = (val > globalAmax) ? val : globalAmax;
    }

    if constexpr (std::is_same_v<T_IN, float>) {
        scalarBuf_.SetValue(0, globalAmax);
        PipeBarrier<PIPE_ALL>();
        DataCopyParams wCp{1, static_cast<uint16_t>(sizeof(float)), 0, 0};
        DataCopyPad(gmAmax_.template ReinterpretCast<float>()[0], scalarBuf_, wCp);
    } else {
        scalarBuf_.SetValue(0, globalAmax);
        PipeBarrier<PIPE_ALL>();
        LocalTensor<T_IN> castDst = reduceTmpBuf_.template ReinterpretCast<T_IN>();
        Cast(castDst, scalarBuf_, RoundMode::CAST_ROUND, 1);
        PipeBarrier<PIPE_V>();
        DataCopyParams wCp{1, static_cast<uint16_t>(sizeof(T_IN)), 0, 0};
        DataCopyPad(gmAmax_[0], castDst, wCp);
    }
    PipeBarrier<PIPE_MTE3>();
}

}  // namespace NsQuantMax
#endif
