#ifndef SOFTMAX_GRAD_H
#define SOFTMAX_GRAD_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include <type_traits>
#include <cstdint>

namespace SoftmaxGrad {

using namespace AscendC;
#include "softmax_grad_tiling_data.h"

constexpr int32_t MAX_UB_SIZE    = 192 * 1024;
constexpr int32_t PP_ELEMENT_NUM = 1024;

template <typename T>
class SoftmaxGradND
{
public:
    TPipe pipe;
    __aicore__ SoftmaxGradND() {}

    __aicore__ void Init(GM_ADDR softmax,
                         GM_ADDR grad_softmax,
                         GM_ADDR grad_x,
                         GM_ADDR workspace,
                         const SoftmaxGradTilingData* tilingData);

    __aicore__ void Process();

private:
    __aicore__ void ProcessRow(int64_t rowIndex);

    // ===== bf16 <-> fp32 手写转换（避开后端 bf16 Cast 不支持）=====
    __aicore__ static inline uint32_t F32ToU32(float x)
    {
        union { float f; uint32_t u; } v;
        v.f = x;
        return v.u;
    }
    __aicore__ static inline float U32ToF32(uint32_t u)
    {
        union { uint32_t u; float f; } v;
        v.u = u;
        return v.f;
    }

    __aicore__ static inline void BF16ToF32(LocalTensor<float> dst, LocalTensor<bfloat16_t> src, int32_t count)
    {
        auto srcU16 = src.template ReinterpretCast<uint16_t>();
        for (int32_t i = 0; i < count; ++i) {
            uint32_t u = static_cast<uint32_t>(srcU16.GetValue(i)) << 16;
            dst.SetValue(i, U32ToF32(u));
        }
    }

    __aicore__ static inline void F32ToBF16(LocalTensor<bfloat16_t> dst, LocalTensor<float> src, int32_t count)
    {
        auto dstU16 = dst.template ReinterpretCast<uint16_t>();
        auto srcU32 = src.template ReinterpretCast<uint32_t>(); // 直接读 float 位型

        for (int32_t i = 0; i < count; ++i) {
            uint32_t x = srcU32.GetValue(i);

            // Inf/NaN：直接截断高16位，避免 rounding 把 NaN 变 Inf
            if ((x & 0x7F800000u) == 0x7F800000u) {
                uint16_t hi = static_cast<uint16_t>(x >> 16);
                // 如果是 NaN，确保 mantissa 非0（避免变成 Inf）
                if ((x & 0x007FFFFFu) != 0 && (hi & 0x007Fu) == 0) {
                    hi |= 0x0001;
                }
                dstU16.SetValue(i, hi);
                continue;
            }

            // round-to-nearest-even（bf16 常用）
            uint32_t lsb = (x >> 16) & 1u;
            uint32_t bias = 0x7FFFu + lsb;
            x += bias;

            dstU16.SetValue(i, static_cast<uint16_t>(x >> 16));
        }
    }

private:
    TBuf<QuePosition::VECCALC> ubTBuf;
    LocalTensor<uint8_t> tmpTensor;

    LocalTensor<T>     yTmp;      // softmax output
    LocalTensor<T>     dyTmp;     // gradOutput
    LocalTensor<float> yFp32;
    LocalTensor<float> dyFp32;
    LocalTensor<float> tmpFp32;   // scratch

    GlobalTensor<T> outGm;
    GlobalTensor<T> gradOutGm;
    GlobalTensor<T> dxGm;

    int64_t outer = 1;
    int64_t axisSize = 1;
    int64_t inner = 1;
    uint32_t needCoreNumber = 1;
    int32_t  tileSize = PP_ELEMENT_NUM;

    int32_t blockIdx = 0;
};

template <typename T>
__aicore__ void SoftmaxGradND<T>::Init(GM_ADDR softmax,
                                      GM_ADDR grad_softmax,
                                      GM_ADDR grad_x,
                                      GM_ADDR workspace,
                                      const SoftmaxGradTilingData* tilingData)
{
    ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
    (void)workspace;

    outer          = tilingData->outer;
    axisSize       = tilingData->axisSize;
    inner          = tilingData->inner;
    needCoreNumber = tilingData->needCoreNum;

    tileSize = static_cast<int32_t>(tilingData->tileSize);
    if (tileSize <= 0) tileSize = PP_ELEMENT_NUM;

    // 32B 对齐需要的元素个数
    int32_t alignElems = (sizeof(T) == 4) ? 8 : 16;

    // 向下对齐到 alignElems 的倍数
    tileSize = (tileSize / alignElems) * alignElems;

    // 小 shape 可能被对齐成 0，这时直接用 alignElems（tileSize 可以大于 axisSize，count 会取 min）
    if (tileSize == 0) tileSize = alignElems;

    // 上限保护
    if (tileSize > PP_ELEMENT_NUM) tileSize = PP_ELEMENT_NUM;


    const int64_t total = outer * axisSize * inner;

    gradOutGm.SetGlobalBuffer((__gm__ T*)grad_softmax, total);
    outGm.SetGlobalBuffer((__gm__ T*)softmax, total);
    dxGm.SetGlobalBuffer((__gm__ T*)grad_x, total);

    blockIdx = GetBlockIdx();

    auto AlignUp = [](uint32_t x, uint32_t a) -> uint32_t {
        return (x + a - 1) / a * a;
    };

    const uint32_t elemTBytes  = static_cast<uint32_t>(tileSize) * sizeof(T);
    const uint32_t elemFBytes  = static_cast<uint32_t>(tileSize) * sizeof(float);

    const uint32_t elemTBytesA = AlignUp(elemTBytes, 32);
    const uint32_t elemFBytesA = AlignUp(elemFBytes, 32);

    const uint32_t needUbBytes = 2 * elemTBytesA + 3 * elemFBytesA;

    pipe.InitBuffer(ubTBuf, needUbBytes);
    tmpTensor = ubTBuf.Get<uint8_t>();

    uint32_t off = 0;
    off = AlignUp(off, 32);
    yTmp = tmpTensor[off].ReinterpretCast<T>();        off += elemTBytesA;
    dyTmp = tmpTensor[off].ReinterpretCast<T>();       off += elemTBytesA;

    yFp32 = tmpTensor[off].ReinterpretCast<float>();   off += elemFBytesA;
    dyFp32 = tmpTensor[off].ReinterpretCast<float>();  off += elemFBytesA;
    tmpFp32 = tmpTensor[off].ReinterpretCast<float>(); off += elemFBytesA;

}

template <typename T>
__aicore__ void SoftmaxGradND<T>::Process()
{
    if (blockIdx >= static_cast<int32_t>(needCoreNumber)) return;

    int64_t rows = outer * inner;
    if (rows <= 0) rows = 1;

    int64_t rowsPerCore =
        (rows + static_cast<int64_t>(needCoreNumber) - 1) /
        static_cast<int64_t>(needCoreNumber);

    int64_t rowBegin = rowsPerCore * blockIdx;
    int64_t rowEnd   = rowBegin + rowsPerCore;
    if (rowBegin >= rows) return;
    if (rowEnd > rows) rowEnd = rows;

    for (int64_t r = rowBegin; r < rowEnd; ++r) {
        ProcessRow(r);
    }
}

template <typename T>
__aicore__ void SoftmaxGradND<T>::ProcessRow(int64_t rowIndex)
{
    int64_t o  = rowIndex / inner;
    int64_t in = rowIndex - o * inner;
    int64_t base = (o * axisSize) * inner + in;

    float s = 0.0f;

    constexpr int32_t DMA_ALIGN_BYTES = 32;
    constexpr int32_t ALIGN_ELEMS_T = DMA_ALIGN_BYTES / static_cast<int32_t>(sizeof(T));
    constexpr int32_t ALIGN_ELEMS_F = DMA_ALIGN_BYTES / static_cast<int32_t>(sizeof(float));

    // -------- pass1: s = sum(dy*y) --------
    int64_t remaining = axisSize;
    int64_t aoff = 0;

    while (remaining > 0) {
        int32_t count = static_cast<int32_t>((remaining > tileSize) ? tileSize : remaining);

        if (inner == 1) {
            const int64_t gmOff = base + aoff;
            const bool canDma =
                (ALIGN_ELEMS_T > 0) &&
                ((gmOff % ALIGN_ELEMS_T) == 0) &&
                ((count % ALIGN_ELEMS_T) == 0);

            if (canDma) {
                DataCopy(yTmp,  outGm[gmOff], static_cast<uint32_t>(count));
                DataCopy(dyTmp, gradOutGm[gmOff], static_cast<uint32_t>(count));
            } else {
                for (int32_t i = 0; i < count; ++i) {
                    yTmp.SetValue(i, outGm.GetValue(gmOff + i));
                    dyTmp.SetValue(i, gradOutGm.GetValue(gmOff + i));
                }
            }
        } else {
            for (int32_t i = 0; i < count; ++i) {
                int64_t idx = base + (aoff + i) * inner;
                yTmp.SetValue(i, outGm.GetValue(idx));
                dyTmp.SetValue(i, gradOutGm.GetValue(idx));
            }
        }
        pipe_barrier(PIPE_ALL);

        if constexpr (std::is_same_v<T, float>) {
            Mul(tmpFp32, dyTmp, yTmp, count);
            pipe_barrier(PIPE_ALL);
            for (int32_t i = 0; i < count; ++i) s += tmpFp32.GetValue(i);
        } else if constexpr (std::is_same_v<T, bfloat16_t>) {
            BF16ToF32(yFp32,  yTmp,  count);
            BF16ToF32(dyFp32, dyTmp, count);
            pipe_barrier(PIPE_ALL);

            Mul(tmpFp32, dyFp32, yFp32, count);
            pipe_barrier(PIPE_ALL);
            for (int32_t i = 0; i < count; ++i) s += tmpFp32.GetValue(i);
        } else {
            // fp16
            Cast(yFp32,  yTmp,  RoundMode::CAST_NONE, count);
            Cast(dyFp32, dyTmp, RoundMode::CAST_NONE, count);
            pipe_barrier(PIPE_ALL);

            Mul(tmpFp32, dyFp32, yFp32, count);
            pipe_barrier(PIPE_ALL);
            for (int32_t i = 0; i < count; ++i) s += tmpFp32.GetValue(i);
        }

        aoff += count;
        remaining -= count;
    }

    // -------- pass2: dx = y * (dy - s) --------
    remaining = axisSize;
    aoff = 0;

    while (remaining > 0) {
        int32_t count = static_cast<int32_t>((remaining > tileSize) ? tileSize : remaining);

        if (inner == 1) {
            const int64_t gmOff = base + aoff;
            const bool canDma =
                (ALIGN_ELEMS_T > 0) &&
                ((gmOff % ALIGN_ELEMS_T) == 0) &&
                ((count % ALIGN_ELEMS_T) == 0);

            if (canDma) {
                DataCopy(yTmp,  outGm[gmOff], static_cast<uint32_t>(count));
                DataCopy(dyTmp, gradOutGm[gmOff], static_cast<uint32_t>(count));
            } else {
                for (int32_t i = 0; i < count; ++i) {
                    yTmp.SetValue(i, outGm.GetValue(gmOff + i));
                    dyTmp.SetValue(i, gradOutGm.GetValue(gmOff + i));
                }
            }
        } else {
            for (int32_t i = 0; i < count; ++i) {
                int64_t idx = base + (aoff + i) * inner;
                yTmp.SetValue(i, outGm.GetValue(idx));
                dyTmp.SetValue(i, gradOutGm.GetValue(idx));
            }
        }
        pipe_barrier(PIPE_ALL);

        if constexpr (std::is_same_v<T, float>) {
            for (int32_t i = 0; i < count; ++i) tmpFp32.SetValue(i, dyTmp.GetValue(i) - s);
            pipe_barrier(PIPE_ALL);

            Mul(dyFp32, yTmp, tmpFp32, count);
            pipe_barrier(PIPE_ALL);

            if (inner == 1) {
                const int64_t gmOff = base + aoff;
                const bool canDma =
                    (ALIGN_ELEMS_F > 0) &&
                    ((gmOff % ALIGN_ELEMS_F) == 0) &&
                    ((count % ALIGN_ELEMS_F) == 0);

                if (canDma) DataCopy(dxGm[gmOff], dyFp32, static_cast<uint32_t>(count));
                else {
                    for (int32_t i = 0; i < count; ++i) dxGm.SetValue(gmOff + i, dyFp32.GetValue(i));
                }
            } else {
                for (int32_t i = 0; i < count; ++i) {
                    int64_t idx = base + (aoff + i) * inner;
                    dxGm.SetValue(idx, dyFp32.GetValue(i));
                }
            }
        } else if constexpr (std::is_same_v<T, bfloat16_t>) {
            BF16ToF32(yFp32,  yTmp,  count);
            BF16ToF32(dyFp32, dyTmp, count);
            pipe_barrier(PIPE_ALL);

            for (int32_t i = 0; i < count; ++i) tmpFp32.SetValue(i, dyFp32.GetValue(i) - s);
            pipe_barrier(PIPE_ALL);

            Mul(dyFp32, yFp32, tmpFp32, count);
            pipe_barrier(PIPE_ALL);

            // fp32 -> bf16（手写）
            F32ToBF16(dyTmp, dyFp32, count);
            pipe_barrier(PIPE_ALL);

            if (inner == 1) {
                const int64_t gmOff = base + aoff;
                const bool canDma =
                    (ALIGN_ELEMS_T > 0) &&
                    ((gmOff % ALIGN_ELEMS_T) == 0) &&
                    ((count % ALIGN_ELEMS_T) == 0);

                if (canDma) DataCopy(dxGm[gmOff], dyTmp, static_cast<uint32_t>(count));
                else {
                    for (int32_t i = 0; i < count; ++i) dxGm.SetValue(gmOff + i, dyTmp.GetValue(i));
                }
            } else {
                for (int32_t i = 0; i < count; ++i) {
                    int64_t idx = base + (aoff + i) * inner;
                    dxGm.SetValue(idx, dyTmp.GetValue(i));
                }
            }
        } else {
            // fp16
            Cast(yFp32,  yTmp,  RoundMode::CAST_NONE, count);
            Cast(dyFp32, dyTmp, RoundMode::CAST_NONE, count);
            pipe_barrier(PIPE_ALL);

            for (int32_t i = 0; i < count; ++i) tmpFp32.SetValue(i, dyFp32.GetValue(i) - s);
            pipe_barrier(PIPE_ALL);

            Mul(dyFp32, yFp32, tmpFp32, count);
            pipe_barrier(PIPE_ALL);

            Cast(dyTmp, dyFp32, RoundMode::CAST_NONE, count);
            pipe_barrier(PIPE_ALL);

            if (inner == 1) {
                const int64_t gmOff = base + aoff;
                const bool canDma =
                    (ALIGN_ELEMS_T > 0) &&
                    ((gmOff % ALIGN_ELEMS_T) == 0) &&
                    ((count % ALIGN_ELEMS_T) == 0);

                if (canDma) DataCopy(dxGm[gmOff], dyTmp, static_cast<uint32_t>(count));
                else {
                    for (int32_t i = 0; i < count; ++i) dxGm.SetValue(gmOff + i, dyTmp.GetValue(i));
                }
            } else {
                for (int32_t i = 0; i < count; ++i) {
                    int64_t idx = base + (aoff + i) * inner;
                    dxGm.SetValue(idx, dyTmp.GetValue(i));
                }
            }
        }

        aoff += count;
        remaining -= count;
    }
}

} // namespace SoftmaxGrad
#endif
