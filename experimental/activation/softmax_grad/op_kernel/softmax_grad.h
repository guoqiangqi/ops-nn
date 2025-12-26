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

constexpr uint32_t UB_ALIGN_BYTES = 32;

__aicore__ __forceinline__ uint32_t AlignUp32(uint32_t x)
{
    return (x + UB_ALIGN_BYTES - 1U) / UB_ALIGN_BYTES * UB_ALIGN_BYTES;
}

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

private:
    TBuf<QuePosition::VECCALC> ubTBuf;
    LocalTensor<uint8_t> tmpTensor;

    LocalTensor<T>     yTmp;      // output
    LocalTensor<T>     dyTmp;     // gradOutput
    LocalTensor<float> yFp32;
    LocalTensor<float> dyFp32;    // fp32 dy or scratch
    LocalTensor<float> tmpFp32;   // scratch

    GlobalTensor<T> outGm;
    GlobalTensor<T> gradOutGm;
    GlobalTensor<T> dxGm;

    int64_t outer = 0;
    int64_t axisSize = 0;
    int64_t inner = 0;
    uint32_t needCoreNumber = 0;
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
    if (tileSize <= 0 || tileSize > PP_ELEMENT_NUM) tileSize = PP_ELEMENT_NUM;

    const int64_t total = outer * axisSize * inner;

    // ✅ 空张量：后续 Process 直接 return
    gradOutGm.SetGlobalBuffer((__gm__ T*)grad_softmax, (total > 0) ? total : 0);
    outGm.SetGlobalBuffer((__gm__ T*)softmax, (total > 0) ? total : 0);
    dxGm.SetGlobalBuffer((__gm__ T*)grad_x, (total > 0) ? total : 0);

    blockIdx = GetBlockIdx();

    // =========================
    // ✅ 关键修复：UB 分段全部 32B 对齐
    // =========================
    const uint32_t elemTBytes = static_cast<uint32_t>(tileSize) * sizeof(T);
    const uint32_t elemFBytes = static_cast<uint32_t>(tileSize) * sizeof(float);

    uint32_t offY      = 0;
    uint32_t offDY     = AlignUp32(offY + elemTBytes);
    uint32_t offYFp32  = AlignUp32(offDY + elemTBytes);
    uint32_t offDYFp32 = AlignUp32(offYFp32 + elemFBytes);
    uint32_t offTmpFp32= AlignUp32(offDYFp32 + elemFBytes);

    uint32_t needUbBytes = AlignUp32(offTmpFp32 + elemFBytes);

    // 防御：不让超 UB（理论上 tiling 已保证）
    ASSERT(needUbBytes <= static_cast<uint32_t>(MAX_UB_SIZE) && "UB allocation too large!");

    pipe.InitBuffer(ubTBuf, needUbBytes);
    tmpTensor = ubTBuf.Get<uint8_t>();

    yTmp    = tmpTensor[offY].ReinterpretCast<T>();
    dyTmp   = tmpTensor[offDY].ReinterpretCast<T>();
    yFp32   = tmpTensor[offYFp32].ReinterpretCast<float>();
    dyFp32  = tmpTensor[offDYFp32].ReinterpretCast<float>();
    tmpFp32 = tmpTensor[offTmpFp32].ReinterpretCast<float>();
}

template <typename T>
__aicore__ void SoftmaxGradND<T>::Process()
{
    // ✅ 空张量直接返回（tiling 可能把 outer/axisSize/inner 清零）
    if (outer == 0 || axisSize == 0 || inner == 0) return;
    if (needCoreNumber == 0) return;

    if (blockIdx >= static_cast<int32_t>(needCoreNumber)) return;

    int64_t rows = outer * inner;
    if (rows <= 0) return;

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
    int64_t base = (o * axisSize) * inner + in; // a=0 起点

    float s = 0.0f;

    constexpr int32_t DMA_ALIGN_BYTES = 32;
    constexpr int32_t ALIGN_ELEMS_T = DMA_ALIGN_BYTES / static_cast<int32_t>(sizeof(T));
    constexpr int32_t ALIGN_ELEMS_F = DMA_ALIGN_BYTES / static_cast<int32_t>(sizeof(float)); // 8

    // -------- pass1: s = sum(dy*y) over axis --------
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
        } else {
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
            for (int32_t i = 0; i < count; ++i) {
                tmpFp32.SetValue(i, dyTmp.GetValue(i) - s);
            }
            pipe_barrier(PIPE_ALL);

            Mul(dyFp32, yTmp, tmpFp32, count);
            pipe_barrier(PIPE_ALL);

            if (inner == 1) {
                const int64_t gmOff = base + aoff;
                const bool canDma =
                    (ALIGN_ELEMS_F > 0) &&
                    ((gmOff % ALIGN_ELEMS_F) == 0) &&
                    ((count % ALIGN_ELEMS_F) == 0);

                if (canDma) {
                    DataCopy(dxGm[gmOff], dyFp32, static_cast<uint32_t>(count));
                } else {
                    for (int32_t i = 0; i < count; ++i) {
                        dxGm.SetValue(gmOff + i, dyFp32.GetValue(i));
                    }
                }
            } else {
                for (int32_t i = 0; i < count; ++i) {
                    int64_t idx = base + (aoff + i) * inner;
                    dxGm.SetValue(idx, dyFp32.GetValue(i));
                }
            }

        } else {
            Cast(yFp32,  yTmp,  RoundMode::CAST_NONE, count);
            Cast(dyFp32, dyTmp, RoundMode::CAST_NONE, count);
            pipe_barrier(PIPE_ALL);

            for (int32_t i = 0; i < count; ++i) {
                tmpFp32.SetValue(i, dyFp32.GetValue(i) - s);
            }
            pipe_barrier(PIPE_ALL);

            Mul(dyFp32, yFp32, tmpFp32, count);
            pipe_barrier(PIPE_ALL);

            if constexpr (std::is_same_v<T, bfloat16_t>) {
                Cast(dyTmp, dyFp32, RoundMode::CAST_RINT, count);
            } else {
                Cast(dyTmp, dyFp32, RoundMode::CAST_NONE, count);
            }
            pipe_barrier(PIPE_ALL);

            if (inner == 1) {
                const int64_t gmOff = base + aoff;
                const bool canDma =
                    (ALIGN_ELEMS_T > 0) &&
                    ((gmOff % ALIGN_ELEMS_T) == 0) &&
                    ((count % ALIGN_ELEMS_T) == 0);

                if (canDma) {
                    DataCopy(dxGm[gmOff], dyTmp, static_cast<uint32_t>(count));
                } else {
                    for (int32_t i = 0; i < count; ++i) {
                        dxGm.SetValue(gmOff + i, dyTmp.GetValue(i));
                    }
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
