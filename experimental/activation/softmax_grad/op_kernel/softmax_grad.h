#ifndef SOFTMAX_GRAD_H
#define SOFTMAX_GRAD_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include <type_traits>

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

    __aicore__ void Init(GM_ADDR gradOutput,
                         GM_ADDR output,
                         GM_ADDR out,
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
    LocalTensor<float> tmpFp32;   // ✅ 新增：额外 scratch，避免 Mul in-place alias

    GlobalTensor<T> outGm;
    GlobalTensor<T> gradOutGm;
    GlobalTensor<T> dxGm;

    int64_t outer = 1;
    int64_t axisSize = 1;
    int64_t inner = 1;
    uint32_t needCoreNumber = 1;
    int32_t  tileSize = PP_ELEMENT_NUM;

    int32_t elemTBytes = 0;
    int32_t elemFBytes = 0;
    int32_t blockIdx = 0;
};

template <typename T>
__aicore__ void SoftmaxGradND<T>::Init(GM_ADDR softmax,
                                      GM_ADDR grad_softmax,
                                      GM_ADDR grad_x,
                                      GM_ADDR workspace,
                                      const SoftmaxGradTilingData* tilingData)
{
    (void)workspace;

    outer          = tilingData->outer;
    axisSize       = tilingData->axisSize;
    inner          = tilingData->inner;
    needCoreNumber = tilingData->needCoreNum;

    tileSize = static_cast<int32_t>(tilingData->tileSize);
    if (tileSize <= 0 || tileSize > PP_ELEMENT_NUM) tileSize = PP_ELEMENT_NUM;

    // ✅ 空张量：直接让 Process 快速返回（不要把 total 强行设成 1）
    const int64_t total = outer * axisSize * inner;

    gradOutGm.SetGlobalBuffer((__gm__ T*)grad_softmax, total);
    outGm.SetGlobalBuffer((__gm__ T*)softmax, total);
    dxGm.SetGlobalBuffer((__gm__ T*)grad_x, total);

    blockIdx = GetBlockIdx();

    // ✅ 按 tileSize 申请刚好够用的 UB
    const uint32_t elemTBytes = static_cast<uint32_t>(tileSize) * sizeof(T);
    const uint32_t elemFBytes = static_cast<uint32_t>(tileSize) * sizeof(float);
    const uint32_t needUbBytes = 2 * elemTBytes + 3 * elemFBytes;

    pipe.InitBuffer(ubTBuf, needUbBytes);
    tmpTensor = ubTBuf.Get<uint8_t>();

    yTmp    = tmpTensor.ReinterpretCast<T>();
    dyTmp   = tmpTensor[elemTBytes].ReinterpretCast<T>();
    yFp32   = tmpTensor[2 * elemTBytes].ReinterpretCast<float>();
    dyFp32  = tmpTensor[2 * elemTBytes + elemFBytes].ReinterpretCast<float>();
    tmpFp32 = tmpTensor[2 * elemTBytes + 2 * elemFBytes].ReinterpretCast<float>();
}

{
    (void)workspace;

    outer          = tilingData->outer;
    axisSize       = tilingData->axisSize;
    inner          = tilingData->inner;
    needCoreNumber = tilingData->needCoreNum;

    tileSize = static_cast<int32_t>(tilingData->tileSize);
    if (tileSize <= 0 || tileSize > PP_ELEMENT_NUM) tileSize = PP_ELEMENT_NUM;

    int64_t total = outer * axisSize * inner;
    if (total <= 0) total = 1;

    // 关键：SetGlobalBuffer 带 size，避免一些版本下 size=0 导致 copy/索引异常
    gradOutGm.SetGlobalBuffer((__gm__ T*)gradOutput, total);
    outGm.SetGlobalBuffer((__gm__ T*)output, total);
    dxGm.SetGlobalBuffer((__gm__ T*)out, total);

    blockIdx = GetBlockIdx();

    pipe.InitBuffer(ubTBuf, MAX_UB_SIZE);
    tmpTensor = ubTBuf.Get<uint8_t>();

    elemTBytes = PP_ELEMENT_NUM * static_cast<int32_t>(sizeof(T));
    elemFBytes = PP_ELEMENT_NUM * static_cast<int32_t>(sizeof(float));

    // layout:
    // 2*T + 3*float  （新增 tmpFp32）
    yTmp    = tmpTensor.ReinterpretCast<T>();
    dyTmp   = tmpTensor[elemTBytes].ReinterpretCast<T>();
    yFp32   = tmpTensor[2 * elemTBytes].ReinterpretCast<float>();
    dyFp32  = tmpTensor[2 * elemTBytes + elemFBytes].ReinterpretCast<float>();
    tmpFp32 = tmpTensor[2 * elemTBytes + 2 * elemFBytes].ReinterpretCast<float>();
}

template <typename T>
__aicore__ void SoftmaxGradND<T>::Process()
{
    if (blockIdx >= static_cast<int32_t>(needCoreNumber)) return;

    int64_t rows = outer * inner; // 每个 row 对应一个 (outerIndex, innerIndex)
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
    // rowIndex -> (o, in)
    int64_t o  = rowIndex / inner;
    int64_t in = rowIndex - o * inner;
    int64_t base = (o * axisSize) * inner + in; // a=0 的起点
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
            // ✅ 用 tmpFp32 存 dy*y，避免复用 dyFp32
            Mul(tmpFp32, dyTmp, yTmp, count);
            pipe_barrier(PIPE_ALL);
            for (int32_t i = 0; i < count; ++i) s += tmpFp32.GetValue(i);
        } else {
            Cast(yFp32,  yTmp,  RoundMode::CAST_NONE, count);
            Cast(dyFp32, dyTmp, RoundMode::CAST_NONE, count);
            pipe_barrier(PIPE_ALL);

            // ✅ tmpFp32 = dyFp32 * yFp32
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
            // ✅ tmpFp32 = dyTmp - s
            for (int32_t i = 0; i < count; ++i) {
                tmpFp32.SetValue(i, dyTmp.GetValue(i) - s);
            }
            pipe_barrier(PIPE_ALL);

            // ✅ dyFp32 = yTmp * tmpFp32  （避免 Mul(dyFp32, yTmp, dyFp32) in-place）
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

            // ✅ tmpFp32 = dyFp32 - s
            for (int32_t i = 0; i < count; ++i) {
                tmpFp32.SetValue(i, dyFp32.GetValue(i) - s);
            }
            pipe_barrier(PIPE_ALL);

            // ✅ dyFp32 = yFp32 * tmpFp32 （避免 Mul(dyFp32, yFp32, dyFp32) in-place）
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
