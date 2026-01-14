/**
 * This file is part of the OpenBOAT project at Nanjing University of Information Science & Technology(NUIST)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2025 AISS Group,  Nanjing University of Information Science & Technology(NUIST).
 * All Rights Reserved.
 *
 * Authors (accounts):

 * - Yu Wenbin <@yu-fachen>
 * - Liang Ke <@gcw_QGCmxkgB>
 *
 * This program is free software: you can redistribute it and/or modify it.
 * Licensed under the CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * See the LICENSE file at the root of the repository for the full text of the License.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file softmax_grad.h
 * \brief
 */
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
    
    for (int32_t i = 0; i < count; ++i) {
        float f = src.GetValue(i);
        
        // 处理0
        if (f == 0.0f) {
            dstU16.SetValue(i, static_cast<uint16_t>(0));
            continue;
        }
        
        // 处理NaN和Inf
        uint32_t* p = reinterpret_cast<uint32_t*>(&f);
        uint32_t x = *p;
        
        // 检查是否是NaN或Inf
        if ((x & 0x7F800000) == 0x7F800000) {
            // NaN或Inf
            if ((x & 0x007FFFFF) != 0) {
                // NaN - 保留NaN特性
                dstU16.SetValue(i, 0x7FC0u);
            } else {
                // Inf - 根据符号
                dstU16.SetValue(i, (x & 0x80000000) ? 0xFF80u : 0x7F80u);
            }
            continue;
        }
        
        // 正常值转换
        // 提取符号、指数和尾数
        uint32_t sign = x & 0x80000000;
        uint32_t exp = x & 0x7F800000;
        uint32_t mant = x & 0x007FFFFF;
        
        // 如果值太小，转换为0
        if (exp <= 0x3F800000) { // 小于约1.0的非常小的数
            dstU16.SetValue(i, static_cast<uint16_t>(0));
            continue;
        }
        
        // 标准转换：截断并舍入
        uint32_t shifted = x + 0x00007FFF; // 添加舍入偏移
        uint32_t truncated = shifted >> 16;
        
        dstU16.SetValue(i, static_cast<uint16_t>(truncated));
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

    uint32_t bn = GetBlockNum();
    uint32_t bi = GetBlockIdx();

    // 关键：当 blockDim=1 时，运行时可能用任意物理核执行这个 block，GetBlockIdx() 可能不是 0
    // 这里强制把“单 block”场景的 blockIdx 归零，保证 rows 分配从 0 开始
    if (bn == 1) {
        bi = 0;
    }
    blockIdx = static_cast<int32_t>(bi);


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

    // 向量计算对齐：float=8，fp16/bf16=16
    constexpr int32_t VEC_ALIGN = (sizeof(T) == 4) ? 8 : 16;

    auto AlignUpI32 = [](int32_t x, int32_t a) -> int32_t {
        if (a == 0) return x;
        return ((x + a - 1) / a) * a;
    };

    // -------- pass1: s = sum(dy*y) --------
    int64_t remaining = axisSize;
    int64_t aoff = 0;

    while (remaining > 0) {
        int32_t valid = static_cast<int32_t>((remaining > tileSize) ? tileSize : remaining);
        
        // 简化的对齐逻辑
        int32_t proc = valid;
        // 如果 valid 很小，确保至少处理 VEC_ALIGN 个元素（已补零）
        if (valid < VEC_ALIGN && VEC_ALIGN <= tileSize) {
            proc = VEC_ALIGN;
        } else {
            // 正常情况，对齐到 VEC_ALIGN
            proc = AlignUpI32(valid, VEC_ALIGN);
            if (proc > tileSize) proc = tileSize;
        }

        // 1) 读 valid 个元素
        if (inner == 1) {
            const int64_t gmOff = base + aoff;
            const bool canDma =
                (ALIGN_ELEMS_T > 0) &&
                ((gmOff % ALIGN_ELEMS_T) == 0) &&
                ((valid % ALIGN_ELEMS_T) == 0);

            if (canDma) {
                DataCopy(yTmp,  outGm[gmOff], static_cast<uint32_t>(valid));
                DataCopy(dyTmp, gradOutGm[gmOff], static_cast<uint32_t>(valid));
            } else {
                for (int32_t i = 0; i < valid; ++i) {
                    yTmp.SetValue(i, outGm.GetValue(gmOff + i));
                    dyTmp.SetValue(i, gradOutGm.GetValue(gmOff + i));
                }
            }
        } else {
            for (int32_t i = 0; i < valid; ++i) {
                int64_t idx = base + (aoff + i) * inner;
                yTmp.SetValue(i, outGm.GetValue(idx));
                dyTmp.SetValue(i, gradOutGm.GetValue(idx));
            }
        }

        // 2) tail 补 0：补到 proc 个元素
        for (int32_t i = valid; i < proc; ++i) {
            yTmp.SetValue(i, static_cast<T>(0));
            dyTmp.SetValue(i, static_cast<T>(0));
        }
        pipe_barrier(PIPE_ALL);

        // 3) 向量算子统一跑 proc 个元素
        if constexpr (std::is_same_v<T, float>) {
            Mul(tmpFp32, dyTmp, yTmp, proc);
            pipe_barrier(PIPE_ALL);
            for (int32_t i = 0; i < proc; ++i) s += tmpFp32.GetValue(i);
        } else if constexpr (std::is_same_v<T, bfloat16_t>) {
            // 用 proc 做转换
            BF16ToF32(yFp32,  yTmp,  proc);
            BF16ToF32(dyFp32, dyTmp, proc);
            pipe_barrier(PIPE_ALL);

            Mul(tmpFp32, dyFp32, yFp32, proc);
            pipe_barrier(PIPE_ALL);
            for (int32_t i = 0; i < proc; ++i) s += tmpFp32.GetValue(i);
        } else {
            // fp16
            Cast(yFp32,  yTmp,  RoundMode::CAST_NONE, proc);
            Cast(dyFp32, dyTmp, RoundMode::CAST_NONE, proc);
            pipe_barrier(PIPE_ALL);

            Mul(tmpFp32, dyFp32, yFp32, proc);
            pipe_barrier(PIPE_ALL);
            for (int32_t i = 0; i < proc; ++i) s += tmpFp32.GetValue(i);
        }

        aoff += valid;
        remaining -= valid;
    }

    // -------- pass2: dx = y * (dy - s) --------
    remaining = axisSize;
    aoff = 0;

    while (remaining > 0) {
        int32_t valid = static_cast<int32_t>((remaining > tileSize) ? tileSize : remaining);
        
        // 与 pass1 相同的对齐逻辑
        int32_t proc = valid;
        if (valid < VEC_ALIGN && VEC_ALIGN <= tileSize) {
            proc = VEC_ALIGN;
        } else {
            proc = AlignUpI32(valid, VEC_ALIGN);
            if (proc > tileSize) proc = tileSize;
        }

        // 1) 读 valid 个元素
        if (inner == 1) {
            const int64_t gmOff = base + aoff;
            const bool canDma =
                (ALIGN_ELEMS_T > 0) &&
                ((gmOff % ALIGN_ELEMS_T) == 0) &&
                ((valid % ALIGN_ELEMS_T) == 0);

            if (canDma) {
                DataCopy(yTmp,  outGm[gmOff], static_cast<uint32_t>(valid));
                DataCopy(dyTmp, gradOutGm[gmOff], static_cast<uint32_t>(valid));
            } else {
                for (int32_t i = 0; i < valid; ++i) {
                    yTmp.SetValue(i, outGm.GetValue(gmOff + i));
                    dyTmp.SetValue(i, gradOutGm.GetValue(gmOff + i));
                }
            }
        } else {
            for (int32_t i = 0; i < valid; ++i) {
                int64_t idx = base + (aoff + i) * inner;
                yTmp.SetValue(i, outGm.GetValue(idx));
                dyTmp.SetValue(i, gradOutGm.GetValue(idx));
            }
        }

        // 2) tail 补 0
        for (int32_t i = valid; i < proc; ++i) {
            yTmp.SetValue(i, static_cast<T>(0));
            dyTmp.SetValue(i, static_cast<T>(0));
        }
        pipe_barrier(PIPE_ALL);

        // 3) dx = y * (dy - s)
        if constexpr (std::is_same_v<T, float>) {
            // 计算 dy - s
            for (int32_t i = 0; i < valid; ++i) {
                tmpFp32.SetValue(i, dyTmp.GetValue(i) - s);
            }
            // 补零
            for (int32_t i = valid; i < proc; ++i) {
                tmpFp32.SetValue(i, 0.0f);
            }
            pipe_barrier(PIPE_ALL);

            Mul(dyFp32, yTmp, tmpFp32, proc);
            pipe_barrier(PIPE_ALL);

            // 写回只写 valid 个元素
            if (inner == 1) {
                const int64_t gmOff = base + aoff;
                const bool canDma =
                    (ALIGN_ELEMS_F > 0) &&
                    ((gmOff % ALIGN_ELEMS_F) == 0) &&
                    ((valid % ALIGN_ELEMS_F) == 0);

                if (canDma) {
                    DataCopy(dxGm[gmOff], dyFp32, static_cast<uint32_t>(valid));
                } else {
                    for (int32_t i = 0; i < valid; ++i) {
                        dxGm.SetValue(gmOff + i, dyFp32.GetValue(i));
                    }
                }
            } else {
                for (int32_t i = 0; i < valid; ++i) {
                    int64_t idx = base + (aoff + i) * inner;
                    dxGm.SetValue(idx, dyFp32.GetValue(i));
                }
            }
        } else if constexpr (std::is_same_v<T, bfloat16_t>) {
            // 用 proc 做转换
            BF16ToF32(yFp32,  yTmp,  proc);
            BF16ToF32(dyFp32, dyTmp, proc);
            pipe_barrier(PIPE_ALL);

            // 计算 dy - s
            for (int32_t i = 0; i < valid; ++i) {
                tmpFp32.SetValue(i, dyFp32.GetValue(i) - s);
            }
            // 补零
            for (int32_t i = valid; i < proc; ++i) {
                tmpFp32.SetValue(i, 0.0f);
            }
            pipe_barrier(PIPE_ALL);

            Mul(dyFp32, yFp32, tmpFp32, proc);
            pipe_barrier(PIPE_ALL);

            // fp32 -> bf16
            F32ToBF16(dyTmp, dyFp32, proc);
            pipe_barrier(PIPE_ALL);

            // 写回只写 valid 个元素
            if (inner == 1) {
                const int64_t gmOff = base + aoff;
                const bool canDma =
                    (ALIGN_ELEMS_T > 0) &&
                    ((gmOff % ALIGN_ELEMS_T) == 0) &&
                    ((valid % ALIGN_ELEMS_T) == 0);

                if (canDma) {
                    DataCopy(dxGm[gmOff], dyTmp, static_cast<uint32_t>(valid));
                } else {
                    for (int32_t i = 0; i < valid; ++i) {
                        dxGm.SetValue(gmOff + i, dyTmp.GetValue(i));
                    }
                }
            } else {
                for (int32_t i = 0; i < valid; ++i) {
                    int64_t idx = base + (aoff + i) * inner;
                    dxGm.SetValue(idx, dyTmp.GetValue(i));
                }
            }
        } else {
            // fp16
            Cast(yFp32,  yTmp,  RoundMode::CAST_NONE, proc);
            Cast(dyFp32, dyTmp, RoundMode::CAST_NONE, proc);
            pipe_barrier(PIPE_ALL);

            // 计算 dy - s
            for (int32_t i = 0; i < valid; ++i) {
                tmpFp32.SetValue(i, dyFp32.GetValue(i) - s);
            }
            // 补零
            for (int32_t i = valid; i < proc; ++i) {
                tmpFp32.SetValue(i, 0.0f);
            }
            pipe_barrier(PIPE_ALL);

            Mul(dyFp32, yFp32, tmpFp32, proc);
            pipe_barrier(PIPE_ALL);

            Cast(dyTmp, dyFp32, RoundMode::CAST_NONE, proc);
            pipe_barrier(PIPE_ALL);

            // 写回只写 valid 个元素
            if (inner == 1) {
                const int64_t gmOff = base + aoff;
                const bool canDma =
                    (ALIGN_ELEMS_T > 0) &&
                    ((gmOff % ALIGN_ELEMS_T) == 0) &&
                    ((valid % ALIGN_ELEMS_T) == 0);

                if (canDma) {
                    DataCopy(dxGm[gmOff], dyTmp, static_cast<uint32_t>(valid));
                } else {
                    for (int32_t i = 0; i < valid; ++i) {
                        dxGm.SetValue(gmOff + i, dyTmp.GetValue(i));
                    }
                }
            } else {
                for (int32_t i = 0; i < valid; ++i) {
                    int64_t idx = base + (aoff + i) * inner;
                    dxGm.SetValue(idx, dyTmp.GetValue(i));
                }
            }
        }

        aoff += valid;
        remaining -= valid;
    }
}

} // namespace SoftmaxGrad
#endif
