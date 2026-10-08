/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file grouped_situ_mx_quant_ut.cpp
 * \brief Kernel UT translation unit for GroupedSituMxQuant.
 *
 * 本 TU 是 AddOpTestCase 的 kernel TU 槽位（经 kernel_src_list 重定向）：
 *  - 原样 #include 真实 kernel 入口源（grouped_situ_mx_quant_apt.cpp），dtype/控制流/
 *    编排模板均被真实实例化；
 *  - CPU 仿真环境无法执行 arch35 RegBase VF 指令（且宿主侧实例化 Reg 指令实现体会
 *    触发编译器缺陷），将 asc_vf_call 分发点替换为宿主直调包装，并以 VF 显式特化
 *    提供标量等价实现（仓内先例：loss/sigmoid_focal_loss_grad 的 UT 做法）；
 *  - GM↔UB 搬运与 TQue 队列同步走仿真器真实实现（CPU 仿真为串行同步模型，
 *    已验证与标量 VF 交错正确）；除真实入口（DTYPE_X=bfloat16_t 分发）外，提供
 *    float16 直推入口 grouped_situ_mx_quant_fp16_ut（镜像入口主体），覆盖 dtype
 *    双分发。
 */

#include "tikicpulib.h"

// ---------------------------------------------------------------------------
// 主模板前向声明 + 显式特化声明（先于 kernel 源包含，保证取地址处绑定到特化实现，
// 主模板体（Reg 指令）不在宿主侧实例化）
// ---------------------------------------------------------------------------
namespace GroupedSituMxQuant {
template <typename T, bool kRoundToInput>
__simd_vf__ inline void SituActivationVF(__ubuf__ T* gate, __ubuf__ T* up, __ubuf__ T* out, uint32_t elements,
                                         float neg2OverBeta, float negBeta, float neg2OverAlpha, float negAlpha,
                                         float beta, float alpha);
} // namespace GroupedSituMxQuant

namespace grouped_situ {
template <typename T>
__simd_vf__ inline void ComputeMaxExpOcpVF(__ubuf__ T* xLocalAddr, __ubuf__ uint16_t* maxExpAddr, uint16_t loopNum2VF);

template <typename T, typename U>
__simd_vf__ inline void ComputeDataVF(__ubuf__ T* xLocalAddr, __ubuf__ uint16_t* recipScaleLocalAddr,
                                      __ubuf__ int8_t* yLocalAddr, uint16_t loopNum2VF);
} // namespace grouped_situ

// 显式特化声明（定义在本 TU 末尾，标量等价实现）
namespace GroupedSituMxQuant {
template <>
inline void SituActivationVF<bfloat16_t, true>(bfloat16_t*, bfloat16_t*, bfloat16_t*, uint32_t, float, float, float,
                                               float, float, float);
template <>
inline void SituActivationVF<bfloat16_t, false>(bfloat16_t*, bfloat16_t*, bfloat16_t*, uint32_t, float, float, float,
                                                float, float, float);
template <>
inline void SituActivationVF<half, true>(half*, half*, half*, uint32_t, float, float, float, float, float, float);
template <>
inline void SituActivationVF<half, false>(half*, half*, half*, uint32_t, float, float, float, float, float, float);
} // namespace GroupedSituMxQuant

namespace grouped_situ {
template <>
inline void ComputeMaxExpOcpVF<bfloat16_t>(bfloat16_t*, uint16_t*, uint16_t);
template <>
inline void ComputeMaxExpOcpVF<half>(half*, uint16_t*, uint16_t);
template <>
inline void ComputeDataVF<bfloat16_t, fp8_e4m3fn_t>(bfloat16_t*, uint16_t*, int8_t*, uint16_t);
template <>
inline void ComputeDataVF<half, fp8_e4m3fn_t>(half*, uint16_t*, int8_t*, uint16_t);
} // namespace grouped_situ

// VF 分发点替换：宿主侧直调（Func 绑定到上述显式特化实现）；ComputeScaleOcpVF 为
// 非模板函数（无法显式特化），由本模板对其函数指针的显式特化拦截（见 kernel 源
// 包含之后）
template <auto Func, typename... Args>
__aicore__ inline void GroupedSituMxQuantUtVfCall(Args... args)
{
    Func(args...);
}

#define asc_vf_call GroupedSituMxQuantUtVfCall
#include "grouped_situ_mx_quant_apt.cpp"
#undef asc_vf_call

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

// ---------------------------------------------------------------------------
// VF 显式特化定义（标量等价实现）。量化契约纯函数取自 tiling_def.h，与 golden 比对共用。
// ---------------------------------------------------------------------------
namespace grouped_situ_mx_quant_ut {

// SiTU 激活：fp32 运算顺序与 SituActivationVF 一致；kRoundToInput 控制子链
// fp32->T->fp32 回写（round-to-input 路径）
template <typename T, bool kRoundToInput>
inline void SituActivationRun(T* gate, T* up, T* out, uint32_t elements, float neg2OverBeta, float negBeta,
                              float neg2OverAlpha, float negAlpha, float beta, float alpha)
{
    for (uint32_t i = 0; i < elements; ++i) {
        float tmp = static_cast<float>(gate[i]) * neg2OverBeta;
        tmp = std::exp(tmp);
        tmp = tmp + 1.0f;
        float branch = beta / tmp;
        branch = branch * 2.0f;
        branch = branch + negBeta;
        tmp = static_cast<float>(gate[i]) * -1.0f;
        tmp = std::exp(tmp);
        tmp = tmp + 1.0f;
        branch = branch / tmp;
        float upTmp = static_cast<float>(up[i]) * neg2OverAlpha;
        upTmp = std::exp(upTmp);
        upTmp = upTmp + 1.0f;
        float upF = alpha / upTmp;
        upF = upF * 2.0f;
        upF = upF + negAlpha;
        if constexpr (kRoundToInput) {
            branch = static_cast<float>(static_cast<T>(branch));
            upF = static_cast<float>(static_cast<T>(upF));
        }
        out[i] = static_cast<T>(branch * upF);
    }
}

// 第一遍：逐组（32 元素）最大指数域
template <typename T>
inline void ComputeMaxExpRun(T* x, uint16_t* maxExp, uint16_t loopNum2VF)
{
    const uint32_t groupCount = static_cast<uint32_t>(loopNum2VF) * 8U;
    for (uint32_t g = 0; g < groupCount; ++g) {
        uint16_t field = 0;
        for (uint32_t j = 0; j < static_cast<uint32_t>(QUANT_BLOCK); ++j) {
            field = std::max(field, ExpFieldOf(x[g * QUANT_BLOCK + j]));
        }
        maxExp[g] = field;
    }
}

// 第二遍：组指数域 -> (scale 字节, recip 位域)；mxScale 侧按 PACK_B16 逐组写 8bit
inline void ComputeScaleRun(uint16_t* maxExp, uint16_t* mxScale, uint16_t* recipScale, uint16_t loopNum1VF,
                            uint32_t totalScaleInUB)
{
    const uint32_t count = std::min<uint32_t>(totalScaleInUB, static_cast<uint32_t>(loopNum1VF) * 128U);
    auto* scaleBytes = reinterpret_cast<uint8_t*>(mxScale);
    for (uint32_t g = 0; g < count; ++g) {
        uint8_t scaleByte = 0;
        uint16_t recipBits = 0;
        ScaleOfGroup(maxExp[g], scaleByte, recipBits);
        scaleBytes[g] = scaleByte;
        recipScale[g] = recipBits;
    }
}

// 第三遍：y = e4m3(act * recip)；recip 按组广播（DIST_E2B_B16）；bf16 路径乘积舍入
// 到 T 域，fp16 路径以 fp32 乘法（recip 以 bf16 位域解释）
template <typename T>
inline void ComputeDataRun(T* x, uint16_t* recipScale, int8_t* y, uint16_t loopNum2VF)
{
    const uint32_t total = static_cast<uint32_t>(loopNum2VF) * 256U;
    for (uint32_t i = 0; i < total; ++i) {
        const uint16_t recipBits = recipScale[i / static_cast<uint32_t>(QUANT_BLOCK)];
        const float recipF = Bf16BitsToFloat(recipBits);
        float prod = 0.0f;
        if (!std::isnan(recipF)) {
            const float actF = static_cast<float>(x[i]);
            if constexpr (std::is_same<T, bfloat16_t>::value) {
                prod = static_cast<float>(static_cast<bfloat16_t>(actF * recipF));
            } else {
                prod = actF * recipF;
            }
        }
        y[i] = static_cast<int8_t>(CastFp8E4m3Fn(prod));
    }
}
} // namespace grouped_situ_mx_quant_ut

// --- 显式特化定义：SituActivationVF ---
template <>
inline void GroupedSituMxQuant::SituActivationVF<bfloat16_t, true>(bfloat16_t* gate, bfloat16_t* up, bfloat16_t* out,
                                                                   uint32_t elements, float neg2OverBeta, float negBeta,
                                                                   float neg2OverAlpha, float negAlpha, float beta,
                                                                   float alpha)
{
    grouped_situ_mx_quant_ut::SituActivationRun<bfloat16_t, true>(gate, up, out, elements, neg2OverBeta, negBeta,
                                                                  neg2OverAlpha, negAlpha, beta, alpha);
}

template <>
inline void GroupedSituMxQuant::SituActivationVF<bfloat16_t, false>(bfloat16_t* gate, bfloat16_t* up, bfloat16_t* out,
                                                                    uint32_t elements, float neg2OverBeta,
                                                                    float negBeta, float neg2OverAlpha, float negAlpha,
                                                                    float beta, float alpha)
{
    grouped_situ_mx_quant_ut::SituActivationRun<bfloat16_t, false>(gate, up, out, elements, neg2OverBeta, negBeta,
                                                                   neg2OverAlpha, negAlpha, beta, alpha);
}

template <>
inline void GroupedSituMxQuant::SituActivationVF<half, true>(half* gate, half* up, half* out, uint32_t elements,
                                                             float neg2OverBeta, float negBeta, float neg2OverAlpha,
                                                             float negAlpha, float beta, float alpha)
{
    grouped_situ_mx_quant_ut::SituActivationRun<half, true>(gate, up, out, elements, neg2OverBeta, negBeta,
                                                            neg2OverAlpha, negAlpha, beta, alpha);
}

template <>
inline void GroupedSituMxQuant::SituActivationVF<half, false>(half* gate, half* up, half* out, uint32_t elements,
                                                              float neg2OverBeta, float negBeta, float neg2OverAlpha,
                                                              float negAlpha, float beta, float alpha)
{
    grouped_situ_mx_quant_ut::SituActivationRun<half, false>(gate, up, out, elements, neg2OverBeta, negBeta,
                                                             neg2OverAlpha, negAlpha, beta, alpha);
}

// --- 显式特化定义：ComputeMaxExpOcpVF ---
template <>
inline void grouped_situ::ComputeMaxExpOcpVF<bfloat16_t>(bfloat16_t* x, uint16_t* maxExp, uint16_t loopNum2VF)
{
    grouped_situ_mx_quant_ut::ComputeMaxExpRun<bfloat16_t>(x, maxExp, loopNum2VF);
}

template <>
inline void grouped_situ::ComputeMaxExpOcpVF<half>(half* x, uint16_t* maxExp, uint16_t loopNum2VF)
{
    grouped_situ_mx_quant_ut::ComputeMaxExpRun<half>(x, maxExp, loopNum2VF);
}

// --- 显式特化定义：ComputeDataVF ---
template <>
inline void grouped_situ::ComputeDataVF<bfloat16_t, fp8_e4m3fn_t>(bfloat16_t* x, uint16_t* recipScale, int8_t* y,
                                                                  uint16_t loopNum2VF)
{
    grouped_situ_mx_quant_ut::ComputeDataRun<bfloat16_t>(x, recipScale, y, loopNum2VF);
}

template <>
inline void grouped_situ::ComputeDataVF<half, fp8_e4m3fn_t>(half* x, uint16_t* recipScale, int8_t* y,
                                                            uint16_t loopNum2VF)
{
    grouped_situ_mx_quant_ut::ComputeDataRun<half>(x, recipScale, y, loopNum2VF);
}

// --- 非模板函数 ComputeScaleOcpVF 的分发拦截：其真实体为 Reg 指令实现，宿主仿真
// 无法执行；此处按函数指针特化 VfCall，改调标量等价实现 ---
template <>
__aicore__ inline void GroupedSituMxQuantUtVfCall<&grouped_situ::ComputeScaleOcpVF>(uint16_t* maxExp, uint16_t* mxScale,
                                                                                    uint16_t* recipScale,
                                                                                    uint16_t loopNum1VF,
                                                                                    uint32_t totalScaleInUB)
{
    grouped_situ_mx_quant_ut::ComputeScaleRun(maxExp, mxScale, recipScale, loopNum1VF, totalScaleInUB);
}

// float16 直推入口：镜像真实入口主体（dtype 双分发的另一分支），含溢出模式保存/恢复
// （__NPU_ARCH__ == 3510 守卫，UT 编译定义 __NPU_ARCH__=3510，随真实入口一致生效）
extern "C" __global__ __aicore__ void grouped_situ_mx_quant_fp16_ut(GM_ADDR x, GM_ADDR expertTokens, GM_ADDR y,
                                                                    GM_ADDR mxscale, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA_WITH_STRUCT(GroupedSituMxQuantTilingData, tilingData, tiling);
    GM_ADDR usrWorkspace = AscendC::GetUserWorkspace(workspace);
    (void)usrWorkspace;
    // Overflow-mode save/restore mirrors the real entry (see grouped_situ_mx_quant_apt.cpp).
#if (__NPU_ARCH__ == 3510)
    int64_t oriOverflowMode = AscendC::GetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>();
#endif
    TPipe pipe;
    GroupedSituMxQuantKernel<half> op;
    op.Init(x, expertTokens, y, mxscale, &tilingData, &pipe);
    op.Process();
#if (__NPU_ARCH__ == 3510)
    AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(oriOverflowMode);
#endif
}
