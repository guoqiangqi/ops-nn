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
 * \file fused_patch_mlp.h
 * \brief fused_patch_mlp kernel（Cube 矩阵乘 + 向量 GELU）
 */

#ifndef FUSED_PATCH_MLP_H
#define FUSED_PATCH_MLP_H

#include "kernel_operator.h"
#include "lib/matmul_intf.h"

namespace FusedPatchMlp {

using namespace AscendC;

// GELU tanh 近似的 sigmoid 等价形式：GELU(x) = x / (1 + exp(-2*sqrt(2/pi) * (x + 0.044715 x^3)))
constexpr float GELU_COEF_CUBIC = 0.044715f;
constexpr float GELU_ALPHA = -1.5957691f; // -2*sqrt(2/pi)
constexpr float SCALAR_ONE = 1.0f;
constexpr uint64_t SYS_WORKSPACE = 16UL * 1024 * 1024; // 与 op_host 保持一致

// 多层 Patch MLP：逐层 Linear(Cube 矩阵乘 + bias) -> GELU（最后一层无激活）。
// 各层输出写入 workspace 中间缓冲，层间用 SyncAll 做全核屏障，最后一层写 y。
template <typename T>
class KernelFusedPatchMlp {
public:
    // bf16 的 bias 表(C2)为 fp32 且硬件不支持 bf16->float 的 C1->C2 搬运，故 bf16 的 bias 用 float；fp16/fp32 用 T
    using BiasT = typename std::conditional<std::is_same<T, bfloat16_t>::value, float, T>::type;
    using AType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, T>;
    using BType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, T>;
    using CType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, T>;
    using BiasType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, BiasT>;
    matmul::Matmul<AType, BType, CType, BiasType> mm0; // 首层 K=patch
    matmul::Matmul<AType, BType, CType, BiasType> mmH; // 后续层 K=hidden
    TPipe pipe; // 供 kernel 入口的 REGIST_MATMUL_OBJ 使用，必须是成员（与 dynamic_rnn/flat_quant 一致）

    __aicore__ inline KernelFusedPatchMlp() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR weights, GM_ADDR biases, GM_ADDR y, GM_ADDR workspace,
                                const FusedPatchMlpTilingData* tiling);
    __aicore__ inline void Process();

private:
    __aicore__ inline void GeluPass(const GlobalTensor<T>& buf);

    TQue<QuePosition::VECIN, 2> inQ_;
    TQue<QuePosition::VECOUT, 2> outQ_;
    TBuf<TPosition::VECCALC> tmpBuf_;
    TBuf<TPosition::VECCALC> xfBuf_; // bf16 路径的 float 计算缓冲（x）
    TBuf<TPosition::VECCALC> tfBuf_; // bf16 路径的 float 计算缓冲（临时）

    GlobalTensor<T> xGm_, wGm_, yGm_;
    GlobalTensor<BiasT> bGm_; // bf16 时为 fp32 bias
    GlobalTensor<T> ws0_, ws1_;

    uint32_t M_ = 0;
    uint32_t patch_ = 0;
    uint32_t hidden_ = 0;
    uint32_t numLayers_ = 0;
};

template <typename T>
__aicore__ inline void KernelFusedPatchMlp<T>::Init(GM_ADDR x, GM_ADDR weights, GM_ADDR biases, GM_ADDR y,
                                                    GM_ADDR workspace, const FusedPatchMlpTilingData* tiling)
{
    M_ = tiling->totalN;
    patch_ = tiling->inFeatures;
    hidden_ = tiling->hiddenSize;
    numLayers_ = tiling->numLayers;

    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
    wGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(weights));
    bGm_.SetGlobalBuffer(reinterpret_cast<__gm__ BiasT*>(biases));
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y));

    // 中间缓冲取用户 workspace 起始：GetUserWorkspace 已跳过框架给 Matmul 预留的系统区，
    // 避免与 Matmul 系统 workspace / SyncAll 同步标志位重叠。两块 [M*hidden] 交替使用。
    __gm__ uint8_t* interBase = reinterpret_cast<__gm__ uint8_t*>(GetUserWorkspace(workspace));
    uint64_t bufElems = static_cast<uint64_t>(M_) * hidden_;
    ws0_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(interBase));
    ws1_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(interBase + bufElems * sizeof(T)));

    // GELU pass 的 UB（按 hidden 一行的粒度双缓冲处理）。REGIST_MATMUL_OBJ 已在 kernel 入口完成。
    pipe.InitBuffer(inQ_, 2, hidden_ * sizeof(T));
    pipe.InitBuffer(outQ_, 2, hidden_ * sizeof(T));
    pipe.InitBuffer(tmpBuf_, hidden_ * sizeof(T));
    // bf16 尾数不足，GELU 在 float 下计算，额外申请两块 float 缓冲
    if constexpr (std::is_same<T, bfloat16_t>::value) {
        pipe.InitBuffer(xfBuf_, hidden_ * sizeof(float));
        pipe.InitBuffer(tfBuf_, hidden_ * sizeof(float));
    }
}

template <typename T>
__aicore__ inline void KernelFusedPatchMlp<T>::Process()
{
    if (M_ == 0 || numLayers_ == 0) {
        return;
    }

    GlobalTensor<T> aGm = xGm_;
    uint32_t curK = patch_;
    uint64_t wOff = 0;
    uint64_t bOff = 0;

    for (uint32_t layer = 0; layer < numLayers_; layer++) {
        bool last = (layer == numLayers_ - 1);
        GlobalTensor<T> cGm = last ? yGm_ : ((layer % 2 == 0) ? ws0_ : ws1_);

        // C[M, hidden] = A[M, curK] @ W[curK, hidden] + bias（首层用 mm0，其余用 mmH）
        if (layer == 0) {
            mm0.SetTensorA(aGm);
            mm0.SetTensorB(wGm_[wOff]);
            mm0.SetBias(bGm_[bOff]);
            mm0.IterateAll(cGm);
            mm0.End();
        } else {
            mmH.SetTensorA(aGm);
            mmH.SetTensorB(wGm_[wOff]);
            mmH.SetBias(bGm_[bOff]);
            mmH.IterateAll(cGm);
            mmH.End();
        }

        // 最后一层后无需屏障（后续无人再读 cGm）；仅层间需要两道 SyncAll
        if (!last) {
            SyncAll(); // 让所有核写出的 cGm 对向量核可见
            GeluPass(cGm);
            SyncAll(); // 让 GELU 结果对下一层 matmul 可见
        }

        aGm = cGm;
        wOff += static_cast<uint64_t>(curK) * hidden_;
        bOff += hidden_;
        curK = hidden_;
    }
}

// 对 buf[M, hidden] 逐行做 GELU（本核负责 M 的一段），向量单元执行
template <typename T>
__aicore__ inline void KernelFusedPatchMlp<T>::GeluPass(const GlobalTensor<T>& buf)
{
    uint32_t bid = GetBlockIdx();
    uint32_t bnum = GetBlockNum();
    if (bnum == 0) {
        bnum = 1;
    }
    uint32_t rowsPer = (M_ + bnum - 1) / bnum;
    uint32_t start = bid * rowsPer;
    uint32_t end = start + rowsPer;
    if (end > M_) {
        end = M_;
    }

    for (uint32_t r = start; r < end; r++) {
        LocalTensor<T> in = inQ_.template AllocTensor<T>();
        DataCopy(in, buf[static_cast<uint64_t>(r) * hidden_], hidden_);
        inQ_.EnQue(in);
        in = inQ_.template DeQue<T>();

        LocalTensor<T> out = outQ_.template AllocTensor<T>();

        if constexpr (std::is_same<T, bfloat16_t>::value) {
            // bf16：转 float 计算 GELU 再转回，规避 bf16 尾数不足的精度损失
            LocalTensor<float> xf = xfBuf_.Get<float>();
            LocalTensor<float> tf = tfBuf_.Get<float>();
            Cast(xf, in, RoundMode::CAST_NONE, hidden_);  // bf16 -> float
            Mul(tf, xf, xf, hidden_);                     // x^2
            Mul(tf, tf, xf, hidden_);                     // x^3
            Muls(tf, tf, GELU_COEF_CUBIC, hidden_);       // 0.044715 * x^3
            Add(tf, xf, tf, hidden_);                     // x + 0.044715 * x^3
            Muls(tf, tf, GELU_ALPHA, hidden_);            // -2*sqrt(2/pi) * (...)
            Exp(tf, tf, hidden_);                         // exp(...)
            Adds(tf, tf, SCALAR_ONE, hidden_);            // 1 + exp(...)
            Div(tf, xf, tf, hidden_);                     // x / (1 + exp(...))
            Cast(out, tf, RoundMode::CAST_RINT, hidden_); // float -> bf16
        } else {
            // fp16 / fp32：直接在 T 上计算（fp32 原生 float；fp16 精度已验证）
            LocalTensor<T> tmp = tmpBuf_.Get<T>();
            Mul(tmp, in, in, hidden_);                                // x^2
            Mul(tmp, tmp, in, hidden_);                               // x^3
            Muls(tmp, tmp, static_cast<T>(GELU_COEF_CUBIC), hidden_); // 0.044715 * x^3
            Add(tmp, in, tmp, hidden_);                               // x + 0.044715 * x^3
            Muls(tmp, tmp, static_cast<T>(GELU_ALPHA), hidden_);      // -2*sqrt(2/pi) * (...)
            Exp(tmp, tmp, hidden_);                                   // exp(...)
            Adds(tmp, tmp, static_cast<T>(SCALAR_ONE), hidden_);      // 1 + exp(...)
            Div(out, in, tmp, hidden_);                               // x / (1 + exp(...))
        }

        outQ_.EnQue(out);
        out = outQ_.template DeQue<T>();
        DataCopy(buf[static_cast<uint64_t>(r) * hidden_], out, hidden_);

        inQ_.FreeTensor(in);
        outQ_.FreeTensor(out);
    }
}

} // namespace FusedPatchMlp

#endif // FUSED_PATCH_MLP_H
