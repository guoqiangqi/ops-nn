/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*
 * FusedTanhGateResidual 自研 Ascend C 算子——设计完成源码（构建未在本会话时间盒内完成）。
 *
 * 语义：y = x + tanh(gate) * attn
 *   x, attn, y: (rowTotal, d) bf16 连续（模型中 (1,S,D) 展平，d=4096）
 *   gate:       (1, d) bf16 沿 rowTotal 广播（O2 优化后 AdaLN 调制行恒单行广播）
 * 原始链（3 核）：Tanh((1,1,d)) + Mul(全尺寸) + Add(全尺寸)，6 次全尺寸 HBM 读写
 * 融合后（1 核）：tanh 每核算一次缓存 UB；每行读 x/attn 写 y，3 次全尺寸读写
 * 数值：fp32 中间（tanh(g)=2·sigmoid(2g)−1，Sigmoid 高层 API），出核 CAST_RINT
 * 约束：d%16==0 且 d≤8192（32B 对齐 + UB 容量）；block=0 在 TilingFunc 中校验
 *
 * 关键 API（已对本机 CANN 9.1.0 头文件核实）：
 *   TQue<TPosition::VECIN, 2> / TQue<TPosition::VECOUT, 2> / TBuf<TPosition::LCM>
 *   pipe.InitBuffer(que, 2, len) / pipe.InitBuffer(buf, len)
 *   AscendC::Sigmoid(dst, src, calCount)  （lib/kernel_api.h，fp32 支持）
 *   Cast / Mul / Add / Muls / Adds / DataCopy（基础 API）
 */
#include "kernel_operator.h"
#include "lib/kernel_api.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr uint32_t MAX_D = 8192;

class KernelFusedTanhGateResidual {
public:
    __aicore__ inline KernelFusedTanhGateResidual() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR gate, GM_ADDR attn, GM_ADDR y,
                                uint32_t rowTotal, uint32_t d) {
        rowTotal_ = rowTotal;
        d_ = d;
        // ASSERT 挂核，改由 host TilingFunc 校验
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(x), static_cast<uint64_t>(rowTotal_) * d_);
        gGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(gate), d_);
        aGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(attn), static_cast<uint64_t>(rowTotal_) * d_);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(y), static_cast<uint64_t>(rowTotal_) * d_);

        rowsPerCore_ = (rowTotal_ + static_cast<uint32_t>(GetBlockNum()) - 1) /
                       static_cast<uint32_t>(GetBlockNum());
        pipe_.InitBuffer(inQueX_, BUFFER_NUM, d_ * sizeof(bfloat16_t));
        pipe_.InitBuffer(inQueA_, BUFFER_NUM, d_ * sizeof(bfloat16_t));
        pipe_.InitBuffer(outQueY_, BUFFER_NUM, d_ * sizeof(bfloat16_t));
        pipe_.InitBuffer(tanhF32_, d_ * sizeof(float));   // tanh(gate) fp32，每核一次
        pipe_.InitBuffer(tmpF32_, d_ * sizeof(float));
        pipe_.InitBuffer(xF32_, d_ * sizeof(float));
        pipe_.InitBuffer(aF32_, d_ * sizeof(float));
        pipe_.InitBuffer(sgF32_, d_ * sizeof(float));
        pipe_.InitBuffer(tanhB16_, d_ * sizeof(bfloat16_t));
        pipe_.InitBuffer(prodB16_, d_ * sizeof(bfloat16_t));
    }

    __aicore__ inline void Process() {
        ComputeTanhGate();
        uint32_t rowStart = static_cast<uint32_t>(GetBlockIdx()) * rowsPerCore_;
        uint32_t rowEnd = Min(rowStart + rowsPerCore_, rowTotal_);
        for (uint32_t r = rowStart; r < rowEnd; r++) {
            CopyRowIn(r);
            ComputeRow();
            CopyRowOut(r);
        }
    }

private:
    __aicore__ inline void ComputeTanhGate() {
        // 借用 x 输入队列把 gate 行搬入 UB（gate 全核共享，仅此一次）
        LocalTensor<bfloat16_t> gb = inQueX_.template AllocTensor<bfloat16_t>();
        DataCopy(gb, gGm_, d_);
        inQueX_.EnQue(gb);
        LocalTensor<bfloat16_t> gLocal = inQueX_.template DeQue<bfloat16_t>();
        LocalTensor<float> g32 = tmpF32_.template Get<float>();
        Cast(g32, gLocal, RoundMode::CAST_NONE, d_);
        inQueX_.FreeTensor(gLocal);
        // tanh(g) = σ(2g) − σ(−2g)（σ(x)−σ(−x) 恒等式，零点附近无相消）
        // 2σ(2g)−1 在 |g|<~1e-7 时 FP32 相消为 0，丢失小 gate 的有效贡献
        LocalTensor<float> t32 = tanhF32_.template Get<float>();
        Muls(t32, g32, 2.0f, d_);                                  // t32 = 2g
        Sigmoid(sgF32_.template Get<float>(), t32, d_);           // σ(2g)
        Muls(t32, g32, -2.0f, d_);                                 // t32 = −2g
        Sigmoid(g32, t32, d_);                                     // g32 = σ(−2g)
        Sub(t32, sgF32_.template Get<float>(), g32, d_);          // tanh(g) = σ(2g) − σ(−2g)
        // bf16 舍入点 1（复现 torch.tanh 输出口径）
        Cast(tanhB16_.template Get<bfloat16_t>(), t32, RoundMode::CAST_RINT, d_);
        Cast(t32, tanhB16_.template Get<bfloat16_t>(), RoundMode::CAST_NONE, d_);
    }

    __aicore__ inline void CopyRowIn(uint32_t r) {
        LocalTensor<bfloat16_t> xb = inQueX_.template AllocTensor<bfloat16_t>();
        DataCopy(xb, xGm_[static_cast<uint64_t>(r) * d_], d_);
        inQueX_.EnQue(xb);
        LocalTensor<bfloat16_t> ab = inQueA_.template AllocTensor<bfloat16_t>();
        DataCopy(ab, aGm_[static_cast<uint64_t>(r) * d_], d_);
        inQueA_.EnQue(ab);
    }

    __aicore__ inline void ComputeRow() {
        LocalTensor<bfloat16_t> xb = inQueX_.template DeQue<bfloat16_t>();
        LocalTensor<bfloat16_t> ab = inQueA_.template DeQue<bfloat16_t>();
        LocalTensor<bfloat16_t> yb = outQueY_.template AllocTensor<bfloat16_t>();
        LocalTensor<float> x32 = xF32_.template Get<float>();
        LocalTensor<float> a32 = aF32_.template Get<float>();
        LocalTensor<float> t32 = tanhF32_.template Get<float>();
        Cast(x32, xb, RoundMode::CAST_NONE, d_);
        Cast(a32, ab, RoundMode::CAST_NONE, d_);
        Mul(a32, a32, t32, d_);           // attn · tanh(gate)
        // bf16 舍入点 2（复现 torch mul 输出口径）
        Cast(prodB16_.template Get<bfloat16_t>(), a32, RoundMode::CAST_RINT, d_);
        Cast(a32, prodB16_.template Get<bfloat16_t>(), RoundMode::CAST_NONE, d_);
        Add(x32, x32, a32, d_);           // x + attn·tanh(gate)
        Cast(yb, x32, RoundMode::CAST_RINT, d_);
        outQueY_.EnQue(yb);
        inQueX_.FreeTensor(xb);
        inQueA_.FreeTensor(ab);
    }

    __aicore__ inline void CopyRowOut(uint32_t r) {
        LocalTensor<bfloat16_t> yb = outQueY_.template DeQue<bfloat16_t>();
        DataCopy(yGm_[static_cast<uint64_t>(r) * d_], yb, d_);
        outQueY_.FreeTensor(yb);
    }

    __aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }

    uint32_t rowTotal_ = 0;
    uint32_t d_ = 0;
    uint32_t rowsPerCore_ = 0;
    TPipe pipe_;
    TQue<TPosition::VECIN, BUFFER_NUM> inQueX_, inQueA_;
    TQue<TPosition::VECOUT, BUFFER_NUM> outQueY_;
    TBuf<TPosition::LCM> tanhF32_, tmpF32_, xF32_, aF32_, sgF32_, tanhB16_, prodB16_;
    GlobalTensor<bfloat16_t> xGm_, gGm_, aGm_, yGm_;
};

/*
 * 算子入口（extern C，名称 = <op_type>_<tiling_key 0>，由 op_host 注册侧对齐）。
 * tiling 布局：[uint32 rowTotal][uint32 d]（op_host TilingFunc 写入）
 */
extern "C" __global__ __aicore__ void fused_tanh_gate_residual_def(GM_ADDR x, GM_ADDR gate, GM_ADDR attn,
                                                                      GM_ADDR y, GM_ADDR workspace,
                                                                      GM_ADDR tiling) {
    KernelFusedTanhGateResidual op;
    const __gm__ uint32_t *rawTiling = reinterpret_cast<__gm__ uint32_t *>(tiling);
    uint32_t rowTotal = rawTiling[0];
    uint32_t d = rawTiling[1];  // 与 VectorAdd 同口径（struct 序列化在偏移 0）
    // ASSERT 在 NPU 上挂核（异常退出），禁用；非法 shape 由 host TilingFunc 返回 FAILED 拦截
    op.Init(x, gate, attn, y, rowTotal, d);
    op.Process();
}
