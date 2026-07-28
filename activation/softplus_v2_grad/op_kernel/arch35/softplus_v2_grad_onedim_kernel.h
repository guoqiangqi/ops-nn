/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 *
 * SoftplusV2Grad OneDim Kernel — 非广播快路径
 *
 * 基于 ascendc-performance-best-practices/reference/broadcast/code/onedim_add_kernel.cpp
 * 模板直接拷贝适配: 将 Add 替换为 SoftplusV2GradVF, 两个输入均走 TQue<DB=2> 双缓冲.
 *
 * 适配要点:
 *   - 两个输入均为满 shape (无标量广播), 均走 TQue<VECIN, 2> 双缓冲
 *   - FP32: 3 个 TQue<DB=2> (qGrad, qSelf, qResult)
 *   - FP16/BF16: 2 个 TQue<DB=2> (输入) + 3 个 TBuf (fp32 中间) + 1 个 TQue<DB=2> (输出)
 *   - SoftplusV2GradVF (Reg API) 原样保留, 禁止降级
 *   - Scalar 优化: P4 局部变量, P9 Init 预计算
 */

#pragma once
#include "kernel_operator.h"
#include "softplus_v2_grad_tiling_struct.h"
#include "softplus_v2_grad_struct.h"
#include "softplus_v2_grad_vf.h"

// ============================================================
// SoftplusV2GradKernelOneDim — OneDim 快路径 Kernel 类
// 模板参数: T (dtype)
// 适用: grad_shape == self_shape (无广播, 合轴塌一维)
// ============================================================
template <typename T>
class SoftplusV2GradKernelOneDim {
    static constexpr uint32_t VL_F = AscendC::GetVecLen() / sizeof(float);

    AscendC::TPipe pipe_;
    AscendC::GlobalTensor<T> gmGrad_;
    AscendC::GlobalTensor<T> gmSelf_;
    AscendC::GlobalTensor<T> gmOut_;

    // FP32 路径: 3 个 TQue<DB=2>
    AscendC::TQue<AscendC::TPosition::VECIN, 2> qGrad_;
    AscendC::TQue<AscendC::TPosition::VECIN, 2> qSelf_;
    AscendC::TQue<AscendC::TPosition::VECOUT, 2> qResult_;

    // FP16/BF16 路径: fp32 中间 TBuf (Cast + VF)
    AscendC::TBuf<AscendC::TPosition::VECCALC> bufGradFp32_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bufSelfFp32_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bufResultFp32_;

    // P4: 热循环参数缓存为局部变量 (Init 中从 tiling 拷贝)
    int64_t dimLen_;
    int64_t tileNum_;
    int64_t blockNum_;
    float beta_;
    float threshold_;
    bool isFp32_;

public:
    __aicore__ inline void Init(GM_ADDR grad, GM_ADDR self, GM_ADDR out,
                                int64_t dimLen, int64_t tileNum, int64_t blockNum,
                                float beta, float threshold)
    {
        gmGrad_.SetGlobalBuffer((__gm__ T*)grad);
        gmSelf_.SetGlobalBuffer((__gm__ T*)self);
        gmOut_.SetGlobalBuffer((__gm__ T*)out);

        dimLen_   = dimLen;
        tileNum_  = tileNum;
        blockNum_ = blockNum;
        beta_     = beta;
        threshold_ = threshold;
        isFp32_   = std::is_same_v<T, float>;

        if (isFp32_) {
            // FP32: 3 TQue<DB=2>, 每个 tileNum * 4 字节
            pipe_.InitBuffer(qGrad_, 2, tileNum_ * sizeof(float));
            pipe_.InitBuffer(qSelf_, 2, tileNum_ * sizeof(float));
            pipe_.InitBuffer(qResult_, 2, tileNum_ * sizeof(float));
        } else {
            // FP16/BF16: 2 TQue<DB=2> (fp16 输入) + 3 TBuf (fp32 中间) + 1 TQue<DB=2> (fp16 输出)
            pipe_.InitBuffer(qGrad_, 2, tileNum_ * sizeof(T));
            pipe_.InitBuffer(qSelf_, 2, tileNum_ * sizeof(T));
            pipe_.InitBuffer(qResult_, 2, tileNum_ * sizeof(T));
            pipe_.InitBuffer(bufGradFp32_, tileNum_ * sizeof(float));
            pipe_.InitBuffer(bufSelfFp32_, tileNum_ * sizeof(float));
            pipe_.InitBuffer(bufResultFp32_, tileNum_ * sizeof(float));
        }
    }

    __aicore__ inline void Process()
    {
        // P4: 运行期推导本核循环参数 (全部局部变量)
        int64_t tn = (tileNum_ > 0) ? tileNum_ : 1;
        int64_t bn = (blockNum_ > 0) ? blockNum_ : 1;
        int64_t ubOuter  = (dimLen_ + tn - 1) / tn;
        int64_t ubTail   = dimLen_ - (ubOuter - 1) * tn;
        int64_t blockFormer = (ubOuter + bn - 1) / bn;
        int64_t blockTail   = ubOuter - (bn - 1) * blockFormer;
        int64_t bid = AscendC::GetBlockIdx();
        int64_t baseOffset = blockFormer * tn * bid;
        bool lastCore = (bid == bn - 1);
        int64_t loops = lastCore ? blockTail : blockFormer;

        int64_t off = baseOffset;
        for (int64_t loop = 0; loop < loops; loop++) {
            int64_t len = (loop == loops - 1) ? (lastCore ? ubTail : tn) : tn;

            if constexpr (std::is_same_v<T, float>) {
                ProcessFp32Tile(off, len);
            } else {
                ProcessFp16Tile(off, len);
            }
            off += tn;
        }
    }

private:
    // ============================================================
    // FP32 tile: CopyIn → VF → CopyOut (TQue<DB=2> 自动流水)
    // 仅 T=float 时实例化 (if constexpr)
    // ============================================================
    __aicore__ inline void ProcessFp32Tile(int64_t off, int64_t len)
    {
        AscendC::DataCopyExtParams ext{1, (uint32_t)(len * sizeof(T)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<T> pad{false, 0, 0, 0};

        // CopyIn grad (MTE2)
        auto gl = qGrad_.template AllocTensor<T>();
        AscendC::DataCopyPad(gl, gmGrad_[off], ext, pad);
        qGrad_.EnQue(gl);

        // CopyIn self (MTE2)
        auto sl = qSelf_.template AllocTensor<T>();
        AscendC::DataCopyPad(sl, gmSelf_[off], ext, pad);
        qSelf_.EnQue(sl);

        // DeQue → VF (V) — TQue 自动处理 MTE2→V 同步
        auto gv = qGrad_.template DeQue<T>();
        auto sv = qSelf_.template DeQue<T>();
        auto rv = qResult_.template AllocTensor<T>();

        uint16_t rep = AscendC::CeilDivision(len, VL_F);
        asc_vf_call<SoftplusV2GradVF<float>>(
            (__ubuf__ float*)rv.GetPhyAddr(),
            (__ubuf__ float*)sv.GetPhyAddr(),
            (__ubuf__ float*)gv.GetPhyAddr(),
            len, VL_F, rep, beta_, threshold_);

        qResult_.EnQue(rv);
        qGrad_.FreeTensor(gv);
        qSelf_.FreeTensor(sv);

        // CopyOut (MTE3) — TQue 自动处理 V→MTE3 同步
        auto ro = qResult_.template DeQue<T>();
        AscendC::DataCopyPad(gmOut_[off], ro, ext);
        qResult_.FreeTensor(ro);
    }

    // ============================================================
    // FP16/BF16 tile: CopyIn(fp16) → Cast(fp32) → VF → Cast(fp16) → CopyOut
    // ============================================================
    __aicore__ inline void ProcessFp16Tile(int64_t off, int64_t len)
    {
        AscendC::DataCopyExtParams ext{1, (uint32_t)(len * sizeof(T)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<T> pad{false, 0, 0, 0};

        // CopyIn grad (MTE2)
        auto gl = qGrad_.template AllocTensor<T>();
        AscendC::DataCopyPad(gl, gmGrad_[off], ext, pad);
        qGrad_.EnQue(gl);

        // CopyIn self (MTE2)
        auto sl = qSelf_.template AllocTensor<T>();
        AscendC::DataCopyPad(sl, gmSelf_[off], ext, pad);
        qSelf_.EnQue(sl);

        // DeQue + Cast fp16→fp32 (V)
        auto gv = qGrad_.template DeQue<T>();
        auto sv = qSelf_.template DeQue<T>();

        AscendC::Cast(bufGradFp32_.template Get<float>(), gv,
                      AscendC::RoundMode::CAST_NONE, len);
        AscendC::Cast(bufSelfFp32_.template Get<float>(), sv,
                      AscendC::RoundMode::CAST_NONE, len);
        qGrad_.FreeTensor(gv);
        qSelf_.FreeTensor(sv);

        // VF (V) — Reg API 原样保留
        uint16_t rep = AscendC::CeilDivision(len, VL_F);
        asc_vf_call<SoftplusV2GradVF<float>>(
            (__ubuf__ float*)bufResultFp32_.Get<float>().GetPhyAddr(),
            (__ubuf__ float*)bufSelfFp32_.Get<float>().GetPhyAddr(),
            (__ubuf__ float*)bufGradFp32_.Get<float>().GetPhyAddr(),
            len, VL_F, rep, beta_, threshold_);

        // Cast fp32→fp16 + EnQue (V)
        auto rv = qResult_.template AllocTensor<T>();
        AscendC::Cast(rv, bufResultFp32_.template Get<float>(),
                      AscendC::RoundMode::CAST_RINT, len);
        qResult_.EnQue(rv);

        // CopyOut (MTE3)
        auto ro = qResult_.template DeQue<T>();
        AscendC::DataCopyPad(gmOut_[off], ro, ext);
        qResult_.FreeTensor(ro);
    }
};
