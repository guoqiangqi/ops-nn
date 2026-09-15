/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*
 * 310P (V200) W8A8 KG(pergroup) kernel for QuantBatchMatmulV4.
 *
 * 契约（与 QuantBatchMatmulV4W8A8Tiling / aclnn 层 CheckParamsA8W8Pergroup 一致）:
 *   x1      INT8  ND (m, k)  行主序, transposeX1=false（激活动态量化产物）
 *   x2      INT8  ND (n, k)  预排分形序 [kf][ng][16n][32B], transposeX2=true
 *             （逻辑 shape 仍为 (n,k)；物理布局 = N1 加载期 transform 重排,
 *              kf=k/32/ng=n/16 全局分形, 与 L1/L0B ZN 期望序一致, gm 连续可大块装载）
 *   x1Scale FP32 ND (m,)                 per-token
 *   x2Scale FP32 ND (k/gs, n)            K轴 per-group × per-channel, gs ∈ {32,64,128,256}
 *   bias    FP32 ND (n,) 可选（scale 之后加）
 *   y       FP16 ND (m, n)
 *
 * 公式: y[m,n] = x1Scale[m] * Σ_j x2Scale[j,n] * (Σ_{k∈Gj} x1[m,k]*x2[n,k]) + bias[n]
 *
 * 结构（自研手写指令流，参考已验证模式）:
 *   - cube:   每组一次 Mmad(int8×int8→int32, initC=true)（L0C 跨组链式累加在 310P 已知不可靠，
 *             改为向量侧 fp32 组间累加 —— W4A8 V200 同款结构）
 *   - vector: l0c_to_ub(BLOCK_MODE_MATRIX) → flat Cast i32→f32 → 按列 Mul x2Scale[j]
 *             → flat Add 进 fp32 累加器；组循环结束后按行 Mul x1Scale(Brcb 广播)
 *             → 可选 bias Add → Cast f16 → 按 (行, n分形) 32B 块拷出
 *   - 同步:   统一核（cube+vector 同核），所有流水点 PipeBarrier<PIPE_ALL>
 *             （W4A8 实测戒律：Mmad/L0C→UB/UB→GM 均需全同步；性能优化留待后续版本）
 *
 * 310P DataCopy 戒律（本 kernel 全部遵守）:
 *   - 一律 32B 对齐、blockLen=1（blockLen>8 会被静默截断为 256B）
 *   - strided 拷贝 blockCount 恒为 16 的倍数（[3,15] 区间会错行）
 *   - x2 装载（N1 后）: 分形序布局下组内数据 GM 连续（ngNum×512B）,
 *     一次 DataCopy(ngNum*16, 1, 0, 0) 整段取出（连续拷贝无 strided 陷阱）
 */

#ifndef QUANT_BATCH_MATMUL_V4_W8A8_V200_H
#define QUANT_BATCH_MATMUL_V4_W8A8_V200_H

#include "kernel_operator.h"
#include "kernel_operator_intf.h"
#include "quant_batch_matmul_v4_tiling_data.h"
/* tbmm utils（OnChipBuffer/BufferType/ArchType/SetPadding 等，V3 arch20 同款依赖）。
 * 注意：相对路径按构建暂存布局（build/tbe/ascendc/<op>/ → ../transpose_batch_mat_mul/utils/）解析，
 * 与 quant_batch_matmul_v3/op_kernel/arch20 的 include 写法一致（源码树下不解析，属仓内既定模式）。 */
#include "../transpose_batch_mat_mul/utils/common.h"
#include "../transpose_batch_mat_mul/utils/common_func.h"
#include "../transpose_batch_mat_mul/utils/iterator.h"
#include "../transpose_batch_mat_mul/utils/mem.h"
#include "../transpose_batch_mat_mul/utils/utils.h"

/* bring-up 调试开关 */
#ifndef QBMM_W8A8_DEBUG
#define QBMM_W8A8_DEBUG 0
#endif

namespace QuantBatchMatmulW8A8Ns {

using namespace AscendC;

constexpr uint32_t W8A8_BLOCK_16 = 16;
constexpr uint32_t W8A8_BLOCK_32 = 32;
constexpr uint32_t W8A8_CONST_2 = 2;
constexpr uint32_t W8A8_CONST_4 = 4;
constexpr uint32_t W8A8_CONST_8 = 8;
constexpr uint32_t W8A8_CONST_64 = 64;
constexpr uint32_t W8A8_MAX_REPEAT_TIMES = 255;
constexpr uint32_t W8A8_MAX_NUMEL_INST = 255 * 64;  // f32 全掩码每 repeat 64 元素
constexpr uint32_t W8A8_UB_SCALE_BLOCK = 8;         // f32 32B 块内元素数
/* N3 m=1 特化: 每 n 分形 256 f32 元素(=32 个 32B 块), strided repeat 的 repStride */
constexpr uint32_t W8A8_M1_REP_STRIDE = 32;
constexpr uint32_t W8A8_M1_DST16_REP_STRIDE = 16;   // f16 dst 每 repeat 16 元素=1 块, 分形间隔 256 元素=16 块

/* ── UB 布局（字节偏移，最坏 tile 128×128）──
 * 0        : ub_c_i32   (mRound*nRound*4 ≤ 64KB)，组循环结束后复用为 ub_out_f16 (≤32KB)
 * 64KB     : ub_c_f32   (≤64KB)
 * 128KB    : ub_accu    (≤64KB)  跨组 fp32 累加器
 * 192KB    : ub_x1s     (mRound*4 ≤ 512B)
 * 193KB    : ub_x1s_calc(8KB)   Brcb 广播区
 * 202KB    : ub_x2s     (nRound*4 ≤ 1KB)
 * 204KB    : ub_bias    (nRound*4 ≤ 1KB)
 * 合计 ≤ ~205KB（310P UB 256KB，可用约 220KB，V3 kernel 先例用到 218KB） */
constexpr uint32_t W8A8_UB_C_OFFSET = 0;
constexpr uint32_t W8A8_UB_F32_OFFSET = 64 * 1024;
constexpr uint32_t W8A8_UB_ACCU_OFFSET = 128 * 1024;
constexpr uint32_t W8A8_UB_X1S_OFFSET = 192 * 1024;
constexpr uint32_t W8A8_UB_X1S_CALC_OFFSET = 193 * 1024;
constexpr uint32_t W8A8_UB_X2S_OFFSET = 202 * 1024;
constexpr uint32_t W8A8_UB_BIAS_OFFSET = 204 * 1024;

/* L1 布局: x1 tile (mRound*gs) @0，x2 tile (nRound*gs) @64KB，均 ≤32KB */
constexpr uint32_t W8A8_L1_A_OFFSET = 0;
constexpr uint32_t W8A8_L1_B_OFFSET = 64 * 1024;

__aicore__ inline uint32_t W8A8RoundUp16(uint32_t v)
{
    return (v + W8A8_BLOCK_16 - 1) / W8A8_BLOCK_16 * W8A8_BLOCK_16;
}

__aicore__ inline uint32_t W8A8CeilDiv(uint32_t a, uint32_t b)
{
    return (a + b - 1) / b;
}

/* L0C(矩阵模式) → UB 增强拷贝（i32→i32, DEQ_NONE）。
 * 与 transpose_batch_mat_mul/utils/iterators/l0c_to_ub_iterator.h 的通用模板等价的内联实现。
 * nBurst = nRound/16（n 分形数），lenBurst = mRound/16（m 分形数），输出布局 [nFrac][mRow][16]。 */
template <typename T>
__aicore__ inline void W8A8L0cToUb(AscendC::LocalTensor<T> &ubTensor, AscendC::LocalTensor<T> &l0cTensor,
                                   uint16_t nBurst, uint16_t lenBurst)
{
    AscendC::DataCopy(ubTensor,
                      l0cTensor,
                      AscendC::DataCopyParams(nBurst, lenBurst, 0, 0),
                      AscendC::DataCopyEnhancedParams(AscendC::BlockMode::BLOCK_MODE_MATRIX,
                                                      AscendC::DeqScale::DEQ_NONE, 0, 0, false,
                                                      pad_t::PAD_NONE, 0));
}

template <typename yType>
class QuantBatchMatmulV4W8A8V200
{
public:
    __aicore__ inline QuantBatchMatmulV4W8A8V200()
    {
        PpMatMulNS::SetPadding<uint64_t>((uint64_t)0x0);
        PpMatMulNS::SetNdpara(1, 0, 0);
        PpMatMulNS::SetAtomicnone();
        PpMatMulNS::SetMasknorm();
    };

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR x1Scale, GM_ADDR x2Scale,
                                GM_ADDR y, const QuantBatchMatmulV4MsdTilingData *tilingData)
    {
        x1Global_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(x1));
        x2Global_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(x2));
        yGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ yType *>(y));
        x1ScaleGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(x1Scale));
        x2ScaleGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(x2Scale));
        if (bias != nullptr) {
            biasGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(bias));
            hasBias_ = true;
        }
        tilingData_ = tilingData;
        mSize_ = tilingData->mSize;
        kSize_ = tilingData->kSize;
        nSize_ = tilingData->nSize;
        groupSize_ = tilingData->groupSize;
        baseM_ = tilingData->matmulTiling.baseM;
        baseN_ = tilingData->matmulTiling.baseN;
        mLoop_ = W8A8CeilDiv(mSize_, baseM_);
        nLoop_ = W8A8CeilDiv(nSize_, baseN_);
        coreLoop_ = mLoop_ * nLoop_;
        coreNum_ = tilingData->coreNum;

        l1A_ = buf_.template GetBuffer<PpMatMulNS::BufferType::ASCEND_CB, int8_t>(W8A8_L1_A_OFFSET);
        l1B_ = buf_.template GetBuffer<PpMatMulNS::BufferType::ASCEND_CB, int8_t>(W8A8_L1_B_OFFSET);
        l0A_ = buf_.template GetBuffer<PpMatMulNS::BufferType::ASCEND_L0A, int8_t>(0);
        l0B_ = buf_.template GetBuffer<PpMatMulNS::BufferType::ASCEND_L0B, int8_t>(0);
        l0c_ = buf_.template GetBuffer<PpMatMulNS::BufferType::ASCEND_L0C, int32_t>(0);

        ubC_ = buf_.template GetBuffer<PpMatMulNS::BufferType::ASCEND_UB, int32_t>(W8A8_UB_C_OFFSET);
        ubOut_ = buf_.template GetBuffer<PpMatMulNS::BufferType::ASCEND_UB, yType>(W8A8_UB_C_OFFSET);  // 复用 i32 区
        ubCF32_ = buf_.template GetBuffer<PpMatMulNS::BufferType::ASCEND_UB, float>(W8A8_UB_F32_OFFSET);
        ubAccu_ = buf_.template GetBuffer<PpMatMulNS::BufferType::ASCEND_UB, float>(W8A8_UB_ACCU_OFFSET);
        ubX1s_ = buf_.template GetBuffer<PpMatMulNS::BufferType::ASCEND_UB, float>(W8A8_UB_X1S_OFFSET);
        ubX1sCalc_ = buf_.template GetBuffer<PpMatMulNS::BufferType::ASCEND_UB, float>(W8A8_UB_X1S_CALC_OFFSET);
        ubX2s_ = buf_.template GetBuffer<PpMatMulNS::BufferType::ASCEND_UB, float>(W8A8_UB_X2S_OFFSET);
        ubBias_ = buf_.template GetBuffer<PpMatMulNS::BufferType::ASCEND_UB, float>(W8A8_UB_BIAS_OFFSET);
    }

    __aicore__ inline void Process()
    {
        uint32_t blockIdx = GetBlockIdx();
        for (uint32_t loopIdx = blockIdx; loopIdx < coreLoop_; loopIdx += coreNum_) {
            uint32_t mIdx = loopIdx / nLoop_;
            uint32_t nIdx = loopIdx % nLoop_;
            ProcessTile(mIdx, nIdx);
        }
        PipeBarrier<PIPE_ALL>();
    }

private:
    /* 单个 (m,n) tile 的完整计算 */
    __aicore__ inline void ProcessTile(uint32_t mIdx, uint32_t nIdx)
    {
        uint32_t mActual = (mIdx == mLoop_ - 1) ? (mSize_ - mIdx * baseM_) : baseM_;
        uint32_t nActual = (nIdx == nLoop_ - 1) ? (nSize_ - nIdx * baseN_) : baseN_;
        uint32_t mRound = W8A8RoundUp16(mActual);
        uint32_t nRound = W8A8RoundUp16(nActual);  // n%16==0 由 tiling 保证
        uint32_t groupNum = kSize_ / groupSize_;

#if QBMM_W8A8_DEBUG
        if (GetBlockIdx() == 0) {
            AscendC::PRINTF("W8A8: m=%u k=%u n=%u gs=%u baseM=%u baseN=%u coreNum=%u mIdx=%u nIdx=%u "
                            "mAct=%u nAct=%u mRound=%u nRound=%u grp=%u\\n",
                            mSize_, kSize_, nSize_, groupSize_, baseM_, baseN_, coreNum_, mIdx, nIdx,
                            mActual, nActual, mRound, nRound, groupNum);
        }
#endif

        /* ── 尾段准备：x1Scale 载入 + Brcb 广播、bias、累加器清零 ── */
        // x1Scale: mActual 个 f32（mRound 按 8 元素块对齐拷贝；尾块读到 padding 不影响写出）
        DataCopy(ubX1s_, x1ScaleGlobal_[mIdx * baseM_],
                 DataCopyParams(1, static_cast<uint16_t>(mRound / W8A8_UB_SCALE_BLOCK), 0, 0));
        PipeBarrier<PIPE_ALL>();
#if QBMM_W8A8_DEBUG
        if (GetBlockIdx() == 0) {
            AscendC::PRINTF("W8A8[s1]: x1s loaded\\n");
        }
#endif
        /* 小 m decode/batch 特化（N3,泛化 m≤8）：向量段 padding 消除。
         * L0C→UB 矩阵模式块内布局 [mRow][16n]，每 n 分形仅前 mActual 行有效；
         * 按行 r 一条 strided repeat 跨全部分形（每行 16 元素小掩码）。
         * accu/ubOut 稀疏布局 [nFrac][256] 仅前 mActual*16 有效；mRound=16 下写出偏移
         * nf*mRound*16+r*16 与稀疏偏移恒等，零改动。行循环发射成本 mActual 条 × 3 段，
         * m≤8 时较 flat(2048 元素)省 2~16×；m>8 走原 flat 路径。
         * x1s 广播链（Brcb+copy）的稠密布局 [f][r][j]=x1s[r] 在稀疏位置同值，直接复用。 */
        const bool vecSmallM = (mActual <= W8A8_CONST_8) && (mRound == W8A8_BLOCK_16);
        Brcb(ubX1sCalc_, ubX1s_, W8A8CeilDiv(mRound, W8A8_CONST_8), {W8A8_CONST_2, W8A8_CONST_4 * W8A8_CONST_4});
        DataCopy(ubX1sCalc_[W8A8_CONST_8], ubX1sCalc_, DataCopyParams(static_cast<uint16_t>(mRound), 1, 1, 1));
        /* row-mul src1 寻址假设: Brcb+copy 产物为 [r][16] 块状(第 r 块 16 元素全 x1s[r])。
         * m=1 已由 N3 验证(块 0 全 x1s[0]); m=2..8 由精度用例 small/m2 判定。 */
        if (hasBias_) {
            DataCopy(ubBias_, biasGlobal_[nIdx * baseN_],
                     DataCopyParams(1, static_cast<uint16_t>(nRound / W8A8_UB_SCALE_BLOCK), 0, 0));
        }
        SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
        Duplicate(ubAccu_, (float)0.0f, mRound * nRound);
        /* count 形式 Duplicate 会切到 counter 掩码模式，计数被后续指令耗尽后即
         * "MASK instruction is all 0"（设备实测 161002/VEC err）。恢复 normal 模式。 */
        SetMaskNorm();
        PipeBarrier<PIPE_ALL>();
#if QBMM_W8A8_DEBUG
        if (GetBlockIdx() == 0) {
            AscendC::PRINTF("W8A8[s2]: prologue done\\n");
        }
#endif

        /* ── K 组主循环 ── */
        for (uint32_t j = 0; j < groupNum; ++j) {
            /* x2Scale 当前组行: [j*n + nTile, +nRound) */
            DataCopy(ubX2s_, x2ScaleGlobal_[static_cast<uint64_t>(j) * nSize_ + nIdx * baseN_],
                     DataCopyParams(1, static_cast<uint16_t>(nRound / W8A8_UB_SCALE_BLOCK), 0, 0));
            /* x1 tile: GM(m,k) → L1 [kWin][m][32B]（V3 CopyTileA ND 已验证形态，blockCount=mRound 恒 16 对齐） */
            LoadX1Tile(mIdx, j, mRound, mActual);
            /* x2 tile: GM(n,k) → L1 [kf][ng][16n][32B] ZN 分形序 */
            LoadX2Tile(nIdx, j, nRound);
            PipeBarrier<PIPE_ALL>();
#if QBMM_W8A8_DEBUG
            if (GetBlockIdx() == 0) {
                AscendC::PRINTF("W8A8[s3]: grp %u L1 loaded\\n", j);
            }
#endif

            /* L1 → L0A: 按 m-分形循环，每分形一次 LoadData2D
             * （repeat=gs/32 个 k 窗，srcStride=mRound/16 为 L1 内分形步长(512B 单位)，
             *  与 transpose_batch_mat_mul/utils l1_to_l0_a<ZN,ZZ> V200 实现等价）
             * L1 → L0B: 线性装载总分形数（l1_to_l0_b<VECTOR,VECTOR> V200 实现等价） */
            for (uint32_t mi = 0; mi < mRound / W8A8_BLOCK_16; ++mi) {
                LoadData(l0A_[static_cast<uint64_t>(mi) * (groupSize_ / W8A8_BLOCK_32) * 512U],
                         l1A_[static_cast<uint64_t>(mi) * 512U],
                         LoadData2dParams(0, static_cast<uint16_t>(groupSize_ / W8A8_BLOCK_32),
                                          static_cast<uint16_t>(mRound / W8A8_BLOCK_16), 0, 0, false, 0));
            }
            LoadData(l0B_, l1B_,
                     LoadData2dParams(0, static_cast<uint16_t>(groupSize_ * nRound / 512U), 1, 0, 0, false, 0));
            PipeBarrier<PIPE_ALL>();
#if QBMM_W8A8_DEBUG
            if (GetBlockIdx() == 0) {
                AscendC::PRINTF("W8A8[s4]: grp %u L0 loaded\\n", j);
            }
#endif

            /* Mmad: int8×int8→int32，本组 initC=true（L0C 跨组链式累加在 310P 不可靠） */
            uint32_t mMmad = (mActual == 1) ? W8A8_CONST_2 : mActual;
            Mmad(l0c_, l0A_, l0B_, MmadParams(mMmad, nActual, groupSize_, 0, false, true));
            PipeBarrier<PIPE_ALL>();
#if QBMM_W8A8_DEBUG
            if (GetBlockIdx() == 0) {
                AscendC::PRINTF("W8A8[s5]: grp %u mmad done\\n", j);
            }
#endif

            /* L0C → UB (int32, 矩阵模式) */
            W8A8L0cToUb(ubC_, l0c_, static_cast<uint16_t>(nRound / W8A8_BLOCK_16),
                        static_cast<uint16_t>(mRound / W8A8_BLOCK_16));
            PipeBarrier<PIPE_ALL>();
#if QBMM_W8A8_DEBUG
            if (GetBlockIdx() == 0) {
                AscendC::PRINTF("W8A8[s6]: grp %u l0c->ub done\\n", j);
            }
#endif

            /* 向量侧: flat cast i32→f32 */
            if (vecSmallM) {
                /* N3 泛化: 按行 r 一条 strided repeat 跨全部分形（16 元素掩码，
                 * 行偏移 r*16, src/dst repStride = 256 元素 = 32 块; m=1 即原 N3 单行路径） */
                for (uint32_t r = 0; r < mActual; ++r) {
                    SetVectorMask<int8_t>((uint64_t)0x0, (uint64_t)0xffff);
                    Cast<float, int32_t, false>(ubCF32_[r * W8A8_BLOCK_16], ubC_[r * W8A8_BLOCK_16],
                                                AscendC::RoundMode::CAST_NONE, (uint64_t)0,
                                                static_cast<uint16_t>(nRound / W8A8_BLOCK_16),
                                                UnaryRepeatParams(1, 1, W8A8_M1_REP_STRIDE, W8A8_M1_REP_STRIDE));
                }
                PipeBarrier<PIPE_V>();
#if QBMM_W8A8_DEBUG
                if (GetBlockIdx() == 0) {
                    AscendC::PRINTF("W8A8[s7]: grp %u smallm cast done\\n", j);
                }
#endif
                /* 按列乘 x2Scale: src0/dst 每 repeat 跨分形(32 块), src1(x2Scale) 连续前移(2 块) */
                for (uint32_t r = 0; r < mActual; ++r) {
                    SetVectorMask<int8_t>((uint64_t)0x0, (uint64_t)0xffff);
                    Mul<float, false>(ubCF32_[r * W8A8_BLOCK_16], ubCF32_[r * W8A8_BLOCK_16],
                                      ubX2s_, (uint64_t)0,
                                      static_cast<uint16_t>(nRound / W8A8_BLOCK_16),
                                      BinaryRepeatParams(1, 1, 1, W8A8_M1_REP_STRIDE, W8A8_M1_REP_STRIDE,
                                                         W8A8_CONST_2));
                }
                PipeBarrier<PIPE_V>();
#if QBMM_W8A8_DEBUG
                if (GetBlockIdx() == 0) {
                    AscendC::PRINTF("W8A8[s8]: grp %u smallm col-mul done\\n", j);
                }
#endif
                /* 累加 accu += ub_c_f32（同稀疏布局, 三元 repStride 均 32 块） */
                for (uint32_t r = 0; r < mActual; ++r) {
                    SetVectorMask<int8_t>((uint64_t)0x0, (uint64_t)0xffff);
                    Add<float, false>(ubAccu_[r * W8A8_BLOCK_16], ubAccu_[r * W8A8_BLOCK_16],
                                      ubCF32_[r * W8A8_BLOCK_16], (uint64_t)0,
                                      static_cast<uint16_t>(nRound / W8A8_BLOCK_16),
                                      BinaryRepeatParams(1, 1, 1, W8A8_M1_REP_STRIDE, W8A8_M1_REP_STRIDE,
                                                         W8A8_M1_REP_STRIDE));
                }
                PipeBarrier<PIPE_ALL>();
#if QBMM_W8A8_DEBUG
                if (GetBlockIdx() == 0) {
                    AscendC::PRINTF("W8A8[s9]: grp %u smallm accu done\\n", j);
                }
#endif
            } else {
                SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
                FlatCastI32ToF32(ubCF32_, ubC_, mRound * nRound);
                PipeBarrier<PIPE_V>();
#if QBMM_W8A8_DEBUG
                if (GetBlockIdx() == 0) {
                    AscendC::PRINTF("W8A8[s7]: grp %u cast done\\n", j);
                }
#endif

                /* 按列乘本组 x2Scale[j, n]（[nFrac][m][16] 布局，每 repeat 一行 16 列 × 该分形 16 个 scale）
                 * 注意: 二元向量算子必须显式传 <float, false>（isSetMask=false 用 SetVectorMask 的掩码），
                 * 否则第 4 参 uint64_t mask=0 会被当作掩码 → "MASK instruction is all 0" 设备故障。 */
                SetVectorMask<int8_t>((uint64_t)0x0, (uint64_t)0xffff);
                for (uint32_t i = 0; i < nRound / W8A8_BLOCK_16; ++i) {
                    Mul<float, false>(ubCF32_[i * mRound * W8A8_BLOCK_16], ubCF32_[i * mRound * W8A8_BLOCK_16],
                                      ubX2s_[i * W8A8_BLOCK_16], (uint64_t)0, mRound,
                                      BinaryRepeatParams(1, 1, 1, W8A8_CONST_2, W8A8_CONST_2, 0));
                }
                PipeBarrier<PIPE_V>();
#if QBMM_W8A8_DEBUG
                if (GetBlockIdx() == 0) {
                    AscendC::PRINTF("W8A8[s8]: grp %u col-mul done\\n", j);
                }
#endif

                /* flat 累加 accu += ub_c_f32 */
                SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
                FlatAdd(ubAccu_, ubAccu_, ubCF32_, mRound * nRound);
                PipeBarrier<PIPE_ALL>();
#if QBMM_W8A8_DEBUG
                if (GetBlockIdx() == 0) {
                    AscendC::PRINTF("W8A8[s9]: grp %u accu done\\n", j);
                }
#endif
            }
        }

        /* ── 尾段: 按行乘 x1Scale（Brcb 广播，V3 per-token 已验证形态）── */
        if (vecSmallM) {
            /* N3 泛化: 行 r 的 src1 = ubX1sCalc_ 第 r 块(16 元素全 x1s[r], 块状布局),
             * repStride=0(行内全部分形读同一块); m=1 即原 N3 路径(repStride 0 语义相同) */
            for (uint32_t r = 0; r < mActual; ++r) {
                SetVectorMask<int8_t>((uint64_t)0x0, (uint64_t)0xffff);
                Mul<float, false>(ubAccu_[r * W8A8_BLOCK_16], ubAccu_[r * W8A8_BLOCK_16],
                                  ubX1sCalc_[r * W8A8_BLOCK_16], (uint64_t)0,
                                  static_cast<uint16_t>(nRound / W8A8_BLOCK_16),
                                  BinaryRepeatParams(1, 1, 1, W8A8_M1_REP_STRIDE, W8A8_M1_REP_STRIDE, 0));
            }
            PipeBarrier<PIPE_V>();
        } else {
            SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
            for (uint32_t i = 0; i < nRound / W8A8_BLOCK_16; ++i) {
                Mul<float, false>(ubAccu_[i * mRound * W8A8_BLOCK_16], ubAccu_[i * mRound * W8A8_BLOCK_16], ubX1sCalc_,
                                  (uint64_t)0, mRound / W8A8_CONST_4,
                                  BinaryRepeatParams(1, 1, 1, W8A8_CONST_8, W8A8_CONST_8, W8A8_CONST_8));
            }
            PipeBarrier<PIPE_V>();
        }
#if QBMM_W8A8_DEBUG
        if (GetBlockIdx() == 0) {
            AscendC::PRINTF("W8A8[s10]: row-mul done\\n");
        }
#endif

        /* 可选 bias（scale 后加）: 按列广播 Add */
        if (hasBias_) {
            if (vecSmallM) {
                for (uint32_t r = 0; r < mActual; ++r) {
                    SetVectorMask<int8_t>((uint64_t)0x0, (uint64_t)0xffff);
                    Add<float, false>(ubAccu_[r * W8A8_BLOCK_16], ubAccu_[r * W8A8_BLOCK_16],
                                      ubBias_, (uint64_t)0,
                                      static_cast<uint16_t>(nRound / W8A8_BLOCK_16),
                                      BinaryRepeatParams(1, 1, 1, W8A8_M1_REP_STRIDE, W8A8_M1_REP_STRIDE,
                                                         W8A8_CONST_2));
                }
            } else {
                SetVectorMask<int8_t>((uint64_t)0x0, (uint64_t)0xffff);
                for (uint32_t i = 0; i < nRound / W8A8_BLOCK_16; ++i) {
                    Add<float, false>(ubAccu_[i * mRound * W8A8_BLOCK_16], ubAccu_[i * mRound * W8A8_BLOCK_16],
                                      ubBias_[i * W8A8_BLOCK_16], (uint64_t)0, mRound,
                                      BinaryRepeatParams(1, 1, 1, W8A8_CONST_2, W8A8_CONST_2, 0));
                }
            }
            PipeBarrier<PIPE_V>();
        }

        /* flat cast f32→f16 */
        if (vecSmallM) {
            /* N3 泛化: dst(f16) 每 repeat 16 元素=1 块, 分形间隔 16 块; src(f32) repStride 32 块 */
            for (uint32_t r = 0; r < mActual; ++r) {
                SetVectorMask<int8_t>((uint64_t)0x0, (uint64_t)0xffff);
                Cast<yType, float, false>(ubOut_[r * W8A8_BLOCK_16], ubAccu_[r * W8A8_BLOCK_16],
                                          AscendC::RoundMode::CAST_NONE, (uint64_t)0,
                                          static_cast<uint16_t>(nRound / W8A8_BLOCK_16),
                                          UnaryRepeatParams(1, 1, W8A8_M1_DST16_REP_STRIDE, W8A8_M1_REP_STRIDE));
            }
        } else {
            SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
            FlatCastF32ToF16(ubOut_, ubAccu_, mRound * nRound);
        }
        PipeBarrier<PIPE_ALL>();
#if QBMM_W8A8_DEBUG
        if (GetBlockIdx() == 0) {
            AscendC::PRINTF("W8A8[s11]: out cast done\\n");
        }
#endif

        /* 写出: 按 (行, n分形) 32B 块拷贝到 GM ND（尾行/尾列天然只拷有效部分） */
        uint64_t dstBase = static_cast<uint64_t>(mIdx) * baseM_ * nSize_ + nIdx * baseN_;
        for (uint32_t r = 0; r < mActual; ++r) {
            for (uint32_t nf = 0; nf < nRound / W8A8_BLOCK_16; ++nf) {
                DataCopy(yGlobal_[dstBase + static_cast<uint64_t>(r) * nSize_ + nf * W8A8_BLOCK_16],
                         ubOut_[static_cast<uint64_t>(nf) * mRound * W8A8_BLOCK_16 + r * W8A8_BLOCK_16],
                         DataCopyParams(1, 1, 0, 0));
            }
        }
        PipeBarrier<PIPE_ALL>();
#if QBMM_W8A8_DEBUG
        if (GetBlockIdx() == 0) {
            AscendC::PRINTF("W8A8[s12]: tile copyout done\n");
        }
#endif
    }

    /* x1 GM(m,k) → L1: [kWin][m][32B]，每列窗一次 strided 拷贝（blockCount=mRound 16对齐，
     * srcStride=k/32-1）。尾 m 块（mActual<mRound）按行拷贝避免 GM 越界读（W4A8 先例），
     * L1 补齐行留旧值（Mmad 产出垃圾行，尾段写出只拷 mActual 行）。 */
    __aicore__ inline void LoadX1Tile(uint32_t mIdx, uint32_t groupIdx, uint32_t mRound, uint32_t mActual)
    {
        uint64_t srcBase = static_cast<uint64_t>(mIdx) * baseM_ * kSize_ +
                           static_cast<uint64_t>(groupIdx) * groupSize_;
        uint16_t srcStride = static_cast<uint16_t>(kSize_ / W8A8_BLOCK_32 - 1);
        for (uint32_t kf = 0; kf < groupSize_ / W8A8_BLOCK_32; ++kf) {
            if (mActual == mRound) {
                DataCopy(l1A_[static_cast<uint64_t>(kf) * mRound * W8A8_BLOCK_32],
                         x1Global_[srcBase + kf * W8A8_BLOCK_32],
                         DataCopyParams(static_cast<uint16_t>(mRound), 1, srcStride, 0));
            } else {
                for (uint32_t r = 0; r < mActual; ++r) {
                    DataCopy(l1A_[static_cast<uint64_t>(kf) * mRound * W8A8_BLOCK_32 + r * W8A8_BLOCK_32],
                             x1Global_[srcBase + static_cast<uint64_t>(r) * kSize_ + kf * W8A8_BLOCK_32],
                             DataCopyParams(1, 1, 0, 0));
                }
            }
        }
    }

    /* N1: x2 GM 为预排分形序 [kf][ng][16n][32B]（加载期 transform 重排；kf=k/32、ng=n/16 全局分形，
     * 与 L1/L0B 期望的 ZN 分形序一致）。组 j 的数据 = kf∈[j*gs/32,(j+1)*gs/32) × tile 内 ng；
     * 同 kf 段内 ng 连续（ngNum×512B）。
     * 搬运形态: ngNum≥8 时 blockLen=8(256B 突发)× ngNum*2 块 —— blockLen=1 的 128×32B 小突发
     * 实测 MTE 效率反而低于 strided（N1 v1 在 k=2048 劣化 8%），256B 突发才是正确大块形态;
     * ngNum<8 时退回 blockLen=1（blockCount=ngNum*16 保持 16 对齐, 避开 [3,15] 与 blockLen 截断）。 */
    __aicore__ inline void LoadX2Tile(uint32_t nIdx, uint32_t groupIdx, uint32_t nRound)
    {
        uint32_t ngNum = nRound / W8A8_BLOCK_16;
        uint32_t kfNum = groupSize_ / W8A8_BLOCK_32;
        uint64_t ngTotal = static_cast<uint64_t>(nSize_) / W8A8_BLOCK_16;
        uint64_t ngBase = (static_cast<uint64_t>(nIdx) * baseN_) / W8A8_BLOCK_16;
        for (uint32_t kf = 0; kf < kfNum; ++kf) {
            uint64_t src = ((static_cast<uint64_t>(groupIdx) * kfNum + kf) * ngTotal + ngBase) * 512UL;
            if (ngNum >= W8A8_CONST_4) {
                DataCopy(l1B_[static_cast<uint64_t>(kf) * ngNum * 512UL],
                         x2Global_[src],
                         DataCopyParams(static_cast<uint16_t>(ngNum * W8A8_CONST_2), W8A8_CONST_8, 0, 0));
            } else {
                DataCopy(l1B_[static_cast<uint64_t>(kf) * ngNum * 512UL],
                         x2Global_[src],
                         DataCopyParams(static_cast<uint16_t>(ngNum * W8A8_BLOCK_16), 1, 0, 0));
            }
        }
    }

    /* flat i32→f32，按 64 元素/repeat 分块（V3 形态） */
    __aicore__ inline void FlatCastI32ToF32(AscendC::LocalTensor<float> &dst, AscendC::LocalTensor<int32_t> &src,
                                            uint32_t total)
    {
        uint32_t totalRepeats = total / W8A8_CONST_64;
        uint32_t repeatCount = totalRepeats / W8A8_MAX_REPEAT_TIMES;
        uint32_t repeatRemainder = totalRepeats % W8A8_MAX_REPEAT_TIMES;
        for (uint32_t i = 0; i < repeatCount; ++i) {
            Cast<float, int32_t, false>(dst[i * W8A8_MAX_NUMEL_INST], src[i * W8A8_MAX_NUMEL_INST],
                                        AscendC::RoundMode::CAST_NONE, (uint64_t)0, W8A8_MAX_REPEAT_TIMES,
                                        UnaryRepeatParams(1, 1, W8A8_CONST_8, W8A8_CONST_8));
        }
        if (repeatRemainder > 0) {
            Cast<float, int32_t, false>(dst[repeatCount * W8A8_MAX_NUMEL_INST], src[repeatCount * W8A8_MAX_NUMEL_INST],
                                        AscendC::RoundMode::CAST_NONE, (uint64_t)0, repeatRemainder,
                                        UnaryRepeatParams(1, 1, W8A8_CONST_8, W8A8_CONST_8));
        }
    }

    /* flat f32→f16，src 64 元素/repeat，dst 64 元素(128B)/repeat（V3 形态） */
    __aicore__ inline void FlatCastF32ToF16(AscendC::LocalTensor<yType> &dst, AscendC::LocalTensor<float> &src,
                                            uint32_t total)
    {
        uint32_t totalRepeats = total / W8A8_CONST_64;
        uint32_t repeatCount = totalRepeats / W8A8_MAX_REPEAT_TIMES;
        uint32_t repeatRemainder = totalRepeats % W8A8_MAX_REPEAT_TIMES;
        for (uint32_t i = 0; i < repeatCount; ++i) {
            Cast<yType, float, false>(dst[i * W8A8_MAX_NUMEL_INST], src[i * W8A8_MAX_NUMEL_INST],
                                      AscendC::RoundMode::CAST_NONE, (uint64_t)0, W8A8_MAX_REPEAT_TIMES,
                                      UnaryRepeatParams(1, 1, W8A8_CONST_4, W8A8_CONST_8));
        }
        if (repeatRemainder > 0) {
            Cast<yType, float, false>(dst[repeatCount * W8A8_MAX_NUMEL_INST], src[repeatCount * W8A8_MAX_NUMEL_INST],
                                      AscendC::RoundMode::CAST_NONE, (uint64_t)0, repeatRemainder,
                                      UnaryRepeatParams(1, 1, W8A8_CONST_4, W8A8_CONST_8));
        }
    }

    /* flat fp32 Add: accu += src（全掩码 64 元素/repeat） */
    __aicore__ inline void FlatAdd(AscendC::LocalTensor<float> &dst, AscendC::LocalTensor<float> &dstSrc,
                                   AscendC::LocalTensor<float> &src, uint32_t total)
    {
        uint32_t totalRepeats = total / W8A8_CONST_64;
        uint32_t repeatCount = totalRepeats / W8A8_MAX_REPEAT_TIMES;
        uint32_t repeatRemainder = totalRepeats % W8A8_MAX_REPEAT_TIMES;
        for (uint32_t i = 0; i < repeatCount; ++i) {
            Add<float, false>(dst[i * W8A8_MAX_NUMEL_INST], dstSrc[i * W8A8_MAX_NUMEL_INST],
                              src[i * W8A8_MAX_NUMEL_INST], (uint64_t)0, W8A8_MAX_REPEAT_TIMES,
                              BinaryRepeatParams(1, 1, 1, W8A8_CONST_8, W8A8_CONST_8, W8A8_CONST_8));
        }
        if (repeatRemainder > 0) {
            Add<float, false>(dst[repeatCount * W8A8_MAX_NUMEL_INST], dstSrc[repeatCount * W8A8_MAX_NUMEL_INST],
                              src[repeatCount * W8A8_MAX_NUMEL_INST], (uint64_t)0, repeatRemainder,
                              BinaryRepeatParams(1, 1, 1, W8A8_CONST_8, W8A8_CONST_8, W8A8_CONST_8));
        }
    }

public:
    PpMatMulNS::OnChipBuffer<PpMatMulNS::ArchType::ASCEND_V200> buf_;

private:
    AscendC::GlobalTensor<int8_t> x1Global_;
    AscendC::GlobalTensor<int8_t> x2Global_;
    AscendC::GlobalTensor<yType> yGlobal_;
    AscendC::GlobalTensor<float> x1ScaleGlobal_;
    AscendC::GlobalTensor<float> x2ScaleGlobal_;
    AscendC::GlobalTensor<float> biasGlobal_;

    AscendC::LocalTensor<int8_t> l1A_;
    AscendC::LocalTensor<int8_t> l1B_;
    AscendC::LocalTensor<int8_t> l0A_;
    AscendC::LocalTensor<int8_t> l0B_;
    AscendC::LocalTensor<int32_t> l0c_;
    AscendC::LocalTensor<int32_t> ubC_;
    AscendC::LocalTensor<yType> ubOut_;
    AscendC::LocalTensor<float> ubCF32_;
    AscendC::LocalTensor<float> ubAccu_;
    AscendC::LocalTensor<float> ubX1s_;
    AscendC::LocalTensor<float> ubX1sCalc_;
    AscendC::LocalTensor<float> ubX2s_;
    AscendC::LocalTensor<float> ubBias_;

    const QuantBatchMatmulV4MsdTilingData *tilingData_ = nullptr;
    bool hasBias_ = false;
    uint32_t mSize_ = 0;
    uint32_t kSize_ = 0;
    uint32_t nSize_ = 0;
    uint32_t groupSize_ = 0;
    uint32_t baseM_ = 0;
    uint32_t baseN_ = 0;
    uint32_t mLoop_ = 0;
    uint32_t nLoop_ = 0;
    uint32_t coreLoop_ = 0;
    uint32_t coreNum_ = 1;
};

}  // namespace QuantBatchMatmulW8A8Ns

#endif  // QUANT_BATCH_MATMUL_V4_W8A8_V200_H
