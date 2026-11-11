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
 * \file block_mmad_fma_mul.h
 * \brief fp32高精度模式vector FMA矩阵乘: C[i][j:j+baseN] = bias[j] + A*B, regbase大小256B, fp32一次处理64个数;
 *        支持A/B转置输入: transA为A tile原生[K,baseM]取向驻留 + VF广播装载编译期步长交换(零开销);
 *        transB为CopyIn阶段两步直转(staging原生[N,K]取向搬入 + DataCopyGather转置pass -> BT[K,baseN]),
 *        VF计算体对全布局统一为NN形态(B恒行连续装载), 4布局每k步发射槽逐指令相同;
 *        双计算路径(transB=0时按tiling的baseN运行时分发): baseN=128为MR=8xNR=2(26发射槽/16FMA);
 *        baseN=256为宽n路径MR=4xNS动态(NS=ceil(tailN/64)编译期模板1~4, Process标量switch分发,
 *        n子块共享A广播, 24发射槽/16FMA且寄存器24个低于regbase干净预算25, n尾免pad至256),
 *        N in (128,256]时宽路径发射量为128路径的~73%(如N=192: 19槽x192宽 vs 26槽x256宽);
 *        bias经C乒乓预初始化承载: operator()在k循环前将CPing填充为bias行广播(无bias清零)、CPong清零,
 *        FmaVf全部k组统一"从UB装载C"路径, VF体内零运行时分支(VF硬约束, 实测分支使编译器对整个
 *        计算体保守化, 破坏MTE2/V流水, 性能显著劣化);
 *        地址计算AddrReg硬件化: B/A装载走(base, AddrReg)双段寻址, VAG装入步长后由VLOOP硬件
 *        每迭代自动增量游标, k循环体内全VF指令、零scalar地址算术;
 *        B/C的UB行距即baseN(编译期FMA_BLOCK_N=128或宽路径FMA_BASE_N_WIDE=256), 全掩码, 地址由指针偏移计算
 */

#pragma once
#include "./block_mmad.h"
#include "../utils/layout_utils.h"
#include "../utils/tuple_utils.h"
#include "../policy/dispatch_policy.h"

namespace Cmct {
namespace Gemm {
namespace Block {
template <class L1TileShape_, class L0TileShape_, class AType_, class BType_, class CType_, class BiasType_,
          class TileCopy_>
class BlockMmad<MatmulFmaMul<>, L1TileShape_, L0TileShape_, AType_, BType_, CType_, BiasType_, TileCopy_> {
public:
    using AType = AType_;
    using BType = BType_;
    using CType = CType_;
    using A_T = typename AType::T;
    using B_T = typename BType::T;
    using C_T = typename CType::T;
    // 转置标记由MatmulType编译期推导(builder的LayoutA/LayoutB tag -> TagToTrans -> isTrans)
    static constexpr bool TRANS_A = AType_::isTrans;
    static constexpr bool TRANS_B = BType_::isTrans;
    using TupleShape = AscendC::Shape<int64_t, int64_t, int64_t, int64_t>;
    uint64_t m_;
    uint64_t n_;
    uint64_t k_;
    uint64_t baseM_{0};
    uint64_t baseN_{0};
    uint64_t baseK_{0};
    uint64_t tailM_{0};
    uint64_t tailN_{0};
    uint64_t tailK_{0};
    uint64_t currentK_{0};
    uint64_t loopK_{0};
    bool hasBias_{false};
    // transB专用: BT转置tile与gather索引表的UB偏移(Init时按tiling尺寸计算)
    uint64_t ubOffsetBT_{0};
    uint64_t ubOffsetIdx_{0};
    // bias行(128宽, 按tile的n段填充, 无bias为Init预清零的零行)的UB偏移
    uint64_t ubOffsetBias_{0};

    __aicore__ inline BlockMmad()
    {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0x0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0x1);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0x0);
    }

    __aicore__ inline ~BlockMmad()
    {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0x0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0x1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0x0);
    }

public:
    __aicore__ inline void Init(const TupleShape& shape, const TupleShape& blockInfo, uint64_t tailK, uint64_t baseK,
                                uint64_t loopK, bool hasBias)
    {
        m_ = Get<DIMENSION_M>(shape);
        n_ = Get<DIMENSION_N>(shape);
        k_ = Get<DIMENSION_K>(shape);
        baseM_ = Get<0>(blockInfo);
        baseN_ = Get<1>(blockInfo);
        baseK_ = baseK;
        tailM_ = baseM_;
        tailN_ = baseN_;
        tailK_ = tailK;
        currentK_ = baseK_;
        loopK_ = loopK;
        hasBias_ = hasBias;
        // bias行接在UB布局末尾(偏移公式与operator()一致), 仅作GM->UB的搬运暂存,
        // 由operator()的预填充阶段将其广播到CPing(无bias则CPing直接清零)
        if constexpr (TRANS_B) {
            InitTranspose();
            ubOffsetBias_ = ubOffsetIdx_ + FMA_IDX_ELEMS;
        } else {
            const uint64_t bTileElems = baseK_ * baseN_;
            ubOffsetBias_ = baseM_ * baseK_ * 2 + bTileElems * 2 + baseM_ * baseN_ * 3;
        }
    }

    __aicore__ inline void SetTailM(int64_t tailM) { tailM_ = tailM; }

    __aicore__ inline void SetTailN(int64_t tailN) { tailN_ = tailN; }

    // transB初始化: BT转置tile与gather索引表(UB布局末尾, 即Out之后, 偏移公式与operator()一致),
    // 每核一次, 表Init后只读跨tile复用; SetValue写入与VF体内装载同为Vector管序(硬件保序), 无需跨管同步
    __aicore__ inline void InitTranspose()
    {
        const uint64_t bTileElems = baseN_ * FMA_BSTRIDE;
        // UB布局: APing + BPing(staging) + CPing + APong + BPong + CPong + Out + BT + idx
        ubOffsetBT_ = baseM_ * baseK_ * 2 + bTileElems * 2 + baseM_ * baseN_ * 3;
        ubOffsetIdx_ = ubOffsetBT_ + baseK_ * baseN_;
        // idx[lane j] = j * FMA_BSTRIDE(元素粒度, DataCopyGather per-lane索引单位为元素)
        AscendC::LocalTensor<uint32_t> idxTab = ubLocal_.ReinterpretCast<uint32_t>()[ubOffsetIdx_];
        for (uint32_t j = 0U; j < FMA_IDX_ELEMS; ++j) {
            idxTab.SetValue(j, j * FMA_BSTRIDE);
        }
    }

    // 搬入A矩阵分块(tailM, currentK); transA时A存储为[k, m]行优先, tile以[K, baseM]原生取向驻留,
    // 行内右补零至alignM, VF广播地址k*baseM+m由FmaVf编译期步长交换, 与NN指令数逐条相同
    __aicore__ inline void CopyInA(const AscendC::GlobalTensor<float>& aGlobal,
                                   const AscendC::LocalTensor<float>& aubLocal)
    {
        if constexpr (TRANS_A) {
            // M尾垃圾列[tailM, alignM)补零, [alignM, baseM)驻留旧值均不读; K尾垃圾行不搬运
            uint32_t alignM = AscendC::CeilAlign(tailM_, ALIGN_NUM);
            uint8_t rightPadding = static_cast<uint8_t>(alignM - tailM_);
            AscendC::DataCopyPadExtParams<float> copyPadParams{true, 0, rightPadding, 0};
            uint32_t srcStride = static_cast<uint32_t>((m_ - tailM_) * sizeof(float));
            uint32_t dstStride = static_cast<uint32_t>((baseM_ - alignM) / ALIGN_NUM);
            AscendC::DataCopyExtParams copyParams{static_cast<uint16_t>(currentK_),
                                                  static_cast<uint32_t>(tailM_ * sizeof(float)), srcStride, dstStride,
                                                  0};
            AscendC::DataCopyPad(aubLocal, aGlobal, copyParams, copyPadParams);
        } else {
            uint32_t alignK = AscendC::CeilAlign(currentK_, ALIGN_NUM);
            uint8_t rightPadding = static_cast<uint8_t>(alignK - currentK_);
            AscendC::DataCopyPadExtParams<float> copyPadParams{true, 0, rightPadding, 0};
            uint32_t srcStride = static_cast<uint32_t>((k_ - currentK_) * sizeof(float));
            uint32_t dstStride = static_cast<uint32_t>((baseK_ - alignK) / ALIGN_NUM);
            AscendC::DataCopyExtParams copyParams{static_cast<uint16_t>(tailM_),
                                                  static_cast<uint32_t>(currentK_ * sizeof(float)), srcStride,
                                                  dstStride, 0};
            AscendC::DataCopyPad(aubLocal, aGlobal, copyParams, copyPadParams);
        }
    }

    // 搬入B矩阵分块; transB时B存储为[n, k]行优先, 原生[N, BSTRIDE行距]取向搬入staging缓冲(此为
    // 两步直转第一步, 仅MTE2原生搬入), 转置由Process内TransposeTileVf转pass完成;
    // N尾垃圾行不搬运(驻留旧值, gather索引恒在staging界内安全); K尾垃圾列右补零防御不读
    __aicore__ inline void CopyInB(const AscendC::GlobalTensor<float>& bGlobal,
                                   const AscendC::LocalTensor<float>& bubLocal)
    {
        if constexpr (TRANS_B) {
            uint32_t padK = AscendC::CeilAlign(currentK_, ALIGN_NUM);
            uint8_t rightPadding = static_cast<uint8_t>(padK - currentK_);
            AscendC::DataCopyPadExtParams<float> copyPadParams{true, 0, rightPadding, 0};
            uint32_t srcStride = static_cast<uint32_t>((k_ - currentK_) * sizeof(float));
            uint32_t dstStride = static_cast<uint32_t>((FMA_BSTRIDE - padK) / ALIGN_NUM);
            for (uint32_t row = 0U; row < tailN_; row += FMA_COPY_ROWS) {
                uint32_t rows = (tailN_ - row < FMA_COPY_ROWS) ? (tailN_ - row) : FMA_COPY_ROWS;
                AscendC::DataCopyExtParams copyParams{static_cast<uint16_t>(rows),
                                                      static_cast<uint32_t>(currentK_ * sizeof(float)), srcStride,
                                                      dstStride, 0};
                AscendC::DataCopyPad(bubLocal[row * FMA_BSTRIDE], bGlobal[row * k_], copyParams, copyPadParams);
            }
        } else {
            // B为(k, n)行优先, 每行n方向tailN个连续数据, 行宽为baseN_
            uint32_t alignN = AscendC::CeilAlign(tailN_, ALIGN_NUM);
            uint8_t rightPadding = static_cast<uint8_t>(alignN - tailN_);
            AscendC::DataCopyPadExtParams<float> copyPadParams{true, 0, rightPadding, 0};
            uint32_t srcStride = static_cast<uint32_t>((n_ - tailN_) * sizeof(float));
            uint32_t dstStride = static_cast<uint32_t>((baseN_ - alignN) / ALIGN_NUM);
            AscendC::DataCopyExtParams copyParams{static_cast<uint16_t>(currentK_),
                                                  static_cast<uint32_t>(tailN_ * sizeof(float)), srcStride, dstStride,
                                                  0};
            AscendC::DataCopyPad(bubLocal, bGlobal, copyParams, copyPadParams);
        }
    }

    // 搬入bias列向量[n]的[nBase, nBase+tailN)段 -> UB单行(baseN宽), 尾部补零至baseN
    // (bias与转置布局无关, 仅与C列对应); 每tile按自身n段搬一次, 同tile的k组经预填充复用
    __aicore__ inline void CopyInBias(const AscendC::GlobalTensor<float>& biasGlobal,
                                      const AscendC::LocalTensor<float>& biasLocal)
    {
        uint8_t rightPadding = static_cast<uint8_t>(baseN_ - tailN_);
        AscendC::DataCopyPadExtParams<float> copyPadParams{true, 0, rightPadding, 0.0f};
        AscendC::DataCopyExtParams copyParams{1, static_cast<uint32_t>(tailN_ * sizeof(float)), 0, 0, 0};
        AscendC::DataCopyPad(biasLocal, biasGlobal, copyParams, copyPadParams);
    }

    // bias行广播填充CPing执行体: bias行(128宽, 仅列方向与m无关)装载两半到寄存器后逐行写回CPing;
    // 在operator()预填充阶段调用(V管线), 与k循环首组的MTE2搬入并行, 墙钟时间被完全隐藏;
    // V管程序序保证填充先于FmaVf首组从CPing装载, 无需跨管同步; VF硬约束: 单层uint16_t循环;
    // 行递增走AddrReg硬件游标(步长FMA_BLOCK_N), 循环体零scalar地址计算
    static __simd_vf__ inline void BiasFillVf(__ubuf__ float* dstPtr, __ubuf__ float* biasPtr, uint64_t rows)
    {
        AscendC::Reg::RegTensor<float> regTensorB0;
        AscendC::Reg::RegTensor<float> regTensorB1;
        AscendC::Reg::MaskReg pregAll = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorB0, biasPtr);
        AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorB1, biasPtr + FMA_VL_FP32);
        for (uint16_t r = 0; r < static_cast<uint16_t>(rows); ++r) {
            AscendC::Reg::AddrReg rAddr = AscendC::Reg::CreateAddrReg<float>(r, FMA_BLOCK_N);
            AscendC::Reg::DataCopy<float>(dstPtr, regTensorB0, rAddr, pregAll);
            AscendC::Reg::DataCopy<float>(dstPtr + FMA_VL_FP32, regTensorB1, rAddr, pregAll);
        }
    }

    // bias行广播填充CPing(宽n路径, 行宽256): bias行4半装载后逐行写回, 行递增AddrReg硬件游标
    static __simd_vf__ inline void BiasFillVfWide(__ubuf__ float* dstPtr, __ubuf__ float* biasPtr, uint64_t rows)
    {
        AscendC::Reg::RegTensor<float> regTensorB0;
        AscendC::Reg::RegTensor<float> regTensorB1;
        AscendC::Reg::RegTensor<float> regTensorB2;
        AscendC::Reg::RegTensor<float> regTensorB3;
        AscendC::Reg::MaskReg pregAll = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorB0, biasPtr);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorB1, biasPtr + FMA_SUB_N);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorB2, biasPtr + 2U * FMA_SUB_N);
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorB3, biasPtr + 3U * FMA_SUB_N);
        for (uint16_t r = 0; r < static_cast<uint16_t>(rows); ++r) {
            AscendC::Reg::AddrReg rAddr = AscendC::Reg::CreateAddrReg<float>(r, FMA_BASE_N_WIDE);
            AscendC::Reg::DataCopy<float>(dstPtr, regTensorB0, rAddr, pregAll);
            AscendC::Reg::DataCopy<float>(dstPtr + FMA_SUB_N, regTensorB1, rAddr, pregAll);
            AscendC::Reg::DataCopy<float>(dstPtr + 2U * FMA_SUB_N, regTensorB2, rAddr, pregAll);
            AscendC::Reg::DataCopy<float>(dstPtr + 3U * FMA_SUB_N, regTensorB3, rAddr, pregAll);
        }
    }

    // C[i][j:j+128] += A[i][k] * B[k][j:j+128], regbase 256B, fp32一次64个数;
    // MR=8行 x NR=2寄存器分块: 每行C占2个寄存器, B行一次加载供8行复用,
    // 每k步2条B行装载 + 8条A广播装载(DIST_BRC_B32) + 16条MulAddDst = 26发射槽;
    // 地址计算AddrReg硬件化(VAG游标 + VLOOP自动增量, 消化k循环体内全部scalar算术):
    //   B/A装载走(base, AddrReg)双段式, base为组内循环不变量(m组层预置), k递增由
    //   VAG装入A游标后VLOOP每迭代硬件自动增量, k循环体26条全VF指令零scalar计算;
    // transA: A tile原生[K, baseM]取向驻留, 广播装载编译期步长交换(addr(m,k) = m*aMStride + k*aKStride,
    //         NN:(aStride,1) / TN:(1,aStride)), 指令数与发射槽和NN逐指令相同(零开销);
    // B恒为[K,N]取向(transB转置已在Process转pass完成), 行装载恒为行连续LoadDist, 全布局统一NN形态;
    // baseN由tiling固定为2倍regbase宽度128, B/C的UB行宽即FMA_BLOCK_N, 无需n方向分块循环;
    // VF体内严禁运行时分支(实测会使编译器对整个计算体保守化, 破坏MTE2/V流水): 所有k组一律
    // 从UB装载C——首k组装载到的即operator()预填充的CPing(有bias为bias行广播, 无bias为0),
    // 次k组为预清零的CPong, 其余k组为UB累积值(乒乓接力), bias语义完全由预填充内容承载;
    // 单k组时CPing即最终结果, 调用方免Add直接CopyOut(CPing)
    template <bool TRANS_A>
    static __simd_vf__ inline void FmaVf(__ubuf__ float* cubPtr, __ubuf__ float* aubPtr, __ubuf__ float* bubPtr,
                                         uint64_t mAub, uint64_t kBub, uint64_t aStride)
    {
        const uint32_t aMStride = TRANS_A ? 1U : static_cast<uint32_t>(aStride);
        const uint32_t aKStride = TRANS_A ? static_cast<uint32_t>(aStride) : 1U;
        AscendC::Reg::RegTensor<float> regTensorA0;
        AscendC::Reg::RegTensor<float> regTensorA1;
        AscendC::Reg::RegTensor<float> regTensorA2;
        AscendC::Reg::RegTensor<float> regTensorA3;
        AscendC::Reg::RegTensor<float> regTensorA4;
        AscendC::Reg::RegTensor<float> regTensorA5;
        AscendC::Reg::RegTensor<float> regTensorA6;
        AscendC::Reg::RegTensor<float> regTensorA7;
        AscendC::Reg::RegTensor<float> regTensorB0;
        AscendC::Reg::RegTensor<float> regTensorB1;
        AscendC::Reg::RegTensor<float> regTensorC0;
        AscendC::Reg::RegTensor<float> regTensorC1;
        AscendC::Reg::RegTensor<float> regTensorC2;
        AscendC::Reg::RegTensor<float> regTensorC3;
        AscendC::Reg::RegTensor<float> regTensorC4;
        AscendC::Reg::RegTensor<float> regTensorC5;
        AscendC::Reg::RegTensor<float> regTensorC6;
        AscendC::Reg::RegTensor<float> regTensorC7;
        AscendC::Reg::RegTensor<float> regTensorC8;
        AscendC::Reg::RegTensor<float> regTensorC9;
        AscendC::Reg::RegTensor<float> regTensorC10;
        AscendC::Reg::RegTensor<float> regTensorC11;
        AscendC::Reg::RegTensor<float> regTensorC12;
        AscendC::Reg::RegTensor<float> regTensorC13;
        AscendC::Reg::RegTensor<float> regTensorC14;
        AscendC::Reg::RegTensor<float> regTensorC15;
        AscendC::Reg::MaskReg pregAll = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
        uint16_t mNum = static_cast<uint16_t>(mAub);
        // m方向8行一组, 尾部不足8行由后续逐行循环处理
        uint16_t mIdx = 0;
        for (; mIdx + FMA_MR <= mNum; mIdx += FMA_MR) {
            const uint32_t row0 = (mIdx + 0U) * FMA_BLOCK_N;
            const uint32_t row1 = (mIdx + 1U) * FMA_BLOCK_N;
            const uint32_t row2 = (mIdx + 2U) * FMA_BLOCK_N;
            const uint32_t row3 = (mIdx + 3U) * FMA_BLOCK_N;
            const uint32_t row4 = (mIdx + 4U) * FMA_BLOCK_N;
            const uint32_t row5 = (mIdx + 5U) * FMA_BLOCK_N;
            const uint32_t row6 = (mIdx + 6U) * FMA_BLOCK_N;
            const uint32_t row7 = (mIdx + 7U) * FMA_BLOCK_N;
            // 从UB加载C(所有k组统一路径, 首k组即预填充的CPing内容)
            AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorC0,
                                                                             cubPtr + row0 + 0U * FMA_VL_FP32);
            AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorC1,
                                                                             cubPtr + row0 + 1U * FMA_VL_FP32);
            AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorC2,
                                                                             cubPtr + row1 + 0U * FMA_VL_FP32);
            AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorC3,
                                                                             cubPtr + row1 + 1U * FMA_VL_FP32);
            AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorC4,
                                                                             cubPtr + row2 + 0U * FMA_VL_FP32);
            AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorC5,
                                                                             cubPtr + row2 + 1U * FMA_VL_FP32);
            AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorC6,
                                                                             cubPtr + row3 + 0U * FMA_VL_FP32);
            AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorC7,
                                                                             cubPtr + row3 + 1U * FMA_VL_FP32);
            AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorC8,
                                                                             cubPtr + row4 + 0U * FMA_VL_FP32);
            AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorC9,
                                                                             cubPtr + row4 + 1U * FMA_VL_FP32);
            AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorC10,
                                                                             cubPtr + row5 + 0U * FMA_VL_FP32);
            AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorC11,
                                                                             cubPtr + row5 + 1U * FMA_VL_FP32);
            AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorC12,
                                                                             cubPtr + row6 + 0U * FMA_VL_FP32);
            AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorC13,
                                                                             cubPtr + row6 + 1U * FMA_VL_FP32);
            AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorC14,
                                                                             cubPtr + row7 + 0U * FMA_VL_FP32);
            AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorC15,
                                                                             cubPtr + row7 + 1U * FMA_VL_FP32);
            // 本组8行的A基址(组内行偏移r*aMStride为循环不变, k递增交由AddrReg硬件游标),
            // k循环体内地址零scalar计算: B/A装载均走(base, AddrReg)双段式, VLOOP每迭代硬件自动增量
            __ubuf__ float* aRowBase = aubPtr + static_cast<uint32_t>(mIdx) * aMStride;
            for (uint16_t kIdx = 0; kIdx < static_cast<uint16_t>(kBub); ++kIdx) {
                // B行游标(k步进FMA_BLOCK_N): bubPtr/bubPtr+64两个常量base + 同一游标
                AscendC::Reg::AddrReg bAddr = AscendC::Reg::CreateAddrReg<float>(kIdx, FMA_BLOCK_N);
                // A的k向游标(步长aKStride: NN为1列进, TN为aStride行进), 广播装载base为组内行常量
                AscendC::Reg::AddrReg aAddr = AscendC::Reg::CreateAddrReg<float>(kIdx, aKStride);
                // 将B[k][j:j+128]前后两半搬到regTensorB0/B1
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorB0, bubPtr, bAddr);
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorB1, bubPtr + FMA_VL_FP32,
                                                                                 bAddr);
                // load将A[i][k]扩充搬进regTensorA, 广播到64个lane, 步长按TRANS_A编译期交换
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(regTensorA0,
                                                                                    aRowBase + 0U * aMStride, aAddr);
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(regTensorA1,
                                                                                    aRowBase + 1U * aMStride, aAddr);
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(regTensorA2,
                                                                                    aRowBase + 2U * aMStride, aAddr);
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(regTensorA3,
                                                                                    aRowBase + 3U * aMStride, aAddr);
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(regTensorA4,
                                                                                    aRowBase + 4U * aMStride, aAddr);
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(regTensorA5,
                                                                                    aRowBase + 5U * aMStride, aAddr);
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(regTensorA6,
                                                                                    aRowBase + 6U * aMStride, aAddr);
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(regTensorA7,
                                                                                    aRowBase + 7U * aMStride, aAddr);
                // regTensorC = regTensorC + regTensorA * regTensorB
                AscendC::Reg::MulAddDst(regTensorC0, regTensorA0, regTensorB0, pregAll);
                AscendC::Reg::MulAddDst(regTensorC1, regTensorA0, regTensorB1, pregAll);
                AscendC::Reg::MulAddDst(regTensorC2, regTensorA1, regTensorB0, pregAll);
                AscendC::Reg::MulAddDst(regTensorC3, regTensorA1, regTensorB1, pregAll);
                AscendC::Reg::MulAddDst(regTensorC4, regTensorA2, regTensorB0, pregAll);
                AscendC::Reg::MulAddDst(regTensorC5, regTensorA2, regTensorB1, pregAll);
                AscendC::Reg::MulAddDst(regTensorC6, regTensorA3, regTensorB0, pregAll);
                AscendC::Reg::MulAddDst(regTensorC7, regTensorA3, regTensorB1, pregAll);
                AscendC::Reg::MulAddDst(regTensorC8, regTensorA4, regTensorB0, pregAll);
                AscendC::Reg::MulAddDst(regTensorC9, regTensorA4, regTensorB1, pregAll);
                AscendC::Reg::MulAddDst(regTensorC10, regTensorA5, regTensorB0, pregAll);
                AscendC::Reg::MulAddDst(regTensorC11, regTensorA5, regTensorB1, pregAll);
                AscendC::Reg::MulAddDst(regTensorC12, regTensorA6, regTensorB0, pregAll);
                AscendC::Reg::MulAddDst(regTensorC13, regTensorA6, regTensorB1, pregAll);
                AscendC::Reg::MulAddDst(regTensorC14, regTensorA7, regTensorB0, pregAll);
                AscendC::Reg::MulAddDst(regTensorC15, regTensorA7, regTensorB1, pregAll);
            }
            AscendC::Reg::DataCopy<float>(cubPtr + row0 + 0U * FMA_VL_FP32, regTensorC0, pregAll);
            AscendC::Reg::DataCopy<float>(cubPtr + row0 + 1U * FMA_VL_FP32, regTensorC1, pregAll);
            AscendC::Reg::DataCopy<float>(cubPtr + row1 + 0U * FMA_VL_FP32, regTensorC2, pregAll);
            AscendC::Reg::DataCopy<float>(cubPtr + row1 + 1U * FMA_VL_FP32, regTensorC3, pregAll);
            AscendC::Reg::DataCopy<float>(cubPtr + row2 + 0U * FMA_VL_FP32, regTensorC4, pregAll);
            AscendC::Reg::DataCopy<float>(cubPtr + row2 + 1U * FMA_VL_FP32, regTensorC5, pregAll);
            AscendC::Reg::DataCopy<float>(cubPtr + row3 + 0U * FMA_VL_FP32, regTensorC6, pregAll);
            AscendC::Reg::DataCopy<float>(cubPtr + row3 + 1U * FMA_VL_FP32, regTensorC7, pregAll);
            AscendC::Reg::DataCopy<float>(cubPtr + row4 + 0U * FMA_VL_FP32, regTensorC8, pregAll);
            AscendC::Reg::DataCopy<float>(cubPtr + row4 + 1U * FMA_VL_FP32, regTensorC9, pregAll);
            AscendC::Reg::DataCopy<float>(cubPtr + row5 + 0U * FMA_VL_FP32, regTensorC10, pregAll);
            AscendC::Reg::DataCopy<float>(cubPtr + row5 + 1U * FMA_VL_FP32, regTensorC11, pregAll);
            AscendC::Reg::DataCopy<float>(cubPtr + row6 + 0U * FMA_VL_FP32, regTensorC12, pregAll);
            AscendC::Reg::DataCopy<float>(cubPtr + row6 + 1U * FMA_VL_FP32, regTensorC13, pregAll);
            AscendC::Reg::DataCopy<float>(cubPtr + row7 + 0U * FMA_VL_FP32, regTensorC14, pregAll);
            AscendC::Reg::DataCopy<float>(cubPtr + row7 + 1U * FMA_VL_FP32, regTensorC15, pregAll);
        }
        // m方向尾部不足8行, 逐行计算(从UB加载C, 所有k组统一路径); k循环体同AddrReg零scalar模式
        for (; mIdx < mNum; ++mIdx) {
            AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorC0, cubPtr + mIdx * FMA_BLOCK_N);
            AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorC1,
                                                                             cubPtr + mIdx * FMA_BLOCK_N + FMA_VL_FP32);
            __ubuf__ float* aRowBase = aubPtr + static_cast<uint32_t>(mIdx) * aMStride;
            for (uint16_t kIdx = 0; kIdx < static_cast<uint16_t>(kBub); ++kIdx) {
                AscendC::Reg::AddrReg bAddr = AscendC::Reg::CreateAddrReg<float>(kIdx, FMA_BLOCK_N);
                AscendC::Reg::AddrReg aAddr = AscendC::Reg::CreateAddrReg<float>(kIdx, aKStride);
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorB0, bubPtr, bAddr);
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorB1, bubPtr + FMA_VL_FP32,
                                                                                 bAddr);
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(regTensorA0, aRowBase, aAddr);
                AscendC::Reg::MulAddDst(regTensorC0, regTensorA0, regTensorB0, pregAll);
                AscendC::Reg::MulAddDst(regTensorC1, regTensorA0, regTensorB1, pregAll);
            }
            AscendC::Reg::DataCopy<float>(cubPtr + mIdx * FMA_BLOCK_N, regTensorC0, pregAll);
            AscendC::Reg::DataCopy<float>(cubPtr + mIdx * FMA_BLOCK_N + FMA_VL_FP32, regTensorC1, pregAll);
        }
    }

    // 宽n路径计算体(baseN=256): MR=4行 x NS个64宽子块寄存器分块, B/C的UB行距恒为FMA_BASE_N_WIDE
    // (与CopyInB写入/BiasFillVfWide预填充/CopyOut读出的tile布局一致, NS=4时行宽恰满baseN);
    // 每 k 步 NS条B装载 + 4条A广播装载 + 4*NS条MulAddDst, n子块共享A广播, 装载/FMA = 1/NS+1/MR,
    // 寄存器 = 4*NS+4+NS(NS=4时24个, 低于regbase干净预算25, (MR=8,NR=2)的27个已轻微溢出);
    // 动态nSub裁剪: NS为编译期模板参数由Process标量流switch分发(nSub=ceil(tailN/64)),
    // N=192只发射3子块(免pad至256的25%浪费), N尾块<64部分按整块发射(CopyOut裁剪不读, 垃圾无害);
    // 结构约束同FmaVf: 单层uint16_t循环/无运行时分支/无类成员访问; 地址AddrReg硬件化:
    // B/A装载走(base, AddrReg)双段寻址, k递增由VAG+VLOOP硬件自动增量, k循环体零scalar算术;
    // A行指针预提升(k循环外, r*aMStride组内常量), transA步长编译期交换与FmaVf一致
    template <bool TRANS_A, uint32_t NS>
    static __simd_vf__ inline void FmaVfWide(__ubuf__ float* cubPtr, __ubuf__ float* aubPtr, __ubuf__ float* bubPtr,
                                             uint64_t mAub, uint64_t kBub, uint64_t aStride)
    {
        const uint32_t aMStride = TRANS_A ? 1U : static_cast<uint32_t>(aStride);
        const uint32_t aKStride = TRANS_A ? static_cast<uint32_t>(aStride) : 1U;
        // UB行距恒为baseN(FMA_BASE_N_WIDE): 与CopyInB写入/BiasFillVfWide预填充/CopyOut读出的B/C tile布局一致;
        // NS仅裁剪每k步发射的64宽子块数(nSub=ceil(tailN/64)), [tailN,baseN)垃圾列/垃圾段不被读(B)或不被写出(C)
        constexpr uint32_t rowStride = FMA_BASE_N_WIDE;
        AscendC::Reg::RegTensor<float> regA[FMA_MR_WIDE];
        AscendC::Reg::RegTensor<float> regB[NS];
        AscendC::Reg::RegTensor<float> regC[FMA_MR_WIDE][NS];
        AscendC::Reg::MaskReg pregAll = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
        uint16_t mNum = static_cast<uint16_t>(mAub);
        // m方向4行一组, 尾部不足4行由后续逐行循环处理
        uint16_t mIdx = 0;
        for (; mIdx + FMA_MR_WIDE <= mNum; mIdx += FMA_MR_WIDE) {
            __ubuf__ float* cBase = cubPtr + mIdx * rowStride;
#pragma unroll
            for (uint32_t idx = 0; idx < FMA_MR_WIDE * NS; ++idx) {
                const uint32_t r = idx / NS;
                const uint32_t nb = idx % NS;
                AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(
                    regC[r][nb], cBase + r * rowStride + nb * FMA_SUB_N);
            }
            __ubuf__ float* aRowBase = aubPtr + static_cast<uint32_t>(mIdx) * aMStride;
            for (uint16_t kIdx = 0; kIdx < static_cast<uint16_t>(kBub); ++kIdx) {
                AscendC::Reg::AddrReg bAddr = AscendC::Reg::CreateAddrReg<float>(kIdx, rowStride);
                AscendC::Reg::AddrReg aAddr = AscendC::Reg::CreateAddrReg<float>(kIdx, aKStride);
#pragma unroll
                for (uint32_t nb = 0; nb < NS; ++nb) {
                    AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(regB[nb], bubPtr + nb * FMA_SUB_N,
                                                                                      bAddr);
                }
#pragma unroll
                for (uint32_t r = 0; r < FMA_MR_WIDE; ++r) {
                    AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(
                        regA[r], aRowBase + r * aMStride, aAddr);
                }
#pragma unroll
                for (uint32_t idx = 0; idx < FMA_MR_WIDE * NS; ++idx) {
                    const uint32_t r = idx / NS;
                    const uint32_t nb = idx % NS;
                    AscendC::Reg::MulAddDst(regC[r][nb], regA[r], regB[nb], pregAll);
                }
            }
#pragma unroll
            for (uint32_t idx = 0; idx < FMA_MR_WIDE * NS; ++idx) {
                const uint32_t r = idx / NS;
                const uint32_t nb = idx % NS;
                AscendC::Reg::StoreAlign<float>(cBase + r * rowStride + nb * FMA_SUB_N, regC[r][nb], pregAll);
            }
        }
        // m方向尾部不足4行, 逐行计算(所有k组统一UB装载路径)
        for (; mIdx < mNum; ++mIdx) {
            __ubuf__ float* cRow = cubPtr + mIdx * rowStride;
#pragma unroll
            for (uint32_t nb = 0; nb < NS; ++nb) {
                AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(regC[0][nb], cRow + nb * FMA_SUB_N);
            }
            __ubuf__ float* aRow = aubPtr + static_cast<uint32_t>(mIdx) * aMStride;
            for (uint16_t kIdx = 0; kIdx < static_cast<uint16_t>(kBub); ++kIdx) {
                AscendC::Reg::AddrReg bAddr = AscendC::Reg::CreateAddrReg<float>(kIdx, rowStride);
                AscendC::Reg::AddrReg aAddr = AscendC::Reg::CreateAddrReg<float>(kIdx, aKStride);
#pragma unroll
                for (uint32_t nb = 0; nb < NS; ++nb) {
                    AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(regB[nb], bubPtr + nb * FMA_SUB_N,
                                                                                      bAddr);
                }
                AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(regA[0], aRow, aAddr);
#pragma unroll
                for (uint32_t nb = 0; nb < NS; ++nb) {
                    AscendC::Reg::MulAddDst(regC[0][nb], regA[0], regB[nb], pregAll);
                }
            }
#pragma unroll
            for (uint32_t nb = 0; nb < NS; ++nb) {
                AscendC::Reg::StoreAlign<float>(cRow + nb * FMA_SUB_N, regC[0][nb], pregAll);
            }
        }
    }

    // 转置pass执行体(两步直转第二步): staging[N, K]tile(行距FMA_BSTRIDE) -> BT[K, N]tile(行距FMA_BLOCK_N);
    // 每行k: 2条DataCopyGather列收集 + 2条DataCopy写回, t0[lane i] = staging[i*BSTRIDE + k] = B[k][i],
    // t1[lane i] = staging[(i+64)*BSTRIDE + k] = B[k][64+i], B32数据配U32索引(per-lane元素粒度);
    // N尾垃圾行复制为BT垃圾列(索引恒在staging界内, 越界读驻留旧值安全), K尾循环界与FmaVf同kBub不读;
    // VF硬约束: 单层uint16_t循环/无分支, 4个RegTensor
    static __simd_vf__ inline void TransposeTileVf(__ubuf__ float* dstPtr, __ubuf__ float* srcPtr,
                                                   __ubuf__ uint32_t* idxPtr, uint64_t kBub)
    {
        AscendC::Reg::RegTensor<uint32_t> regTensorIdx0;
        AscendC::Reg::RegTensor<uint32_t> regTensorIdx1;
        AscendC::Reg::RegTensor<float> regTensorT0;
        AscendC::Reg::RegTensor<float> regTensorT1;
        AscendC::Reg::MaskReg pregAll = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
        // idx0[lane i] = i*BSTRIDE, idx1[lane i] = (i+64)*BSTRIDE, 表由InitTranspose一次性生成
        AscendC::Reg::DataCopy<uint32_t, AscendC::Reg::LoadDist::DIST_NORM>(regTensorIdx0, idxPtr);
        AscendC::Reg::DataCopy<uint32_t, AscendC::Reg::LoadDist::DIST_NORM>(regTensorIdx1, idxPtr + FMA_VL_FP32);
        for (uint16_t kIdx = 0; kIdx < static_cast<uint16_t>(kBub); ++kIdx) {
            // BT[k][n] = staging[n][k]: base逐行k滑动(列内元素粒度), idx跨行收集
            AscendC::Reg::DataCopyGather(regTensorT0, srcPtr + kIdx, regTensorIdx0, pregAll);
            AscendC::Reg::DataCopyGather(regTensorT1, srcPtr + kIdx, regTensorIdx1, pregAll);
            AscendC::Reg::DataCopy<float>(dstPtr + kIdx * FMA_BLOCK_N, regTensorT0, pregAll);
            AscendC::Reg::DataCopy<float>(dstPtr + kIdx * FMA_BLOCK_N + FMA_VL_FP32, regTensorT1, pregAll);
        }
    }

    // 寄存体内核调度(VF体内无类成员访问与运行时分支, 分支在编译期/标量流消除):
    //   transB=1: 先转置pass(TransposeTileVf: staging列收集 -> BT[K,N])再FmaVf读BT,
    //             连续VF_CALL硬件保序: pass写BT先于FmaVf读BT, 无需显式同步(转置恒128宽, UB预算);
    //   transB=0: baseN==256走宽n路径FmaVfWide(MR=4 x NS动态, nSub=ceil(tailN/64)标量switch分发
    //             到NS=1~4编译期模板, N尾免pad), 否则FmaVf(MR=8 x NR=2, 128宽);
    // C乒乓接力, 全部k组统一UB装载(首组即预填充的CPing, 见FmaVf)
    __aicore__ inline void Process(uint64_t ubOffsetA, uint64_t ubOffsetB, uint64_t ubOffsetC)
    {
        AscendC::LocalTensor<float> aubLocal = ubLocal_[ubOffsetA];
        AscendC::LocalTensor<float> bubLocal = ubLocal_[ubOffsetB];
        AscendC::LocalTensor<float> cubLocal = ubLocal_[ubOffsetC];
        __ubuf__ float* cubPtr = (__ubuf__ float*)cubLocal.GetPhyAddr();
        __ubuf__ float* bubPtr = (__ubuf__ float*)bubLocal.GetPhyAddr();
        __ubuf__ float* aubPtr = (__ubuf__ float*)aubLocal.GetPhyAddr();
        // A tile行距: NN为baseK, TN为baseM([K, baseM]原生取向)
        const uint64_t aStride = TRANS_A ? baseM_ : baseK_;
        if constexpr (TRANS_B) {
            __ubuf__ float* btPtr = (__ubuf__ float*)ubLocal_[ubOffsetBT_].GetPhyAddr();
            __ubuf__ uint32_t* idxPtr = (__ubuf__ uint32_t*)ubLocal_.ReinterpretCast<uint32_t>()[ubOffsetIdx_]
                                            .GetPhyAddr();
            AscendC::VF_CALL<TransposeTileVf>(btPtr, bubPtr, idxPtr, currentK_);
            AscendC::VF_CALL<FmaVf<TRANS_A>>(cubPtr, aubPtr, btPtr, tailM_, currentK_, aStride);
        } else {
            if (baseN_ == FMA_BASE_N_WIDE) {
                // 实际需要计算的64宽子块数(不足64的尾块按整块发射, CopyOut裁剪不读)
                const uint64_t nSub = (tailN_ + FMA_SUB_N - 1) / FMA_SUB_N;
                switch (nSub) {
                    case 1:
                        AscendC::VF_CALL<FmaVfWide<TRANS_A, 1>>(cubPtr, aubPtr, bubPtr, tailM_, currentK_, aStride);
                        break;
                    case 2:
                        AscendC::VF_CALL<FmaVfWide<TRANS_A, 2>>(cubPtr, aubPtr, bubPtr, tailM_, currentK_, aStride);
                        break;
                    case 3:
                        AscendC::VF_CALL<FmaVfWide<TRANS_A, 3>>(cubPtr, aubPtr, bubPtr, tailM_, currentK_, aStride);
                        break;
                    default:
                        AscendC::VF_CALL<FmaVfWide<TRANS_A, 4>>(cubPtr, aubPtr, bubPtr, tailM_, currentK_, aStride);
                        break;
                }
            } else {
                AscendC::VF_CALL<FmaVf<TRANS_A>>(cubPtr, aubPtr, bubPtr, tailM_, currentK_, aStride);
            }
        }
    }

    __aicore__ inline void CopyOut(const AscendC::GlobalTensor<float>& cGlobal,
                                   const AscendC::LocalTensor<float>& outubLocal)
    {
        uint16_t blockCount = static_cast<uint16_t>(tailM_);
        uint32_t blockLen = static_cast<uint32_t>(tailN_ * sizeof(float));
        uint32_t srcStride = static_cast<uint32_t>((baseN_ - tailN_) / ALIGN_NUM);
        uint32_t dstStride = static_cast<uint32_t>((n_ - tailN_) * sizeof(float));
        AscendC::DataCopyExtParams copyParams{blockCount, blockLen, srcStride, dstStride, 0};
        AscendC::DataCopyPad(cGlobal, outubLocal, copyParams);
    }

    __aicore__ inline void operator()(const AscendC::GlobalTensor<float>& cGlobal,
                                      const AscendC::GlobalTensor<float>& aGlobal,
                                      const AscendC::GlobalTensor<float>& bGlobal,
                                      const AscendC::GlobalTensor<float>& biasGlobal)
    {
        // transB时B乒乓为staging缓冲([N, BSTRIDE行距], 大于NN的[K, N]tile), C乒乓后追加Out,
        // transB时Out后再追加BT与索引表, 末尾为bias行(偏移公式与Init一致):
        //   NN: 2x16KB(A) + 2x32KB(B) + 2x32KB(C) + 32KB(Out) + 0.5KB(bias) = 192.5KB;
        //   NT/TT: 2x16KB(A) + 2x36KB(staging) + 2x32KB(C) + 32KB(Out) + 32KB(BT) + 1KB(idx+bias) = 233KB(248KB内)
        const uint64_t bTileElems = TRANS_B ? baseN_ * FMA_BSTRIDE : baseK_ * baseN_;
        uint64_t ubOffsetAPing = 0;
        uint64_t ubOffsetBPing = baseM_ * baseK_ + ubOffsetAPing;
        // for C accumulate ping
        uint64_t ubOffsetCPing = bTileElems + ubOffsetBPing;
        uint64_t ubOffsetAPong = baseM_ * baseN_ + ubOffsetCPing;
        uint64_t ubOffsetBPong = baseM_ * baseK_ + ubOffsetAPong;
        // for C accumulate pong
        uint64_t ubOffsetCPong = bTileElems + ubOffsetBPong;
        uint64_t ubOffsetOut = baseM_ * baseN_ + ubOffsetCPong;
        uint64_t ubOffsetA[] = {ubOffsetAPing, ubOffsetAPong};
        uint64_t ubOffsetB[] = {ubOffsetBPing, ubOffsetBPong};
        uint64_t ubOffsetC[] = {ubOffsetCPing, ubOffsetCPong};

        // C乒乓预初始化(FmaVf免运行时分支的代价与前提, 在k循环之前与MTE2搬入并行执行):
        //   CPing: 有bias时装入bias行并广播填充全baseM行(首k组C寄存器初值=bias), 无bias清零;
        //   CPong: 恒清零(次k组从CPong装载需0初值, 单k组时Add分支虽不读亦无害);
        // 有bias路径: CopyInBias(MTE2)后标量流等待其完成, 再发射BiasFillVf(V管广播写CPing),
        // 与k循环首组CopyInA/B(MTE2)两管线并行; V管程序序保证填充先于FmaVf首组从CPing装载
        if (hasBias_) {
            CopyInBias(biasGlobal, ubLocal_[ubOffsetBias_]);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0x0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0x0);
            __ubuf__ float* cpingPtr = (__ubuf__ float*)ubLocal_[ubOffsetCPing].GetPhyAddr();
            __ubuf__ float* biasPtr = (__ubuf__ float*)ubLocal_[ubOffsetBias_].GetPhyAddr();
            if (baseN_ == FMA_BASE_N_WIDE) {
                AscendC::VF_CALL<BiasFillVfWide>(cpingPtr, biasPtr, baseM_);
            } else {
                AscendC::VF_CALL<BiasFillVf>(cpingPtr, biasPtr, baseM_);
            }
        } else {
            AscendC::Duplicate<float>(ubLocal_[ubOffsetCPing], 0, static_cast<int32_t>(baseM_ * baseN_));
        }
        AscendC::Duplicate<float>(ubLocal_[ubOffsetCPong], 0, static_cast<int32_t>(baseM_ * baseN_));
        for (uint64_t j = 0; j < loopK_; ++j) {
            currentK_ = (j + 1 == loopK_) ? tailK_ : baseK_;
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(j & 0x1);
            if constexpr (TRANS_A) {
                // A为[k, m]行优先, 第j轮k分块位于第j * baseK_行, m分块为列偏移(由调度器计算)
                CopyInA(aGlobal[j * baseK_ * m_], ubLocal_[ubOffsetA[j & 0x1]]);
            } else {
                CopyInA(aGlobal[j * baseK_], ubLocal_[ubOffsetA[j & 0x1]]);
            }
            if constexpr (TRANS_B) {
                // B为[n, k]行优先, 第j轮k分块为行内偏移, 原生搬入staging后由Process转pass转成[K, N]
                CopyInB(bGlobal[j * baseK_], ubLocal_[ubOffsetB[j & 0x1]]);
            } else {
                // B为(k, n)行优先, 第j轮k分块位于第j * baseK_行
                CopyInB(bGlobal[j * baseK_ * n_], ubLocal_[ubOffsetB[j & 0x1]]);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(j & 0x1);
            if (loopK_ == 1U && j == 0U) {
                // 单k组快路径: CopyOut源为CPing, 需等上一tile的CopyOut读完CPing;
                // 置于CopyIn之后使MTE2搬入与上一tile CopyOut(MTE3)并行, 残余暴露仅为两者时差
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0x0);
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(j & 0x1);
            // 微指令完成(tailM, currentK) * (currentK, tailN) -> (tailM, tailN), 累加到C[j&1]
            Process(ubOffsetA[j & 0x1], ubOffsetB[j & 0x1], ubOffsetC[j & 0x1]);
            // A矩阵和B矩阵使用完毕，可以搬新的进来了
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(j & 0x1);
        }
        if (loopK_ == 1U) {
            // 单k组: CPing即最终结果(含预填充的bias初值), 免Add与CPong
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0x0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0x0);
            CopyOut(cGlobal, ubLocal_[ubOffsetCPing]);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0x0);
        } else {
            // CPing(含bias初值) + CPong即最终结果, Add支持dst==src0原地累加
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0x0);
            AscendC::Add(ubLocal_[ubOffsetOut], ubLocal_[ubOffsetCPing], ubLocal_[ubOffsetCPong],
                         static_cast<int32_t>(baseM_ * baseN_));
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0x0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0x0);
            CopyOut(cGlobal, ubLocal_[ubOffsetOut]);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0x0);
        }
    }

private:
    constexpr static uint16_t DIMENSION_M = 0;
    constexpr static uint16_t DIMENSION_N = 1;
    constexpr static uint16_t DIMENSION_K = 2;
    // regbase大小256B, fp32一次只能做64个数
    constexpr static uint32_t FMA_VL_FP32 = 64;
    // m方向8行一组寄存器阻塞(MR=8)
    constexpr static uint32_t FMA_MR = 8;
    // NR=2寄存器分块, B/C行宽为2倍regbase宽度128
    constexpr static uint32_t FMA_BLOCK_N = FMA_VL_FP32 * 2;
    // 宽n路径(MR=4 x NS动态): baseN=256(4个64宽regbase子块), nSub=ceil(tailN/64)裁剪发射,
    // NS为编译期模板参数(1~4, Process标量流switch分发, VF体内免运行时分支)
    constexpr static uint32_t FMA_SUB_N = FMA_VL_FP32;
    constexpr static uint32_t FMA_BASE_N_WIDE = FMA_VL_FP32 * 4;
    constexpr static uint32_t FMA_MR_WIDE = 4;
    constexpr static uint64_t ALIGN_NUM = 8;
    // transB staging行距(元素数): 72 = bank错开(288B行距, 128B bank相位错开32B,
    // 转置pass gather冲突64路->16路); 约束: >= baseK且%8 == 0, B slot 32KB->36KB(UB预算168.5KB内)
    constexpr static uint32_t FMA_BSTRIDE = 72;
    // transB转置pass gather lane索引表: 2寄存器x64 lane = 128项uint32(元素粒度)
    constexpr static uint32_t FMA_IDX_ELEMS = FMA_VL_FP32 * 2;
    // strided 2D DataCopyPad单批行数上限分块(staging按n方向128行分批搬入)
    constexpr static uint32_t FMA_COPY_ROWS = 32;
    AscendC::LocalTensor<float> ubLocal_{AscendC::TPosition::VECIN, 0, AscendC::TOTAL_UB_SIZE};
};
} // namespace Block
} // namespace Gemm
} // namespace Cmct
