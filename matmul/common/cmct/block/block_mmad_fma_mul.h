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
 * \brief fp32高精度模式vector FMA矩阵乘: C[i][j:j+128] = bias[j] + A*B, regbase大小256B, fp32一次处理64个数;
 *        支持A/B转置输入: transA为A tile原生[K,baseM]取向驻留 + VF广播装载编译期步长交换(零开销);
 *        transB为CopyIn阶段两步直转(staging原生[N,K]取向搬入 + DataCopyGather转置pass -> BT[K,baseN]),
 *        VF计算体对全布局统一为NN形态(B恒行连续装载), 4布局每k步发射槽逐指令相同;
 *        bias经首k组C寄存器初值装载(免UB预清零/预填充): 首组装载bias行写CPing, 次组清零写CPong,
 *        其余k组乒乓接力UB装载, 末尾Add得最终结果; 单k组CPing即结果直接CopyOut;
 *        baseN由tiling固定为2倍regbase宽度128(NR=2寄存器分块行宽), B/C的UB行宽即FMA_BLOCK_N, 全掩码, 地址由指针偏移计算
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
        // bias行接在UB布局末尾(偏移公式与operator()一致); 无bias时Init清零一次, 跨tile复用
        // (FmaVf首组寄存器初值恒为装载bias行, 无bias即装载零行, 数值等价于清零)
        if constexpr (TRANS_B) {
            InitTranspose();
            ubOffsetBias_ = ubOffsetIdx_ + FMA_IDX_ELEMS;
        } else {
            const uint64_t bTileElems = baseK_ * baseN_;
            ubOffsetBias_ = baseM_ * baseK_ * 2 + bTileElems * 2 + baseM_ * baseN_ * 3;
        }
        if (!hasBias_) {
            AscendC::Duplicate<float>(ubLocal_[ubOffsetBias_], 0, static_cast<int32_t>(FMA_BLOCK_N));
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

    // 搬入bias列向量[n]的[nBase, nBase+tailN)段 -> UB 128宽单行, 尾部补零至128
    // (bias与转置布局无关, 仅与C列对应); 每tile按自身n段搬一次, 同tile的k组经FmaVf首组复用
    __aicore__ inline void CopyInBias(const AscendC::GlobalTensor<float>& biasGlobal,
                                      const AscendC::LocalTensor<float>& biasLocal)
    {
        uint8_t rightPadding = static_cast<uint8_t>(FMA_BLOCK_N - tailN_);
        AscendC::DataCopyPadExtParams<float> copyPadParams{true, 0, rightPadding, 0.0f};
        AscendC::DataCopyExtParams copyParams{1, static_cast<uint32_t>(tailN_ * sizeof(float)), 0, 0, 0};
        AscendC::DataCopyPad(biasLocal, biasGlobal, copyParams, copyPadParams);
    }

    // C[i][j:j+128] += A[i][k] * B[k][j:j+128], regbase 256B, fp32一次64个数;
    // MR=8行 x NR=2寄存器分块: 每行C占2个寄存器, B行一次加载供8行复用,
    // 每k步2条B行装载 + 8条A广播装载(DIST_BRC_B32) + 16条MulAddDst = 26发射槽;
    // transA: A tile原生[K, baseM]取向驻留, 广播装载编译期步长交换(addr(m,k) = m*aMStride + k*aKStride,
    //         NN:(aStride,1) / TN:(1,aStride)), 指令数与发射槽和NN逐指令相同(零开销);
    // B恒为[K,N]取向(transB转置已在Process转pass完成), 行装载恒为行连续LoadDist, 全布局统一NN形态;
    // baseN由tiling固定为2倍regbase宽度128, B/C的UB行宽即FMA_BLOCK_N, 无需n方向分块循环;
    // C寄存器初值三段化(免UB预清零): 首k组装载bias行(无bias为零行, C=Ab+bias的bias源, 仅列方向
    // 与m无关)写CPing, 次k组清零写CPong, 其余k组从UB加载已累积的C(乒乓接力);
    // 单k组时CPing即最终结果, 调用方免Add直接CopyOut(CPing)
    template <bool TRANS_A>
    static __simd_vf__ inline void FmaVf(__ubuf__ float* cubPtr, __ubuf__ float* aubPtr, __ubuf__ float* bubPtr,
                                         __ubuf__ float* biasPtr, uint64_t mAub, uint64_t kBub, uint64_t aStride,
                                         bool firstGroup, bool secondGroup)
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
            if (firstGroup) {
                // 首k组: C寄存器初值 = bias行两半(无bias为零行), 偶数寄存器取前64列, 奇数取后64列
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorC0,
                                                                                 biasPtr + 0U * FMA_VL_FP32);
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorC1,
                                                                                 biasPtr + 1U * FMA_VL_FP32);
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorC2,
                                                                                 biasPtr + 0U * FMA_VL_FP32);
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorC3,
                                                                                 biasPtr + 1U * FMA_VL_FP32);
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorC4,
                                                                                 biasPtr + 0U * FMA_VL_FP32);
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorC5,
                                                                                 biasPtr + 1U * FMA_VL_FP32);
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorC6,
                                                                                 biasPtr + 0U * FMA_VL_FP32);
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorC7,
                                                                                 biasPtr + 1U * FMA_VL_FP32);
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorC8,
                                                                                 biasPtr + 0U * FMA_VL_FP32);
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorC9,
                                                                                 biasPtr + 1U * FMA_VL_FP32);
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorC10,
                                                                                 biasPtr + 0U * FMA_VL_FP32);
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorC11,
                                                                                 biasPtr + 1U * FMA_VL_FP32);
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorC12,
                                                                                 biasPtr + 0U * FMA_VL_FP32);
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorC13,
                                                                                 biasPtr + 1U * FMA_VL_FP32);
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorC14,
                                                                                 biasPtr + 0U * FMA_VL_FP32);
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorC15,
                                                                                 biasPtr + 1U * FMA_VL_FP32);
            } else if (secondGroup) {
                // 次k组: C寄存器清零(CPing已含bias初值, CPong从零累加)
                AscendC::Reg::Duplicate<float, AscendC::Reg::MaskMergeMode::ZEROING, float>(regTensorC0, 0.0f, pregAll);
                AscendC::Reg::Duplicate<float, AscendC::Reg::MaskMergeMode::ZEROING, float>(regTensorC1, 0.0f, pregAll);
                AscendC::Reg::Duplicate<float, AscendC::Reg::MaskMergeMode::ZEROING, float>(regTensorC2, 0.0f, pregAll);
                AscendC::Reg::Duplicate<float, AscendC::Reg::MaskMergeMode::ZEROING, float>(regTensorC3, 0.0f, pregAll);
                AscendC::Reg::Duplicate<float, AscendC::Reg::MaskMergeMode::ZEROING, float>(regTensorC4, 0.0f, pregAll);
                AscendC::Reg::Duplicate<float, AscendC::Reg::MaskMergeMode::ZEROING, float>(regTensorC5, 0.0f, pregAll);
                AscendC::Reg::Duplicate<float, AscendC::Reg::MaskMergeMode::ZEROING, float>(regTensorC6, 0.0f, pregAll);
                AscendC::Reg::Duplicate<float, AscendC::Reg::MaskMergeMode::ZEROING, float>(regTensorC7, 0.0f, pregAll);
                AscendC::Reg::Duplicate<float, AscendC::Reg::MaskMergeMode::ZEROING, float>(regTensorC8, 0.0f, pregAll);
                AscendC::Reg::Duplicate<float, AscendC::Reg::MaskMergeMode::ZEROING, float>(regTensorC9, 0.0f, pregAll);
                AscendC::Reg::Duplicate<float, AscendC::Reg::MaskMergeMode::ZEROING, float>(regTensorC10, 0.0f,
                                                                                            pregAll);
                AscendC::Reg::Duplicate<float, AscendC::Reg::MaskMergeMode::ZEROING, float>(regTensorC11, 0.0f,
                                                                                            pregAll);
                AscendC::Reg::Duplicate<float, AscendC::Reg::MaskMergeMode::ZEROING, float>(regTensorC12, 0.0f,
                                                                                            pregAll);
                AscendC::Reg::Duplicate<float, AscendC::Reg::MaskMergeMode::ZEROING, float>(regTensorC13, 0.0f,
                                                                                            pregAll);
                AscendC::Reg::Duplicate<float, AscendC::Reg::MaskMergeMode::ZEROING, float>(regTensorC14, 0.0f,
                                                                                            pregAll);
                AscendC::Reg::Duplicate<float, AscendC::Reg::MaskMergeMode::ZEROING, float>(regTensorC15, 0.0f,
                                                                                            pregAll);
            } else {
                // 其余k组: 从UB加载已累积的C(乒乓接力)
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
            }
            for (uint16_t kIdx = 0; kIdx < static_cast<uint16_t>(kBub); ++kIdx) {
                // 将B[k][j:j+128]前后两半搬到regTensorB0/B1
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorB0,
                                                                                 bubPtr + kIdx * FMA_BLOCK_N);
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(
                    regTensorB1, bubPtr + kIdx * FMA_BLOCK_N + FMA_VL_FP32);
                // load将A[i][k]扩充搬进regTensorA, 广播到64个lane, 步长按TRANS_A编译期交换
                const uint32_t aBase = static_cast<uint32_t>(mIdx) * aMStride + static_cast<uint32_t>(kIdx) * aKStride;
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(regTensorA0,
                                                                                    aubPtr + aBase + 0U * aMStride);
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(regTensorA1,
                                                                                    aubPtr + aBase + 1U * aMStride);
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(regTensorA2,
                                                                                    aubPtr + aBase + 2U * aMStride);
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(regTensorA3,
                                                                                    aubPtr + aBase + 3U * aMStride);
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(regTensorA4,
                                                                                    aubPtr + aBase + 4U * aMStride);
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(regTensorA5,
                                                                                    aubPtr + aBase + 5U * aMStride);
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(regTensorA6,
                                                                                    aubPtr + aBase + 6U * aMStride);
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(regTensorA7,
                                                                                    aubPtr + aBase + 7U * aMStride);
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
        // m方向尾部不足8行, 逐行计算
        for (; mIdx < mNum; ++mIdx) {
            if (firstGroup) {
                // 首k组: C寄存器初值 = bias行两半(无bias为零行)
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorC0,
                                                                                 biasPtr + 0U * FMA_VL_FP32);
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorC1,
                                                                                 biasPtr + 1U * FMA_VL_FP32);
            } else if (secondGroup) {
                // 次k组: C寄存器清零
                AscendC::Reg::Duplicate<float, AscendC::Reg::MaskMergeMode::ZEROING, float>(regTensorC0, 0.0f, pregAll);
                AscendC::Reg::Duplicate<float, AscendC::Reg::MaskMergeMode::ZEROING, float>(regTensorC1, 0.0f, pregAll);
            } else {
                // 其余k组: 从UB加载已累积的C
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorC0,
                                                                                 cubPtr + mIdx * FMA_BLOCK_N);
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(
                    regTensorC1, cubPtr + mIdx * FMA_BLOCK_N + FMA_VL_FP32);
            }
            for (uint16_t kIdx = 0; kIdx < static_cast<uint16_t>(kBub); ++kIdx) {
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(regTensorB0,
                                                                                 bubPtr + kIdx * FMA_BLOCK_N);
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(
                    regTensorB1, bubPtr + kIdx * FMA_BLOCK_N + FMA_VL_FP32);
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(
                    regTensorA0,
                    aubPtr + static_cast<uint32_t>(mIdx) * aMStride + static_cast<uint32_t>(kIdx) * aKStride);
                AscendC::Reg::MulAddDst(regTensorC0, regTensorA0, regTensorB0, pregAll);
                AscendC::Reg::MulAddDst(regTensorC1, regTensorA0, regTensorB1, pregAll);
            }
            AscendC::Reg::DataCopy<float>(cubPtr + mIdx * FMA_BLOCK_N, regTensorC0, pregAll);
            AscendC::Reg::DataCopy<float>(cubPtr + mIdx * FMA_BLOCK_N + FMA_VL_FP32, regTensorC1, pregAll);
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

    // 寄存体内核调度(VF体内无类成员访问, 分支在编译期消除):
    //   transB=0: B已是[K,N]取向, 直接FmaVf(100% NN路径);
    //   transB=1: 先转置pass(TransposeTileVf: staging列收集 -> BT[K,N])再FmaVf读BT,
    //             连续VF_CALL硬件保序: pass写BT先于FmaVf读BT, 无需显式同步;
    // C乒乓接力, 首组寄存器初值为bias行, 次组清零, 其余UB装载(见FmaVf)
    __aicore__ inline void Process(uint64_t ubOffsetA, uint64_t ubOffsetB, uint64_t ubOffsetC, bool firstGroup,
                                   bool secondGroup)
    {
        AscendC::LocalTensor<float> aubLocal = ubLocal_[ubOffsetA];
        AscendC::LocalTensor<float> bubLocal = ubLocal_[ubOffsetB];
        AscendC::LocalTensor<float> cubLocal = ubLocal_[ubOffsetC];
        __ubuf__ float* cubPtr = (__ubuf__ float*)cubLocal.GetPhyAddr();
        __ubuf__ float* bubPtr = (__ubuf__ float*)bubLocal.GetPhyAddr();
        __ubuf__ float* aubPtr = (__ubuf__ float*)aubLocal.GetPhyAddr();
        __ubuf__ float* biasPtr = (__ubuf__ float*)ubLocal_[ubOffsetBias_].GetPhyAddr();
        // A tile行距: NN为baseK, TN为baseM([K, baseM]原生取向)
        const uint64_t aStride = TRANS_A ? baseM_ : baseK_;
        if constexpr (TRANS_B) {
            __ubuf__ float* btPtr = (__ubuf__ float*)ubLocal_[ubOffsetBT_].GetPhyAddr();
            __ubuf__ uint32_t* idxPtr = (__ubuf__ uint32_t*)ubLocal_.ReinterpretCast<uint32_t>()[ubOffsetIdx_]
                                            .GetPhyAddr();
            AscendC::VF_CALL<TransposeTileVf>(btPtr, bubPtr, idxPtr, currentK_);
            AscendC::VF_CALL<FmaVf<TRANS_A>>(cubPtr, aubPtr, btPtr, biasPtr, tailM_, currentK_, aStride, firstGroup,
                                             secondGroup);
        } else {
            AscendC::VF_CALL<FmaVf<TRANS_A>>(cubPtr, aubPtr, bubPtr, biasPtr, tailM_, currentK_, aStride, firstGroup,
                                             secondGroup);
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

        // bias行准备: 有bias按本tile的n段搬入(MTE2, 与后续A/B搬入同队列保序), 无bias为Init预清零的零行;
        // C乒乓接力免UB预清零: 首组寄存器初值为bias行写CPing, 次组清零写CPong, 其余UB装载
        if (hasBias_) {
            CopyInBias(biasGlobal, ubLocal_[ubOffsetBias_]);
        }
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
            Process(ubOffsetA[j & 0x1], ubOffsetB[j & 0x1], ubOffsetC[j & 0x1], j == 0, j == 1);
            // A矩阵和B矩阵使用完毕，可以搬新的进来了
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(j & 0x1);
        }
        if (loopK_ == 1U) {
            // 单k组: CPing即最终结果(首组寄存器初值含bias), 免Add与CPong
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
