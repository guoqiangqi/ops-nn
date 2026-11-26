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
 * \file block_mmad_hadamard_dynamic_quant_v3.h
 * \brief HadamardDynamicQuantV3 block mmad：
 *        1) 支持单tile沿N合并多个Hadamard块（nL1 = nGroup*K）；
 *        2) LoadTile/ComputeTile 两段式，支持跨tile的A预取（MTE2与cube重叠）；
 *        3) 组内三级流水：MTE1(g+1) / MMAD(g) / FIX(g-1) 重叠。
 */

#ifndef MATMUL_BLOCK_BLOCK_MMAD_HADAMARD_DYNAMIC_QUANT_V3_H
#define MATMUL_BLOCK_BLOCK_MMAD_HADAMARD_DYNAMIC_QUANT_V3_H
#include "cmct/block/block_mmad.h"
#include "cmct/utils/common_utils.h"
#include "cmct/utils/layout_utils.h"
#include "cmct/utils/tuple_utils.h"
#include "cmct/policy/dispatch_policy.h"

namespace Cmct {
namespace Gemm {
namespace Block {
template <class AType_, class BType_, class CType_, class BiasType_>
class BlockMmadHadamardDynamicQuantV3 {
public:
    using L0cType = float;
    using AType = AType_;
    using BType = BType_;
    using CType = CType_;
    using BiasType = BiasType_;
    using A_T = typename AType::T;
    using B_T = typename BType::T;
    using C_T = typename CType::T;
    using Bias_T = typename BiasType::T;
    using TupleShape = AscendC::Shape<int64_t, int64_t, int64_t, int64_t>;
    using TupleL1L0Shape = AscendC::Shape<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>;
    uint64_t m_{1};
    uint64_t n_{1};
    uint64_t k_{1};
    uint64_t b_{1};
    uint64_t orgKa_{1};
    uint64_t mL1_{1};
    uint64_t nL1_{1};
    uint64_t kL1_{1};
    uint64_t baseM_{16};
    uint64_t baseN_{16};
    uint64_t baseK_{16};
    uint64_t subBlockId_{0};
    uint16_t curSubBlockId_{0};
    bool bResident_{false}; // B常驻L0B（nGroup<=2时可用）
    constexpr static uint64_t BUFFER_NUM = 2;
    constexpr static uint64_t HALF_L0_SIZE = L0A_SIZE / BUFFER_NUM / sizeof(A_T);
    constexpr static uint64_t HALF_L0C_SIZE = AscendC::TOTAL_L0C_SIZE / BUFFER_NUM / sizeof(L0cType);
    constexpr static int32_t C0_SIZE = AscendC::AuxGetC0Size<typename AType::T>();

    __aicore__ inline BlockMmadHadamardDynamicQuantV3()
    {
        if ASCEND_IS_AIC {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(ZERO_FLAG);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(FIRST_FLAG);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(ZERO_FLAG);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(FIRST_FLAG);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(SIXTH_FLAG);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(SEVENTH_FLAG);
        }
    }

    __aicore__ inline ~BlockMmadHadamardDynamicQuantV3()
    {
        if ASCEND_IS_AIC {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ZERO_FLAG);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(FIRST_FLAG);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(ZERO_FLAG);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(FIRST_FLAG);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(SIXTH_FLAG);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(SEVENTH_FLAG);
        }
    }

public:
    __aicore__ inline void SetBResident(bool v) { bResident_ = v; }

    __aicore__ inline void Init(const TupleShape& shape, const TupleShape& tileL1, const TupleShape& tileL0)
    {
        m_ = Get<MKN_M>(shape);
        n_ = Get<MKN_N>(shape);
        k_ = Get<MKN_K>(shape);
        b_ = Get<MKN_B>(shape);
        orgKa_ = b_ * k_;
        mL1_ = Get<MKN_M>(tileL1);
        nL1_ = Get<MKN_N>(tileL1);
        kL1_ = Get<MKN_K>(tileL1);
        baseM_ = Get<MKN_M>(tileL0);
        baseN_ = Get<MKN_N>(tileL0);
        baseK_ = Get<MKN_K>(tileL0);
        subBlockId_ = 0;
        aL1OneBuffer_ = Cmct::Gemm::Align(mL1_, AscendC::BLOCK_CUBE) * Cmct::Gemm::Align(nL1_, AscendC::BLOCK_CUBE);
        bL1OneBuffer_ = Cmct::Gemm::Align(kL1_, AscendC::BLOCK_CUBE) * Cmct::Gemm::Align(kL1_, AscendC::BLOCK_CUBE);
    }

    __aicore__ inline void CopyInA1(const AscendC::GlobalTensor<A_T>& aGlobal,
                                    const AscendC::LocalTensor<A_T>& al1Local, uint64_t curML1, uint64_t curKL1,
                                    uint64_t srcDValue)
    {
        AscendC::Nd2NzParams nd2nzParams;
        nd2nzParams.ndNum = 1;
        uint64_t nDim = curML1;
        uint64_t dDim = curKL1;
        nd2nzParams.nValue = nDim;
        nd2nzParams.dValue = dDim;
        nd2nzParams.srcNdMatrixStride = 1;
        nd2nzParams.srcDValue = srcDValue;
        nd2nzParams.dstNzC0Stride = Cmct::Gemm::Align(nDim, AscendC::BLOCK_CUBE);
        nd2nzParams.dstNzNStride = 1;
        nd2nzParams.dstNzMatrixStride = nd2nzParams.dstNzC0Stride * Cmct::Gemm::Align(dDim, AscendC::BLOCK_CUBE);
        AscendC::DataCopy(al1Local, aGlobal, nd2nzParams);
    }

    __aicore__ inline void CopyInB1(const AscendC::GlobalTensor<B_T>& rotGlobal,
                                    const AscendC::LocalTensor<B_T>& bl1Local, uint64_t curNL1, uint64_t curKL1)
    {
        if constexpr (BType::format == CubeFormat::NZ) {
            // GM数据已是Nz分形布局，与L1目标布局一致，直接连续搬移即可
            AscendC::DataCopy(bl1Local, rotGlobal, static_cast<uint32_t>(curNL1 * curKL1));
            return;
        }
        AscendC::Nd2NzParams nd2nzParams;
        nd2nzParams.ndNum = 1;
        uint64_t nDim = curKL1;
        uint64_t dDim = curNL1;
        nd2nzParams.nValue = nDim;
        nd2nzParams.dValue = dDim;
        nd2nzParams.srcNdMatrixStride = 1;
        nd2nzParams.srcDValue = k_;
        nd2nzParams.dstNzC0Stride = Cmct::Gemm::Align(nDim, AscendC::BLOCK_CUBE);
        nd2nzParams.dstNzNStride = 1;
        nd2nzParams.dstNzMatrixStride = 1;
        AscendC::DataCopy(bl1Local, rotGlobal, nd2nzParams);
    }

    __aicore__ inline void CopyInA2(const AscendC::LocalTensor<A_T>& a2Local, const AscendC::LocalTensor<A_T>& al1Local,
                                    uint64_t curML1, uint64_t mL0, uint64_t kL0, uint64_t kStartPos)
    {
        AscendC::LoadData2DParamsV2 loadDataParams;
        loadDataParams.mStartPosition = 0;
        loadDataParams.kStartPosition = kStartPos;
        loadDataParams.mStep = Cmct::Gemm::CeilDiv(mL0, AscendC::BLOCK_CUBE);
        loadDataParams.kStep = Cmct::Gemm::CeilDiv(kL0, AscendC::BLOCK_CUBE);
        loadDataParams.srcStride = Cmct::Gemm::CeilDiv(curML1, AscendC::BLOCK_CUBE);
        loadDataParams.dstStride = loadDataParams.mStep;
        loadDataParams.ifTranspose = false;
        AscendC::LoadData<A_T>(a2Local, al1Local, loadDataParams);
    }

    __aicore__ inline void CopyInB2(const AscendC::LocalTensor<B_T>& b2Local, const AscendC::LocalTensor<B_T>& bl1Local,
                                    uint64_t curKL1, uint64_t nL0, uint64_t kL0)
    {
        AscendC::LoadData2DParamsV2 loadDataParams;
        loadDataParams.mStartPosition = 0;
        loadDataParams.kStartPosition = 0;
        loadDataParams.mStep = Cmct::Gemm::CeilDiv(kL0, AscendC::BLOCK_CUBE);
        loadDataParams.kStep = Cmct::Gemm::CeilDiv(nL0, AscendC::BLOCK_CUBE);
        loadDataParams.srcStride = Cmct::Gemm::CeilDiv(curKL1, AscendC::BLOCK_CUBE);
        loadDataParams.dstStride = loadDataParams.kStep;
        loadDataParams.ifTranspose = true;
        AscendC::LoadData(b2Local, bl1Local, loadDataParams);
    }

    __aicore__ inline void CopyOut(const AscendC::LocalTensor<C_T>& dstLocal,
                                   const AscendC::LocalTensor<L0cType>& c1Local, uint64_t baseM, uint64_t baseN,
                                   uint64_t ubOffset, uint64_t tileN)
    {
        AscendC::FixpipeParamsArch3510<AscendC::CO2Layout::ROW_MAJOR> fixpipeParams;
        uint64_t c0 = AscendC::BLOCK_CUBE;
        fixpipeParams.nSize = Cmct::Gemm::Align(baseN, c0);
        fixpipeParams.mSize = baseM;
        fixpipeParams.srcStride = Cmct::Gemm::Align(baseM, AscendC::BLOCK_CUBE);
        fixpipeParams.dstStride = tileN; // 宽UB tile的行跨度
        fixpipeParams.quantPre = QuantMode_t::F322BF16;
        fixpipeParams.dualDstCtl = 0;
        fixpipeParams.unitFlag = 0;
        fixpipeParams.subBlockId = curSubBlockId_;
        fixpipeParams.params.ndNum = 1;
        fixpipeParams.params.srcNdStride = baseM * Cmct::Gemm::Align(baseN, c0) / AscendC::BLOCK_CUBE;
        fixpipeParams.params.dstNdStride = baseM * tileN;
        AscendC::Fixpipe<C_T, L0cType, AscendC::Impl::CFG_ROW_MAJOR_UB>(dstLocal[ubOffset], c1Local, fixpipeParams);
    }

    // 阶段1：发起本tile的GM->L1装载（A整块 + 首轮Hadamard），不等待装载完成，
    // 这样下一个tile的MTE2可以与当前tile的cube/epilogue并行。
    __aicore__ inline void LoadTile(uint64_t bufIdx, AscendC::GlobalTensor<A_T> aGlobal,
                                    AscendC::GlobalTensor<B_T> rotGlobal, TupleL1L0Shape tileShape, bool loadB)
    {
        uint64_t curML1 = Get<MNK_M>(tileShape);
        uint64_t curNL1 = Get<MNK_N>(tileShape); // 宽tile的N（= nGroup*K）
        uint64_t curKL1 = Get<MNK_K>(tileShape); // 单次mmad的K
        uint64_t nGroup = (curKL1 == 0) ? 1 : (curNL1 + curKL1 - 1) / curKL1;
        bool wide = (nGroup > 1);

        uint64_t l1pp = bufIdx & 0x1;
        uint64_t al1Offset = l1pp * aL1OneBuffer_;
        // 宽模式：B按Hadamard块分区、固定不pingpong，首轮一次性装载后整个kernel复用
        uint64_t bl1Offset = aL1OneBuffer_ * NUM_TWO;
        if (!wide && b_ > 1) {
            bl1Offset += l1pp * bL1OneBuffer_;
        }

        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1pp);
        CopyInA1(aGlobal, l1Local_[al1Offset], curML1, curNL1, orgKa_);
        if (loadB || (!wide && b_ > 1)) {
            for (uint64_t g = 0; g < nGroup; ++g) {
                CopyInB1(rotGlobal[g * curKL1 * curKL1], l1Local_[bl1Offset + g * bL1OneBuffer_], curKL1, curKL1);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1pp);
    }

    // 阶段2：等待本tile的A落到L1后，执行nGroup组 cube+fixpipe（组内三级流水），并释放L1 A buffer。
    template <typename T>
    __aicore__ inline void ComputeTile(T cTensor, uint64_t bufIdx, TupleL1L0Shape tileShape, bool firstTile)
    {
        uint64_t curML1 = Get<MNK_M>(tileShape);
        uint64_t curNL1 = Get<MNK_N>(tileShape);
        uint64_t curKL1 = Get<MNK_K>(tileShape);
        uint64_t curNL0 = Get<MNK_N0>(tileShape);
        uint64_t nGroup = (curKL1 == 0) ? 1 : (curNL1 + curKL1 - 1) / curKL1;
        // 同一tile的所有Hadamard块必须写入同一个AIV子核的UB，subBlockId每个tile只切换一次
        curSubBlockId_ = (subBlockId_++) & 0x1;

        uint64_t l1pp = bufIdx & 0x1;
        uint64_t al1Offset = l1pp * aL1OneBuffer_;
        bool wide = (nGroup > 1);
        uint64_t bl1Offset = aL1OneBuffer_ * NUM_TWO;
        if (!wide && b_ > 1) {
            bl1Offset += l1pp * bL1OneBuffer_;
        }

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1pp);

        const uint64_t baseSlot = l0PingPong_;
        {
            // 预取第0组
            uint64_t slot0 = baseSlot & 0x1;
            uint64_t flag0 = slot0 + SIXTH_FLAG;
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(static_cast<uint16_t>(flag0));
            CopyInA2(l0aLocal_[HALF_L0_SIZE * slot0], l1Local_[al1Offset], curML1, curML1, curKL1, 0);
            if (firstTile || !bResident_) {
                // B常驻模式下只在首tile把Hadamard装进L0B，后续tile不再从L1重复读
                uint64_t bSlot0 = bResident_ ? 0 : slot0;
                CopyInB2(l0bLocal_[HALF_L0_SIZE * bSlot0], l1Local_[bl1Offset], curKL1, curNL0, curKL1);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<uint16_t>(flag0));
        }
        for (uint64_t g = 0; g < nGroup; ++g) {
            uint64_t curSlot = (baseSlot + g) & 0x1;
            uint64_t curFlag = curSlot + SIXTH_FLAG;

            // (1) 发起本组MMAD：等本组L1->L0完成、L0C半区空闲
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<uint16_t>(curFlag));
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(curSlot);
            AscendC::MmadParams mmadParams;
            mmadParams.m = curML1;
            mmadParams.n = curNL0;
            mmadParams.k = curKL1;
            mmadParams.disableGemv = true;
            mmadParams.unitFlag = 0;
            mmadParams.cmatrixInitVal = true;
            uint64_t bL0Slot = bResident_ ? (g & 0x1) : curSlot;
            Mmad(mmadParams, curSlot * HALF_L0C_SIZE, HALF_L0_SIZE * curSlot, HALF_L0_SIZE * bL0Slot);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(static_cast<uint16_t>(curFlag));
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(curSlot);

            // (2) 预取下一组的A2/B2：与本组MMAD并行执行
            if (g + 1 < nGroup) {
                uint64_t nxtSlot = (baseSlot + g + 1) & 0x1;
                uint64_t nxtFlag = nxtSlot + SIXTH_FLAG;
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(static_cast<uint16_t>(nxtFlag));
                CopyInA2(l0aLocal_[HALF_L0_SIZE * nxtSlot], l1Local_[al1Offset], curML1, curML1, curKL1,
                         Cmct::Gemm::CeilDiv((g + 1) * curKL1, C0_SIZE));
                if (firstTile || !bResident_) {
                    uint64_t bSlotNext = bResident_ ? ((g + 1) & 0x1) : nxtSlot;
                    CopyInB2(l0bLocal_[HALF_L0_SIZE * bSlotNext], l1Local_[bl1Offset + (g + 1) * bL1OneBuffer_],
                             curKL1, curNL0, curKL1);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<uint16_t>(nxtFlag));
            } else {
                // 最后一个Hadamard块的L1读已全部发起，释放L1 A buffer
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1pp);
            }

            // (3) 输出上一组：与本组MMAD并行执行
            if (g >= 1) {
                uint64_t prevSlot = (baseSlot + g - 1) & 0x1;
                AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(prevSlot);
                CopyOut(cTensor, c1Local_[prevSlot * HALF_L0C_SIZE], curML1, curNL0, (g - 1) * curNL0, curNL1);
                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(prevSlot);
            }
        }
        {
            // 输出最后一组
            uint64_t lastSlot = (baseSlot + nGroup - 1) & 0x1;
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(lastSlot);
            CopyOut(cTensor, c1Local_[lastSlot * HALF_L0C_SIZE], curML1, curNL0, (nGroup - 1) * curNL0, curNL1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(lastSlot);
        }
        l0PingPong_ = baseSlot + nGroup;
    }

private:
    __aicore__ inline void Mmad(AscendC::MmadParams& mmadParams, uint64_t l0cOffset, uint64_t l0aOffset,
                                uint64_t l0bOffset)
    {
        mmadParams.cmatrixSource = false;
        AscendC::Mmad(c1Local_[l0cOffset], l0aLocal_[l0aOffset], l0bLocal_[l0bOffset], mmadParams);
    }

private:
    constexpr static uint16_t MKN_M = 0;
    constexpr static uint16_t MKN_N = 1;
    constexpr static uint16_t MKN_K = 2;
    constexpr static uint16_t MKN_B = 3;
    constexpr static uint16_t MKN_M0 = 4;
    constexpr static uint16_t MKN_N0 = 5;
    constexpr static uint16_t ZERO_FLAG = 0;
    constexpr static uint16_t FIRST_FLAG = 1;
    constexpr static uint16_t SIXTH_FLAG = 6;
    constexpr static uint16_t SEVENTH_FLAG = 7;
    constexpr static uint16_t NUM_TWO = 2;
    uint64_t aL1OneBuffer_ = 0;
    uint64_t bL1OneBuffer_ = 0;
    uint64_t l0PingPong_ = 0;
    AscendC::LocalTensor<A_T> l0aLocal_{AscendC::TPosition::A2, 0, L0A_SIZE};
    AscendC::LocalTensor<B_T> l0bLocal_{AscendC::TPosition::B2, 0, L0B_SIZE};
    AscendC::LocalTensor<L0cType> c1Local_{AscendC::TPosition::CO1, 0, AscendC::TOTAL_L0C_SIZE};
    AscendC::LocalTensor<A_T> l1Local_{AscendC::TPosition::A1, 0, AscendC::TOTAL_L1_SIZE};
};
} // namespace Block
} // namespace Gemm
} // namespace Cmct
#endif
