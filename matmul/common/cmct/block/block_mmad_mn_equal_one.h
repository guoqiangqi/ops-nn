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
 * \file block_mmad_mn_equal_one.h
 * \brief
 */

#ifndef MATMUL_BLOCK_BLOCK_MN_EQUAL_ONE_H
#define MATMUL_BLOCK_BLOCK_MN_EQUAL_ONE_H
#include "./block_mmad.h"
#include "../utils/layout_utils.h"
#include "../utils/tuple_utils.h"
#include "../policy/dispatch_policy.h"
#include "adv_api/reduce/reduce.h"

namespace Cmct {
namespace Gemm {
namespace Block {
template <class L1TileShape_, class L0TileShape_, class AType_, class BType_, class CType_, class BiasType_,
          class TileCopy_>
class BlockMmad<MatmulMNEqualOne<>, L1TileShape_, L0TileShape_, AType_, BType_, CType_, BiasType_, TileCopy_> {
public:
    using AType = AType_;
    using BType = BType_;
    using CType = CType_;
    using A_T = typename AType::T;
    using B_T = typename BType::T;
    using C_T = typename CType::T;
    using TupleShape = AscendC::Shape<int64_t, int64_t, int64_t, int64_t>;
    uint64_t m_;
    uint64_t n_;
    uint64_t k_;
    bool transA_{false};
    bool transB_{false};

    __aicore__ inline BlockMmad()
    {

    }

    __aicore__ inline ~BlockMmad()
    {

    }

public:
    __aicore__ inline void Init(const TupleShape& shape)
    {
        m_ = Get<DIMENSION_M>(shape);
        n_ = Get<DIMENSION_N>(shape);
        k_ = Get<DIMENSION_K>(shape);
    }

    __aicore__ inline void CopyInA(const AscendC::GlobalTensor<float>& aGlobal, const AscendC::LocalTensor<float>& aubLocal)
    {
        AscendC::DataCopyPadExtParams<float> copyPadParams{false, 0, 0, 0};
        // m = 1 或者 m != 1但是A未转置 都是搬一行
        if (m_ == 1 || !transA_) {
            AscendC::DataCopyExtParams copyParams{1, static_cast<uint32_t>(k_ * sizeof(float)), 0, 0, 0};
            AscendC::DataCopyPad(aubLocal, aGlobal, copyParams, copyPadParams);
        } else {
            uint32_t srcStride = static_cast<uint32_t>((m_ - 1) * static_cast<uint32_t>(sizeof(float)));
            AscendC::DataCopyExtParams copyParams{static_cast<uint16_t>(k_), static_cast<uint32_t>(sizeof(float)), srcStride, 0, 0};
            AscendC::DataCopyPad(aubLocal, aGlobal, copyParams, copyPadParams);
        }
    }

    __aicore__ inline void CopyInB(const AscendC::GlobalTensor<float>& bGlobal, const AscendC::LocalTensor<float>& bubLocal)
    {
        AscendC::DataCopyPadExtParams<float> copyPadParams{false, 0, 0, 0};
        // n = 1 或者 n != 1但是B转置 都是搬一行(n=1时一列但是顺序排布，不需要跳读)
        if (n_ == 1 || transB_) {
            AscendC::DataCopyExtParams copyParams{1, static_cast<uint32_t>(k_ * sizeof(float)), 0, 0, 0};
            AscendC::DataCopyPad(bubLocal, bGlobal, copyParams, copyPadParams);
        } else {
            uint32_t srcStride = static_cast<uint32_t>((n_ - 1) * static_cast<uint32_t>(sizeof(float)));
            AscendC::DataCopyExtParams copyParams{static_cast<uint16_t>(k_), static_cast<uint32_t>(sizeof(float)), srcStride, 0, 0};
            AscendC::DataCopyPad(bubLocal, bGlobal, copyParams, copyPadParams);
        }
    }

    __aicore__ inline void AivProcess(uint64_t ubOffsetA, uint64_t ubOffsetB, uint64_t ubOffsetC, uint64_t ubOffsetOut)
    {
        AscendC::LocalTensor<float> aubLocal = ubLocal_[ubOffsetA];
        AscendC::LocalTensor<float> bubLocal = ubLocal_[ubOffsetB];
        AscendC::LocalTensor<float> cubLocal = ubLocal_[ubOffsetC];
        AscendC::LocalTensor<float> outLocal = ubLocal_[ubOffsetOut];
        int32_t calCount = static_cast<int32_t>(k_);
        AscendC::Mul(cubLocal, aubLocal, bubLocal, calCount);
        constexpr bool isReuse = true;
        uint32_t shape[] = {1, static_cast<uint32_t>(k_)};
        AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, isReuse>(outLocal, cubLocal, shape, true);
    }

    __aicore__ inline void CopyOut(const AscendC::GlobalTensor<float>& cGlobal, const AscendC::LocalTensor<float>& cubLocal,
                                   const uint64_t tailMain)
    {
        uint32_t blockLen = static_cast<uint32_t>(tailMain * sizeof(float));
        AscendC::DataCopyExtParams copyParams{1, blockLen, 0, 0, 0};
        AscendC::DataCopyPad(cGlobal, cubLocal, copyParams);
    }

    __aicore__ inline void operator()(const AscendC::GlobalTensor<float>& cGlobal,
                                      const AscendC::GlobalTensor<float>& aGlobal,
                                      const AscendC::GlobalTensor<float>& bGlobal,
                                      const uint64_t tailMain)
    {
        // todo : n=1场景 非对齐 PINGPONG
        uint64_t ubOffsetAPing = 0;
        CopyInA(aGlobal, ubLocal_[ubOffsetAPing]);
        uint64_t ubOffsetBPing = k_ + ubOffsetAPing;
        uint64_t ubOffsetCPing = k_ + ubOffsetBPing;
        uint64_t ubOffsetOutPing = k_ + ubOffsetCPing;
        for (uint64_t i = 0; i < tailMain; ++i) {
            CopyInB(bGlobal[i], ubLocal_[ubOffsetBPing]);
            AivProcess(ubOffsetAPing, ubOffsetBPing, ubOffsetCPing, ubOffsetOutPing+i);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0x0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0x0);
        CopyOut(cGlobal, ubLocal_[ubOffsetOutPing], tailMain);
    }

private:
    constexpr static uint16_t DIMENSION_M = 0;
    constexpr static uint16_t DIMENSION_N = 1;
    constexpr static uint16_t DIMENSION_K = 2;
    AscendC::LocalTensor<float> ubLocal_{AscendC::TPosition::VECIN, 0, AscendC::TOTAL_UB_SIZE};
};
} // namespace Block
} // namespace Gemm
} // namespace Cmct
#endif
