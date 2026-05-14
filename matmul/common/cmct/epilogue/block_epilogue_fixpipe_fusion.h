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
 * \file block_epilogue_fixpipe_fusion.h
 * \brief BlockEpilogue for fixpipe path with FusionOp (Add/Mul).
 *        After fixpipe writes matmul result to UB, this epilogue reads x3 from GM,
 *        does Add/Mul in UB, then writes result to GM.
 *        Interface is compatible with BlockEpilogueFixpipe.
 */

#pragma once
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif
#include "fusion/default_fusion_op.h"
#include "fusion/fusion_add.h"
#include "fusion/fusion_mul.h"
#include "../utils/common_utils.h"
#include "../utils/status_utils.h"
namespace Cmct {
namespace Gemm {
namespace Block {

template <
    typename L0TileShape_, typename DataTypeOut_, typename DataTypeIn_, typename DispatchPolicy_,
    typename FusionOp_>
class BlockEpilogueFixpipeFusion {
public:
    using FusionParams = typename FusionOp_::Params;

    __aicore__ inline BlockEpilogueFixpipeFusion()
    {}

    struct Arguments {
        GM_ADDR outGmAddr{nullptr};
        typename FusionOp_::Arguments fusionArgs{};
    };

    struct Params {
        GM_ADDR outGmAddr{nullptr};
        FusionParams fusionParams{};
    };

    using DataTypeOut = DataTypeOut_;
    using DataTypeIn = DataTypeIn_;
    using FusionOp = FusionOp_;
    using DispatchPolicy = DispatchPolicy_;

    static constexpr uint16_t ZERO_FLAG = 0;
    static constexpr int64_t l0M = GetIntegralConstant<MNK_M, L0TileShape_>();
    static constexpr int64_t l0N = GetIntegralConstant<MNK_N, L0TileShape_>();
    // block shape: mL1, nL1, k, batch, mL0, nL0
    using BlockShape = Shape<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>;
    using ProblemShape = Shape<int64_t, int64_t, int64_t, int64_t>;

    // input ub tensor and output global tensor
    AscendC::LocalTensor<DataTypeIn> ubLocal_{AscendC::TPosition::VECIN, 0, AscendC::TOTAL_UB_SIZE};
    AscendC::LocalTensor<DataTypeIn> ubLocalTmp_;
    AscendC::GlobalTensor<DataTypeOut> outputGlobal_;
    AscendC::GlobalTensor<DataTypeIn> x3Global_;

    // attribute
    ProblemShape problemShape_;

    __aicore__ inline void Init(Params const &params, ProblemShape &problemShape)
    {
        outputGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ DataTypeOut *>(params.outGmAddr));
        x3Global_.SetGlobalBuffer(reinterpret_cast<__gm__ DataTypeIn *>(params.fusionParams.inputGmAddr));
        problemShape_ = problemShape;
        ASCENDC_ASSERT(sizeof(DataTypeIn) >= sizeof(DataTypeOut),
            { KERNEL_LOG(KERNEL_EORROR, "Unsupport dtype size %zu, %zu!", sizeof(DataTypeIn), sizeof(DataTypeOut)); });
    }

    __aicore__ inline void Run(BlockShape const &blockShape, int64_t dstOffset, bool splitM)
    {
        int64_t blockShapeM = Get<MNK_M0>(blockShape);
        int64_t halfBlockShapeM = Cmct::Gemm::CeilDiv(blockShapeM, AscendC::GetTaskRation());
        if (splitM) {
            blockShapeM = (static_cast<uint64_t>(blockShapeM) & 1UL) > 0UL
                              ? (halfBlockShapeM - AscendC::GetSubBlockIdx())
                              : halfBlockShapeM;
        }
        int64_t blockShapeN = Get<MNK_N0>(blockShape);
        int64_t N = Get<MNK_N>(problemShape_);
        // Fixpipe writes matmul result to UB in compact layout (srcStride=0)
        int64_t dataCount = blockShapeM * blockShapeN;
        if (dataCount <= 0) {
            return;
        }
        // GM offset: SubBlock 1 needs extra offset
        int64_t offset = dstOffset + halfBlockShapeM * N * (AscendC::GetSubBlockIdx() & 0x1);

        // UB layout: [matmul result: dataCount] [x3: dataCount] [output: dataCount]
        AscendC::LocalTensor<DataTypeIn> x3Local = ubLocalTmp_[dataCount];
        AscendC::LocalTensor<DataTypeIn> outLocal = ubLocalTmp_[dataCount * 2];

        // Step 1: Read x3 from GM to UB (compact layout)
        AscendC::DataCopyExtParams x3CopyParams{
            static_cast<uint16_t>(blockShapeM),
            static_cast<uint32_t>(blockShapeN * sizeof(DataTypeIn)),
            static_cast<uint32_t>((N - blockShapeN) * sizeof(DataTypeIn)),
            0,
            0};
        AscendC::DataCopyPadExtParams<DataTypeIn> padParams{false, 0, 0, 0};
        AscendC::DataCopyPad(x3Local, x3Global_[offset], x3CopyParams, padParams);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ZERO_FLAG);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ZERO_FLAG);

        // Step 2: Add or Mul (result to separate output buffer)
        if constexpr (AscendC::IsSameType<FusionOp_, FusionAdd<DataTypeOut_, DataTypeIn_>>::value) {
            AscendC::Add(outLocal, ubLocalTmp_, x3Local, dataCount);
        } else {
            AscendC::Mul(outLocal, ubLocalTmp_, x3Local, dataCount);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ZERO_FLAG);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ZERO_FLAG);

        // Step 3: Write output to GM (compact in UB, stride in GM)
        AscendC::DataCopyExtParams outCopyParams{
            static_cast<uint16_t>(blockShapeM),
            static_cast<uint32_t>(blockShapeN * sizeof(DataTypeOut)),
            0,
            static_cast<uint32_t>((N - blockShapeN) * sizeof(DataTypeOut)),
            0};
        AscendC::DataCopyPad<DataTypeOut>(outputGlobal_[offset], outLocal, outCopyParams);
    }

    __aicore__ inline auto GetTensor(uint64_t uBPingPong)
    {
        // GetTensor from ub — same layout as BlockEpilogueFixpipe
        int64_t ubOffset = (uBPingPong * AscendC::TOTAL_UB_SIZE / sizeof(DataTypeOut)) >> 1;
        ubLocalTmp_ = ubLocal_[ubOffset];
        return ubLocalTmp_;
    }

    __aicore__ inline void operator()(BlockShape const &blockShape, int64_t dstOffset = 0, bool splitM = false)
    {
        Run(blockShape, dstOffset, splitM);
        return;
    }

    __host_aicore__ static Status CanImplement(Arguments const &args)
    {
        if (l0M * l0N * sizeof(DataTypeIn_) > TOTAL_UB_SIZE) {
            return Status::l1L0ErrorExceedsLimit;
        }
        return Status::success;
    }
};
} // namespace Block
} // namespace Gemm
} // namespace Cmct
#endif // BLOCK_EPILOGUE_FIXPIPE_FUSION_H
