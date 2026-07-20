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
 * \file block_epilogue_mergebatch.h
 * \brief MergeBatch epilogue for fused Add/Mul.
 */

#pragma once
#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif
#include "../utils/common_utils.h"
#include "../utils/tuple_utils.h"
#include "fusion/merge_batch_fusion.h"

namespace Cmct {
namespace Gemm {
namespace Block {

template <typename DataTypeOut_, typename DataTypeIn_, typename FusionOp_>
class BlockEpilogueMergeBatch {
public:
    using DataTypeOut = DataTypeOut_;
    using DataTypeIn = DataTypeIn_;
    using FusionOp = FusionOp_;
    using FusionParams = typename FusionOp::Params;
    using TupleShape = Shape<int64_t, int64_t, int64_t, int64_t>;

    struct Arguments {
        GM_ADDR cGmAddr{nullptr};
        typename FusionOp::Arguments fusionArgs{};
    };

    struct Params {
        GM_ADDR cGmAddr{nullptr};
        FusionParams fusionParams{};
    };

    struct FusionRange {
        int64_t rowBegin{0};
        int64_t rowCount{0};
    };

    AscendC::GlobalTensor<DataTypeOut> outputGlobal_;
    AscendC::LocalTensor<DataTypeIn> fusionUbLocal_{AscendC::TPosition::VECIN, 0,
                                                    AscendC::TOTAL_UB_SIZE / sizeof(DataTypeIn)};
    FusionOp fusionOp_;
    uint64_t m_{0};
    uint64_t n_{0};

    __aicore__ inline void Init(Params const& params, const TupleShape& problemShape)
    {
        outputGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ DataTypeOut*>(params.cGmAddr));
        m_ = Get<MNK_M>(problemShape);
        n_ = Get<MNK_N>(problemShape);
        fusionOp_.Init(params.fusionParams);
    }

    __aicore__ inline FusionRange GetFusionRange(int64_t batchRows) const
    {
        int64_t taskRation = static_cast<int64_t>(AscendC::GetTaskRation());
        if (batchRows <= 0 || taskRation <= 0) {
            return {0, 0};
        }
        int64_t rowsPerSubBlock = CeilDiv(static_cast<int64_t>(m_), taskRation);
        int64_t rowBegin = rowsPerSubBlock * static_cast<int64_t>(AscendC::GetSubBlockIdx());
        int64_t rowCount = static_cast<int64_t>(m_) > rowBegin ?
                               AscendC::Std::min(rowsPerSubBlock, static_cast<int64_t>(m_) - rowBegin) :
                               0;
        return {rowBegin, rowCount};
    }

    __aicore__ inline void ApplyAndCopyOut(AscendC::LocalTensor<DataTypeIn> yLocal,
                                           AscendC::LocalTensor<DataTypeIn> x3Local, int64_t curCount, int64_t curRows,
                                           int64_t curOffset, uint32_t dstStride)
    {
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        fusionOp_.Apply(yLocal, x3Local, yLocal, curCount);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopyExtParams outParams{static_cast<uint16_t>(curRows),
                                             static_cast<uint32_t>(n_ * sizeof(DataTypeIn)), dstStride, 0, 0};
        AscendC::DataCopyPad<DataTypeOut>(outputGlobal_[curOffset], yLocal, outParams);
    }

    __aicore__ inline int64_t GetStageRowsFromUb(int64_t resultRows, int64_t& nAlign) const
    {
        nAlign = Align(static_cast<uint64_t>(n_), static_cast<uint64_t>(AscendC::BLOCK_CUBE));
        if (nAlign <= 0 || resultRows <= 0) {
            return 0;
        }
        int64_t ubElems = AscendC::TOTAL_UB_SIZE / sizeof(DataTypeIn);
        int64_t resultElems = resultRows * nAlign;
        int64_t stageElems = ubElems - resultElems;
        int64_t taskRation = static_cast<int64_t>(AscendC::GetTaskRation());
        if (stageElems <= 0 || nAlign <= 0 || taskRation <= 0) {
            return 0;
        }
        int64_t stageRows = Cmct::Gemm::FloorDiv(stageElems, nAlign * taskRation);
        return AscendC::Std::min(stageRows, static_cast<int64_t>(UINT16_MAX));
    }

    __aicore__ inline auto GetTensor() { return fusionUbLocal_; }

    __aicore__ inline void RunFromUb(int64_t offsetC, int64_t batchRows)
    {
        FusionRange range = GetFusionRange(batchRows);
        int64_t rowCountAll = batchRows * m_;
        if (range.rowCount <= 0 || rowCountAll <= 0) {
            return;
        }
        int64_t nAlign = 0;
        int64_t stageRows = GetStageRowsFromUb(rowCountAll, nAlign);
        ASCENDC_ASSERT(stageRows > 0, {
            KERNEL_LOG(KERNEL_EORROR, "Unsupport mergebatch fusion UB size %ld, %ld, %ld!",
                       static_cast<int64_t>(AscendC::TOTAL_UB_SIZE / sizeof(DataTypeIn)), rowCountAll, nAlign);
        });
        if (stageRows <= 0) {
            return;
        }

        int64_t x3Offset = rowCountAll * nAlign + static_cast<int64_t>(AscendC::GetSubBlockIdx()) * stageRows * nAlign;
        AscendC::LocalTensor<DataTypeIn> x3Local = fusionUbLocal_[x3Offset];
        uint32_t dstStride = static_cast<uint32_t>((nAlign - n_) * sizeof(DataTypeIn) / UB_ALIGN_SIZE);
        for (int64_t batchOffset = 0; batchOffset < batchRows; ++batchOffset) {
            int64_t localBatchRowOffset = batchOffset * static_cast<int64_t>(m_);
            int64_t fusionBatchRowOffset = localBatchRowOffset + range.rowBegin;
            for (int64_t rowOffset = 0; rowOffset < range.rowCount; rowOffset += stageRows) {
                int64_t curRows = AscendC::Std::min(stageRows, range.rowCount - rowOffset);
                int64_t fusionRowOffset = fusionBatchRowOffset + rowOffset;
                int64_t curOffset = offsetC + fusionRowOffset * n_;
                AscendC::LocalTensor<DataTypeIn> yLocal = fusionUbLocal_[(localBatchRowOffset + rowOffset) * nAlign];
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
                fusionOp_.CopyX3(x3Local, curRows, curOffset, fusionRowOffset, nAlign, static_cast<int64_t>(n_));
                ApplyAndCopyOut(yLocal, x3Local, curRows * nAlign, curRows, curOffset, dstStride);
            }
        }
    }
};

} // namespace Block
} // namespace Gemm
} // namespace Cmct
