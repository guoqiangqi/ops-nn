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
    AscendC::LocalTensor<DataTypeIn> fusionUbLocal_{ // 共享 UB：前半段存 cube 的 C 结果，尾部用于暂存 x3。
        AscendC::TPosition::VECIN, 0, AscendC::TOTAL_UB_SIZE / sizeof(DataTypeIn)};
    FusionOp fusionOp_;
    uint64_t m_{0};
    uint64_t n_{0};

    __aicore__ inline void Init(Params const& params, const TupleShape& problemShape)
    {
        outputGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ DataTypeOut*>(params.cGmAddr)); // 最终 y 仍然写回 GM。
        m_ = Get<MNK_M>(problemShape); // 缓存 M，用于计算 merged batch 在 UB 中的行映射。
        n_ = Get<MNK_N>(problemShape); // 缓存 N，用于计算 GM 偏移和 UB 行 stride。
        fusionOp_.Init(params.fusionParams); // 初始化 add/mul 融合所需的 x3 源信息。
    }

    // 决定当前 AIV subblock 消费 UB 中的哪些行。
    __aicore__ inline FusionRange GetFusionRange(int64_t batchRows) const
    {
        if ((AscendC::GetSubBlockIdx() & 0x1) != 0) { // Fixpipe 只写 subBlock0 的 UB，因此 subBlock1 不能读取这块数据。
            return {0, 0}; // 关闭 subBlock1 的消费，避免读取未写入的 UB 数据。
        }
        return {0, batchRows * static_cast<int64_t>(m_)}; // subBlock0 处理 UB 中存放的全部 merged 行。
    }

    __aicore__ inline void ApplyAndCopyOut(
        AscendC::LocalTensor<DataTypeIn> yLocal, AscendC::LocalTensor<DataTypeIn> x3Local, int64_t curCount,
        int64_t curRows, int64_t curOffset, uint32_t dstStride)
    {
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0); // 确保 x3 的 MTE2 搬运在 vector 计算前可见。
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0); // 等待 x3 数据进入 UB。
        fusionOp_.Apply(yLocal, x3Local, yLocal, curCount); // 在 UB 中对 C 结果原地执行 add/mul。
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0); // vector 结果已经准备好写回 GM。
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0); // 等待 vector 完成后再由 MTE3 写最终 y。
        AscendC::DataCopyExtParams outParams{ // 将 UB 中按 N 对齐的行拷回 GM 中紧凑的 N 行。
            static_cast<uint16_t>(curRows), static_cast<uint32_t>(n_ * sizeof(DataTypeIn)), dstStride, 0, 0};
        AscendC::DataCopyPad<DataTypeOut>(outputGlobal_[curOffset], yLocal, outParams); // 最终输出写到 y 的 GM。
    }

    // 计算 C 结果占用后，剩余 UB 还能暂存多少行 x3。
    __aicore__ inline int64_t GetStageRowsFromUb(int64_t resultRows, int64_t& nAlign) const
    {
        int64_t alignUnit = static_cast<int64_t>(AscendC::AuxGetC0Size<DataTypeIn>()); // x3 和 C 行使用相同的 UB 对齐粒度。
        if (alignUnit <= 0) {
            return 0;
        }
        nAlign = Align(static_cast<uint64_t>(n_), static_cast<uint64_t>(alignUnit)); // Fixpipe 和 vector 共同使用的对齐后行宽。
        if (nAlign <= 0 || resultRows <= 0) {
            return 0;
        }
        int64_t ubElems = AscendC::TOTAL_UB_SIZE / sizeof(DataTypeIn); // UB 总容量，单位是数据元素个数。
        int64_t resultElems = resultRows * nAlign; // cube C 结果已经占用的 UB 空间。
        int64_t stageElems = ubElems - resultElems; // 剩余可用于 x3 暂存的 UB 空间。
        if (stageElems <= 0) {
            return 0;
        }
        return AscendC::Std::min(stageElems / nAlign, static_cast<int64_t>(UINT16_MAX)); // 将剩余空间换算成行数，并限制在 DataCopy block count 范围内。
    }

    // 将 UB buffer 暴露给 AIC，使 Fixpipe 可以把 C 写进去。
    __aicore__ inline auto GetTensor()
    {
        return fusionUbLocal_; // kernel 将这个 LocalTensor 作为 C 输出传给 blockMmadOp。
    }

    // 直接从 UB 消费 cube C，融合 x3 后再把最终 y 写回 GM。
    __aicore__ inline void RunFromUb(int64_t offsetC, int64_t batchRows)
    {
        FusionRange range = GetFusionRange(batchRows); // 计算当前 subblock 有效处理的行范围。
        int64_t rowCountAll = batchRows * m_; // 当前分片中 Fixpipe 写入的 C 总行数。
        if (range.rowCount <= 0 || rowCountAll <= 0) {
            return;
        }
        int64_t nAlign = 0; // 由 GetStageRowsFromUb 填充，作为 UB 行 stride 使用。
        int64_t stageRows = GetStageRowsFromUb(rowCountAll, nAlign); // 每轮 vector 循环可暂存的 x3 行数。
        ASCENDC_ASSERT(stageRows > 0, {
            KERNEL_LOG(KERNEL_EORROR, "Unsupport mergebatch fusion UB size %ld, %ld, %ld!",
                       static_cast<int64_t>(AscendC::TOTAL_UB_SIZE / sizeof(DataTypeIn)), rowCountAll, nAlign);
        });
        if (stageRows <= 0) {
            return;
        }

        AscendC::LocalTensor<DataTypeIn> x3Local = fusionUbLocal_[rowCountAll * nAlign]; // 将 x3 暂存区放在 C 结果区域之后。
        uint32_t dstStride = static_cast<uint32_t>((nAlign - n_) * sizeof(DataTypeIn) / UB_ALIGN_SIZE); // 写回 GM 时跳过 UB 行尾 padding。
        int64_t offset = offsetC + range.rowBegin * n_; // 当前 subblock 行范围对应的 GM 起始偏移。
        for (int64_t rowOffset = 0; rowOffset < range.rowCount; rowOffset += stageRows) { // 按 x3 暂存容量分批处理行。
            int64_t curRows = AscendC::Std::min(stageRows, range.rowCount - rowOffset); // 当前批次的行数，兼容尾块。
            int64_t curOffset = offset + rowOffset * n_; // 当前暂存行对应的 GM 输出/x3 偏移。
            int64_t localRowOffset = range.rowBegin + rowOffset; // 当前暂存行对应的 UB C 行偏移。
            AscendC::LocalTensor<DataTypeIn> yLocal = fusionUbLocal_[localRowOffset * nAlign]; // 直接指向 UB 中的 C 结果。
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0); // 确保上一轮输出搬运不会与本轮 x3 输入搬运冲突。
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0); // 在加载 x3 到 UB 前做同步。
            fusionOp_.CopyX3(x3Local, curRows, curOffset, localRowOffset, nAlign, static_cast<int64_t>(n_)); // 将 x3 行加载到暂存区。
            ApplyAndCopyOut(yLocal, x3Local, curRows * nAlign, curRows, curOffset, dstStride); // 将 C 与 x3 融合，并把最终行写回 GM。
        }
    }

};

} // namespace Block
} // namespace Gemm
} // namespace Cmct
