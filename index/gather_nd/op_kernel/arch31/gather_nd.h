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
 * \file gather_nd.h
 * \brief GatherNd 算子 kernel 类定义（arch30 架构）— ops-direct-invoke 移植（adapt）
 *
 * ==== PROVENANCE ====
 * source : kernel_direct/gather_nd_custom/gather_nd_custom.cpp
 *          (DIRECT_HANDOFF.json role kernel_implementation; class KernelGatherNd,
 *           lines 44-188)
 * sha256 : 3b9b6cb605ba7b68b76ee42c550f93ec672949840f476b18ce7a0b1883b2822a
 * mode   : adapt
 * diff summary (adapt only — compute body copied verbatim, no data-path/layout
 *            rewrite; see TilingContract.md §5 K0 row):
 *   - class KernelGatherNd -> NsGatherNd::GatherNd<D_T_X, BUFFER_MODE>
 *     (design/Interface.md「Kernel 入口契约」; template params declared but not
 *     consumed — byte-view kernel, TilingContract.md §1.1/§6).
 *   - direct 5-param Init(x, indices, y, tilingData, zeroBuf) -> registry
 *     Init(x, indices, y, workspace, tilingData): the direct 5th GM param
 *     zeroBuf (deviation D2) is carried by the registry workspace param
 *     (TilingContract.md §3.3 workspace zero-source slot, 32768 B, launch-side
 *     memset); zeroGm.SetGlobalBuffer(workspace).
 *   - xDims member widened uint32_t[8] -> uint64_t[8] (D3 fix, TilingContract.md
 *     §3.1); neg wrap and boundary check use an int64 intermediate
 *     (TilingContract.md §3.3: no int32/uint32 truncation before compare).
 *   - batch loop × intra-row chunk double-buffer MTE2→MTE3 byte copy, empty
 *     early return, UB budget guard, out-of-bound zero-fill from the zero
 *     source: unchanged.
 * tiling struct: op_kernel/arch30/gather_nd_tiling_data.h (172 B, shared with
 *   host implement-tiling; adapt of
 *   kernel_direct/gather_nd_custom/gather_nd_custom_tiling.h
 *   sha256 1d427482b1579d9236aaf2a568cca9c6224577887dcc8908e2a38c857478391a).
 */

#ifndef GATHER_ND_H
#define GATHER_ND_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "gather_nd_tiling_data.h"
#include "gather_nd_tiling_key.h"

namespace NsGatherNd {

using namespace AscendC;

// 事件 ID（3-方案设计.md §3.3）：EID_IDX=0、dataBuf[0]→EID_BUF0、dataBuf[1]→EID_BUF1。
// 不同 HardEvent 类型的事件数组相互独立，故 EID_IDX 与 EID_BUF0 同为 0 不冲突。
template <typename D_T_X, int BUFFER_MODE>
class GatherNd {
    // BUFFER_MODE 为 TPL 标记参数（TilingContract.md §1.2/§6）：唯一合法值 1（双缓冲），
    // SEL 组合固定 D_T_X=0（float32 占位，kernel 不消费）、BUFFER_MODE=1。采纳 kernel 只有
    // 双缓冲一种实现（TilingContract.md §1.1 buffer 模式行），故下方为固定双缓冲 ping-pong。
    static constexpr int32_t EID_IDX = 0;  // indices MTE2 -> 标量 GetValue
    static constexpr int32_t EID_BUF0 = 0; // dataBuf[0] MTE2_MTE3 / MTE3_MTE2
    static constexpr int32_t EID_BUF1 = 1; // dataBuf[1] MTE2_MTE3 / MTE3_MTE2
    static constexpr uint32_t MAX_RANK = 8;
    static constexpr uint32_t ALIGN_32B_ELEMS = 8; // 8 个 int32 = 32B

public:
    __aicore__ inline GatherNd() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR indices, GM_ADDR y, GM_ADDR workspace,
                                const GatherNdTilingData* tilingData)
    {
        this->tiling = tilingData;
        n = tilingData->N;
        rowBytes = tilingData->rowBytes; // A * elemSize；A==0 时 rowBytes==0
        k = tilingData->K;
        elemSize = tilingData->elemSize;
        chunkBytes = tilingData->chunkBytes;
        negIndexSupport = (tilingData->negIndexSupport != 0);
        for (uint32_t i = 0; i < MAX_RANK; ++i) {
            strides[i] = tilingData->strides[i];
            xDims[i] = tilingData->xDims[i];
        }
        uint32_t b = tilingData->batchRows; // B = min(N, 8192/K)；N==0 时为 0
        batchRows = (b == 0) ? 1u : b;

        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(x));
        idxGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(indices));
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(y));
        // D2 adapt：直调第 5 参 zeroBuf 的等价物迁入 registry workspace 形参
        // （TilingContract.md §3.3 workspace 零源 slot，chunkBytes=32768 B，launch 侧清零）。
        zeroGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(workspace));

        // idxBuf：B*K 个 int32，按 32B（8 个 int32）对齐；DataCopyPad GMToUB 会把尾块补齐至 32B。
        uint32_t idxElemsRaw = batchRows * k;
        idxElems = (idxElemsRaw + ALIGN_32B_ELEMS - 1u) / ALIGN_32B_ELEMS * ALIGN_32B_ELEMS;
        idxBytes = idxElems * static_cast<uint32_t>(sizeof(int32_t));
        ubBudget = idxBytes + 2u * chunkBytes;
    }

    __aicore__ inline void Process()
    {
        // 空输出（N==0 或 A==0，y 总字节 = N*rowBytes == 0）：kernel 早退，不写 y。
        if (n == 0 || rowBytes == 0) {
            return;
        }
        // UB 预算复核（禁止硬编码；GetRuntimeUBSize 在 DAV_3003 返回 TOTAL_UB_SIZE=118KB）。
        // 设计预算：idxBuf≤32KB + 2×chunkBytes(64KB) = 96KB < 118KB。
        const uint32_t ubSize = AscendC::GetRuntimeUBSize();
        if (ubSize != 0 && ubBudget > ubSize) {
            return;
        }

        AscendC::LocalMemAllocator<AscendC::Hardware::UB> ubAlloc;
        AscendC::LocalTensor<int32_t> idxBuf = ubAlloc.Alloc<int32_t>(idxElems);
        AscendC::LocalTensor<uint8_t> dataBuf0 = ubAlloc.Alloc<uint8_t>(chunkBytes);
        AscendC::LocalTensor<uint8_t> dataBuf1 = ubAlloc.Alloc<uint8_t>(chunkBytes);
        dataBufs[0] = dataBuf0;
        dataBufs[1] = dataBuf1;

        bool bufUsed[2] = {false, false};
        uint32_t bufIdx = 0;

        for (uint64_t n0 = 0; n0 < n; n0 += batchRows) {
            const uint64_t remain = n - n0;
            const uint32_t bRows = static_cast<uint32_t>(
                (remain < static_cast<uint64_t>(batchRows)) ? remain : static_cast<uint64_t>(batchRows));

            // ---- 批内 indices 整批搬入 UB（int32），供标量解码 ----
            const uint32_t idxBatchBytes = static_cast<uint32_t>(bRows * k) * static_cast<uint32_t>(sizeof(int32_t));
            AscendC::DataCopyExtParams idxParams{static_cast<uint16_t>(1), idxBatchBytes, 0u, 0u, 0u};
            AscendC::DataCopyPadExtParams<int32_t> idxPad;
            AscendC::DataCopyPad(idxBuf, idxGm[n0 * k], idxParams, idxPad);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EID_IDX);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EID_IDX);

            for (uint32_t i = 0; i < bRows; ++i) {
                const uint64_t rowN = n0 + i;
                uint64_t lin = 0;
                bool valid = true;
                for (uint32_t c = 0; c < k; ++c) {
                    // D3 修复（TilingContract.md §3.3）：边界判定与 norm 回绕以 int64 中间量进行，
                    // 禁止先 int32/uint32 截断再比较；索引契约仍为 int32。
                    int64_t v = static_cast<int64_t>(idxBuf.GetValue(i * k + c));
                    if (negIndexSupport && v < 0) {
                        v += static_cast<int64_t>(xDims[c]); // 单次回绕
                    }
                    if (v < 0 || v >= static_cast<int64_t>(xDims[c])) {
                        valid = false;
                        break;
                    }
                    lin += static_cast<uint64_t>(v) * strides[c];
                }

                const uint64_t srcRowOff = lin * rowBytes;
                const uint64_t dstRowOff = rowN * rowBytes;
                for (uint64_t cOff = 0; cOff < rowBytes; cOff += chunkBytes) {
                    const uint64_t chunkRemain = rowBytes - cOff;
                    const uint32_t chunkLen = static_cast<uint32_t>((chunkRemain < static_cast<uint64_t>(chunkBytes)) ?
                                                                        chunkRemain :
                                                                        static_cast<uint64_t>(chunkBytes));
                    const uint32_t b = bufIdx;
                    // 复用前先等上一次 MTE3 搬出完成（双缓冲跨 chunk/行安全）
                    if (bufUsed[b]) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(b);
                    }

                    if (valid) {
                        AscendC::DataCopyExtParams p{static_cast<uint16_t>(1), chunkLen, 0u, 0u, 0u};
                        AscendC::DataCopyPadExtParams<uint8_t> pad;
                        AscendC::DataCopyPad(dataBufs[b], xGm[srcRowOff + cOff], p, pad);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(b);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(b);
                    } else {
                        // 越界行写 0：从 host 提供的全 0 GM 缓冲区（workspace 零源 slot）经 MTE2
                        // 搬入 chunkLen 字节，与 valid 行同走 MTE2→MTE3 路径，规避 V/S→MTE3 在
                        // KirinX90 仿真的顺序缺陷（kernel_direct/5-debug-零填充排查记录.md §3）。
                        AscendC::DataCopyExtParams p{static_cast<uint16_t>(1), chunkLen, 0u, 0u, 0u};
                        AscendC::DataCopyPadExtParams<uint8_t> pad;
                        AscendC::DataCopyPad(dataBufs[b], zeroGm[0], p, pad);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(b);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(b);
                    }

                    AscendC::DataCopyExtParams po{static_cast<uint16_t>(1), chunkLen, 0u, 0u, 0u};
                    AscendC::DataCopyPad(yGm[dstRowOff + cOff], dataBufs[b], po);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(b);
                    bufUsed[b] = true;
                    bufIdx ^= 1u;
                }
            }
        }

        // F4 fix (KERNEL-11): the entry-side PipeBarrier<PIPE_ALL> (coarse
        // all-pipe barrier, rule-forbidden without scenario exemption) is
        // replaced by a fine-grained drain of the outstanding MTE3 copy-outs.
        // Double buffering leaves at most one un-waited SetFlag<MTE3_MTE2> per
        // used buffer (its last use); waiting each guarantees every UB->GM copy
        // has completed before the kernel returns. A buffer that was never used
        // was never SetFlag'd, so it must not be waited (WaitFlag without a
        // matching SetFlag would hang). The n==0/rowBytes==0 and UB-budget
        // early returns above precede this point, so reaching here implies at
        // least one chunk was issued.
        for (uint32_t b = 0u; b < 2u; ++b) {
            if (bufUsed[b]) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(b);
            }
        }
    }

private:
    const GatherNdTilingData* tiling;
    AscendC::GlobalTensor<uint8_t> xGm;
    AscendC::GlobalTensor<int32_t> idxGm;
    AscendC::GlobalTensor<uint8_t> yGm;
    AscendC::GlobalTensor<uint8_t> zeroGm;
    AscendC::LocalTensor<uint8_t> dataBufs[2];

    uint64_t n;
    uint64_t rowBytes;
    uint64_t strides[MAX_RANK];
    uint64_t xDims[MAX_RANK]; // D3 修复：uint32 -> uint64（TilingContract.md §3.1）
    uint32_t k;
    uint32_t elemSize;
    uint32_t chunkBytes;
    uint32_t batchRows;
    uint32_t idxElems;
    uint32_t idxBytes;
    uint32_t ubBudget;
    bool negIndexSupport;
};

} // namespace NsGatherNd
#endif // GATHER_ND_H
