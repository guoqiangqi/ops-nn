/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms of conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_linear_cross_entropy_loss_grad.cpp
 * \brief fused_linear_cross_entropy_loss_grad A5（DAV_3510/arch35）kernel 入口。
 *
 * 单一 kernel 入口、内部三段编排（DESIGN.md §2 架构总基线）：
 *   高性能模式（MODE=highPerf，迭代一主线）：Vector 更新链 → U 物化 GM workspace → 段间全参与屏障
 *     → dgrad/wgrad 双 GEMM（省显存 prologue 编译期裁剪）。
 *   省显存模式（MODE=memSave，迭代二启用）：fwdGemm prologue → softmax 重建 → 同上公共链。
 *
 * 编排形态：KERNEL_TYPE_MIX_AIC_1_1（1 AIC + 1 AIV 成组）；AIV 跑 Vector 段、AIC 经
 * AscendC::Matmul 跑 GEMM 段；段2→段3 之间一次 SyncAll<false>（AIC+AIV 全参与屏障，P-3 定稿）。
 *
 * 边界短路（DESIGN.md §3.5）：
 *   - H==0：两输出均无元素，直接 return；
 *   - BT==0：inputGradOut [0,H] 空；weightGradOut [V,H] 为对 0 行求和 → 全 0（AIV 协作分块清零），
 *     GEMM/Vector 段全部跳过；
 *   - BT 非 8 倍数：targetMask 仅读前 BT 个 bit（LSB-first，尾部 padding bit 不参与计算）。
 *
 * dtype 感知：per-bin 编译宏 DTYPE_INPUT / DTYPE_MASKED_TARGET（asc_opc 按 binary.json 签名下发），
 * 与 TPL 模板维度 T_IN/T_IDX 并存；TilingKey 分发仅用 ASCENDC_TPL 机制（编译期 if constexpr），
 * 全文禁用废弃宏 TILING_KEY_IS / BEGIN_TILING_DATA_DEF。
 */

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "flceg_tiling_key.h"
#include "flceg_tiling_data.h"
#include "flceg_stage_vector.h"
#include "flceg_stage_gemm.h"

using namespace AscendC;

namespace {

constexpr uint32_t FLCEG_ZERO_BUF_BYTES = 4096;  // BT=0 清零路径 UB 零块（32B 对齐）

// BT=0 短路：weightGradOut [V,H] 全 0 直写（对 0 行求和的数学结果，spec boundary 首条）
template <typename TIn>
__aicore__ inline void FlcegZeroWeightGradOut(const FlcegTilingData *__restrict tilingData, TPipe *pipe,
    GM_ADDR weightGradOut)
{
    const uint32_t blockDim = tilingData->blockDim;
    const int64_t totalBytes = tilingData->v * tilingData->h * static_cast<int64_t>(sizeof(TIn));
    const int64_t byteStart = static_cast<int64_t>(GetBlockIdx()) * totalBytes / blockDim;
    const int64_t byteEnd = static_cast<int64_t>(GetBlockIdx() + 1) * totalBytes / blockDim;
    if (byteEnd <= byteStart) {
        return;
    }
    GlobalTensor<TIn> wgradGm;
    wgradGm.SetGlobalBuffer(reinterpret_cast<__gm__ TIn *>(weightGradOut));
    TBuf<> zeroBuf;
    pipe->InitBuffer(zeroBuf, FLCEG_ZERO_BUF_BYTES);
    LocalTensor<TIn> zeroUb = zeroBuf.GetWithOffset<TIn>(FLCEG_ZERO_BUF_BYTES / sizeof(TIn), 0);
    Duplicate(zeroUb, static_cast<TIn>(0), FLCEG_ZERO_BUF_BYTES / sizeof(TIn));
    for (int64_t off = byteStart; off < byteEnd;) {
        const uint32_t chunkBytes =
            static_cast<uint32_t>(byteEnd - off) >= FLCEG_ZERO_BUF_BYTES ? FLCEG_ZERO_BUF_BYTES
                                                                          : static_cast<uint32_t>(byteEnd - off);
        DataCopyExtParams zeroParams{1, chunkBytes, 0, 0, 0};
        DataCopyPad(wgradGm[(off) / static_cast<int64_t>(sizeof(TIn))], zeroUb, zeroParams);
        off += chunkBytes;
    }
    PipeBarrier<PIPE_ALL>();
}

}  // namespace

// 模板参数顺序与 FLCEG_TPL_KEY_DECL 声明顺序一致（T_IDX → T_IN → MODE；仓先例 transpose_batch_mat_mul 同款）
template <uint64_t T_IDX, uint64_t T_IN, uint64_t MODE>
__global__ __aicore__ void fused_linear_cross_entropy_loss_grad(
    GM_ADDR grad, GM_ADDR input, GM_ADDR weight, GM_ADDR targetMask, GM_ADDR maskedTarget,
    GM_ADDR logitsMaxOptional, GM_ADDR sumExpLogitsOptional, GM_ADDR softmaxOptional, GM_ADDR inputGradOut,
    GM_ADDR weightGradOut, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);  // 设备核配比 AIC:AIV=1:2（POC 实测 aic=32/aiv=64；
                                                        // 对齐仓内 950 MIX 先例 conv3d_v2 的 1_2 形态）
    REGISTER_TILING_DEFAULT(FlcegTilingData);
    GET_TILING_DATA(tilingData, tiling);
    TPipe pipe;
    __gm__ uint8_t *userWorkspace = GetUserWorkspace(workspace);

    // ── 边界短路 ──
    if (tilingData.h == 0) {
        return;  // inputGradOut [BT,0] / weightGradOut [V,0]：均无元素
    }
    if (tilingData.bt == 0) {
        if ASCEND_IS_AIV {
            FlcegZeroWeightGradOut<DTYPE_INPUT>(&tilingData, &pipe, weightGradOut);
        }
        return;  // inputGradOut [0,H] 空；GEMM/Vector 段跳过
    }

    if constexpr (MODE == FLCEG_MODE_HIGH_PERF) {
        // ── KFC 注册（P-1 定稿：3510 AscendC::Matmul 的 MIX 编程模型）──
        // AIC 分区：REGIST 宏内启动 KfcServer 服务循环并 return（此后 AIC 不再执行用户代码）；
        // AIV 分区：建立 KfcCommClient 后继续执行（GEMM 调用经 client 转发至配对 AIC）。
        flceg::FlcegGemmStage<DTYPE_INPUT> gemmStage;
        gemmStage.Init(&tilingData, userWorkspace, input, weight, inputGradOut, weightGradOut);
        REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), gemmStage.dgradMm_, &tilingData.dgradT,
            gemmStage.wgradMm_, &tilingData.wgradT);

        // ── AIV 诊断心跳（P-1 调试用，后续移除）：探针字段 [0]magic [1]UB 大小 [2]AIV 核号
        //    [3]taskRation；置于 REGIST 之后、vecStage.Init 之前（区分分区未发射 vs 核内早期中止）──
        if ASCEND_IS_AIV {
            if (tilingData.bt > 0) {
                TBuf<> hbBuf;
                pipe.InitBuffer(hbBuf, 64);
                LocalTensor<uint32_t> hb = hbBuf.GetWithOffset<uint32_t>(16, 0);
                hb.SetValue(0, 0xC0DEC0DEu);
                hb.SetValue(1, static_cast<uint32_t>(GetRuntimeUBSize()));
                hb.SetValue(2, static_cast<uint32_t>(GetBlockIdx()));
                hb.SetValue(3, static_cast<uint32_t>(GetTaskRation()));
                GlobalTensor<uint32_t> uTail;
                uTail.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(userWorkspace));
                const int64_t tailOff = (static_cast<int64_t>(tilingData.bt) * tilingData.v * 2 - 64) / 4;
                DataCopyExtParams hbParams{1, 64, 0, 0, 0};
                DataCopyPad(uTail[tailOff], hb, hbParams);
                PipeBarrier<PIPE_ALL>();
            }
        }
        // ── 段2：Vector 更新链（AIV）——P 直通 softmaxOptional，U 物化 GM workspace ──
        if ASCEND_IS_AIV {
            flceg::FlcegVectorStage<DTYPE_INPUT, DTYPE_MASKED_TARGET> vecStage;
            vecStage.Init(&tilingData, &pipe, softmaxOptional, grad, targetMask, maskedTarget, userWorkspace);
            vecStage.ProcessHighPerf();
        }
        // ── 段2→段3 屏障：U 全量物化完成后、段3 读 U 前。KFC 模型下 AIC 已在服务循环内，
        //    故取 AIV-only 屏障（SyncAll 默认 isAIVOnly=true）；AIV 侧 tile 级 outQue DeQue
        //    已保证自身 MTE3 排空（P-3 定稿）──
        SyncAll();
        // ── 段3：双反向 GEMM（AIV client 驱动）——dgrad=U·weight(K=V)、wgrad=U^T·input(K=BT) ──
        if ASCEND_IS_AIV {
            gemmStage.ProcessDualGemm();
        }
    } else {
        // MODE == FLCEG_MODE_MEM_SAVE：省显存模式（fwdGemm prologue + softmax 重建链），迭代二启用
        return;
    }
}
