/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms of conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You should not use this file compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT OF MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_linear_cross_entropy_loss_grad.cpp
 * \brief fused_linear_cross_entropy_loss_grad A5（DAV_3510/arch35）kernel 入口。
 *
 * 单一 kernel 入口、内部三段编排（DESIGN.md §2 架构总基线）：
 *   高性能模式（MODE=highPerf，迭代一主线）：Vector 更新链 → U 物化 GM workspace → 段间全参与屏障
 *     → dgrad/wgrad 双 GEMM（省显存 prologue 编译期裁剪）。
 *   省显存模式（MODE=memSave，迭代二）：fwdGemm prologue → softmax 重建 → 同上公共链。
 *     编排为 wave 级双缓冲（DESIGN §3.4/§3.5 在 KFC 约束下的落地形态，见下方编排说明）。
 *
 * 编排形态：KERNEL_TYPE_MIX_AIC_1_2（1 AIC + 2 AIV 成组，AIC:AIV=1:2）；AIC 经 AscendC::Matmul
 * KFC 服务循环承载全部 3 个 GEMM（fwd/dgrad/wgrad），AIV client 驱动请求 + 跑 Vector 段；
 * 段间屏障取 SyncAll()（AIV 全核，P-3 定稿；host 侧 tiling 成功路径已设
 * SetScheduleMode(BATCH_MODE_SCHEDULE)——TOPK-11 多 stream 死锁防护）。
 *
 * 省显存模式 wave 编排说明（迭代二）：
 *   - DESIGN §3.5 的 stripe 级 CrossCore flag 握手以"AIC 产出后 Set ready flag"为前提；KFC 模型下
 *     AIC 分区在 REGIST 宏内进 KfcServer 服务循环、无用户态代码，该形态不可实现；
 *   - 落地形态：logits 双缓冲槽（slot = stripe%2，2×[R,V] FP32，不物化全量 [BT,V] logits）按 wave
 *     推进——每 wave 产出 2 个 stripe（AIV client 轮转驱动 fwdGemm 块，IterateAll sync=true 保证
 *     逐请求 fixpipe 完成可见）→ SyncAll（槽全量就绪）→ Vector 消费两槽（softmax 重建 + U 物化）
 *     → SyncAll（消费完毕、槽可复用；末 wave 兼作段2→段3 屏障）；
 *   - wave 循环内 SyncAll 为 KFC 约束下的正确性编排（替代多 kernel 直调的 host 流同步，闭合穿刺
 *     简化项 1/2）；跨 wave 生产/消费重叠（细粒度流水）为迭代三性能项（PLAN.md iterations[3]）。
 *
 * 边界短路（DESIGN.md §3.5）：
 *   - H==0：两输出均无元素，直接 return；
 *   - BT==0：inputGradOut [0,H] 空；weightGradOut [V,H] 为对 0 行求和 → 全 0（AIV 协作分块清零），
 *     GEMM/Vector 段全部跳过；
 *   - BT 非 8 倍数：targetMask 位图语义仅读前 BT 个 bit（LSB-first，尾部 padding bit 不参与计算；
 *     per-element bool 语义按元素逐个读取，见 flceg_stage_vector.h TOPK-6 双语义说明）。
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
__aicore__ inline void FlcegZeroWeightGradOut(
    const FusedLinearCrossEntropyLossGradTilingData *__restrict tilingData, TPipe *pipe,
    GM_ADDR weightGradOut)
{
    const uint32_t blockDim = tilingData->blockDim;
    // RED-1：blockDim 为下方除数的派生源，0 值防御性提前返回（host 侧 HOST-3 已拦截，
    // 此处为 kernel 侧纵深防御，消除除零）
    if (blockDim == 0) {
        return;
    }
    const int64_t totalElems = tilingData->v * tilingData->h;
    // RED-2：区间划分按 AIV 全局核号域——MIX_AIC_1_2 下 AIV 分区 GetBlockIdx() ∈ [0, blockDim×ration)
    //（dav_3510 GetBlockIdxImpl：get_block_idx()*get_subblockdim()+get_subblockid()），分母与
    // gemm/vector 段任务轮转 stride（aivStride_）同源，核号域与划分粒度一致（原实现以 blockDim
    // 为分母，核号 g ∈ [blockDim, 2×blockDim) 时起点 ≥ 张量末尾，写区间越界）
    // RED-7（二轮复检）：划分域由字节域改为元素域，GM 落点直接用元素下标 wgradGm[elemStart]——
    // 原实现 floor(g×totalBytes/aivStride) 字节边界 + off/sizeof(TIn) 元素下标（整除截断回退）在
    // totalBytes 非 aivStride 倍数的奇字节边界（如 v=130,h=1,fp16：totalBytes=260，边界 65 等）时
    // 相邻核经截断回退后产生 1 字节重叠（MTE3 并发写同一字节）与 1 字节空洞（BT=0 全 0 契约
    // 破坏，输出为 at::empty 未初始化值）；元素域划分下 [elemStart,elemEnd) 严格不重叠且
    // 并集完整覆盖 [0,totalElems)，chunkBytes 恒为 sizeof(TIn) 整数倍。
    const int64_t taskRation = GetTaskRation();  // MIX 下 AIV 侧返回组内 AIV 数（AIC 侧恒 1）
    const uint32_t aivStride = blockDim * static_cast<uint32_t>(taskRation > 0 ? taskRation : 1);
    const int64_t elemStart = static_cast<int64_t>(GetBlockIdx()) * totalElems / aivStride;
    const int64_t elemEnd = static_cast<int64_t>(GetBlockIdx() + 1) * totalElems / aivStride;
    if (elemEnd <= elemStart) {
        return;
    }
    GlobalTensor<TIn> wgradGm;
    wgradGm.SetGlobalBuffer(reinterpret_cast<__gm__ TIn *>(weightGradOut));
    TBuf<> zeroBuf;
    pipe->InitBuffer(zeroBuf, FLCEG_ZERO_BUF_BYTES);
    LocalTensor<TIn> zeroUb = zeroBuf.GetWithOffset<TIn>(FLCEG_ZERO_BUF_BYTES / sizeof(TIn), 0);
    Duplicate(zeroUb, static_cast<TIn>(0), FLCEG_ZERO_BUF_BYTES / sizeof(TIn));
    // KERNEL-9：本点保留 SetFlag/WaitFlag（ISASI 类接口）而非迁移 Mutex::Lock/Unlock——目标构建
    // 环境 CANN 9.0.1 的 ascendc include 树不提供 AllocMutexID/Mutex 内建函数（9.3.0-beta.1 起
    // 才可用），迁移不可编译；V→MTE3 事件配对在本点语义正确（KERNEL-10 无缺陷）。CANN 升级后
    // 按检视报告三段式（AllocMutexID → Lock/Unlock<PIPE_V>/<PIPE_MTE3> → ReleaseMutexID）迁移。
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);  // V→MTE3 硬事件同步：防 MTE3 读到未写完的零块（api-pipeline 跨 pipe 纪律）
    const int64_t chunkElemsMax = static_cast<int64_t>(FLCEG_ZERO_BUF_BYTES / sizeof(TIn));
    for (int64_t off = elemStart; off < elemEnd;) {
        const int64_t chunkElems = (elemEnd - off) >= chunkElemsMax ? chunkElemsMax : (elemEnd - off);
        const uint32_t chunkBytes = static_cast<uint32_t>(chunkElems * static_cast<int64_t>(sizeof(TIn)));
        DataCopyExtParams zeroParams{1, chunkBytes, 0, 0, 0};
        DataCopyPad(wgradGm[off], zeroUb, zeroParams);
        off += chunkElems;
    }
    // KERNEL-11：实际依赖仅为 MTE3 搬出流水排空，改用细粒度 PIPE_MTE3 屏障（禁 PIPE_ALL 全流水阻塞）
    PipeBarrier<PIPE_MTE3>();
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
    REGISTER_TILING_DEFAULT(FusedLinearCrossEntropyLossGradTilingData);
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
        NsFusedLinearCrossEntropyLossGrad::FlcegGemmStage<DTYPE_INPUT> gemmStage;
        gemmStage.Init(&tilingData, userWorkspace, input, weight, inputGradOut, weightGradOut);
        REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), gemmStage.dgradMm_, &tilingData.dgradT,
            gemmStage.wgradMm_, &tilingData.wgradT);

        // ── 段2：Vector 更新链（AIV）——P 直通 softmaxOptional，U 物化 GM workspace ──
        if ASCEND_IS_AIV {
            NsFusedLinearCrossEntropyLossGrad::FlcegVectorStage<DTYPE_INPUT, DTYPE_MASKED_TARGET> vecStage;
            vecStage.Init(&tilingData, &pipe, softmaxOptional, grad, targetMask, maskedTarget,
                logitsMaxOptional, sumExpLogitsOptional, userWorkspace);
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
        // ── MODE == FLCEG_MODE_MEM_SAVE：省显存模式（fwdGemm prologue + softmax 重建 + 双 GEMM）──
        // 3 个 Matmul 对象（fwd/dgrad/wgrad）一次 REGIST 注册（变参，MAX_MATMUL_OBJ=4 内；
        // P-1-5 多对象共存 + flat_quant 双对象先例；AIC 服务循环按 instID 分发请求）。
        NsFusedLinearCrossEntropyLossGrad::FlcegGemmStage<DTYPE_INPUT> gemmStage;
        gemmStage.Init(&tilingData, userWorkspace, input, weight, inputGradOut, weightGradOut);
        REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), gemmStage.fwdMm_, &tilingData.fwdT,
            gemmStage.dgradMm_, &tilingData.dgradT, gemmStage.wgradMm_, &tilingData.wgradT);

        if ASCEND_IS_AIV {
            NsFusedLinearCrossEntropyLossGrad::FlcegVectorStage<DTYPE_INPUT, DTYPE_MASKED_TARGET> vecStage;
            vecStage.Init(&tilingData, &pipe, softmaxOptional, grad, targetMask, maskedTarget,
                logitsMaxOptional, sumExpLogitsOptional, userWorkspace);
            // ── wave 循环（wave 级双缓冲，见文件头编排说明；全部 AIV 同步执行相同轮数）──
            const uint32_t waveCnt = tilingData.waveCnt;
            for (uint32_t w = 0; w < waveCnt; w++) {
                // 段1：本 wave 两 stripe 的 fwdGemm 块（AIV client 轮转驱动；IterateAll sync=true
                //      保证逐请求完成，末请求返回即本核全部块就绪）
                gemmStage.ProcessFwdWave(w);
                SyncAll();  // 槽全量就绪（全部 AIV 的 fwd 块完成且 GM 可见）
                // 段2：消费两槽——减给定全局 max → Exp → 除给定全局 sum → one-hot 减 → 乘 grad
                //      → U 物化（P 重建链，AP-004；先减后乘乘序见 iter-fix-onemul-order）
                vecStage.ProcessMemSaveWave(w);
                SyncAll();  // 消费完毕、槽可复用；末 wave 兼作段2→段3 屏障（U 全量物化）
            }
            // 段1 收尾（fwd Matmul 对象 End，per-object 消息；KfcServer 至 client 析构才退出）
            gemmStage.EndFwd();
            // 段3：双反向 GEMM（AIV client 驱动）——dgrad=U·weight(K=V)、wgrad=U^T·input(K=BT)
            gemmStage.ProcessDualGemm();
        }
    }
}
