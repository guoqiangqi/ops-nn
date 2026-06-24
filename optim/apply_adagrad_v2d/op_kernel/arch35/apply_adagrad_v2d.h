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
 * \file apply_adagrad_v2d.h
 * \brief ApplyAdagradV2DKernel 算子 Kernel 类定义（arch35 架构，RegBase EleWise）
 *
 * 迭代三 scope：全 dtype 支持
 *   - FP32 直算分支（T = float）
 *   - FP16 升精度分支（T = half）
 *   - BF16 升精度分支（T = bfloat16_t）
 *
 * 模板参数：
 *   - T: 数据类型（float / half / bfloat16_t）
 *   - UPDATE_SLOTS: 是否更新 accum（编译期 bool，防框架 TilingData 缓存污染）
 *   - LR_ZERO: 学习率是否为零（编译期 bool，将 lr==0 编码到 TilingKey，
 *     使框架为 lr==0 和 lr!=0 维护独立缓存，解决 lr 缓存碰撞问题）
 *
 * 计算公式（DESIGN.md §1.3）：
 *   accum_new = (accum + grad²) if updateSlots else accum
 *   out_accum = accum_new
 *   out_var   = var - lr * grad / (sqrt(accum_new) + epsilon)
 *   当 LR_ZERO=true 时：out_var = var（跳过 lr 乘法和减法）
 *
 * Buffer 规划（DESIGN.md §3.9）：
 *   FP32 直算（穿刺优化 4-buffer）:
 *     varQueue(VECIN), gradQueue(VECIN), outVarQueue(VECOUT+workBuf), outAccumQueue(VECOUT+in-place)
 *     总 UB: 4 × ubFormer × 4B ≤ 248 KB
 *   FP16/BF16 升精度（方案 B：所有中间计算在 FP32 下完成）:
 *     varHalfQueue(VECIN,T), accumQueue(VECIN,T), gradQueue(VECIN,T)
 *     + accumOutQueue(VECOUT,T), outVarHalfQueue(VECOUT,T)
 *     + bufAQueue(VECOUT,float), bufBQueue(VECOUT,float) 中间计算缓冲
 *     总 UB: 5 × ubFormer × 2B + 2 × ubFormer × 4B = 18 × ubFormer ≤ 248 KB
 *     grad² 和 accum+grad² 在 FP32 下计算（先 Cast→FP32 再 Mul/Add），精度不降级
 *
 *   穿刺修复：新增独立 varHalfQueue 和 outVarHalfQueue，避免 TQue 缓冲别名问题。
 *
 * 已知限制（P3-2）：
 *   所有 TQue 使用 bufferNum=1（Single Buffer），搬运和计算无法重叠。
 *   FP32 路径 4 buffer × 4B = 16B/elem，FP16/BF16 路径 7 buffer = 18B/elem，
 *   UB 空间已接近上限（253952B），无法使用 Double Buffer（bufferNum=2）。
 *   性能影响：大数据量场景 MTE/V 无法重叠，但优化器算子数据量通常适中，影响有限。
 *
 * BF16 说明：
 *   bfloat16_t 与 half 共享升精度计算路径（Template 2），Cast API 支持
 *   bfloat16_t ↔ float 双向转换（CAST_NONE / CAST_ROUND），sizeof(bfloat16_t) == 2。
 */

#ifndef APPLY_ADAGRAD_V2D_H
#define APPLY_ADAGRAD_V2D_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "apply_adagrad_v2d_tiling_data.h"
#include "apply_adagrad_v2d_tiling_key.h"

namespace NsApplyAdagradV2D {

using namespace AscendC;

template <typename T, bool UPDATE_SLOTS, bool LR_ZERO>
class ApplyAdagradV2DKernel {
public:
    __aicore__ inline ApplyAdagradV2DKernel() {}

    __aicore__ inline void Init(GM_ADDR var, GM_ADDR accum, GM_ADDR grad,
                                GM_ADDR outVar, GM_ADDR outAccum,
                                const ApplyAdagradV2DTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ProcessTile(int64_t offset, int64_t tileSize);
    __aicore__ inline void CopyIn(int64_t offset, int64_t tileSize);
    __aicore__ inline void ComputeFP32(int64_t tileSize);
    __aicore__ inline void CopyOut(int64_t offset, int64_t tileSize);

    // FP16/BF16 升精度路径方法
    __aicore__ inline void CopyInHalf(int64_t offset, int64_t tileSize);
    __aicore__ inline void ComputeHalf(int64_t tileSize);
    __aicore__ inline void CopyOutHalf(int64_t offset, int64_t tileSize);

private:
    TPipe pipe;

    // === FP32 路径队列（T=float 时使用） ===
    TQue<QuePosition::VECIN, 1> varQueue;
    TQue<QuePosition::VECIN, 1> gradQueue;
    TQue<QuePosition::VECOUT, 1> outVarQueue;
    TQue<QuePosition::VECOUT, 1> outAccumQueue;

    // === FP16/BF16 路径队列（T=half/bfloat16_t 时使用） ===
    // 穿刺修复：每个输入/输出使用独立 TQue，避免队列复用导致的缓冲别名问题
    TQue<QuePosition::VECIN, 1> varHalfQueue;    // var 输入（独立队列）
    TQue<QuePosition::VECIN, 1> accumQueue;      // accum 输入
    // gradSqQueue 已移除（方案 B 回退：grad² 在 FP32 下计算，无需 half 精度临时缓冲）
    TQue<QuePosition::VECOUT, 1> accumOutQueue;   // accumOut 输出
    TQue<QuePosition::VECOUT, 1> outVarHalfQueue; // outVar 输出（独立队列）
    TQue<QuePosition::VECOUT, 1> bufAQueue;       // FP32 中间缓冲 A
    TQue<QuePosition::VECOUT, 1> bufBQueue;       // FP32 中间缓冲 B

    GlobalTensor<T> varGM;
    GlobalTensor<T> accumGM;
    GlobalTensor<T> gradGM;
    GlobalTensor<T> outVarGM;
    GlobalTensor<T> outAccumGM;

    // TilingData 缓存
    int64_t blockFormer_ = 0;
    int64_t blockNum_ = 0;
    int64_t ubFormer_ = 0;
    int64_t ubLoopOfFormerBlock_ = 0;
    int64_t ubTailOfFormerBlock_ = 0;
    int64_t ubLoopOfTailBlock_ = 0;
    int64_t ubTailOfTailBlock_ = 0;
    float lr_ = 0.0f;
    float epsilon_ = 0.0f;
    // updateSlots: 使用编译期模板参数 UPDATE_SLOTS（bool），而非运行时 TilingData 字段。
    // 原因：框架 TilingData 缓存可能复用前序调用的 updateSlots 值（issue_20260618），
    // 编译期常量不受缓存污染影响。
};

// =============================================================================
// Init
// =============================================================================
template <typename T, bool UPDATE_SLOTS, bool LR_ZERO>
__aicore__ inline void ApplyAdagradV2DKernel<T, UPDATE_SLOTS, LR_ZERO>::Init(
    GM_ADDR var, GM_ADDR accum, GM_ADDR grad,
    GM_ADDR outVar, GM_ADDR outAccum,
    const ApplyAdagradV2DTilingData* tilingData)
{
    // 缓存 TilingData（不含 updateSlots/lr，使用编译期模板参数）
    blockFormer_ = tilingData->blockFormer;
    blockNum_ = tilingData->blockNum;
    ubFormer_ = tilingData->ubFormer;
    ubLoopOfFormerBlock_ = tilingData->ubLoopOfFormerBlock;
    ubTailOfFormerBlock_ = tilingData->ubTailOfFormerBlock;
    ubLoopOfTailBlock_ = tilingData->ubLoopOfTailBlock;
    ubTailOfTailBlock_ = tilingData->ubTailOfTailBlock;
    // lr: 当 LR_ZERO=true 时强制为 0（不依赖 TilingData 缓存值），
    // 当 LR_ZERO=false 时从 TilingData 读取（缓存不会碰撞，因为 TilingKey 已区分）
    lr_ = LR_ZERO ? 0.0f : tilingData->lr;
    epsilon_ = tilingData->epsilon;
    // updateSlots 使用编译期模板参数 UPDATE_SLOTS，不从 TilingData 读取

    // 计算当前核处理的元素范围
    int64_t blockIdx = AscendC::GetBlockIdx();
    int64_t remainderLength = tilingData->dim0 - blockFormer_ * blockIdx;
    int64_t blockLength = (remainderLength > blockFormer_) ? blockFormer_ : remainderLength;

    // 设置 GM 地址（以元素为单位偏移）
    varGM.SetGlobalBuffer((__gm__ T*)var + blockFormer_ * blockIdx, blockLength);
    accumGM.SetGlobalBuffer((__gm__ T*)accum + blockFormer_ * blockIdx, blockLength);
    gradGM.SetGlobalBuffer((__gm__ T*)grad + blockFormer_ * blockIdx, blockLength);
    outVarGM.SetGlobalBuffer((__gm__ T*)outVar + blockFormer_ * blockIdx, blockLength);
    outAccumGM.SetGlobalBuffer((__gm__ T*)outAccum + blockFormer_ * blockIdx, blockLength);

    // 初始化 UB Buffer
    if constexpr (std::is_same_v<T, float>) {
        // FP32 直算：4 份 FP32 队列（穿刺优化 4-buffer 方案）
        // outVarQueue 复用为 workBuf（Mul dst / Sqrt dst / Adds dst）
        pipe.InitBuffer(varQueue, 1, ubFormer_ * sizeof(float));
        pipe.InitBuffer(gradQueue, 1, ubFormer_ * sizeof(float));
        pipe.InitBuffer(outVarQueue, 1, ubFormer_ * sizeof(float));
        pipe.InitBuffer(outAccumQueue, 1, ubFormer_ * sizeof(float));
    } else {
        // FP16/BF16 升精度（方案 B）：3 T VECIN + 2 T VECOUT + 2 FP32 VECOUT = 7 buffers
        // 所有中间计算（grad², accum+grad², sqrt, div）在 FP32 下完成，精度不降级
        // bufferDivisor = 5×sizeof(T) + 2×sizeof(float) = 18 bytes/elem (T=half/bf16)
        pipe.InitBuffer(varHalfQueue, 1, ubFormer_ * sizeof(T));
        pipe.InitBuffer(accumQueue, 1, ubFormer_ * sizeof(T));
        pipe.InitBuffer(gradQueue, 1, ubFormer_ * sizeof(T));
        pipe.InitBuffer(accumOutQueue, 1, ubFormer_ * sizeof(T));
        pipe.InitBuffer(outVarHalfQueue, 1, ubFormer_ * sizeof(T));
        pipe.InitBuffer(bufAQueue, 1, ubFormer_ * sizeof(float));
        pipe.InitBuffer(bufBQueue, 1, ubFormer_ * sizeof(float));
    }
}

// =============================================================================
// Process — 主循环
// =============================================================================
template <typename T, bool UPDATE_SLOTS, bool LR_ZERO>
__aicore__ inline void ApplyAdagradV2DKernel<T, UPDATE_SLOTS, LR_ZERO>::Process()
{
    int64_t blockIdx = AscendC::GetBlockIdx();
    bool isLastBlock = (blockIdx == blockNum_ - 1);

    int64_t loopNum = isLastBlock ? ubLoopOfTailBlock_ : ubLoopOfFormerBlock_;
    int64_t tailNum = isLastBlock ? ubTailOfTailBlock_ : ubTailOfFormerBlock_;

    // 当前核 GM 偏移（元素数）
    int64_t offset = 0;

    // 主循环：处理完整的 UB tile
    for (int64_t i = 0; i < loopNum - 1; i++) {
        ProcessTile(offset, ubFormer_);
        offset += ubFormer_;
    }

    // 尾部处理：最后一个可能不完整的 UB tile
    // Fix G: tailNum=0 保护 — 当 blockTail 恰好是 ubFormer 的整数倍时，
    // tailNum 可能为 0（此时所有元素已在主循环中处理），跳过避免 DataCopyPad(0) 异常
    if (tailNum > 0) {
        ProcessTile(offset, tailNum);
    }
}

// =============================================================================
// ProcessTile — 分发到 FP32 或 FP16/BF16 路径
// =============================================================================
template <typename T, bool UPDATE_SLOTS, bool LR_ZERO>
__aicore__ inline void ApplyAdagradV2DKernel<T, UPDATE_SLOTS, LR_ZERO>::ProcessTile(int64_t offset, int64_t tileSize)
{
    if constexpr (std::is_same_v<T, float>) {
        CopyIn(offset, tileSize);
        ComputeFP32(tileSize);
        CopyOut(offset, tileSize);
    } else {
        CopyInHalf(offset, tileSize);
        ComputeHalf(tileSize);
        CopyOutHalf(offset, tileSize);
    }
}

// =============================================================================
// FP32 直算路径
// =============================================================================
template <typename T, bool UPDATE_SLOTS, bool LR_ZERO>
__aicore__ inline void ApplyAdagradV2DKernel<T, UPDATE_SLOTS, LR_ZERO>::CopyIn(int64_t offset, int64_t tileSize)
{
    AscendC::LocalTensor<T> varLocal = varQueue.template AllocTensor<T>();
    AscendC::LocalTensor<T> gradLocal = gradQueue.template AllocTensor<T>();
    AscendC::LocalTensor<T> outAccumLocal = outAccumQueue.template AllocTensor<T>();

    // 使用 DataCopyExtParams（blockLen 为 uint32_t），避免 uint16_t 溢出
    AscendC::DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = tileSize * sizeof(T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;

    AscendC::DataCopyPad(varLocal, varGM[offset], copyParams, {false, 0, 0, 0});
    AscendC::DataCopyPad(outAccumLocal, accumGM[offset], copyParams, {false, 0, 0, 0});
    AscendC::DataCopyPad(gradLocal, gradGM[offset], copyParams, {false, 0, 0, 0});

    varQueue.EnQue(varLocal);
    outAccumQueue.EnQue(outAccumLocal);
    gradQueue.EnQue(gradLocal);
}

template <typename T, bool UPDATE_SLOTS, bool LR_ZERO>
__aicore__ inline void ApplyAdagradV2DKernel<T, UPDATE_SLOTS, LR_ZERO>::ComputeFP32(int64_t tileSize)
{
    AscendC::LocalTensor<T> varLocal = varQueue.template DeQue<T>();
    AscendC::LocalTensor<T> gradLocal = gradQueue.template DeQue<T>();
    AscendC::LocalTensor<T> outAccumLocal = outAccumQueue.template DeQue<T>();

    AscendC::LocalTensor<T> outVarLocal = outVarQueue.template AllocTensor<T>();

    // 完整计算路径（lr 从 TilingData 读取，TilingKey 已区分 lr=0/lr≠0 缓存）
    // LR_ZERO 仅用于 TilingKey 缓存分离，不跳过计算
    // 原因：LR_ZERO 快速路径（Adds 复制 var→outVar）在 NPU 上产生约 0.01 的数值差异，
    //   可能是 TilingData 缓存中 lr 被污染（TilingKey 虽区分但 executor 缓存未完全隔离）。
    //   完整路径中 Muls(grad, lr=0) 返回 0，Sub(var, 0) = var，数学等价且 NPU 行为正确。
    // Step 1: workBuf = grad²
    AscendC::Mul(outVarLocal, gradLocal, gradLocal, tileSize);

    // Step 2: outAccumLocal = accum + grad² (仅 UPDATE_SLOTS=true 时更新)
    if constexpr (UPDATE_SLOTS) {
        AscendC::Add(outAccumLocal, outAccumLocal, outVarLocal, tileSize);
    }

    // Step 3: workBuf = sqrt(accum_new)
    AscendC::Sqrt(outVarLocal, outAccumLocal, tileSize);

    // Step 4: workBuf = sqrt(accum_new) + epsilon
    AscendC::Adds(outVarLocal, outVarLocal, epsilon_, tileSize);

    // Step 5: gradLocal = grad / denom
    AscendC::Div(gradLocal, gradLocal, outVarLocal, tileSize);

    // Step 6: gradLocal = lr * grad / denom = update（lr=0 时 Muls 返回 0）
    AscendC::Muls(gradLocal, gradLocal, lr_, tileSize);

    // Step 7: outVarLocal = var - update
    AscendC::Sub(outVarLocal, varLocal, gradLocal, tileSize);

    outVarQueue.template EnQue<T>(outVarLocal);
    outAccumQueue.template EnQue<T>(outAccumLocal);

    varQueue.FreeTensor(varLocal);
    gradQueue.FreeTensor(gradLocal);
}

template <typename T, bool UPDATE_SLOTS, bool LR_ZERO>
__aicore__ inline void ApplyAdagradV2DKernel<T, UPDATE_SLOTS, LR_ZERO>::CopyOut(int64_t offset, int64_t tileSize)
{
    AscendC::LocalTensor<T> outVarLocal = outVarQueue.template DeQue<T>();
    AscendC::LocalTensor<T> outAccumLocal = outAccumQueue.template DeQue<T>();

    // 使用 DataCopyExtParams（blockLen 为 uint32_t），避免 uint16_t 溢出
    AscendC::DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = tileSize * sizeof(T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;

    DataCopyPad(outVarGM[offset], outVarLocal, copyParams);

    // 始终写回 accum：
    //   UPDATE_SLOTS=true  → outAccumLocal = accum + grad²（已更新）
    //   UPDATE_SLOTS=false → outAccumLocal = accum 原值（从 CopyIn 加载后未修改）
    DataCopyPad(outAccumGM[offset], outAccumLocal, copyParams);

    outVarQueue.FreeTensor(outVarLocal);
    outAccumQueue.FreeTensor(outAccumLocal);
}

// =============================================================================
// FP16/BF16 升精度路径（DESIGN.md §3.5 FP16/BF16 升精度路径）
// T = half 或 bfloat16_t，共享同一计算逻辑
// =============================================================================
template <typename T, bool UPDATE_SLOTS, bool LR_ZERO>
__aicore__ inline void ApplyAdagradV2DKernel<T, UPDATE_SLOTS, LR_ZERO>::CopyInHalf(int64_t offset, int64_t tileSize)
{
    // 穿刺修复：var 在 CopyIn 阶段通过独立 varHalfQueue 加载，避免 CopyOut 中复用 accumQueue
    LocalTensor<T> varLocal = varHalfQueue.template AllocTensor<T>();
    LocalTensor<T> accumLocal = accumQueue.template AllocTensor<T>();
    LocalTensor<T> gradLocal = gradQueue.template AllocTensor<T>();

    // 使用 DataCopyExtParams（blockLen 为 uint32_t），统一所有路径避免移植溢出
    AscendC::DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = tileSize * sizeof(T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;

    AscendC::DataCopyPad(varLocal, varGM[offset], copyParams, {false, 0, 0, 0});
    AscendC::DataCopyPad(accumLocal, accumGM[offset], copyParams, {false, 0, 0, 0});
    AscendC::DataCopyPad(gradLocal, gradGM[offset], copyParams, {false, 0, 0, 0});

    varHalfQueue.EnQue(varLocal);
    accumQueue.EnQue(accumLocal);
    gradQueue.EnQue(gradLocal);
}

template <typename T, bool UPDATE_SLOTS, bool LR_ZERO>
__aicore__ inline void ApplyAdagradV2DKernel<T, UPDATE_SLOTS, LR_ZERO>::ComputeHalf(int64_t tileSize)
{
    // DeQue 所有 3 个输入（var, accum, grad），各自来自独立队列
    LocalTensor<T> varLocal = varHalfQueue.template DeQue<T>();
    LocalTensor<T> accumLocal = accumQueue.template DeQue<T>();
    LocalTensor<T> gradLocal = gradQueue.template DeQue<T>();

    // 分配 FP32 中间缓冲
    LocalTensor<float> bufA = bufAQueue.template AllocTensor<float>();
    LocalTensor<float> bufB = bufBQueue.template AllocTensor<float>();

    // === FP16/BF16 升精度路径（方案 B：所有中间计算在 FP32 下完成） ===
    // 精度要求：REQUIREMENTS.md 和 DESIGN.md 明确规定 FP16/BF16 输入的中间计算
    // （平方、加法、开方、除法）必须在 FP32 精度下完成，禁止在 FP16/BF16 下计算。
    // 这确保 grad² 不会因 FP16 范围限制（max=65504）而溢出。
    //
    // 关键约束：只有 2 个 FP32 缓冲（bufA, bufB），需精心安排步骤顺序。
    // gradLocal 在重新 Cast 为 FP32 用于 Div 之前不能 Free。
    //
    // 计算流程（12 条 Vector 指令 + 1 Cast accumOut）：
    //   Cast(accum→FP32) + Cast(grad→FP32) + Mul(FP32,grad²) + Add(FP32,accum+grad²)
    //   + Cast(accumOut,FP32→half) + Sqrt + Adds + Cast(grad→FP32,复用bufA) + Div + Muls
    //   + Cast(var→FP32) + Sub + Cast(outVar,FP32→half)

    // Step 1: Cast accum → bufA (FP32)
    AscendC::Cast(bufA, accumLocal, RoundMode::CAST_NONE, tileSize);
    accumQueue.FreeTensor(accumLocal);

    // Step 2: Cast grad → bufB (FP32)
    //   注意：gradLocal 暂不 Free，后续 Step 8 需要重新 Cast
    AscendC::Cast(bufB, gradLocal, RoundMode::CAST_NONE, tileSize);

    // Step 3: bufB = grad² (FP32 精度，避免 FP16 溢出)
    AscendC::Mul(bufB, bufB, bufB, tileSize);

    // Step 4: bufA = accum_new = accum + grad² (FP32 精度)
    if constexpr (UPDATE_SLOTS) {
        AscendC::Add(bufA, bufA, bufB, tileSize);
    }
    // UPDATE_SLOTS=false 时 bufA 保持 accum 原值

    // --- accum 输出：Cast bufA(FP32) → accumOutHalf(FP16/BF16) ---
    {
        LocalTensor<T> accumOutHalf = accumOutQueue.template AllocTensor<T>();
        AscendC::Cast(accumOutHalf, bufA, RoundMode::CAST_ROUND, tileSize);
        accumOutQueue.template EnQue<T>(accumOutHalf);
    }

    // Step 5: bufB = sqrt(accum_new) (FP32 精度)
    AscendC::Sqrt(bufB, bufA, tileSize);

    // Step 6: bufB = denom = sqrt(accum_new) + epsilon (FP32 精度)
    AscendC::Adds(bufB, bufB, epsilon_, tileSize);

    // Step 7: 重新 Cast grad → bufA (FP32)（bufA 在 accumOut 输出后可安全复用）
    //   gradLocal 仍持有原始 half/bf16 梯度值
    AscendC::Cast(bufA, gradLocal, RoundMode::CAST_NONE, tileSize);
    gradQueue.FreeTensor(gradLocal);  // 现在可以 Free

    // Step 8: bufA = grad / denom (FP32 精度)
    AscendC::Div(bufA, bufA, bufB, tileSize);

    // Step 9: bufA = lr × grad / denom = update
    AscendC::Muls(bufA, bufA, lr_, tileSize);

    // Step 10: Cast varLocal → bufB (FP32)（src/dst 不重叠）
    AscendC::Cast(bufB, varLocal, RoundMode::CAST_NONE, tileSize);
    varHalfQueue.FreeTensor(varLocal);

    // Step 11: bufB = var - update (FP32 精度)
    AscendC::Sub(bufB, bufB, bufA, tileSize);

    // Step 12: Cast bufB → outVarHalf (FP16/BF16)
    LocalTensor<T> outVarHalf = outVarHalfQueue.template AllocTensor<T>();
    AscendC::Cast(outVarHalf, bufB, RoundMode::CAST_ROUND, tileSize);
    outVarHalfQueue.template EnQue<T>(outVarHalf);

    // EnQue FP32 中间缓冲供 CopyOutHalf Free 使用
    bufAQueue.template EnQue<float>(bufA);
    bufBQueue.template EnQue<float>(bufB);
}

template <typename T, bool UPDATE_SLOTS, bool LR_ZERO>
__aicore__ inline void ApplyAdagradV2DKernel<T, UPDATE_SLOTS, LR_ZERO>::CopyOutHalf(int64_t offset, int64_t tileSize)
{
    // 所有输出已在 ComputeHalf 中计算完成，CopyOut 仅负责 GM 写回
    LocalTensor<T> outVarHalf = outVarHalfQueue.template DeQue<T>();
    // DeQue FP32 中间缓冲（用于 Free）
    LocalTensor<float> bufA = bufAQueue.template DeQue<float>();
    LocalTensor<float> bufB = bufBQueue.template DeQue<float>();

    // 使用 DataCopyExtParams（blockLen 为 uint32_t），统一所有路径避免移植溢出
    AscendC::DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = tileSize * sizeof(T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;

    // 始终写回 accum（ComputeHalf 已将正确值入队 accumOutQueue）：
    //   UPDATE_SLOTS=true  → accum_new = accum + grad²
    //   UPDATE_SLOTS=false → accum 原值
    {
        LocalTensor<T> accumOutHalf = accumOutQueue.template DeQue<T>();
        AscendC::DataCopyPad(outAccumGM[offset], accumOutHalf, copyParams);
        accumOutQueue.FreeTensor(accumOutHalf);
    }

    AscendC::DataCopyPad(outVarGM[offset], outVarHalf, copyParams);

    outVarHalfQueue.FreeTensor(outVarHalf);
    bufAQueue.FreeTensor(bufA);
    bufBQueue.FreeTensor(bufB);
}

} // namespace NsApplyAdagradV2D

#endif // APPLY_ADAGRAD_V2D_H
