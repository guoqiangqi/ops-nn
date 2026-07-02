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
 * \brief ApplyAdagradV2dKernel 算子 Kernel 类定义（arch35 架构，RegBase EleWise）
 *
 * 对齐 CANNDEV ApplyAdagradV2D：2 输出（var, accum）。
 * lr 为标量 Tensor 输入，kernel 从 GM_ADDR 运行时读取（DataCopyPad + GetValue），
 * 不存入 TilingData。epsilon 为 REQUIRED_ATTR(Float)，存入 TilingData。
 *
 * 模板参数：
 *   - T: 数据类型（float / half / bfloat16_t）
 *   - UPDATE_SLOTS: 是否更新 accum（编译期 bool，编码到 TilingKey）
 *
 * 计算公式：
 *   accum_new = (accum + grad²) if updateSlots else accum
 *   var_new   = var - lr * grad / (sqrt(accum_new) + epsilon)
 *
 * DUAL-WRITE: kernel 同时写回输出地址（var_out, accum_out）和输入地址（var、accum），
 * 保证 inplace 语义下输入地址被正确更新。
 *
 * Buffer 规划：
 *   FP32 直算（4-buffer）:
 *     varQueue(VECIN), gradQueue(VECIN), outVarQueue(VECOUT+workBuf), outAccumQueue(VECOUT)
 *     总 UB: 4 × ubFormer × 4B ≤ 248 KB
 *   FP16/BF16 升精度（所有中间计算在 FP32 下完成）:
 *     varHalfQueue(VECIN,T), accumQueue(VECIN,T), gradQueue(VECIN,T)
 *     + accumOutQueue(VECOUT,T), outVarHalfQueue(VECOUT,T)
 *     + bufAQueue(VECOUT,float), bufBQueue(VECOUT,float) 中间计算缓冲
 *     总 UB: 5 × ubFormer × 2B + 2 × ubFormer × 4B = 18 × ubFormer ≤ 248 KB
 *
 * 已知限制：
 *   所有 TQue 使用 bufferNum=1（Single Buffer），搬运和计算无法重叠。
 *   UB 空间已接近上限，无法使用 Double Buffer。
 */

#ifndef APPLY_ADAGRAD_V2D_H
#define APPLY_ADAGRAD_V2D_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "apply_adagrad_v2d_tiling_data.h"
#include "apply_adagrad_v2d_tiling_key.h"

namespace NsApplyAdagradV2d {

using namespace AscendC;

// 硬件常量
constexpr uint32_t MTE2_MIN_BLOCK_SIZE = 32;   // MTE2 minimum block size on dav-3510
constexpr uint32_t SCALAR_UB_SIZE = 64;        // 标量读取 UB buffer 大小

template <typename T, bool UPDATE_SLOTS>
class ApplyAdagradV2dKernel {
public:
    __aicore__ inline ApplyAdagradV2dKernel() {}

    __aicore__ inline void Init(GM_ADDR var, GM_ADDR accum,
                                GM_ADDR lr, GM_ADDR grad,
                                GM_ADDR var_out, GM_ADDR accum_out,
                                const ApplyAdagradV2dTilingData* tilingData);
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

    // === 标量读取队列（CACHE-SAFE: 从 GM_ADDR 读取 lr/epsilon） ===
    TQue<QuePosition::VECIN, 1> queSc;

    // === FP32 路径队列（T=float 时使用） ===
    TQue<QuePosition::VECIN, 1> varQueue;
    TQue<QuePosition::VECIN, 1> gradQueue;
    TQue<QuePosition::VECOUT, 1> outVarQueue;
    TQue<QuePosition::VECOUT, 1> outAccumQueue;

    // === FP16/BF16 路径队列（T=half/bfloat16_t 时使用） ===
    TQue<QuePosition::VECIN, 1> varHalfQueue;
    TQue<QuePosition::VECIN, 1> accumQueue;
    TQue<QuePosition::VECOUT, 1> accumOutQueue;
    TQue<QuePosition::VECOUT, 1> outVarHalfQueue;
    TQue<QuePosition::VECOUT, 1> bufAQueue;
    TQue<QuePosition::VECOUT, 1> bufBQueue;

    GlobalTensor<T> varGM;
    GlobalTensor<T> accumGM;
    GlobalTensor<T> gradGM;
    // 输出地址（var_out, accum_out）
    GlobalTensor<T> varOutGM;
    GlobalTensor<T> accumOutGM;
    // DUAL-WRITE: 同时写回输入地址，保证 inplace 语义
    GlobalTensor<T> varInGM;
    GlobalTensor<T> accumInGM;

    // TilingData 缓存（不含 lr，CACHE-SAFE）
    int64_t blockFormer_ = 0;
    int64_t blockNum_ = 0;
    int64_t ubFormer_ = 0;
    int64_t ubLoopOfFormerBlock_ = 0;
    int64_t ubTailOfFormerBlock_ = 0;
    int64_t ubLoopOfTailBlock_ = 0;
    int64_t ubTailOfTailBlock_ = 0;
    // lr: 从 GM_ADDR 读取（CACHE-SAFE，不存入 TilingData）
    float lr_ = 0.0f;
    // epsilon: 从 TilingData 读取（REQUIRED_ATTR(Float)，存入 TilingData）
    float epsilon_ = 0.0f;
    // updateSlots: 编译期模板参数 UPDATE_SLOTS
};

// =============================================================================
// Init
// =============================================================================
template <typename T, bool UPDATE_SLOTS>
__aicore__ inline void ApplyAdagradV2dKernel<T, UPDATE_SLOTS>::Init(
    GM_ADDR var, GM_ADDR accum,
    GM_ADDR lr, GM_ADDR grad,
    GM_ADDR var_out, GM_ADDR accum_out,
    const ApplyAdagradV2dTilingData* tilingData)
{
    // 缓存 TilingData（lr 不存入 TilingData，CACHE-SAFE；epsilon 存入 TilingData）
    blockFormer_ = tilingData->blockFormer;
    blockNum_ = tilingData->blockNum;
    ubFormer_ = tilingData->ubFormer;
    ubLoopOfFormerBlock_ = tilingData->ubLoopOfFormerBlock;
    ubTailOfFormerBlock_ = tilingData->ubTailOfFormerBlock;
    ubLoopOfTailBlock_ = tilingData->ubLoopOfTailBlock;
    ubTailOfTailBlock_ = tilingData->ubTailOfTailBlock;
    epsilon_ = tilingData->epsilon;

    // === CACHE-SAFE: 从 GM_ADDR 读取 lr 标量 ===
    // lr 为标量 Tensor 输入（非属性），每次调用从 GM_ADDR 读取新值，
    // 不存入 TilingData。epsilon 从 TilingData 读取（REQUIRED_ATTR）。
    pipe.InitBuffer(queSc, 1, SCALAR_UB_SIZE);

    DataCopyExtParams cpSc;
    cpSc.blockCount = 1;
    cpSc.blockLen = MTE2_MIN_BLOCK_SIZE;
    cpSc.srcStride = 0;
    cpSc.dstStride = 0;

    // Read lr (float scalar tensor)
    {
        LocalTensor<float> scBuf = queSc.template AllocTensor<float>();
        GlobalTensor<float> lrGM;
        lrGM.SetGlobalBuffer((__gm__ float*)lr, 1);
        DataCopyPad(scBuf, lrGM[0], cpSc, {false, 0, 0, 0});
        event_t evtMte2S = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
        SetFlag<HardEvent::MTE2_S>(evtMte2S);
        WaitFlag<HardEvent::MTE2_S>(evtMte2S);
        lr_ = scBuf.GetValue(0);
        queSc.FreeTensor(scBuf);
    }
    // updateSlots 使用编译期模板参数 UPDATE_SLOTS

    // 计算当前核处理的元素范围
    int64_t blockIdx = AscendC::GetBlockIdx();
    int64_t remainderLength = tilingData->dim0 - blockFormer_ * blockIdx;
    int64_t blockLength = (remainderLength > blockFormer_) ? blockFormer_ : remainderLength;

    // 设置 GM 地址（以元素为单位偏移）
    varGM.SetGlobalBuffer((__gm__ T*)var + blockFormer_ * blockIdx, blockLength);
    accumGM.SetGlobalBuffer((__gm__ T*)accum + blockFormer_ * blockIdx, blockLength);
    gradGM.SetGlobalBuffer((__gm__ T*)grad + blockFormer_ * blockIdx, blockLength);
    // 输出地址
    varOutGM.SetGlobalBuffer((__gm__ T*)var_out + blockFormer_ * blockIdx, blockLength);
    accumOutGM.SetGlobalBuffer((__gm__ T*)accum_out + blockFormer_ * blockIdx, blockLength);
    // DUAL-WRITE: 同时写回输入地址，保证 inplace 语义
    varInGM.SetGlobalBuffer((__gm__ T*)var + blockFormer_ * blockIdx, blockLength);
    accumInGM.SetGlobalBuffer((__gm__ T*)accum + blockFormer_ * blockIdx, blockLength);

    // 初始化 UB Buffer
    if constexpr (std::is_same_v<T, float>) {
        // FP32 直算：4 份 FP32 队列
        pipe.InitBuffer(varQueue, 1, ubFormer_ * sizeof(float));
        pipe.InitBuffer(gradQueue, 1, ubFormer_ * sizeof(float));
        pipe.InitBuffer(outVarQueue, 1, ubFormer_ * sizeof(float));
        pipe.InitBuffer(outAccumQueue, 1, ubFormer_ * sizeof(float));
    } else {
        // FP16/BF16 升精度（方案 B）：3 T VECIN + 2 T VECOUT + 2 FP32 VECOUT = 7 buffers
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
template <typename T, bool UPDATE_SLOTS>
__aicore__ inline void ApplyAdagradV2dKernel<T, UPDATE_SLOTS>::Process()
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
    // tailNum=0 保护：当 blockTail 恰好是 ubFormer 的整数倍时，
    // tailNum 可能为 0（此时所有元素已在主循环中处理），跳过避免 DataCopyPad(0) 异常
    if (tailNum > 0) {
        ProcessTile(offset, tailNum);
    }
}

// =============================================================================
// ProcessTile — 分发到 FP32 或 FP16/BF16 路径
// =============================================================================
template <typename T, bool UPDATE_SLOTS>
__aicore__ inline void ApplyAdagradV2dKernel<T, UPDATE_SLOTS>::ProcessTile(int64_t offset, int64_t tileSize)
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
template <typename T, bool UPDATE_SLOTS>
__aicore__ inline void ApplyAdagradV2dKernel<T, UPDATE_SLOTS>::CopyIn(int64_t offset, int64_t tileSize)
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

template <typename T, bool UPDATE_SLOTS>
__aicore__ inline void ApplyAdagradV2dKernel<T, UPDATE_SLOTS>::ComputeFP32(int64_t tileSize)
{
    AscendC::LocalTensor<T> varLocal = varQueue.template DeQue<T>();
    AscendC::LocalTensor<T> gradLocal = gradQueue.template DeQue<T>();
    AscendC::LocalTensor<T> outAccumLocal = outAccumQueue.template DeQue<T>();

    AscendC::LocalTensor<T> outVarLocal = outVarQueue.template AllocTensor<T>();

    // lr 从 GM_ADDR 读取（CACHE-SAFE），epsilon 从 TilingData 读取（REQUIRED_ATTR）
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

template <typename T, bool UPDATE_SLOTS>
__aicore__ inline void ApplyAdagradV2dKernel<T, UPDATE_SLOTS>::CopyOut(int64_t offset, int64_t tileSize)
{
    AscendC::LocalTensor<T> outVarLocal = outVarQueue.template DeQue<T>();
    AscendC::LocalTensor<T> outAccumLocal = outAccumQueue.template DeQue<T>();

    // 使用 DataCopyExtParams（blockLen 为 uint32_t），避免 uint16_t 溢出
    AscendC::DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = tileSize * sizeof(T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;

    DataCopyPad(varOutGM[offset], outVarLocal, copyParams);
    DataCopyPad(accumOutGM[offset], outAccumLocal, copyParams);
    // DUAL-WRITE: 同时写回输入地址，保证 inplace 语义
    DataCopyPad(varInGM[offset], outVarLocal, copyParams);

    // 始终写回 accum 输入地址（inplace）：
    //   UPDATE_SLOTS=true  → outAccumLocal = accum + grad²（已更新）
    //   UPDATE_SLOTS=false → outAccumLocal = accum 原值（从 CopyIn 加载后未修改）
    DataCopyPad(accumInGM[offset], outAccumLocal, copyParams);

    outVarQueue.FreeTensor(outVarLocal);
    outAccumQueue.FreeTensor(outAccumLocal);
}

// =============================================================================
// FP16/BF16 升精度路径
// T = half 或 bfloat16_t，共享同一计算逻辑
// =============================================================================
template <typename T, bool UPDATE_SLOTS>
__aicore__ inline void ApplyAdagradV2dKernel<T, UPDATE_SLOTS>::CopyInHalf(int64_t offset, int64_t tileSize)
{
    // var 在 CopyIn 阶段通过独立 varHalfQueue 加载，避免 CopyOut 中复用 accumQueue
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

template <typename T, bool UPDATE_SLOTS>
__aicore__ inline void ApplyAdagradV2dKernel<T, UPDATE_SLOTS>::ComputeHalf(int64_t tileSize)
{
    // DeQue 所有 3 个输入（var, accum, grad），各自来自独立队列
    LocalTensor<T> varLocal = varHalfQueue.template DeQue<T>();
    LocalTensor<T> accumLocal = accumQueue.template DeQue<T>();
    LocalTensor<T> gradLocal = gradQueue.template DeQue<T>();

    // 分配 FP32 中间缓冲
    LocalTensor<float> bufA = bufAQueue.template AllocTensor<float>();
    LocalTensor<float> bufB = bufBQueue.template AllocTensor<float>();

    // === FP16/BF16 升精度路径：所有中间计算在 FP32 下完成 ===
    // FP16/BF16 输入的中间计算（平方、加法、开方、除法）必须在 FP32 精度下完成，
    // 确保 grad² 不会因 FP16 范围限制（max=65504）而溢出。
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

template <typename T, bool UPDATE_SLOTS>
__aicore__ inline void ApplyAdagradV2dKernel<T, UPDATE_SLOTS>::CopyOutHalf(int64_t offset, int64_t tileSize)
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

    // 写回 accum：输出地址 + 输入地址（inplace，ComputeHalf 已将正确值入队 accumOutQueue）：
    //   UPDATE_SLOTS=true  → accum_new = accum + grad²
    //   UPDATE_SLOTS=false → accum 原值
    {
        LocalTensor<T> accumOutHalf = accumOutQueue.template DeQue<T>();
        AscendC::DataCopyPad(accumOutGM[offset], accumOutHalf, copyParams);
        AscendC::DataCopyPad(accumInGM[offset], accumOutHalf, copyParams);
        accumOutQueue.FreeTensor(accumOutHalf);
    }

    // DUAL-WRITE: 写输出地址 + 写回 var 输入地址（inplace）
    AscendC::DataCopyPad(varOutGM[offset], outVarHalf, copyParams);
    AscendC::DataCopyPad(varInGM[offset], outVarHalf, copyParams);

    outVarHalfQueue.FreeTensor(outVarHalf);
    bufAQueue.FreeTensor(bufA);
    bufBQueue.FreeTensor(bufB);
}

} // namespace NsApplyAdagradV2d

#endif // APPLY_ADAGRAD_V2D_H
