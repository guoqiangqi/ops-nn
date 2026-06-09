/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file grouped_quant_max_regbase_refer.h
 * @brief GroupedQuantMax Kernel — Reference Implementation
 *
 * 修正清单（相对原 grouped_quant_max_regbase.h）：
 *   [FIX-1] 新增 tileMaxBuf_ 声明（原代码使用但未声明）
 *   [FIX-2] Compute 函数签名补齐 groupIndex 参数
 *   [FIX-3] VL 初始化赋值（VECTOR_REG_WIDTH / sizeof(float)）
 *   [FIX-4] Process 中 blockSize 改为成员变量 blockSize_
 *   [FIX-5] Process 中 actualCoreNum 改为 tilingData_->actualCoreNum
 *   [FIX-6] Compute 末尾：tile max 回写到 groupMaxLocal（按 group 维护 running max）
 *   [FIX-7] MergeAmax 逐 group ReduceMax（原代码只做一次全局 reduce，不正确）
 *   [FIX-8] MergeAmax 搬运长度修正（原 tilingData_->numCore 字段不存在）
 *   [FIX-9] InitBuffer 传入大小建议显式 AlignUp（虽然内部会对齐，注释说明一致性）
 *   [FIX-10] MergeAmax 中 amaxBuf_ 清零防止 padding 脏数据影响 ReduceMax
 *   [FIX-11] workspace 布局：按 [numGroups][actualCoreNum] 存储，便于逐 group reduce
 */

#ifndef GROUPED_QUANT_MAX_REGBASE_REFER_H
#define GROUPED_QUANT_MAX_REGBASE_REFER_H
#define FLOAT_OVERFLOW_MODE_CTRL 60

#include "kernel_operator.h"
#include "grouped_quant_max_tiling_data.h"
#include "grouped_quant_max_common.h"

namespace GroupedQuantMax {
using namespace AscendC;

template <typename T, typename U, uint64_t RoundMode>
class GroupedQuantMaxRegbase : public GroupedQuantMaxBase<T, U, RoundMode> {
public:
    __aicore__ inline GroupedQuantMaxRegbase(const GroupedQuantMaxTilingData* tilingData) : tilingData_(tilingData){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR scale, GM_ADDR groupList, GM_ADDR y, GM_ADDR amax, GM_ADDR workspace);
    __aicore__ inline void Process();
    __aicore__ inline void MergeAmax();

private:
    __aicore__ inline void CopyXAndCompute(int64_t dataCount, int64_t offset, int64_t groupIndex);
    __aicore__ inline void CopyInX(int64_t xLen, int64_t xInOffset);
    __aicore__ inline void Compute(int64_t dataCount, int64_t groupIndex);  // [FIX-2] 补齐 groupIndex 参数
    __aicore__ inline void CopyOutY(int64_t yLen, int64_t yOutOffset);

private:
    constexpr static int32_t bufferNum_ = 2;
    constexpr static int64_t WS_RESERVE = 1024 * 1024;
    constexpr static int32_t REDUCE_TMP_SIZE = 8 * 1024;
    // [FIX-9] 32 字节对齐常量
    constexpr static int64_t ALIGN_BYTES = 32;
    constexpr static int64_t FLOAT_ALIGN_ELEM = ALIGN_BYTES / sizeof(float);  // 8

    TPipe pipe_;
    TQue<QuePosition::VECIN, bufferNum_> inQueueX_;
    TQue<QuePosition::VECOUT, bufferNum_> outQueueY_;
    TBuf<TPosition::VECCALC> scaleBuf_;
    TBuf<TPosition::VECCALC> groupListBuf_;
    TBuf<TPosition::VECCALC> amaxBuf_;
    TBuf<TPosition::VECCALC> reduceDstBuf_;
    TBuf<TPosition::VECCALC> groupMaxBuf_;
    TBuf<TPosition::VECCALC> tileMaxBuf_;  // [FIX-1] 新增：每次 Compute 的 tile 级别 max

    GlobalTensor<T> xGm_;
    GlobalTensor<float> scaleGm_;
    GlobalTensor<int64_t> groupListGm_;
    GlobalTensor<U> yGm_;
    GlobalTensor<T> amaxGm_;
    GlobalTensor<float> gmWorkspaceFp32_;

    const GroupedQuantMaxTilingData* tilingData_;
    int32_t coreIdx_ = 0;
    int64_t blockLen_ = 1;
    float scaleValue_ = 0.0f;
    int64_t numGroups_ = 0;
    int64_t blockSize_ = 0;
    uint16_t VL_ = 0;  // [FIX-3] 重命名为 VL_，Init 中赋值
};

// ============================================================================
// Init
// ============================================================================
template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void GroupedQuantMaxRegbase<T, U, RoundMode>::Init(
    GM_ADDR x, GM_ADDR scale, GM_ADDR groupList, GM_ADDR y, GM_ADDR amax, GM_ADDR workspace)
{
    SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(0);
    coreIdx_ = GetBlockIdx();
    numGroups_ = tilingData_->numGroups;
    blockSize_ = tilingData_->blockSize;

    // [FIX-3] VL_ = 向量寄存器能容纳的 float 元素数
    // 910D VF 寄存器宽度 512bit = 64 字节 = 16 个 float
    VL_ = 16;

    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
    scaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale));
    groupListGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(groupList));
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ U*>(y));
    amaxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(amax));

    // [FIX-11] workspace 布局：[numGroups][actualCoreNum]，总元素 = numGroups * actualCoreNum
    gmWorkspaceFp32_.SetGlobalBuffer(
        reinterpret_cast<__gm__ float*>(workspace + WS_RESERVE),
        numGroups_ * tilingData_->actualCoreNum);

    if (coreIdx_ == tilingData_->actualCoreNum - 1) {
        blockLen_ = tilingData_->blockTailFactor;
    } else {
        blockLen_ = tilingData_->blockFactor;
    }

    // ===== Buffer 分配 =====
    // inQueueX_ / outQueueY_：tiling 侧已保证 ubFactor * sizeof(T/U) 为 32 的倍数
    pipe_.InitBuffer(inQueueX_, bufferNum_, tilingData_->ubFactor * sizeof(T));
    pipe_.InitBuffer(outQueueY_, bufferNum_, tilingData_->ubFactor * sizeof(U));

    // scaleBuf_：numGroups * 4 字节（InitBuffer 内部会 AlignUp 到 32B）
    pipe_.InitBuffer(scaleBuf_, numGroups_ * sizeof(float));
    LocalTensor<float> scaleLocal = scaleBuf_.Get<float>();
    DataCopyExtParams scaleCopyParams{1, static_cast<uint32_t>(numGroups_ * sizeof(float)), 0, 0, 0};
    DataCopyPad(scaleLocal, scaleGm_[0], scaleCopyParams, {false, 0, 0, 0});

    // groupListBuf_：numGroups * 8 字节
    pipe_.InitBuffer(groupListBuf_, numGroups_ * sizeof(int64_t));
    LocalTensor<int64_t> groupListLocal = groupListBuf_.Get<int64_t>();
    DataCopyExtParams glCopyParams{1, static_cast<uint32_t>(numGroups_ * sizeof(int64_t)), 0, 0, 0};
    DataCopyPad(groupListLocal, groupListGm_[0], glCopyParams, {false, 0, 0, 0});

    // groupMaxBuf_：每个 group 维护一个 running max（fp32）
    pipe_.InitBuffer(groupMaxBuf_, numGroups_ * sizeof(float));
    LocalTensor<float> groupMaxLocal = groupMaxBuf_.Get<float>();
    Duplicate<float>(groupMaxLocal, 0.0f, numGroups_);

    // [FIX-1] tileMaxBuf_：Compute 中用于暂存当前 tile 的 max，1 个 float
    // 最小分配 32B（对齐要求）
    pipe_.InitBuffer(tileMaxBuf_, ALIGN_BYTES);

    // MTE2→V 同步：确保 scale/groupList 搬运完成
    int32_t eventIDMTE2ToV = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V);
    SetFlag<AscendC::HardEvent::MTE2_V>(eventIDMTE2ToV);
    WaitFlag<AscendC::HardEvent::MTE2_V>(eventIDMTE2ToV);

    // amaxBuf_：MergeAmax 中用于搬入 workspace 数据做 ReduceMax
    // 大小 = actualCoreNum * sizeof(float)，对齐到 32B
    int64_t amaxBufBytes = tilingData_->actualCoreNum * sizeof(float);
    amaxBufBytes = ((amaxBufBytes + ALIGN_BYTES - 1) / ALIGN_BYTES) * ALIGN_BYTES;
    pipe_.InitBuffer(amaxBuf_, amaxBufBytes);

    // reduceDstBuf_：ReduceMax 结果暂存，至少 32B
    pipe_.InitBuffer(reduceDstBuf_, ALIGN_BYTES);
}

// ============================================================================
// Process：主计算循环
// ============================================================================
template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void GroupedQuantMaxRegbase<T, U, RoundMode>::Process()
{
    if (coreIdx_ >= tilingData_->actualCoreNum) {
        return;
    }

    LocalTensor<int64_t> groupListLocal = groupListBuf_.Get<int64_t>();
    LocalTensor<float> scaleLocal = scaleBuf_.Get<float>();
    LocalTensor<float> groupMaxLocal = groupMaxBuf_.Get<float>();

    int64_t coreStart = coreIdx_ * tilingData_->blockFactor;
    int64_t coreEnd = coreStart + blockLen_;

    int64_t firstGroup = -1;
    int64_t lastGroup = -1;

    // 确定当前核处理的 group 范围: [firstGroup, lastGroup]
    for (int64_t g = 0; g < numGroups_; ++g) {
        int64_t groupEnd = groupListLocal.GetValue(g) * blockSize_;  // [FIX-4] 使用成员 blockSize_
        if (firstGroup == -1 && groupEnd > coreStart) {
            firstGroup = g;
        }
        if (groupEnd >= coreEnd) {
            lastGroup = g;
            break;
        }
    }
    // 边界保护：如果遍历完仍未找到 lastGroup
    if (lastGroup == -1) {
        lastGroup = numGroups_ - 1;
    }

    // 逐 group 处理当前核负责的数据段
    for (int64_t g = firstGroup; g <= lastGroup; ++g) {
        int64_t groupStart = (g == 0) ? 0 : groupListLocal.GetValue(g - 1) * blockSize_;
        int64_t groupEnd = groupListLocal.GetValue(g) * blockSize_;

        int64_t segStart = (coreStart > groupStart) ? coreStart : groupStart;
        int64_t segEnd = (coreEnd < groupEnd) ? coreEnd : groupEnd;
        int64_t segLen = segEnd - segStart;

        if (segLen <= 0) continue;

        scaleValue_ = scaleLocal.GetValue(g);

        // 按 ubFactor 循环搬运计算
        int64_t ubFactor = tilingData_->ubFactor;
        int64_t loopNum = segLen / ubFactor;
        int64_t loopTail = segLen % ubFactor;

        for (int64_t i = 0; i < loopNum; ++i) {
            CopyXAndCompute(ubFactor, segStart + i * ubFactor, g);
        }
        if (loopTail != 0) {
            CopyXAndCompute(loopTail, segStart + loopNum * ubFactor, g);
        }
    }

    // V→MTE3 同步：确保所有 CopyOut 完成
    int32_t eventIDVToMTE3 = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3);
    SetFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);
    WaitFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);

    // [FIX-5][FIX-11] 将每个 group 的 local max 写入 workspace
    // workspace 布局：[numGroups][actualCoreNum]
    for (int64_t g = firstGroup; g <= lastGroup; ++g) {
        float localAmax = groupMaxLocal.GetValue(g);
        int64_t wsOffset = g * tilingData_->actualCoreNum + coreIdx_;
        gmWorkspaceFp32_.SetValue(wsOffset, localAmax);
    }

    PipeBarrier<PIPE_ALL>();
}

// ============================================================================
// CopyXAndCompute
// ============================================================================
template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void GroupedQuantMaxRegbase<T, U, RoundMode>::CopyXAndCompute(
    int64_t dataCount, int64_t offset, int64_t groupIndex)
{
    CopyInX(dataCount, offset);
    Compute(dataCount, groupIndex);  // [FIX-2] 传入 groupIndex
    CopyOutY(dataCount, offset);
}

// ============================================================================
// CopyInX：从 GM 搬运 x 到 UB（DataCopyPad 支持非对齐 GM 地址和任意长度）
// ============================================================================
template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void GroupedQuantMaxRegbase<T, U, RoundMode>::CopyInX(int64_t xLen, int64_t xInOffset)
{
    LocalTensor<T> xLocal = inQueueX_.AllocTensor<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(xLen * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams = {false, 0, 0, 0};
    DataCopyPad<T>(xLocal, xGm_[xInOffset], copyParams, padParams);
    inQueueX_.EnQue(xLocal);
}

// ============================================================================
// Compute：VF RegBase 计算 — 量化 + 取绝对值最大值
// ============================================================================
template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void GroupedQuantMaxRegbase<T, U, RoundMode>::Compute(int64_t dataCount, int64_t groupIndex)
{
    LocalTensor<T> xLocal = inQueueX_.DeQue<T>();
    LocalTensor<U> outLocal = outQueueY_.AllocTensor<U>();
    LocalTensor<float> tileMaxLocal = tileMaxBuf_.Get<float>();
    LocalTensor<float> groupMaxLocal = groupMaxBuf_.Get<float>();

    __local_mem__ T* xLocalAddr = (__local_mem__ T*)xLocal.GetPhyAddr();
    __local_mem__ U* outLocalAddr = (__local_mem__ U*)outLocal.GetPhyAddr();
    __local_mem__ float* tileMaxLocalAddr = (__local_mem__ float*)tileMaxLocal.GetPhyAddr();

    uint16_t vfLoopNum = (dataCount + VL_ - 1) / VL_;  // [FIX-3] 使用 VL_

    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<T> vregX;
        AscendC::Reg::RegTensor<float> vregFloatAbsT;
        AscendC::Reg::RegTensor<float> vregTileMaxFp32;
        AscendC::Reg::RegTensor<float> vregFloatX;
        AscendC::Reg::RegTensor<float> vregS;
        AscendC::Reg::RegTensor<float> vregFloatY;
        AscendC::Reg::RegTensor<U> vregY;

        AscendC::Reg::MaskReg mask = AscendC::Reg::CreateMask<float>();

        // 初始化 tileMax 为当前 group 已有的 running max
        // [FIX-6] 加载 groupMaxLocal[groupIndex] 作为初始值，确保跨 tile 累积
        float currentGroupMax = groupMaxLocal.GetValue(groupIndex);
        tileMaxLocal.SetValue(0, currentGroupMax);
        AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(vregTileMaxFp32, tileMaxLocalAddr);

        AscendC::Reg::Duplicate<float>(vregS, scaleValue_, mask);

        uint32_t count = dataCount;
        for (uint16_t i = 0; i < vfLoopNum; i++) {
            mask = AscendC::Reg::UpdateMask<float>(count);

            // Load x 并转换为 FP32
            if constexpr (IsSameType<T, float>::value) {
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(
                    vregFloatX, xLocalAddr + i * VL_);
            } else if constexpr (IsSameType<T, half>::value) {
                AscendC::Reg::DataCopy<half, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
                    vregX, xLocalAddr + i * VL_);
                AscendC::Reg::Cast<float, half, GroupedQuantMaxBase<T, U, RoundMode>::CAST_TRAIT_HALF_TO_FP32>(
                    vregFloatX, vregX, mask);
            } else if constexpr (IsSameType<T, bfloat16_t>::value) {
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(
                    vregX, xLocalAddr + i * VL_);
                AscendC::Reg::Cast<float, bfloat16_t, GroupedQuantMaxBase<T, U, RoundMode>::CAST_TRAIT_BF16_TO_FP32>(
                    vregFloatX, vregX, mask);
            }

            // |x| 并更新 tile max
            AscendC::Reg::Abs<float>(vregFloatAbsT, vregFloatX, mask);
            AscendC::Reg::Max<float>(vregTileMaxFp32, vregTileMaxFp32, vregFloatAbsT, mask);

            // y = x * scale
            AscendC::Reg::Mul(vregFloatY, vregFloatX, vregS, mask);

            // Cast FP32 → FP8 output
            if constexpr (IsSameType<U, hifloat8_t>::value) {
                AscendC::Reg::Cast<U, float, GroupedQuantMaxBase<T, U, RoundMode>::CAST_TRAIT_FP32_TO_HIFP8>(
                    vregY, vregFloatY, mask);
                AscendC::Reg::DataCopy<U, AscendC::Reg::StoreDist::DIST_PACK4_B32>(
                    outLocalAddr + i * VL_, vregY, mask);
            } else if constexpr (IsSameType<U, fp8_e5m2_t>::value) {
                AscendC::Reg::Cast<U, float, GroupedQuantMaxBase<T, U, RoundMode>::CAST_TRAIT_FP32_TO_FP8E5M2>(
                    vregY, vregFloatY, mask);
                AscendC::Reg::DataCopy<U, AscendC::Reg::StoreDist::DIST_PACK4_B32>(
                    outLocalAddr + i * VL_, vregY, mask);
            } else if constexpr (IsSameType<U, fp8_e4m3fn_t>::value) {
                AscendC::Reg::Cast<U, float, GroupedQuantMaxBase<T, U, RoundMode>::CAST_TRAIT_FP32_TO_FP8E4M3>(
                    vregY, vregFloatY, mask);
                AscendC::Reg::DataCopy<U, AscendC::Reg::StoreDist::DIST_PACK4_B32>(
                    outLocalAddr + i * VL_, vregY, mask);
            }

            count -= VL_;
        }

        // Reduce 向量寄存器中的 max 为标量
        AscendC::Reg::Reduce<AscendC::Reg::ReduceType::MAX>(vregTileMaxFp32, vregTileMaxFp32, mask);
        AscendC::Reg::DataCopy<float, AscendC::Reg::StoreDist::DIST_NORM>(tileMaxLocalAddr, vregTileMaxFp32, mask);
    }

    // [FIX-6] 将 tile 级别的 max 回写到 groupMaxLocal，维护 running max
    float tileMax = tileMaxLocal.GetValue(0);
    float prevMax = groupMaxLocal.GetValue(groupIndex);
    float newMax = (tileMax > prevMax) ? tileMax : prevMax;
    groupMaxLocal.SetValue(groupIndex, newMax);

    inQueueX_.FreeTensor(xLocal);
    outQueueY_.EnQue(outLocal);
}

// ============================================================================
// CopyOutY：从 UB 搬出 y 到 GM（DataCopyPad 支持任意长度）
// ============================================================================
template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void GroupedQuantMaxRegbase<T, U, RoundMode>::CopyOutY(int64_t yLen, int64_t yOutOffset)
{
    LocalTensor<U> outLocal = outQueueY_.DeQue<U>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(yLen * sizeof(U)), 0, 0, 0};
    DataCopyPad(yGm_[yOutOffset], outLocal, copyParams);
    outQueueY_.FreeTensor(outLocal);
}

// ============================================================================
// MergeAmax：全核同步后，core0 汇总各核各 group 的 max，输出最终 amax
// ============================================================================
template <typename T, typename U, uint64_t RoundMode>
__aicore__ inline void GroupedQuantMaxRegbase<T, U, RoundMode>::MergeAmax()
{
    SyncAll();

    if (coreIdx_ != 0) {
        return;
    }

    int64_t actualCoreNum = tilingData_->actualCoreNum;
    LocalTensor<float> amaxFp32Local = amaxBuf_.Get<float>();
    LocalTensor<float> dstLocal = reduceDstBuf_.Get<float>();

    // [FIX-7] 逐 group 进行 ReduceMax：
    // workspace 布局 [numGroups][actualCoreNum]
    // 每个 group 有 actualCoreNum 个值需要 reduce
    for (int64_t g = 0; g < numGroups_; ++g) {
        int64_t wsOffset = g * actualCoreNum;

        // [FIX-10] 清零 amaxBuf_ 防止 padding 脏数据影响 ReduceMax
        // ReduceMax 内部按 8 的倍数处理，超出 actualCoreNum 的部分需为 0
        int64_t alignedCount = ((actualCoreNum + FLOAT_ALIGN_ELEM - 1) / FLOAT_ALIGN_ELEM) * FLOAT_ALIGN_ELEM;
        Duplicate<float>(amaxFp32Local, 0.0f, alignedCount);

        // 从 workspace 搬入当前 group 的所有核 max 值
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(actualCoreNum * sizeof(float)), 0, 0, 0};
        DataCopyPad(amaxFp32Local, gmWorkspaceFp32_[wsOffset], copyParams, {false, 0, 0, 0});

        // MTE2→V 同步
        int32_t eventIDMTE2ToV = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V);
        SetFlag<AscendC::HardEvent::MTE2_V>(eventIDMTE2ToV);
        WaitFlag<AscendC::HardEvent::MTE2_V>(eventIDMTE2ToV);

        // ReduceMax 获取当前 group 的全局最大值
        ReduceMax<float>(dstLocal, amaxFp32Local, amaxFp32Local,
                         static_cast<int32_t>(actualCoreNum), false);

        // 将结果写出到 GM amax[g]
        if constexpr (IsSameType<T, float>::value) {
            int32_t eventIDVToMTE3 = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3);
            SetFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);
            WaitFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);

            DataCopyExtParams amaxCopyParams{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
            DataCopyPad(amaxGm_[g], dstLocal, amaxCopyParams);
        } else if constexpr (IsSameType<T, half>::value || IsSameType<T, bfloat16_t>::value) {
            // amax dtype == x dtype，需从 FP32 Cast 回 T
            LocalTensor<T> amaxCastLocal = amaxBuf_.Get<T>();
            Cast<T, float>(amaxCastLocal, dstLocal, RoundMode::CAST_RINT, 1);

            int32_t eventIDVToMTE3 = GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3);
            SetFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);
            WaitFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);

            DataCopyExtParams amaxCopyParams{1, static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
            DataCopyPad(amaxGm_[g], amaxCastLocal, amaxCopyParams);
        }
    }
}

} // namespace GroupedQuantMax
#endif // GROUPED_QUANT_MAX_REGBASE_REFER_H
