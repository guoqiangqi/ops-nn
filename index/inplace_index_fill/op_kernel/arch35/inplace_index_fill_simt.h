/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file inplace_index_fill_simt.h
 * \brief SIMT kernel implementation with dual-path optimization:
 *        Path A (sparse): iterate over indicesNum*P*Q, random write
 *        Path B (dense):  build mask bitmap, iterate over N*P*Q, sequential write
 */
#ifndef INPLACE_INDEX_FILL_SIMT_H_
#define INPLACE_INDEX_FILL_SIMT_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "inplace_index_fill_struct.h"
#include "simt_api/asc_simt.h"

namespace InplaceIndexFillSimt {
using namespace AscendC;
using namespace InplaceIndexFill;

// ============================================================================
// 前向声明：三个 SIMT 核函数
// ============================================================================

// MaskFill: 多线程并行构建 mask 位图
// 每个线程处理 indices 数组的一部分，将对应 mask[nIdx] 置 1
template <typename T_X, typename INDEX_TYPE, typename COM_T>
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_THREAD_NUM) inline void InplaceIndexFillSimtMaskFill(
    uint64_t blockIdx, uint64_t blockNum,
    __gm__ INDEX_TYPE* indices, __gm__ int8_t* mask,
    COM_T indicesNum, uint64_t n);

// ComputeByIndices (路径A): 稀疏场景，按 indicesNum*P*Q 遍历
// 每个线程从线性索引反算 (sliceId, pIdx, qIdx)，读 indices[sliceId] 得到 nIdx，随机写 y[offset]
template <typename T_X, typename INDEX_TYPE, typename COM_T>
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_THREAD_NUM) inline void InplaceIndexFillSimtComputeByIndices(
    __gm__ T_X* y, __gm__ INDEX_TYPE* indices, T_X value,
    COM_T total_num, COM_T p, COM_T n, COM_T q,
    COM_T slice_size, COM_T shift, COM_T magic,
    COM_T shift_q, COM_T magic_q);

// ComputeByN (路径B): 稠密场景，按 N*P*Q 顺序遍历
// 每个线程从线性索引 i 反算 nIdx，查 mask[nIdx]，若为 1 则顺序写 y[i]=value
template <typename T_X, typename INDEX_TYPE, typename COM_T>
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_THREAD_NUM) inline void InplaceIndexFillSimtComputeByN(
    __gm__ T_X* y, __gm__ int8_t* mask, T_X value,
    COM_T total_num, COM_T p, COM_T n, COM_T q,
    COM_T shift_n, COM_T magic_n,
    COM_T shift_q, COM_T magic_q);

// ============================================================================
// 主类定义
// ============================================================================
template <typename T_X, typename INDEX_TYPE, typename COM_T>
class InplaceIndexFillSimtImpl {
public:
    __aicore__ inline InplaceIndexFillSimtImpl(
        const InplaceIndexFill::InplaceIndexFillSimtTilingData* tilingData, TPipe* pipe)
        : pipe_(pipe), tilingData_(tilingData),
          blockIdx_(GetBlockIdx()), blockNum_(GetBlockNum()) {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR indices, GM_ADDR value, GM_ADDR workspace);
    __aicore__ inline void Process(__gm__ T_X* y, GM_ADDR workspace);

private:
    __aicore__ inline void BuildIndicesMask(GM_ADDR workspace);
    __aicore__ inline void CopyTensor();
    __aicore__ inline void CopyIn(int64_t offset, int64_t dataLen);
    __aicore__ inline void CopyOut(int64_t offset, int64_t dataLen);

private:
    TPipe* pipe_;                    // 管道对象，管理 UB 队列
    // 双缓冲队列：用于 x→y 的 SIMD 搬运流水线
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, SIMT_DB_BUFFER> dataQueue_;
    GlobalTensor<T_X> xGm_;         // x 输入的 GM 地址（带偏移）
    GlobalTensor<T_X> yGm_;         // y 输出的 GM 地址（带偏移）
    GlobalTensor<T_X> valueGm_;     // value 标量的 GM 地址
    GlobalTensor<INDEX_TYPE> indicesGm_;  // indices 数组的 GM 地址
    GlobalTensor<int8_t> maskGm_;   // mask 位图的 GM 地址（workspace 上）
    const InplaceIndexFill::InplaceIndexFillSimtTilingData* tilingData_;
    uint32_t blockIdx_ = 0;         // 当前核的 block ID
    uint64_t offset_ = 0;           // 当前核在 x/y 上的起始偏移
    uint32_t blockNum_ = 0;         // 总核数
    T_X fillValue;                  // 填充值（从 GM 读取后缓存）
};

// ============================================================================
// MaskFill 实现：构建 mask 位图
// ============================================================================
template <typename T_X, typename INDEX_TYPE, typename COM_T>
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_THREAD_NUM) inline void InplaceIndexFillSimtMaskFill(
    uint64_t blockIdx, uint64_t blockNum,
    __gm__ INDEX_TYPE* indices, __gm__ int8_t* mask,
    COM_T indicesNum, uint64_t n)
{
    // 计算全局线程 ID：blockIdx * 每核线程数 + 核内线程 ID
    COM_T threadIdx = static_cast<COM_T>(blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx());
    // 计算全局线程总数：总核数 * 每核线程数
    COM_T threadNum = static_cast<COM_T>(blockNum * Simt::GetThreadNum());

    // 每个线程以 stride=threadNum 遍历 indices 数组
    for (COM_T idx = threadIdx; idx < indicesNum; idx += threadNum) {
        // 读取 indices[idx]，处理负索引
        INDEX_TYPE nIdx = static_cast<INDEX_TYPE>(indices[idx]);
        nIdx = nIdx >= 0 ? nIdx : nIdx + n;
        // 越界检查：跳过无效索引
        if (nIdx < 0 || nIdx >= static_cast<INDEX_TYPE>(n)) {
            continue;
        }
        // 将 mask[nIdx] 置 1，表示该位置需要填充
        // 多线程可能同时写同一位置（indices 有重复），但写入值相同，结果正确
        mask[nIdx] = static_cast<int8_t>(1);
    }
}

// ============================================================================
// BuildIndicesMask：初始化 mask 并调用 MaskFill
// ============================================================================
template <typename T_X, typename INDEX_TYPE, typename COM_T>
__aicore__ inline void InplaceIndexFillSimtImpl<T_X, INDEX_TYPE, COM_T>::BuildIndicesMask(GM_ADDR workspace)
{
    // 将 workspace 内存设置为 mask 的 GlobalTensor，大小为 N 字节
    maskGm_.SetGlobalBuffer((__gm__ int8_t*)(workspace), tilingData_->n * sizeof(int8_t));

    // 只有核 0 负责将 mask 初始化为全 0
    if (blockIdx_ == 0) {
        InitOutput<int8_t>(maskGm_, tilingData_->n, int8_t(0));
    }
    // 核间同步：确保所有核看到 mask 已初始化完毕
    SyncAll();

    // 所有核并行填充 mask
    uint64_t n = tilingData_->n;
    COM_T indicesNum = static_cast<COM_T>(tilingData_->indicesNum);
    Simt::VF_CALL<InplaceIndexFillSimtMaskFill<T_X, INDEX_TYPE, COM_T>>(
        Simt::Dim3(SIMT_THREAD_NUM),
        blockIdx_, blockNum_,
        (__gm__ INDEX_TYPE*)(indicesGm_.GetPhyAddr()),
        (__gm__ int8_t*)(maskGm_.GetPhyAddr()),
        indicesNum, n);

    // 核间同步：确保所有核的 mask 填充完毕后再进入计算阶段
    SyncAll();
}

// ============================================================================
// Init：初始化 GM 地址和 UB 队列
// ============================================================================
template <typename T_X, typename INDEX_TYPE, typename COM_T>
__aicore__ inline void InplaceIndexFillSimtImpl<T_X, INDEX_TYPE, COM_T>::Init(
    GM_ADDR x, GM_ADDR y, GM_ADDR indices, GM_ADDR value, GM_ADDR workspace)
{
    // 设置 value 和 indices 的 GM 地址
    valueGm_.SetGlobalBuffer((__gm__ T_X*)(value));
    indicesGm_.SetGlobalBuffer((__gm__ INDEX_TYPE*)(indices));
    // 从 GM 读取 fillValue 标量并缓存到寄存器
    fillValue = valueGm_.GetValue(0);

    // 只有 blockIdx < simdUsedCoreNum 的核参与 x→y 搬运
    // 其余核只参与 SIMT 计算，不需要初始化搬运相关资源
    if (blockIdx_ >= tilingData_->simdUsedCoreNum) {
        return;
    }

    // 计算当前核在 x/y 上的起始偏移
    // 前 frontCoreNum 个核每个处理 loopsPerFrontCore 个 block
    // 后面的核每个处理 loopsPerTailCore 个 block
    if (blockIdx_ < tilingData_->frontCoreNum) {
        offset_ = blockIdx_ * tilingData_->loopsPerFrontCore * tilingData_->blockSize;
    } else {
        offset_ = (tilingData_->frontCoreNum * tilingData_->loopsPerFrontCore * tilingData_->blockSize)
                + ((blockIdx_ - tilingData_->frontCoreNum) * tilingData_->loopsPerTailCore * tilingData_->blockSize);
    }

    // 设置 x 和 y 的 GM 地址（带当前核的偏移）
    xGm_.SetGlobalBuffer((__gm__ T_X*)(x) + offset_);
    yGm_.SetGlobalBuffer((__gm__ T_X*)(y) + offset_);

    // 初始化双缓冲队列，每个 buffer 大小 = blockSize * sizeof(T_X)
    pipe_->InitBuffer(dataQueue_, SIMT_DB_BUFFER, tilingData_->blockSize * sizeof(T_X));
}

// ============================================================================
// CopyIn：从 xGm_ 搬运一个 block 到 UB（VECIN 队列）
// ============================================================================
template <typename T_X, typename INDEX_TYPE, typename COM_T>
__aicore__ inline void InplaceIndexFillSimtImpl<T_X, INDEX_TYPE, COM_T>::CopyIn(int64_t offset, int64_t dataLen)
{
    // DataCopyExtParams: {blockCount, blockLen, srcStride, dstStride, rsv}
    DataCopyExtParams inParams = {
        static_cast<uint16_t>(1),                        // blockCount: 搬运 1 个连续块
        static_cast<uint32_t>(dataLen * sizeof(T_X)),    // blockLen: 搬运字节数
        static_cast<uint32_t>(0),                        // srcStride: 源端无间隔
        static_cast<uint32_t>(0),                        // dstStride: 目的端无间隔
        static_cast<uint32_t>(0)                         // rsv: 保留字段
    };
    // padParams: 不需要 padding
    DataCopyPadExtParams<T_X> padParams = {
        false, static_cast<uint8_t>(0), static_cast<uint8_t>(0), static_cast<T_X>(0)
    };
    // 从队列分配一个 UB buffer
    LocalTensor<T_X> xLocal = dataQueue_.AllocTensor<T_X>();
    // 从 GM 搬运到 UB
    DataCopyPad(xLocal, xGm_[offset], inParams, padParams);
    // 入队，通知下游可以消费
    dataQueue_.EnQue(xLocal);
}

// ============================================================================
// CopyOut：从 UB（VECOUT 队列）搬运一个 block 到 yGm_
// ============================================================================
template <typename T_X, typename INDEX_TYPE, typename COM_T>
__aicore__ inline void InplaceIndexFillSimtImpl<T_X, INDEX_TYPE, COM_T>::CopyOut(int64_t offset, int64_t dataLen)
{
    DataCopyExtParams outParams = {
        static_cast<uint16_t>(1),                        // blockCount: 搬运 1 个连续块
        static_cast<uint32_t>(dataLen * sizeof(T_X)),    // blockLen: 搬运字节数
        static_cast<uint32_t>(0),                        // srcStride
        static_cast<uint32_t>(0),                        // dstStride
        static_cast<uint32_t>(0)                         // rsv
    };
    // 从队列取出已填充的 UB buffer
    LocalTensor<T_X> yLocal = dataQueue_.DeQue<T_X>();
    // 从 UB 搬运到 GM
    DataCopyPad(yGm_[offset], yLocal, outParams);
    // 释放 UB buffer 回队列
    dataQueue_.FreeTensor(yLocal);
}

// ============================================================================
// CopyTensor：将 x 完整拷贝到 y（SIMD 搬运）
// 只有 blockIdx < simdUsedCoreNum 的核执行此操作
// ============================================================================
template <typename T_X, typename INDEX_TYPE, typename COM_T>
__aicore__ inline void InplaceIndexFillSimtImpl<T_X, INDEX_TYPE, COM_T>::CopyTensor()
{
    // 非搬运核直接返回
    if (blockIdx_ >= tilingData_->simdUsedCoreNum) {
        return;
    }

    // 确定当前核的循环次数
    int64_t loopSize = blockIdx_ < tilingData_->frontCoreNum
        ? tilingData_->loopsPerFrontCore
        : tilingData_->loopsPerTailCore;

    // 处理前 loopSize-1 个完整 block
    int64_t offset = 0;
    for (int64_t idx = 0; idx < loopSize - 1; idx++) {
        offset = idx * tilingData_->blockSize;
        CopyIn(offset, tilingData_->blockSize);
        CopyOut(offset, tilingData_->blockSize);
    }

    // 处理最后一个 block（可能是尾块，大小不同）
    offset = (loopSize - 1) * tilingData_->blockSize;
    int64_t dataLen = tilingData_->blockSize;
    // 最后一个核的最后一个 block 使用 tailBlockSize
    if (blockIdx_ == tilingData_->simdUsedCoreNum - 1) {
        dataLen = tilingData_->tailBlockSize;
    }
    CopyIn(offset, dataLen);
    CopyOut(offset, dataLen);
}

// ============================================================================
// Process：主流程，选择路径A或路径B执行
// ============================================================================
template <typename T_X, typename INDEX_TYPE, typename COM_T>
__aicore__ inline void InplaceIndexFillSimtImpl<T_X, INDEX_TYPE, COM_T>::Process(
    __gm__ T_X* y, GM_ADDR workspace)
{
    // 第一步：将 x 完整拷贝到 y（inplace 操作需要先拷贝）
    CopyTensor();

    // 核间同步：确保所有核的搬运完成后再开始 SIMT 计算
    SyncAll();

    // 读取 tiling 参数
    COM_T p = static_cast<COM_T>(tilingData_->p);
    COM_T q = static_cast<COM_T>(tilingData_->q);
    COM_T n = static_cast<COM_T>(tilingData_->n);

    // 第二层运行时分支：根据 indicesNum 与 N 的比值选择路径
    if (tilingData_->indicesNum * 5 <= tilingData_->n) {
        // ================================================================
        // 路径A：稀疏场景（indicesNum * 5 <= N）
        // 遍历量 = indicesNum * P * Q（较小）
        // 缺点：随机读 indices + 随机写 y，但因为遍历量小，总体仍然快
        // ================================================================
        COM_T process_num = static_cast<COM_T>(tilingData_->indicesNum * p * q);
        // slice_size = P * Q，用于从线性索引反算 sliceId
        COM_T slice_size = static_cast<COM_T>(p * q);

        // 预计算 magic number 除法参数（替代昂贵的整数除法）
        COM_T shift = 0;
        COM_T magic = 0;
        GetUintDivMagicAndShift(magic, shift, slice_size);

        COM_T shift_q = 0;
        COM_T magic_q = 0;
        GetUintDivMagicAndShift(magic_q, shift_q, q);

        // 调用路径A的 SIMT 核函数
        Simt::VF_CALL<InplaceIndexFillSimtComputeByIndices<T_X, INDEX_TYPE, COM_T>>(
            Simt::Dim3{SIMT_THREAD_NUM},
            y, (__gm__ INDEX_TYPE*)indicesGm_.GetPhyAddr(),
            fillValue, process_num, p, n, q,
            slice_size, shift, magic, shift_q, magic_q);
    } else {
        // ================================================================
        // 路径B：稠密场景（indicesNum * 5 > N）
        // 先构建 mask 位图，再按 N*P*Q 顺序遍历
        // 优点：顺序写 y[i]，100% 缓存命中，零写冲突
        // ================================================================
        BuildIndicesMask(workspace);

        COM_T process_num = static_cast<COM_T>(tilingData_->n * p * q);

        // 预计算 magic number 除法参数
        COM_T shift_n = 0;
        COM_T magic_n = 0;
        GetUintDivMagicAndShift(magic_n, shift_n, n);

        COM_T shift_q = 0;
        COM_T magic_q = 0;
        GetUintDivMagicAndShift(magic_q, shift_q, q);

        // 调用路径B的 SIMT 核函数
        Simt::VF_CALL<InplaceIndexFillSimtComputeByN<T_X, INDEX_TYPE, COM_T>>(
            Simt::Dim3{SIMT_THREAD_NUM},
            y, (__gm__ int8_t*)maskGm_.GetPhyAddr(),
            fillValue, process_num, p, n, q,
            shift_n, magic_n, shift_q, magic_q);
    }
}

// ============================================================================
// 路径A 核函数：ComputeByIndices
// 适用于稀疏场景（indicesNum 远小于 N）
// 遍历空间：indicesNum * P * Q
// ============================================================================
template <typename T_X, typename INDEX_TYPE, typename COM_T>
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_THREAD_NUM) inline void InplaceIndexFillSimtComputeByIndices(
    __gm__ T_X* y, __gm__ INDEX_TYPE* indices, T_X value,
    COM_T total_num, COM_T p, COM_T n, COM_T q,
    COM_T slice_size, COM_T shift, COM_T magic,
    COM_T shift_q, COM_T magic_q)
{
    // 计算全局线程 ID 和总线程数
    COM_T threadIdx = static_cast<COM_T>(Simt::GetBlockIdx() * Simt::GetThreadNum() + Simt::GetThreadIdx());
    COM_T threadNum = static_cast<COM_T>(Simt::GetBlockNum() * Simt::GetThreadNum());

    for (COM_T i = threadIdx; i < total_num; i += threadNum) {
        // 从线性索引 i 反算三维坐标：
        // i 的布局是 [indicesNum, P, Q]，即 i = sliceId * (P*Q) + pIdx * Q + qIdx
        // sliceId = i / slice_size（slice_size = P*Q）
        COM_T sliceId = Simt::UintDiv(i, magic, shift);
        // innerId = i - sliceId * slice_size = pIdx * Q + qIdx
        COM_T innerId = i - (sliceId * slice_size);

        // 从 indices 数组读取 nIdx（随机读）
        INDEX_TYPE nIdx = static_cast<INDEX_TYPE>(indices[sliceId]);
        // 处理负索引：Python 风格的负索引转换
        nIdx = nIdx >= 0 ? nIdx : nIdx + n;
        // 越界检查
        if (nIdx < 0 || nIdx >= static_cast<INDEX_TYPE>(n)) {
            continue;
        }

        // 从 innerId 反算 pIdx 和 qIdx
        // pIdx = innerId / Q
        COM_T pIdx = Simt::UintDiv(innerId, magic_q, shift_q);
        // qIdx = innerId - pIdx * Q = innerId % Q
        COM_T qOffset = innerId - (pIdx * q);

        // 计算目标地址：y 的布局是 [P, N, Q]
        // offset = pIdx * N * Q + nIdx * Q + qIdx
        COM_T offset = pIdx * n * q + nIdx * q + qOffset;
        // 写入填充值（随机写）
        y[offset] = value;
    }
}

// ============================================================================
// 路径B 核函数：ComputeByN
// 适用于稠密场景（indicesNum 接近或超过 N）
// 遍历空间：N * P * Q（即 x 的全部元素）
// ============================================================================
template <typename T_X, typename INDEX_TYPE, typename COM_T>
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_THREAD_NUM) inline void InplaceIndexFillSimtComputeByN(
    __gm__ T_X* y, __gm__ int8_t* mask, T_X value,
    COM_T total_num, COM_T p, COM_T n, COM_T q,
    COM_T shift_n, COM_T magic_n,
    COM_T shift_q, COM_T magic_q)
{
    // 计算全局线程 ID 和总线程数
    COM_T threadIdx = static_cast<COM_T>(Simt::GetBlockIdx() * Simt::GetThreadNum() + Simt::GetThreadIdx());
    COM_T threadNum = static_cast<COM_T>(Simt::GetBlockNum() * Simt::GetThreadNum());

    for (COM_T i = threadIdx; i < total_num; i += threadNum) {
        // 从线性索引 i 反算 nIdx：
        // y 的布局是 [P, N, Q]，即 i = pIdx * N * Q + nIdx * Q + qIdx
        // 先算 pnIdx = i / Q（得到 pIdx*N + nIdx）
        COM_T pnIdx = Simt::UintDiv(i, magic_q, shift_q);
        // 再算 pIdx = pnIdx / N
        COM_T pIdx = Simt::UintDiv(pnIdx, magic_n, shift_n);
        // nIdx = pnIdx - pIdx * N = pnIdx % N
        COM_T nIdx = pnIdx - (pIdx * n);

        // 查 mask 位图：如果 mask[nIdx]==0，说明该 n 位置不需要填充，跳过
        // mask 很小（N 字节），100% 驻留 DCache，读取延迟极低
        if (mask[nIdx] == 0) {
            continue;
        }
        // 顺序写：y[i] = value
        // i 是严格递增的，写地址天然连续，硬件可合并写请求
        y[i] = value;
    }
}

} // namespace InplaceIndexFillSimt

#endif // INPLACE_INDEX_FILL_SIMT_H_
