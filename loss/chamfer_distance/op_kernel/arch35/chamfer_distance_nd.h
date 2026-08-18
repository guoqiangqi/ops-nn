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
 * \file chamfer_distance_nd.h
 * \brief ChamferDistance arch35 内核: 逐查询点对另一点集做最小平方距离 + argmin 归约
 *
 * 输入布局 (2, B, N): xyz[0] 为全部 x 坐标、xyz[1] 为全部 y 坐标(见 01 §6.1)。
 * 调度: B*N 个查询点摊平分核; 每个查询点内, 被查集合按段过 UB, 段内一次
 *       ReduceMin(calIndex=true) 出(最小值, 段内下标), 跨段用标量严格小于更新。
 */

#ifndef CHAMFER_DISTANCE_ND_H
#define CHAMFER_DISTANCE_ND_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "../inc/platform.h"
#include "chamfer_distance_tiling_data.h"

namespace ChamferDistance {
using namespace AscendC;
using AscendC::MicroAPI::LoadDist;
using AscendC::MicroAPI::MaskPattern;
using AscendC::MicroAPI::MaskReg;
using AscendC::MicroAPI::RegTensor;
using AscendC::MicroAPI::UpdateMask;

// VF 计算段: 一次算一段被查点到查询点的平方距离。
// 范式照 activation/relu6_d 的工作实现 —— __simd_vf__ 自由函数 + 每轮 UpdateMask(剩余元素数) + 裸指针推进;
// 成员函数里包 __VEC_SCOPE__ 再配 AddrReg/三元选 mask 会触发后端 "Unsupported Inst must be hoisted"。
constexpr static AscendC::MicroAPI::CastTrait g_cdCastWiden = {
    AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN, AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN};

__simd_vf__ inline void ChamferDistVF(__ubuf__ float* distAddr, __ubuf__ float* xAddr, __ubuf__ float* yAddr,
                                      float negX1, float negY1, uint32_t count, uint32_t fp32Lane, uint16_t repeatTimes)
{
    AscendC::MicroAPI::RegTensor<float> dx;
    AscendC::MicroAPI::RegTensor<float> dy;
    AscendC::MicroAPI::RegTensor<float> sqX;
    AscendC::MicroAPI::RegTensor<float> sqY;
    AscendC::MicroAPI::MaskReg mask;

    for (uint16_t i = 0; i < repeatTimes; ++i) {
        uint32_t rem = count - static_cast<uint32_t>(i) * fp32Lane;
        mask = AscendC::MicroAPI::UpdateMask<float>(rem);
        AscendC::MicroAPI::LoadAlign(dx, xAddr + i * fp32Lane);
        AscendC::MicroAPI::LoadAlign(dy, yAddr + i * fp32Lane);
        // d = (x2 - x1)^2 + (y2 - y1)^2, 标量用加负值
        AscendC::MicroAPI::Adds(dx, dx, negX1, mask);
        AscendC::MicroAPI::Adds(dy, dy, negY1, mask);
        AscendC::MicroAPI::Mul(sqX, dx, dx, mask);
        AscendC::MicroAPI::Mul(sqY, dy, dy, mask);
        AscendC::MicroAPI::Add(sqX, sqX, sqY, mask);
        AscendC::MicroAPI::StoreAlign(distAddr + i * fp32Lane, sqX, mask);
    }
}

template <typename T>
class ChamferDistanceND {
public:
    __aicore__ inline ChamferDistanceND() {}

    __aicore__ inline void Init(GM_ADDR xyz1, GM_ADDR xyz2, GM_ADDR dist1, GM_ADDR dist2, GM_ADDR idx1, GM_ADDR idx2,
                                const ChamferDistanceArch35TilingData* tiling, TPipe* pipe);
    __aicore__ inline void Process();

private:
    // 一个方向: query 集合逐点扫 scan 集合, 结果落 dist/idx
    __aicore__ inline void RunDirection(const GlobalTensor<T>& queryGm, const GlobalTensor<T>& scanGm,
                                        const GlobalTensor<T>& distGm, const GlobalTensor<int32_t>& idxGm);
    __aicore__ inline void CopyInQuery(const GlobalTensor<T>& queryGm, int64_t taskBase, int64_t len);
    __aicore__ inline void CopyInScan(const GlobalTensor<T>& scanGm, int64_t base, int64_t len);
    __aicore__ inline void CalcDistVec(int64_t len, float x1, float y1);
    __aicore__ inline void ReduceChunk(int64_t len, float& segMin, int32_t& segIdx);
    __aicore__ inline void FlushOut(const GlobalTensor<T>& distGm, const GlobalTensor<int32_t>& idxGm, int64_t taskBase,
                                    int64_t count);

    __aicore__ inline int64_t AlignUp(int64_t x, int64_t base) const { return (x + base - 1) / base * base; }

    TPipe* pipe_ = nullptr;
    GlobalTensor<T> xyz1Gm_;
    GlobalTensor<T> xyz2Gm_;
    GlobalTensor<T> dist1Gm_;
    GlobalTensor<T> dist2Gm_;
    GlobalTensor<int32_t> idx1Gm_;
    GlobalTensor<int32_t> idx2Gm_;

    // x/y 分成两块独立缓冲: 放同一块里用元素偏移取 y, 在 fp16 下偏移只有 VL 的一半字节数,
    // 不满足向量访存对齐, 真机报 VEC_ERROR。
    TQue<TPosition::VECIN, 1> scanXQue_; // 被查段的 x(原始 dtype)
    TQue<TPosition::VECIN, 1> scanYQue_; // 被查段的 y(原始 dtype)
    TBuf<TPosition::VECCALC> xF32Buf_;   // fp16 输入搬入后转 fp32 的暂存(fp32 输入不占用)
    TBuf<TPosition::VECCALC> yF32Buf_;
    // 查询点 x/y 也必须分成两块: 同一块里用元素偏移取 y, 在 fp16 下偏移只有 16B,
    // 不满足 UB 搬运的 32B 对齐(与 scan 缓冲同源的坑)
    TBuf<TPosition::VECCALC> queryXBuf_;
    TBuf<TPosition::VECCALC> queryYBuf_; // 当前输出块的查询点 x/y(原始 dtype)
    TBuf<TPosition::VECCALC> distBuf_;   // 段内距离(fp32)
    TBuf<TPosition::VECCALC> workBuf_;   // ReduceMin 的 work tensor
    TBuf<TPosition::VECCALC> redBuf_;    // ReduceMin 的输出(值 + 下标)
    TQue<TPosition::VECOUT, 1> outDistQue_;
    TQue<TPosition::VECOUT, 1> outIdxQue_;

    int64_t b_ = 0;
    int64_t n_ = 0;
    int64_t planeSize_ = 0; // B*N, x 平面与 y 平面的间距
    int64_t taskNum_ = 0;
    int64_t colsPerChunk_ = 0;
    int64_t chunkNum_ = 0;
    int64_t startTask_ = 0;
    int64_t endTask_ = 0;
    int64_t outTileLen_ = 0;

protected:
    constexpr static uint32_t BLOCK_SIZE = platform::GetUbBlockSize();
    constexpr static uint32_t VL_FP32 = platform::GetVRegSize() / sizeof(float);
    // 跨段最小值的初值必须是 +inf, 不能用 3.4e38 之类的"极大值"哨兵:
    // 坐标取到 fp32 极值域时真实距离会溢出成 inf, 而 `inf < 3.4e38` 为假 → 哨兵反而赢过真实值,
    // 输出 3.4e38 而不是 inf(真机实测过的缺陷)。
    constexpr static float DIST_INIT_VALUE = __builtin_inff();
};

template <typename T>
__aicore__ inline void ChamferDistanceND<T>::Init(GM_ADDR xyz1, GM_ADDR xyz2, GM_ADDR dist1, GM_ADDR dist2,
                                                  GM_ADDR idx1, GM_ADDR idx2,
                                                  const ChamferDistanceArch35TilingData* tiling, TPipe* pipe)
{
    pipe_ = pipe;
    b_ = tiling->b;
    n_ = tiling->n;
    planeSize_ = b_ * n_;
    taskNum_ = tiling->taskNum;
    colsPerChunk_ = tiling->colsPerChunk;
    chunkNum_ = tiling->chunkNum;

    int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    startTask_ = blockIdx * tiling->tasksPerCore;
    int64_t myTasks = (blockIdx == tiling->realCoreNum - 1) ? tiling->tailTasks : tiling->tasksPerCore;
    endTask_ = startTask_ + myTasks;

    xyz1Gm_.SetGlobalBuffer((__gm__ T*)xyz1);
    xyz2Gm_.SetGlobalBuffer((__gm__ T*)xyz2);
    dist1Gm_.SetGlobalBuffer((__gm__ T*)dist1);
    dist2Gm_.SetGlobalBuffer((__gm__ T*)dist2);
    idx1Gm_.SetGlobalBuffer((__gm__ int32_t*)idx1);
    idx2Gm_.SetGlobalBuffer((__gm__ int32_t*)idx2);

    // 输出按 32B 整块攒够再落盘, 避免逐点写 GM
    outTileLen_ = static_cast<int64_t>(BLOCK_SIZE / sizeof(int32_t));
    int64_t chunkAlign = AlignUp(colsPerChunk_, static_cast<int64_t>(VL_FP32));
    pipe_->InitBuffer(scanXQue_, 1, static_cast<uint32_t>(chunkAlign * sizeof(T)));
    pipe_->InitBuffer(scanYQue_, 1, static_cast<uint32_t>(chunkAlign * sizeof(T)));
    if constexpr (sizeof(T) == sizeof(half)) {
        pipe_->InitBuffer(xF32Buf_, static_cast<uint32_t>(chunkAlign * sizeof(float)));
        pipe_->InitBuffer(yF32Buf_, static_cast<uint32_t>(chunkAlign * sizeof(float)));
    }
    pipe_->InitBuffer(distBuf_, static_cast<uint32_t>(chunkAlign * sizeof(float)));
    pipe_->InitBuffer(workBuf_, static_cast<uint32_t>(chunkAlign * sizeof(float)));
    pipe_->InitBuffer(queryXBuf_, static_cast<uint32_t>(outTileLen_ * sizeof(T)));
    pipe_->InitBuffer(queryYBuf_, static_cast<uint32_t>(outTileLen_ * sizeof(T)));
    pipe_->InitBuffer(redBuf_, BLOCK_SIZE);
    pipe_->InitBuffer(outDistQue_, 1, static_cast<uint32_t>(outTileLen_ * sizeof(T)));
    pipe_->InitBuffer(outIdxQue_, 1, static_cast<uint32_t>(outTileLen_ * sizeof(int32_t)));
}

template <typename T>
__aicore__ inline void ChamferDistanceND<T>::Process()
{
    if (taskNum_ <= 0 || n_ <= 0 || startTask_ >= endTask_) {
        return;
    }
    RunDirection(xyz1Gm_, xyz2Gm_, dist1Gm_, idx1Gm_); // set1 -> set2
    RunDirection(xyz2Gm_, xyz1Gm_, dist2Gm_, idx2Gm_); // set2 -> set1
}

template <typename T>
__aicore__ inline void ChamferDistanceND<T>::CopyInQuery(const GlobalTensor<T>& queryGm, int64_t taskBase, int64_t len)
{
    LocalTensor<T> xBuf = queryXBuf_.template Get<T>();
    LocalTensor<T> yBuf = queryYBuf_.template Get<T>();
    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = static_cast<uint32_t>(len * sizeof(T));
    params.srcStride = 0;
    params.dstStride = 0;
    DataCopyPadExtParams<T> pad;
    pad.isPad = true;
    pad.leftPadding = 0;
    pad.rightPadding = 0;
    pad.paddingValue = static_cast<T>(0);

    // x 平面与 y 平面在 GM 中相隔 B*N 个元素(布局 (2, B, N))
    AscendC::DataCopyPad(xBuf, queryGm[taskBase], params, pad);
    AscendC::DataCopyPad(yBuf, queryGm[planeSize_ + taskBase], params, pad);
    AscendC::PipeBarrier<PIPE_ALL>();
}

template <typename T>
__aicore__ inline void ChamferDistanceND<T>::CopyInScan(const GlobalTensor<T>& scanGm, int64_t base, int64_t len)
{
    LocalTensor<T> xBuf = scanXQue_.template AllocTensor<T>();
    LocalTensor<T> yBuf = scanYQue_.template AllocTensor<T>();

    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = static_cast<uint32_t>(len * sizeof(T));
    params.srcStride = 0;
    params.dstStride = 0;
    DataCopyPadExtParams<T> pad;
    pad.isPad = true;
    pad.leftPadding = 0;
    pad.rightPadding = static_cast<uint8_t>(AlignUp(len, static_cast<int64_t>(BLOCK_SIZE / sizeof(T))) - len);
    pad.paddingValue = static_cast<T>(0);

    // x 平面与 y 平面在 GM 中相隔 B*N 个元素(布局 (2, B, N))
    AscendC::DataCopyPad(xBuf, scanGm[base], params, pad);
    AscendC::DataCopyPad(yBuf, scanGm[planeSize_ + base], params, pad);
    scanXQue_.template EnQue<T>(xBuf);
    scanYQue_.template EnQue<T>(yBuf);
}

template <typename T>
__aicore__ inline void ChamferDistanceND<T>::CalcDistVec(int64_t len, float x1, float y1)
{
    LocalTensor<T> xBuf = scanXQue_.template DeQue<T>();
    LocalTensor<T> yBuf = scanYQue_.template DeQue<T>();
    LocalTensor<float> distBuf = distBuf_.template Get<float>();

    uint32_t fp32Lane = VL_FP32;
    uint16_t repeatTimes = static_cast<uint16_t>((len + fp32Lane - 1) / fp32Lane);
    int64_t alignLen = AlignUp(len, static_cast<int64_t>(VL_FP32));

    __ubuf__ float* xAddr = nullptr;
    __ubuf__ float* yAddr = nullptr;
    if constexpr (sizeof(T) == sizeof(half)) {
        // fp16 在搬入后整段转 fp32, VF 主体只跑 fp32 一条路径:
        // VF 内用 DIST_UNPACK_B16 边载边转会触发真机 VEC_ERROR, 且两条路径也更难对齐行为
        LocalTensor<float> xF32 = xF32Buf_.template Get<float>();
        LocalTensor<float> yF32 = yF32Buf_.template Get<float>();
        AscendC::Cast(xF32, xBuf, AscendC::RoundMode::CAST_NONE, static_cast<int32_t>(alignLen));
        AscendC::Cast(yF32, yBuf, AscendC::RoundMode::CAST_NONE, static_cast<int32_t>(alignLen));
        AscendC::PipeBarrier<PIPE_V>();
        xAddr = (__ubuf__ float*)xF32.GetPhyAddr();
        yAddr = (__ubuf__ float*)yF32.GetPhyAddr();
    } else {
        xAddr = (__ubuf__ float*)xBuf.GetPhyAddr();
        yAddr = (__ubuf__ float*)yBuf.GetPhyAddr();
    }
    ChamferDistVF((__ubuf__ float*)distBuf.GetPhyAddr(), xAddr, yAddr, -x1, -y1, static_cast<uint32_t>(len), fp32Lane,
                  repeatTimes);

    scanXQue_.FreeTensor(xBuf);
    scanYQue_.FreeTensor(yBuf);
}

template <typename T>
__aicore__ inline void ChamferDistanceND<T>::ReduceChunk(int64_t len, float& segMin, int32_t& segIdx)
{
    LocalTensor<float> distBuf = distBuf_.template Get<float>();
    LocalTensor<float> workBuf = workBuf_.template Get<float>();
    LocalTensor<float> redBuf = redBuf_.template Get<float>();

    // calIndex=true: redBuf[0] 为最小值, redBuf[1] 为其下标(按位存放, 需重解释为整数)
    AscendC::ReduceMin<float>(redBuf, distBuf, workBuf, static_cast<int32_t>(len), true);
    AscendC::PipeBarrier<PIPE_V>();
    segMin = redBuf.GetValue(0);
    segIdx = static_cast<int32_t>(redBuf.template ReinterpretCast<uint32_t>().GetValue(1));
}

template <typename T>
__aicore__ inline void ChamferDistanceND<T>::FlushOut(const GlobalTensor<T>& distGm, const GlobalTensor<int32_t>& idxGm,
                                                      int64_t taskBase, int64_t count)
{
    LocalTensor<T> outDist = outDistQue_.template DeQue<T>();
    LocalTensor<int32_t> outIdx = outIdxQue_.template DeQue<int32_t>();

    DataCopyExtParams distParams;
    distParams.blockCount = 1;
    distParams.blockLen = static_cast<uint32_t>(count * sizeof(T));
    distParams.srcStride = 0;
    distParams.dstStride = 0;
    AscendC::DataCopyPad(distGm[taskBase], outDist, distParams);

    DataCopyExtParams idxParams = distParams;
    idxParams.blockLen = static_cast<uint32_t>(count * sizeof(int32_t));
    AscendC::DataCopyPad(idxGm[taskBase], outIdx, idxParams);

    outDistQue_.FreeTensor(outDist);
    outIdxQue_.FreeTensor(outIdx);
}

template <typename T>
__aicore__ inline void ChamferDistanceND<T>::RunDirection(const GlobalTensor<T>& queryGm, const GlobalTensor<T>& scanGm,
                                                          const GlobalTensor<T>& distGm,
                                                          const GlobalTensor<int32_t>& idxGm)
{
    LocalTensor<T> queryXBuf = queryXBuf_.template Get<T>();
    LocalTensor<T> queryYBuf = queryYBuf_.template Get<T>();
    int64_t task = startTask_;
    while (task < endTask_) {
        int64_t tileLen = (endTask_ - task) < outTileLen_ ? (endTask_ - task) : outTileLen_;
        CopyInQuery(queryGm, task, tileLen);

        LocalTensor<T> outDist = outDistQue_.template AllocTensor<T>();
        LocalTensor<int32_t> outIdx = outIdxQue_.template AllocTensor<int32_t>();
        for (int64_t k = 0; k < tileLen; ++k) {
            float x1 = static_cast<float>(queryXBuf.GetValue(k));
            float y1 = static_cast<float>(queryYBuf.GetValue(k));
            int64_t bIdx = (task + k) / n_;

            float best = DIST_INIT_VALUE;
            int32_t bestIdx = 0;
            for (int64_t c = 0; c < chunkNum_; ++c) {
                int64_t colOff = c * colsPerChunk_;
                int64_t len = (n_ - colOff) < colsPerChunk_ ? (n_ - colOff) : colsPerChunk_;
                CopyInScan(scanGm, bIdx * n_ + colOff, len);
                CalcDistVec(len, x1, y1);
                float segMin = DIST_INIT_VALUE;
                int32_t segIdx = 0;
                ReduceChunk(len, segMin, segIdx);
                // 严格小于: 并列时保留更早的段, 与"取最小下标"一致
                if (segMin < best) {
                    best = segMin;
                    bestIdx = static_cast<int32_t>(colOff) + segIdx;
                }
            }
            outDist.SetValue(k, static_cast<T>(best));
            outIdx.SetValue(k, bestIdx);
        }
        outDistQue_.template EnQue<T>(outDist);
        outIdxQue_.template EnQue<int32_t>(outIdx);
        FlushOut(distGm, idxGm, task, tileLen);
        task += tileLen;
    }
}

} // namespace ChamferDistance

#endif // CHAMFER_DISTANCE_ND_H
