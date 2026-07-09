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
 * \file max_unpool3d_fused.h
 * \brief 纯 NPU(aicore) 融合 MaxUnpool3d 散射。语义：out[r, idx[r,i]] = self[r,i]，碰撞按 i 升序覆盖
 *        (numpy 末次写赢)。值按位宽 reinterpret 成 int16(纯字节搬运)。
 *
 *  v2 分桶(O(k))：每核每行四趟——
 *    Pass1 直方图：扫 k 个 idx，count[idx>>shift]++（标量 4 连读）。
 *    Pass2 前缀和：offset[b]/cursor[b]（每桶对齐 16，避免 flush 越界邻桶）。
 *    Pass3 放置：扫 k 个 (idx,val)，按 i 序写入 UB 每桶 FIFO；FIFO 满 D 个则 DataCopy 突发 flush 到 GM
 *               桶区 bktWS[cursor[b]]（合并散射写为顺序突发，避开 32B padding 越界）。桶内保持 i 序。
 *    Pass4 逐 tile：UB tile 清零→流式读本桶 cnt_b 个更新→按 i 序 SetValue 进 tile(末次写赢)→单次写出。
 */
#ifndef __MAX_UNPOOL3D_FUSED_H__
#define __MAX_UNPOOL3D_FUSED_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "max_unpool3d_fused_tiling_data.h"
#include "max_unpool3d_fused_tiling_key.h"

namespace NsMaxUnpool3dFused {

using namespace AscendC;

constexpr uint32_t UPD_CHUNK = 8192; // 流式块（pass1/3 载更新、pass4 载桶）

template <typename TV, typename TI>
class MaxUnpool3dFused {
public:
    __aicore__ inline MaxUnpool3dFused() {}

    __aicore__ inline void Init(GM_ADDR self, GM_ADDR indices, GM_ADDR out, GM_ADDR workspace,
                                const MaxUnpool3dFusedTilingData* t)
    {
        rows_ = t->rows;
        m_ = t->m;
        k_ = t->k;
        tileLen_ = t->tileLen;
        numTiles_ = t->numTiles;
        shift_ = t->shift;
        fifoDepth_ = t->fifoDepth;
        bktStride_ = t->bktStride;
        int64_t usedCore = t->usedCoreNum;

        int64_t blk = GetBlockIdx();
        int64_t base = t->rowsPerCore;
        int64_t fc = t->frontCoreNum;
        if (blk < fc) {
            rowStart_ = blk * (base + 1);
            rowEnd_ = rowStart_ + (base + 1);
        } else {
            rowStart_ = fc * (base + 1) + (blk - fc) * base;
            rowEnd_ = rowStart_ + base;
        }
        if (rowEnd_ > rows_)
            rowEnd_ = rows_;

        selfGm_.SetGlobalBuffer((__gm__ TV*)self);
        idxGm_.SetGlobalBuffer((__gm__ TI*)indices);
        outGm_.SetGlobalBuffer((__gm__ TV*)out);

        // GM 桶区（跳过系统 16MB 前缀）：bktIdx[usedCore*stride] 紧接 bktVal[usedCore*stride]
        __gm__ uint8_t* ws = AscendC::GetUserWorkspace(workspace);
        __gm__ int32_t* bktIdxBase = (__gm__ int32_t*)ws;
        __gm__ int16_t* bktValBase = (__gm__ int16_t*)(ws + (uint64_t)usedCore * bktStride_ * sizeof(int32_t));
        bktIdxGm_.SetGlobalBuffer(bktIdxBase + (uint64_t)blk * bktStride_, bktStride_);
        bktValGm_.SetGlobalBuffer(bktValBase + (uint64_t)blk * bktStride_, bktStride_);

        pipe_.InitBuffer(metaBuf_, 4 * numTiles_ * sizeof(int32_t)); // count/offset/cursor/fifoCnt
        // bigBuf：max(pass3, pass4)
        uint32_t pass4 = (uint32_t)tileLen_ * sizeof(TV) + UPD_CHUNK * sizeof(int32_t) + UPD_CHUNK * sizeof(int16_t);
        uint32_t pass3 = UPD_CHUNK * sizeof(int32_t) + UPD_CHUNK * sizeof(int16_t) +
                         (uint32_t)numTiles_ * fifoDepth_ * sizeof(int32_t) +
                         (uint32_t)numTiles_ * fifoDepth_ * sizeof(int16_t);
        bigBytes_ = pass4 > pass3 ? pass4 : pass3;
        pipe_.InitBuffer(bigBuf_, bigBytes_);
    }

    __aicore__ inline void Process()
    {
        LocalTensor<int32_t> meta = metaBuf_.Get<int32_t>();
        LocalTensor<int32_t> count = meta;
        LocalTensor<int32_t> offset = meta[numTiles_];
        LocalTensor<int32_t> cursor = meta[2 * numTiles_];
        LocalTensor<int32_t> fcnt = meta[3 * numTiles_];

        eM2S_ = (int32_t)GetTPipePtr()->FetchEventID(HardEvent::MTE2_S);
        eSM2_ = (int32_t)GetTPipePtr()->FetchEventID(HardEvent::S_MTE2);
        eSM3_ = (int32_t)GetTPipePtr()->FetchEventID(HardEvent::S_MTE3);
        eM3S_ = (int32_t)GetTPipePtr()->FetchEventID(HardEvent::MTE3_S);
        eVS_ = (int32_t)GetTPipePtr()->FetchEventID(HardEvent::V_S);
        eM3V_ = (int32_t)GetTPipePtr()->FetchEventID(HardEvent::MTE3_V);

        for (int64_t r = rowStart_; r < rowEnd_; ++r) {
            Histogram(count, r);
            PrefixSum(count, offset, cursor, fcnt);
            Place(offset, cursor, fcnt, r);
            ScatterTiles(count, offset, r);
        }
    }

private:
    // Pass1：直方图
    __aicore__ inline void Histogram(LocalTensor<int32_t>& count, int64_t r)
    {
        for (int64_t b = 0; b < numTiles_; ++b)
            count.SetValue(b, 0);
        LocalTensor<TI> idxL = bigBuf_.GetWithOffset<TI>(UPD_CHUNK, 0);
        int64_t base = r * k_;
        bool first = true;
        for (int64_t off = 0; off < k_; off += UPD_CHUNK) {
            uint32_t cn = (k_ - off < (int64_t)UPD_CHUNK) ? (uint32_t)(k_ - off) : UPD_CHUNK;
            if (!first)
                WaitFlag<HardEvent::S_MTE2>(eSM2_);
            DataCopyExtParams cp{1, cn * (uint32_t)sizeof(TI), 0, 0, 0};
            DataCopyPadExtParams<TI> dp{false, 0, 0, 0};
            DataCopyPad(idxL, idxGm_[base + off], cp, dp);
            SetFlag<HardEvent::MTE2_S>(eM2S_);
            WaitFlag<HardEvent::MTE2_S>(eM2S_);
            uint32_t c4 = cn & ~3u, j = 0;
            for (; j < c4; j += 4) {
                int64_t b0 = (int64_t)idxL.GetValue(j) >> shift_, b1 = (int64_t)idxL.GetValue(j + 1) >> shift_;
                int64_t b2 = (int64_t)idxL.GetValue(j + 2) >> shift_, b3 = (int64_t)idxL.GetValue(j + 3) >> shift_;
                count.SetValue(b0, count.GetValue(b0) + 1);
                count.SetValue(b1, count.GetValue(b1) + 1);
                count.SetValue(b2, count.GetValue(b2) + 1);
                count.SetValue(b3, count.GetValue(b3) + 1);
            }
            for (; j < cn; ++j) {
                int64_t b = (int64_t)idxL.GetValue(j) >> shift_;
                count.SetValue(b, count.GetValue(b) + 1);
            }
            SetFlag<HardEvent::S_MTE2>(eSM2_);
            first = false;
        }
        WaitFlag<HardEvent::S_MTE2>(eSM2_);
    }

    // Pass2：前缀和（每桶起点对齐 16，桶区 = ceil(cnt,16)+16 guard）
    __aicore__ inline void PrefixSum(LocalTensor<int32_t>& count, LocalTensor<int32_t>& offset,
                                     LocalTensor<int32_t>& cursor, LocalTensor<int32_t>& fcnt)
    {
        int32_t acc = 0;
        for (int64_t b = 0; b < numTiles_; ++b) {
            offset.SetValue(b, acc);
            cursor.SetValue(b, acc);
            fcnt.SetValue(b, 0);
            int32_t cnt = count.GetValue(b);
            int32_t padded = ((cnt + 15) / 16) * 16 + 16;
            acc += padded;
        }
    }

    // Pass3：放置（UB 每桶 FIFO，满 D flush 突发到 GM）
    __aicore__ inline void Place(LocalTensor<int32_t>& offset, LocalTensor<int32_t>& cursor, LocalTensor<int32_t>& fcnt,
                                 int64_t r)
    {
        LocalTensor<TI> idxL = bigBuf_.GetWithOffset<TI>(UPD_CHUNK, 0);
        LocalTensor<TV> valL = bigBuf_.GetWithOffset<TV>(UPD_CHUNK, UPD_CHUNK * sizeof(TI));
        uint32_t fifoBase = UPD_CHUNK * sizeof(TI) + UPD_CHUNK * sizeof(TV);
        LocalTensor<int32_t> fIdx = bigBuf_.GetWithOffset<int32_t>(numTiles_ * fifoDepth_, fifoBase);
        LocalTensor<TV> fVal = bigBuf_.GetWithOffset<TV>(numTiles_ * fifoDepth_,
                                                         fifoBase + (uint32_t)numTiles_ * fifoDepth_ * sizeof(int32_t));
        int64_t base = r * k_;
        bool first = true;
        for (int64_t off = 0; off < k_; off += UPD_CHUNK) {
            uint32_t cn = (k_ - off < (int64_t)UPD_CHUNK) ? (uint32_t)(k_ - off) : UPD_CHUNK;
            if (!first)
                WaitFlag<HardEvent::S_MTE2>(eSM2_);
            DataCopyExtParams cpI{1, cn * (uint32_t)sizeof(TI), 0, 0, 0};
            DataCopyExtParams cpV{1, cn * (uint32_t)sizeof(TV), 0, 0, 0};
            DataCopyPadExtParams<TI> dpI{false, 0, 0, 0};
            DataCopyPadExtParams<TV> dpV{false, 0, 0, 0};
            DataCopyPad(idxL, idxGm_[base + off], cpI, dpI);
            DataCopyPad(valL, selfGm_[base + off], cpV, dpV);
            SetFlag<HardEvent::MTE2_S>(eM2S_);
            WaitFlag<HardEvent::MTE2_S>(eM2S_);
            for (uint32_t j = 0; j < cn; ++j) {
                int64_t ix = (int64_t)idxL.GetValue(j);
                int64_t b = ix >> shift_;
                int32_t p = fcnt.GetValue(b);
                fIdx.SetValue(b * fifoDepth_ + p, (int32_t)(ix - (b << shift_)));
                fVal.SetValue(b * fifoDepth_ + p, valL.GetValue(j));
                p += 1;
                if (p == fifoDepth_) {
                    int32_t cur = cursor.GetValue(b);
                    SetFlag<HardEvent::S_MTE3>(eSM3_);
                    WaitFlag<HardEvent::S_MTE3>(eSM3_);
                    DataCopyExtParams fcI{1, (uint32_t)fifoDepth_ * (uint32_t)sizeof(int32_t), 0, 0, 0};
                    DataCopyExtParams fcV{1, (uint32_t)fifoDepth_ * (uint32_t)sizeof(TV), 0, 0, 0};
                    DataCopyPad(bktIdxGm_[cur], fIdx[b * fifoDepth_], fcI);
                    DataCopyPad(bktValGm_[cur], fVal[b * fifoDepth_], fcV);
                    SetFlag<HardEvent::MTE3_S>(eM3S_);
                    WaitFlag<HardEvent::MTE3_S>(eM3S_);
                    cursor.SetValue(b, cur + fifoDepth_);
                    p = 0;
                }
                fcnt.SetValue(b, p);
            }
            SetFlag<HardEvent::S_MTE2>(eSM2_);
            first = false;
        }
        WaitFlag<HardEvent::S_MTE2>(eSM2_);
        // flush 残余
        for (int64_t b = 0; b < numTiles_; ++b) {
            int32_t p = fcnt.GetValue(b);
            if (p > 0) {
                int32_t cur = cursor.GetValue(b);
                SetFlag<HardEvent::S_MTE3>(eSM3_);
                WaitFlag<HardEvent::S_MTE3>(eSM3_);
                DataCopyExtParams fcI{1, (uint32_t)p * (uint32_t)sizeof(int32_t), 0, 0, 0};
                DataCopyExtParams fcV{1, (uint32_t)p * (uint32_t)sizeof(TV), 0, 0, 0};
                DataCopyPad(bktIdxGm_[cur], fIdx[b * fifoDepth_], fcI);
                DataCopyPad(bktValGm_[cur], fVal[b * fifoDepth_], fcV);
                SetFlag<HardEvent::MTE3_S>(eM3S_);
                WaitFlag<HardEvent::MTE3_S>(eM3S_);
                cursor.SetValue(b, cur + p);
            }
        }
    }

    // Pass4：逐 tile 清零 + 流式读本桶更新 + i 序写入 + 写出
    __aicore__ inline void ScatterTiles(LocalTensor<int32_t>& count, LocalTensor<int32_t>& offset, int64_t r)
    {
        LocalTensor<TV> tile = bigBuf_.GetWithOffset<TV>(tileLen_, 0);
        LocalTensor<int32_t> bIdx = bigBuf_.GetWithOffset<int32_t>(UPD_CHUNK, (uint32_t)tileLen_ * sizeof(TV));
        LocalTensor<TV> bVal = bigBuf_.GetWithOffset<TV>(UPD_CHUNK,
                                                         (uint32_t)tileLen_ * sizeof(TV) + UPD_CHUNK * sizeof(int32_t));
        int64_t outBase = r * m_;
        bool firstTile = true;
        for (int64_t t = 0; t < numTiles_; ++t) {
            int64_t tileBegin = t * tileLen_;
            int64_t tileN = (m_ - tileBegin < tileLen_) ? (m_ - tileBegin) : tileLen_;
            int32_t cntB = count.GetValue(t);
            int32_t offB = offset.GetValue(t);

            if (!firstTile)
                WaitFlag<HardEvent::MTE3_V>(eM3V_);
            Duplicate<TV>(tile, (TV)0, tileLen_);
            SetFlag<HardEvent::V_S>(eVS_);
            WaitFlag<HardEvent::V_S>(eVS_);

            bool firstC = true;
            for (int32_t bo = 0; bo < cntB; bo += UPD_CHUNK) {
                uint32_t bn = (cntB - bo < (int32_t)UPD_CHUNK) ? (uint32_t)(cntB - bo) : UPD_CHUNK;
                if (!firstC)
                    WaitFlag<HardEvent::S_MTE2>(eSM2_);
                DataCopyExtParams cpI{1, bn * (uint32_t)sizeof(int32_t), 0, 0, 0};
                DataCopyExtParams cpV{1, bn * (uint32_t)sizeof(TV), 0, 0, 0};
                DataCopyPadExtParams<int32_t> dpI{false, 0, 0, 0};
                DataCopyPadExtParams<TV> dpV{false, 0, 0, 0};
                DataCopyPad(bIdx, bktIdxGm_[offB + bo], cpI, dpI);
                DataCopyPad(bVal, bktValGm_[offB + bo], cpV, dpV);
                SetFlag<HardEvent::MTE2_S>(eM2S_);
                WaitFlag<HardEvent::MTE2_S>(eM2S_);
                uint32_t c4 = bn & ~3u, j = 0;
                for (; j < c4; j += 4) {
                    tile.SetValue((uint32_t)bIdx.GetValue(j), bVal.GetValue(j));
                    tile.SetValue((uint32_t)bIdx.GetValue(j + 1), bVal.GetValue(j + 1));
                    tile.SetValue((uint32_t)bIdx.GetValue(j + 2), bVal.GetValue(j + 2));
                    tile.SetValue((uint32_t)bIdx.GetValue(j + 3), bVal.GetValue(j + 3));
                }
                for (; j < bn; ++j)
                    tile.SetValue((uint32_t)bIdx.GetValue(j), bVal.GetValue(j));
                SetFlag<HardEvent::S_MTE2>(eSM2_);
                firstC = false;
            }
            if (!firstC)
                WaitFlag<HardEvent::S_MTE2>(eSM2_);

            SetFlag<HardEvent::S_MTE3>(eSM3_);
            WaitFlag<HardEvent::S_MTE3>(eSM3_);
            DataCopyExtParams cpO{1, (uint32_t)tileN * (uint32_t)sizeof(TV), 0, 0, 0};
            DataCopyPad(outGm_[outBase + tileBegin], tile, cpO);
            SetFlag<HardEvent::MTE3_V>(eM3V_);
            firstTile = false;
        }
        WaitFlag<HardEvent::MTE3_V>(eM3V_);
    }

private:
    TPipe pipe_;
    TBuf<TPosition::VECCALC> metaBuf_;
    TBuf<TPosition::VECCALC> bigBuf_;
    GlobalTensor<TV> selfGm_;
    GlobalTensor<TI> idxGm_;
    GlobalTensor<TV> outGm_;
    GlobalTensor<int32_t> bktIdxGm_;
    GlobalTensor<TV> bktValGm_;
    int64_t rows_, m_, k_, tileLen_, numTiles_, shift_, fifoDepth_, bktStride_;
    int64_t rowStart_, rowEnd_;
    uint32_t bigBytes_;
    int32_t eM2S_, eSM2_, eSM3_, eM3S_, eVS_, eM3V_;
};

} // namespace NsMaxUnpool3dFused
#endif // __MAX_UNPOOL3D_FUSED_H__
