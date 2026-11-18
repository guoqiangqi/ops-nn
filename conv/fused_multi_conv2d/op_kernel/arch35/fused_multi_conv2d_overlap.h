/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software and you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You should refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FUSED_MULTI_CONV2D_OVERLAP_H
#define FUSED_MULTI_CONV2D_OVERLAP_H

// 计划第 4 点：跨 band 层间重叠执行器。conv1 band N+1 与 conv2 band N 并行，
// mid 区双缓冲（band 级 ping-pong）消除层间数据冒险。标量入队序：
//   [conv1_band0] [conv1_band1 + conv2_band0] [conv1_band2 + conv2_band1] ... [conv2_last]
// M 队列内 conv1 和 conv2 的 MMAD 顺序排列，FIX 队列内两者的 fixpipe 交错，
// conv1 的 fixpipe（写 mid[B]）与 conv2 的 fixpipe（写 GM）天然并行。
// 仅适用 mid 区可双缓冲（L1 预算内）的用例，host 侧 tiling 决定路由（key 256+）。
//
// 本文件与 impl.h（KernelExecutor）完全独立，不引入其任何定义；
// 仅依赖公共工具（tensorutils/common/geometry）。

#include "fused_multi_conv2d_tensorutils.h"
#include "fused_multi_conv2d_geometry.h"
#include "fused_multi_conv2d_common.h"

namespace FusedMultiConv2d {

namespace Geom = FusedMultiConv2dShape;
using FusedMultiConv2dShape::MaxI;
using FusedMultiConv2dShape::MinI;
using FusedMultiConv2dShape::CeilDiv;
using FusedMultiConv2dShape::Align;

// ==== overlap 路径事件编号（独立于 impl.h 的 EVID，仅用各方向 3..7 避开预置区） ===_
constexpr event_t OVL_L0A_FREE_A = (event_t)3, OVL_L0A_FREE_B = (event_t)4;
constexpr event_t OVL_L0B_FREE_A = (event_t)5, OVL_L0B_FREE_B = (event_t)6;
constexpr event_t OVL_L0A_RDY_A  = (event_t)3, OVL_L0A_RDY_B  = (event_t)4;
constexpr event_t OVL_L0B_RDY_A  = (event_t)1, OVL_L0B_RDY_B  = (event_t)2;
constexpr event_t OVL_MID_RDY_A  = (event_t)0, OVL_MID_RDY_B  = (event_t)1;
constexpr event_t OVL_MID_FREE_A = (event_t)0, OVL_MID_FREE_B = (event_t)1;
constexpr event_t OVL_INPUT_FREE = (event_t)0;
constexpr event_t OVL_W_LANDED   = (event_t)0, OVL_INPUT_RDY  = (event_t)1;

template <typename C, typename TilingT = FusedMultiConv2dTilingData>
class OverlapExecutor {
    using FmT = typename C::FmT;
    using WtT = typename C::WtT;
    using MidT = typename C::MidT;
    using OutT = typename C::OutT;
    using AccT = typename C::AccT;
    static constexpr int WEIGHT_BYTES = C::WEIGHT_ELEM_BYTES;
    static constexpr int MMAD_M0 = 16;

    const TilingT& tiling;
    GlobalTensor<FmT> inputGlobal;
    GlobalTensor<WtT> weight1Global;
    GlobalTensor<WtT> weight2Global;
    GlobalTensor<OutT> outputGlobal;
    LocalTensor<FmT> inputL1;
    LocalTensor<MidT> midL1[2];
    LocalTensor<WtT> weight1L1;
    LocalTensor<WtT> weight2L1;
    LocalTensor<WtT> weightL0B;
    LocalTensor<AccT> accumulatorL0C;
    DBuff<FmT, TPosition::A2> inputL0A;
    DBuff<MidT, TPosition::A2> midL0A;
    Load3DCtx<FmT> load3dCtx1;
    Load3DCtx<MidT> load3dCtx2;
    int alignedCout1, alignedCout2;
    int midStride;
    int fixPingpong = 0;
    int taskBegin, taskEnd;
    int inputSlotSeq = 0;

    struct BandCtx {
        int outRow0, aMid, midReal, padT2, padB2;
        int xRow0, padT1, xRows, padB1;
        int wSub, wIn, conv1MPerBand;
        int conv1TileN, conv1TileBase, conv1TileExtra;
        int conv2TileN, conv2TileBase, conv2TileExtra;
    } bandCtx[2];

public:
    __aicore__ inline OverlapExecutor(GM_ADDR x, GM_ADDR w1, GM_ADDR b1, GM_ADDR w2, GM_ADDR b2,
                                      GM_ADDR dq2, GM_ADDR q1, GM_ADDR q2, GM_ADDR y, const TilingT& tilingData)
        : tiling(tilingData)
    {
        inputGlobal.SetGlobalBuffer((__gm__ FmT*)x);
        weight1Global.SetGlobalBuffer((__gm__ WtT*)w1);
        weight2Global.SetGlobalBuffer((__gm__ WtT*)w2);
        outputGlobal.SetGlobalBuffer((__gm__ OutT*)y);
        InitGeometry();
        InitLocalTensors();
        SeedEventLicenses();
    }

    __aicore__ inline void Run()
    {
        InitTaskRange();
        if (taskBegin >= taskEnd) {
            return;
        }
        Bootstrap();

        MakeBand(taskBegin, bandCtx[0]);
        LoadFmap(taskBegin, bandCtx[0]);
        Conv1Band(taskBegin, bandCtx[0], 0);
        fixPingpong++;

        for (int task = taskBegin + 1; task < taskEnd; ++task) {
            const int slot = fixPingpong & 1;
            MakeBand(task, bandCtx[slot]);
            PrefetchFmap(task, bandCtx[slot]);
            // 标量入队：先 conv1（写 mid[slot]），后 conv2（读 mid[slot^1]）
            Conv1Band(task, bandCtx[slot], slot);
            Conv2Band(task - 1, bandCtx[slot ^ 1], slot ^ 1);
            fixPingpong++;
        }

        Conv2Band(taskEnd - 1, bandCtx[fixPingpong & 1], fixPingpong & 1);
    }

private:
    __aicore__ inline void InitGeometry()
    {
        alignedCout1 = Geom::Align(tiling.cout1, MMAD_M0);
        alignedCout2 = Geom::Align(tiling.cout2, MMAD_M0);
        midStride = tiling.midElems * (int)sizeof(MidT);
    }

    __aicore__ inline void InitLocalTensors()
    {
        inputL1 = TensorAt<TPosition::A1, FmT>(tiling.fmAddr, tiling.fmElems);
        midL1[0] = TensorAt<TPosition::A1, MidT>(tiling.midAddr, tiling.midElems);
        midL1[1] = TensorAt<TPosition::A1, MidT>(tiling.midAddr + midStride, tiling.midElems);
        weight1L1 = TensorAt<TPosition::A1, WtT>(tiling.w1Addr, tiling.w1Elems);
        weight2L1 = TensorAt<TPosition::A1, WtT>(tiling.w2Addr, tiling.w2Elems);
        weightL0B = TensorAt<TPosition::B2, WtT>(L0B_ADDR, tiling.l0bElems);
        accumulatorL0C = TensorAt<TPosition::CO1, AccT>(L0C_ADDR, tiling.l0cElems);
        inputL0A.InitAt(L0A_S0_ADDR, C::L0A1_SLOT_ELEMS);
        midL0A.InitAt(L0A_S0_ADDR, C::L0A2_SLOT_ELEMS);
    }

    __aicore__ inline void SeedEventLicenses()
    {
        SetFlag<HardEvent::M_MTE1>(OVL_L0A_FREE_A);
        SetFlag<HardEvent::M_MTE1>(OVL_L0A_FREE_B);
        SetFlag<HardEvent::M_MTE1>(OVL_L0B_FREE_A);
        SetFlag<HardEvent::M_MTE1>(OVL_L0B_FREE_B);
        SetFlag<HardEvent::MTE1_FIX>(OVL_MID_FREE_A);
        SetFlag<HardEvent::MTE1_FIX>(OVL_MID_FREE_B);
        SetFlag<HardEvent::MTE1_MTE2>(OVL_INPUT_FREE);
    }

    __aicore__ inline void Bootstrap()
    {
        GM2L1(weight1L1, weight1Global, 1, tiling.w1Elems * WEIGHT_BYTES / 32, 0, 0);
        GM2L1(weight2L1, weight2Global, 1, tiling.w2Elems * WEIGHT_BYTES / 32, 0, 0);
        SetFlag<HardEvent::MTE2_MTE1>(OVL_W_LANDED);
    }

    __aicore__ inline void InitTaskRange()
    {
        taskBegin = tiling.chunksPerCore * (int)GetBlockIdx();
        taskEnd = Min(tiling.chunkTotal, tiling.chunksPerCore * ((int)GetBlockIdx() + 1));
    }

    __aicore__ inline void MakeBand(int taskIdx, BandCtx& b)
    {
        const int rowBand = taskIdx % tiling.nchunk;
        b.outRow0 = rowBand * tiling.hb;
        const int rawMidRow = tiling.stride2 * tiling.hb * rowBand - tiling.padH2;
        b.aMid = MaxI(0, rawMidRow);
        b.padT2 = b.aMid - rawMidRow;
        b.midReal = MinI(tiling.midRows - b.padT2, tiling.ho1 - b.aMid);
        b.padB2 = tiling.midRows - b.padT2 - b.midReal;
        const int rawInputRow = tiling.stride1 * b.aMid - tiling.padH1;
        b.xRow0 = MaxI(0, rawInputRow);
        b.padT1 = b.xRow0 - rawInputRow;
        const int reqRows = tiling.stride1 * (b.midReal - 1) + tiling.kh1;
        const int rowEnd = MinI(tiling.hin, rawInputRow + reqRows);
        b.xRows = rowEnd - b.xRow0;
        b.padB1 = rawInputRow + reqRows - rowEnd;
        b.wSub = MinI(tiling.wo1, (tiling.wo2 - 1) * tiling.stride2 - tiling.padW2 + tiling.kw2);
        b.wIn = MinI(tiling.win, (b.wSub - 1) * tiling.stride1 - tiling.padW1 + tiling.kh1);
        b.conv1MPerBand = b.midReal * b.wSub;
        b.conv1TileN = Geom::CeilDiv(b.conv1MPerBand, tiling.mMax1);
        b.conv1TileBase = b.conv1MPerBand / b.conv1TileN;
        b.conv1TileExtra = b.conv1MPerBand % b.conv1TileN;
        const int mRun2 = tiling.hb * tiling.wo2;
        b.conv2TileN = Geom::CeilDiv(mRun2, tiling.mMax2);
        b.conv2TileBase = mRun2 / b.conv2TileN;
        b.conv2TileExtra = mRun2 % b.conv2TileN;
    }

    __aicore__ inline void LoadFmap(int taskIdx, BandCtx& b)
    {
        WaitFlag<HardEvent::MTE1_MTE2>(OVL_INPUT_FREE);
        GM2L1_DN2NZ(inputL1,
                    inputGlobal[(taskIdx / tiling.nchunk) * tiling.xPlane + b.xRow0 * tiling.win],
                    tiling.cin, b.xRows * tiling.win, tiling.hin * tiling.win, b.xRows * tiling.win);
    }

    __aicore__ inline void PrefetchFmap(int taskIdx, BandCtx& b)
    {
        GM2L1_DN2NZ(inputL1,
                    inputGlobal[(taskIdx / tiling.nchunk) * tiling.xPlane + b.xRow0 * tiling.win],
                    tiling.cin, b.xRows * tiling.win, tiling.hin * tiling.win, b.xRows * tiling.win);
    }

    // ==== conv1：一个 band 全部 M 块（MMAD + fixpipe → mid[slot]） ====
    __aicore__ inline void Conv1Band(int taskIdx, BandCtx& b, int slot)
    {
        WaitFlag<HardEvent::MTE1_FIX>(slot ? OVL_MID_FREE_B : OVL_MID_FREE_A);

        LOAD3D_BEGIN<FmT>(load3dCtx1, b.xRows, b.wIn, tiling.cin, tiling.kh1, tiling.kw1,
                          0, 0, b.padT1, b.padB1, tiling.stride1, tiling.stride1, 1, 1);

        for (int tileIdx = 0; tileIdx < b.conv1TileN; ++tileIdx) {
            const int posStart = b.conv1TileBase * tileIdx + MinI(tileIdx, b.conv1TileExtra);
            const int posCount = b.conv1TileBase + (tileIdx < b.conv1TileExtra ? 1 : 0);
            LOAD3D_PREPARE<FmT>(load3dCtx1, posStart, tiling.tileK1, posCount);
            LocalTensor<AccT> accum = accumulatorL0C;

            for (int segIdx = 0; segIdx < tiling.l0bChunks1; ++segIdx) {
                WaitFlag<HardEvent::M_MTE1>((segIdx & 1) ? OVL_L0B_FREE_B : OVL_L0B_FREE_A);
                L0NZ2NZ(weightL0B[(segIdx & 1) * tiling.l0bSlot1Elems],
                        weight1L1[segIdx * tiling.l0bChunkK1 * alignedCout1],
                        alignedCout1, tiling.l0bChunkK1, alignedCout1, tiling.l0bChunkK1);
                SetFlag<HardEvent::MTE1_M>((segIdx & 1) ? OVL_L0B_RDY_B : OVL_L0B_RDY_A);

                for (int kTile = 0; kTile < tiling.tilesPerChunk1; ++kTile) {
                    const int kOff = segIdx * tiling.l0bChunkK1 + kTile * tiling.tileK1;
                    const int curSlot = inputSlotSeq & 1;
                    const int nxtSlot = curSlot ^ 1;
                    WaitFlag<HardEvent::M_MTE1>(nxtSlot ? OVL_L0A_FREE_B : OVL_L0A_FREE_A);
                    LOAD3D_RUN<FmT>(load3dCtx1, inputL0A.get(nxtSlot), inputL1, kOff);
                    SetFlag<HardEvent::MTE1_M>(nxtSlot ? OVL_L0A_RDY_B : OVL_L0A_RDY_A);

                    WaitFlag<HardEvent::MTE1_M>(curSlot ? OVL_L0A_RDY_B : OVL_L0A_RDY_A);
                    WaitFlag<HardEvent::MTE1_M>((segIdx & 1) ? OVL_L0B_RDY_B : OVL_L0B_RDY_A);
                    const bool lastK = (segIdx == tiling.l0bChunks1 - 1 &&
                                       kTile == tiling.tilesPerChunk1 - 1);
                    const uint8_t unitFlag = lastK ? UNIT_FLAG_ENABLE_WITH_FLIP : UNIT_FLAG_ENABLE_ONLY;
                    MMAD(accum, inputL0A.get(curSlot),
                         weightL0B[(segIdx & 1) * tiling.l0bSlot1Elems],
                         posCount, tiling.tileK1, alignedCout1,
                         (segIdx == 0 && kTile == 0), 0, unitFlag);
                    SetFlag<HardEvent::M_MTE1>(curSlot ? OVL_L0A_FREE_A : OVL_L0A_FREE_B);
                    inputSlotSeq++;
                }
                SetFlag<HardEvent::M_MTE1>((segIdx & 1) ? OVL_L0B_FREE_B : OVL_L0B_FREE_A);
            }

            // fixpipe → mid[slot]
            L0C2L1_DEQF16(midL1[slot][posStart * tiling.midC0], accum,
                          posCount, tiling.cout1, b.conv1MPerBand, posCount, 0, false,
                          UNIT_FLAG_ENABLE_WITH_FLIP, b.conv1MPerBand);
        }

        SetFlag<HardEvent::FIX_MTE1>(slot ? OVL_MID_RDY_B : OVL_MID_RDY_A);
    }

    // ==== conv2：一个 band 全部 M 块（读 mid[slot]，MMAD + fixpipe → GM） ====
    __aicore__ inline void Conv2Band(int taskIdx, BandCtx& b, int slot)
    {
        WaitFlag<HardEvent::FIX_MTE1>(slot ? OVL_MID_RDY_B : OVL_MID_RDY_A);

        LOAD3D_BEGIN<MidT>(load3dCtx2, b.midReal, b.wSub, tiling.cout1, tiling.kh2, tiling.kw2,
                           0, 0, b.padT2, b.padB2, tiling.stride2, tiling.stride2, 1, 1);

        const int outBase = (taskIdx / tiling.nchunk) * tiling.yPlane + b.outRow0 * tiling.wo2;

        for (int tileIdx = 0; tileIdx < b.conv2TileN; ++tileIdx) {
            const int posStart = b.conv2TileBase * tileIdx + MinI(tileIdx, b.conv2TileExtra);
            const int posCount = b.conv2TileBase + (tileIdx < b.conv2TileExtra ? 1 : 0);
            LOAD3D_PREPARE<MidT>(load3dCtx2, posStart, tiling.tileK2, posCount);
            LocalTensor<AccT> accum = accumulatorL0C;

            for (int segIdx = 0; segIdx < tiling.l0bChunks2; ++segIdx) {
                WaitFlag<HardEvent::M_MTE1>((segIdx & 1) ? OVL_L0B_FREE_B : OVL_L0B_FREE_A);
                L0NZ2NZ(weightL0B[(segIdx & 1) * tiling.l0bSlot2Elems],
                        weight2L1[segIdx * tiling.l0bChunkK2 * alignedCout2],
                        alignedCout2, tiling.l0bChunkK2, alignedCout2, tiling.l0bChunkK2);
                SetFlag<HardEvent::MTE1_M>((segIdx & 1) ? OVL_L0B_RDY_B : OVL_L0B_RDY_A);

                for (int kTile = 0; kTile < tiling.tilesPerChunk2; ++kTile) {
                    const int kOff = segIdx * tiling.l0bChunkK2 + kTile * tiling.tileK2;
                    const int curSlot = inputSlotSeq & 1;
                    const int nxtSlot = curSlot ^ 1;
                    WaitFlag<HardEvent::M_MTE1>(nxtSlot ? OVL_L0A_FREE_B : OVL_L0A_FREE_A);
                    LOAD3D_RUN<MidT>(load3dCtx2, midL0A.get(nxtSlot), midL1[slot], kOff);
                    SetFlag<HardEvent::MTE1_M>(nxtSlot ? OVL_L0A_RDY_B : OVL_L0A_RDY_A);

                    WaitFlag<HardEvent::MTE1_M>(curSlot ? OVL_L0A_RDY_B : OVL_L0A_RDY_A);
                    WaitFlag<HardEvent::MTE1_M>((segIdx & 1) ? OVL_L0B_RDY_B : OVL_L0B_RDY_A);
                    const bool lastK = (segIdx == tiling.l0bChunks2 - 1 &&
                                       kTile == tiling.tilesPerChunk2 - 1);
                    const uint8_t unitFlag = lastK ? UNIT_FLAG_ENABLE_WITH_FLIP : UNIT_FLAG_ENABLE_ONLY;
                    MMAD(accum, midL0A.get(curSlot),
                         weightL0B[(segIdx & 1) * tiling.l0bSlot2Elems],
                         posCount, tiling.tileK2, alignedCout2,
                         (segIdx == 0 && kTile == 0), 0, unitFlag);
                    SetFlag<HardEvent::M_MTE1>(curSlot ? OVL_L0A_FREE_A : OVL_L0A_FREE_B);
                    inputSlotSeq++;
                }
                SetFlag<HardEvent::M_MTE1>((segIdx & 1) ? OVL_L0B_FREE_B : OVL_L0B_FREE_A);
            }

            // fixpipe → GM
            L0C2GM_NZ2DN_DEQF16(outputGlobal[outBase + posStart], accum,
                                posCount, tiling.cout2, tiling.yPlaneM, posCount, 0, false,
                                UNIT_FLAG_ENABLE_WITH_FLIP);
        }

        // mid[slot] 可写（供两 band 后的 conv1 fixpipe）
        SetFlag<HardEvent::MTE1_FIX>(slot ? OVL_MID_FREE_B : OVL_MID_FREE_A);
    }
};

} // namespace FusedMultiConv2d

#endif
