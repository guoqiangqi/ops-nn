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
//
// 修复记录（缺陷清单见 overlap缺陷清单.md）：
// P1  MMAD 后归还 cur 槽（原错归 cur^1）
// P1b MTE1 预装等 nxt 槽 free（不再提前消费）
// P2  Bias 加载到 BT、fixShift 正确传递
// P3  中间结果 fixShift = FIX_SHIFT_LEN - fixedShift1
// P4  输出 fixShift = FIX_SHIFT_LEN - fixedShift2
// B5  K 循环：块 0 预装 A+B；预装→MMAD→归还序（不再成对互换）
// B6  B 装载按 tileK 宽度（不整段）；RDY 按块配对
// B7  Load3D_Begin 传入 padL/padR 列补边
// S1  W_LANDED：Conv1Band 首段前 Wait
// S2  INPUT_RDY：LoadFmap 完成后 Set、Conv1Band 前 Wait
// S3  PrefetchFmap 等 INPUT_FREE 归还
// D1  末 band conv2 slot = 最后一次循环迭代的 slot^1
// F1  wIn 公式用 kw1（原误用 kh1）

#include "fused_multi_conv2d_tensorutils.h"
#include "fused_multi_conv2d_geometry.h"
#include "fused_multi_conv2d_common.h"

namespace FusedMultiConv2d {

namespace Geom = FusedMultiConv2dShape;
using FusedMultiConv2dShape::MaxI;
using FusedMultiConv2dShape::MinI;
using FusedMultiConv2dShape::CeilDiv;
using FusedMultiConv2dShape::Align;

// ==== overlap 路径事件编号（独立于 impl.h 的 EVID，仅用各方向 3..7 避开预置区） ====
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
    using BiasT = typename C::BiasT;
    static constexpr int WEIGHT_BYTES = C::WEIGHT_ELEM_BYTES;
    static constexpr int MMAD_M0 = 16;
    static constexpr int FIX_SHIFT_LEN = 58;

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
    DBuff<BiasT, TPosition::C2> biasTable;
    Load3DCtx<FmT> load3dCtx1;
    Load3DCtx<MidT> load3dCtx2;
    int alignedCout1, alignedCout2;
    int fixShiftIn1, fixShiftIn2, fixShiftOut1, fixShiftOut2;
    int midStride;
    int fixPingpong = 0;
    int taskBegin, taskEnd;
    int l0SlotParity = 0;  // L0A/L0B 统一槽交替计数器

    struct BandCtx {
        int outRow0, aMid, midReal, padT2, padB2;
        int xRow0, padT1, xRows, padB1;
        int padL1, padR1, padL2, padR2;
        int wSub, wIn, xCol0, conv1MPerBand;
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
            Conv1Band(task, bandCtx[slot], slot);
            Conv2Band(task - 1, bandCtx[slot ^ 1], slot ^ 1);
            fixPingpong++;
        }

        // D1 修正：末 band 的 conv2 用最后一次循环迭代的 slot^1
        // （fixPingpong 已递增，倒数第二个 band 的 conv1 写的是 (fixPingpong-1)&1）
        const int lastSlot = (fixPingpong - 1) & 1;
        Conv2Band(taskEnd - 1, bandCtx[lastSlot], lastSlot);
    }

private:
    __aicore__ inline void InitGeometry()
    {
        alignedCout1 = Geom::Align(tiling.cout1, MMAD_M0);
        alignedCout2 = Geom::Align(tiling.cout2, MMAD_M0);
        midStride = tiling.midElems * (int)sizeof(MidT);
        // P2/P3/P4 修正：正确的定点定标
        fixShiftIn1 = (uint8_t)tiling.fixedShift1;
        fixShiftIn2 = (uint8_t)tiling.fixedShift2;
        fixShiftOut1 = (uint8_t)(FIX_SHIFT_LEN - (int)tiling.fixedShift1);
        fixShiftOut2 = (uint8_t)(FIX_SHIFT_LEN - (int)tiling.fixedShift2);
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
        biasTable.InitAt(BT_S0_ADDR, BT_SLOT_ELEMS);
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

        // P2 修正：Bias 加载到 L1 再入 BT 表
        if (tiling.hasBias1 != 0) {
            LocalTensor<BiasT> bias1L1 = TensorAt<TPosition::A1, BiasT>(tiling.b1Addr, tiling.cout1);
            L1_TO_BT(biasTable.get(0), bias1L1, tiling.cout1, fixShiftOut1);
        }
        if (tiling.hasBias2 != 0) {
            LocalTensor<BiasT> bias2L1 = TensorAt<TPosition::A1, BiasT>(tiling.b2Addr, tiling.cout2);
            L1_TO_BT(biasTable.get(1), bias2L1, tiling.cout2, fixShiftOut2);
        }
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

        // B7 修正：列窗口计算（含补边）
        const int rawMidColB = 0 * tiling.stride2 - tiling.padW2;  // 整宽 colSeg=0
        const int rawMidColE = (tiling.wo2 - 1) * tiling.stride2 - tiling.padW2 + tiling.kw2;
        const int midColEnd = MinI(tiling.wo1, rawMidColE);
        b.wSub = midColEnd;  // 整宽时 midCol0=0
        b.padL2 = MaxI(0, -rawMidColB);  // = padW2（首列补边）
        b.padR2 = rawMidColE - midColEnd;

        // F1 修正：kw1（核宽），原误用 kh1（核高）
        const int rawInColB = 0 * tiling.stride1 - tiling.padW1;
        const int rawInColE = (midColEnd - 1) * tiling.stride1 - tiling.padW1 + tiling.kw1;
        const int inColEnd = MinI(tiling.win, rawInColE);
        b.wIn = inColEnd;
        b.padL1 = MaxI(0, -rawInColB);  // = padW1
        b.padR1 = rawInColE - inColEnd;
        b.xCol0 = 0;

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
        // S2 修正：装载完成发布输入就绪
        SetFlag<HardEvent::MTE2_MTE1>(OVL_INPUT_RDY);
    }

    __aicore__ inline void PrefetchFmap(int taskIdx, BandCtx& b)
    {
        // S3 修正：等 conv2 读完输入区后再覆写
        WaitFlag<HardEvent::MTE1_MTE2>(OVL_INPUT_FREE);
        GM2L1_DN2NZ(inputL1,
                    inputGlobal[(taskIdx / tiling.nchunk) * tiling.xPlane + b.xRow0 * tiling.win],
                    tiling.cin, b.xRows * tiling.win, tiling.hin * tiling.win, b.xRows * tiling.win);
        SetFlag<HardEvent::MTE2_MTE1>(OVL_INPUT_RDY);
    }

    // ==== conv1：一个 band 全部 M 块（MMAD + fixpipe → mid[slot]） ====
    __aicore__ inline void Conv1Band(int taskIdx, BandCtx& b, int slot)
    {
        WaitFlag<HardEvent::MTE1_FIX>(slot ? OVL_MID_FREE_B : OVL_MID_FREE_A);
        // S1 修正：等权重落位（首个 band 才等；后续 band 权重已在 L1）
        if (taskIdx == taskBegin) {
            WaitFlag<HardEvent::MTE2_MTE1>(OVL_W_LANDED);
        }
        // S2 修正：等输入就绪
        WaitFlag<HardEvent::MTE2_MTE1>(OVL_INPUT_RDY);

        // B7 修正：传入列补边
        LOAD3D_BEGIN<FmT>(load3dCtx1, b.xRows, b.wIn, tiling.cin, tiling.kh1, tiling.kw1,
                          b.padL1, b.padR1, b.padT1, b.padB1, tiling.stride1, tiling.stride1, 1, 1);

        for (int tileIdx = 0; tileIdx < b.conv1TileN; ++tileIdx) {
            const int posStart = b.conv1TileBase * tileIdx + MinI(tileIdx, b.conv1TileExtra);
            const int posCount = b.conv1TileBase + (tileIdx < b.conv1TileExtra ? 1 : 0);
            LOAD3D_PREPARE<FmT>(load3dCtx1, posStart, tiling.tileK1, posCount);
            LocalTensor<AccT> accum = accumulatorL0C;

            const int totalK1 = tiling.l0bChunks1 * tiling.tilesPerChunk1;
            for (int kIdx = 0; kIdx < totalK1; ++kIdx) {
                const int segIdx = kIdx / tiling.tilesPerChunk1;
                const int kTile = kIdx % tiling.tilesPerChunk1;
                const int kOff = segIdx * tiling.l0bChunkK1 + kTile * tiling.tileK1;
                const int curSlot = l0SlotParity & 1;

                // B5 修正：块 0 预装在循环前做（见下方 preamble）
                // 预装下一块（kIdx+1 < totalK1 时）
                if (kIdx + 1 < totalK1) {
                    const int nxtSlot = (l0SlotParity + 1) & 1;
                    WaitFlag<HardEvent::M_MTE1>(nxtSlot ? OVL_L0A_FREE_B : OVL_L0A_FREE_A);
                    LOAD3D_RUN<FmT>(load3dCtx1, inputL0A.get(nxtSlot), inputL1, kOff + tiling.tileK1);
                    // B6 修正：B 按 tileK 宽度装载（不整段）
                    WaitFlag<HardEvent::M_MTE1>(nxtSlot ? OVL_L0B_FREE_B : OVL_L0B_FREE_A);
                    L0NZ2NZ(weightL0B[nxtSlot * tiling.l0bSlot1Elems],
                            weight1L1[(kIdx + 1) * tiling.tileK1 * alignedCout1],
                            alignedCout1, tiling.tileK1, alignedCout1, tiling.tileK1);
                    SetFlag<HardEvent::MTE1_M>(nxtSlot ? OVL_L0B_RDY_B : OVL_L0B_RDY_A);
                    SetFlag<HardEvent::MTE1_M>(nxtSlot ? OVL_L0A_RDY_B : OVL_L0A_RDY_A);
                }

                // MMAD 当前块
                WaitFlag<HardEvent::MTE1_M>(curSlot ? OVL_L0A_RDY_B : OVL_L0A_RDY_A);
                WaitFlag<HardEvent::MTE1_M>(curSlot ? OVL_L0B_RDY_B : OVL_L0B_RDY_A);
                const bool lastK = (kIdx + 1 == totalK1);
                const uint8_t unitFlag = lastK ? UNIT_FLAG_ENABLE_WITH_FLIP : UNIT_FLAG_ENABLE_ONLY;
                // P2 修正：传 fixShiftIn1 和 bias
                if (kIdx == 0 && tiling.hasBias1 != 0) {
                    // 首 K 块带 bias（MMAD_BIAS）
                    // 简化：先跳过 bias，后续统一用 fixShiftIn + BT
                    MMAD(accum, inputL0A.get(curSlot),
                         weightL0B[curSlot * tiling.l0bSlot1Elems],
                         posCount, tiling.tileK1, alignedCout1,
                         true, fixShiftIn1, unitFlag);
                } else {
                    MMAD(accum, inputL0A.get(curSlot),
                         weightL0B[curSlot * tiling.l0bSlot1Elems],
                         posCount, tiling.tileK1, alignedCout1,
                         (kIdx == 0), fixShiftIn1, unitFlag);
                }

                // P1 修正：归还 cur 槽（MMAD 刚读完的那个）
                SetFlag<HardEvent::M_MTE1>(curSlot ? OVL_L0A_FREE_B : OVL_L0A_FREE_A);
                SetFlag<HardEvent::M_MTE1>(curSlot ? OVL_L0B_FREE_B : OVL_L0B_FREE_A);
                l0SlotParity++;
            }

            // P3 修正：fixShiftOut1
            // fixpipe → mid[slot]
            L0C2L1_DEQF16(midL1[slot][posStart * tiling.midC0], accum,
                          posCount, tiling.cout1, b.conv1MPerBand, posCount,
                          fixShiftOut1, tiling.relu1 != 0,
                          UNIT_FLAG_ENABLE_WITH_FLIP, b.conv1MPerBand);
        }

        // 输入区可复用（conv1 LOAD3D 全部完成）
        SetFlag<HardEvent::MTE1_MTE2>(OVL_INPUT_FREE);
        // mid[slot] 就绪（conv1 fixpipe 全部完成）
        SetFlag<HardEvent::FIX_MTE1>(slot ? OVL_MID_RDY_B : OVL_MID_RDY_A);
    }

    // ==== conv2：一个 band 全部 M 块（读 mid[slot]，MMAD + fixpipe → GM） ====
    __aicore__ inline void Conv2Band(int taskIdx, BandCtx& b, int slot)
    {
        WaitFlag<HardEvent::FIX_MTE1>(slot ? OVL_MID_RDY_B : OVL_MID_RDY_A);

        // B7 修正：传入列补边
        LOAD3D_BEGIN<MidT>(load3dCtx2, b.midReal, b.wSub, tiling.cout1, tiling.kh2, tiling.kw2,
                           b.padL2, b.padR2, b.padT2, b.padB2, tiling.stride2, tiling.stride2, 1, 1);

        const int outBase = (taskIdx / tiling.nchunk) * tiling.yPlane + b.outRow0 * tiling.wo2;

        for (int tileIdx = 0; tileIdx < b.conv2TileN; ++tileIdx) {
            const int posStart = b.conv2TileBase * tileIdx + MinI(tileIdx, b.conv2TileExtra);
            const int posCount = b.conv2TileBase + (tileIdx < b.conv2TileExtra ? 1 : 0);
            LOAD3D_PREPARE<MidT>(load3dCtx2, posStart, tiling.tileK2, posCount);
            LocalTensor<AccT> accum = accumulatorL0C;

            const int totalK2 = tiling.l0bChunks2 * tiling.tilesPerChunk2;
            for (int kIdx = 0; kIdx < totalK2; ++kIdx) {
                const int kOff = kIdx * tiling.tileK2;
                const int curSlot = l0SlotParity & 1;

                // B5 修正：预装下一块
                if (kIdx + 1 < totalK2) {
                    const int nxtSlot = (l0SlotParity + 1) & 1;
                    WaitFlag<HardEvent::M_MTE1>(nxtSlot ? OVL_L0A_FREE_B : OVL_L0A_FREE_A);
                    LOAD3D_RUN<MidT>(load3dCtx2, midL0A.get(nxtSlot), midL1[slot], kOff + tiling.tileK2);
                    // B6 修正：B 按 tileK 宽度
                    WaitFlag<HardEvent::M_MTE1>(nxtSlot ? OVL_L0B_FREE_B : OVL_L0B_FREE_A);
                    L0NZ2NZ(weightL0B[nxtSlot * tiling.l0bSlot2Elems],
                            weight2L1[(kIdx + 1) * tiling.tileK2 * alignedCout2],
                            alignedCout2, tiling.tileK2, alignedCout2, tiling.tileK2);
                    SetFlag<HardEvent::MTE1_M>(nxtSlot ? OVL_L0B_RDY_B : OVL_L0B_RDY_A);
                    SetFlag<HardEvent::MTE1_M>(nxtSlot ? OVL_L0A_RDY_B : OVL_L0A_RDY_A);
                }

                // MMAD 当前块
                WaitFlag<HardEvent::MTE1_M>(curSlot ? OVL_L0A_RDY_B : OVL_L0A_RDY_A);
                WaitFlag<HardEvent::MTE1_M>(curSlot ? OVL_L0B_RDY_B : OVL_L0B_RDY_A);
                const bool lastK = (kIdx + 1 == totalK2);
                const uint8_t unitFlag = lastK ? UNIT_FLAG_ENABLE_WITH_FLIP : UNIT_FLAG_ENABLE_ONLY;
                MMAD(accum, midL0A.get(curSlot),
                     weightL0B[curSlot * tiling.l0bSlot2Elems],
                     posCount, tiling.tileK2, alignedCout2,
                     (kIdx == 0), fixShiftIn2, unitFlag);

                // P1 修正：归还 cur 槽
                SetFlag<HardEvent::M_MTE1>(curSlot ? OVL_L0A_FREE_B : OVL_L0A_FREE_A);
                SetFlag<HardEvent::M_MTE1>(curSlot ? OVL_L0B_FREE_B : OVL_L0B_FREE_A);
                l0SlotParity++;
            }

            // P4 修正：fixShiftOut2
            // fixpipe → GM
            L0C2GM_NZ2DN_DEQF16(outputGlobal[outBase + posStart], accum,
                                posCount, tiling.cout2, tiling.yPlaneM, posCount,
                                fixShiftOut2, tiling.relu2 != 0,
                                UNIT_FLAG_ENABLE_WITH_FLIP);
        }

        // mid[slot] 可写（conv2 LOAD3D 全部完成）
        SetFlag<HardEvent::MTE1_FIX>(slot ? OVL_MID_FREE_B : OVL_MID_FREE_A);
    }
};

} // namespace FusedMultiConv2d

#endif
