/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FUSED_MULTI_CONV2D_GEOMETRY_COMMON_H
#define FUSED_MULTI_CONV2D_GEOMETRY_COMMON_H

#if defined(__NPU_ARCH__)
#define FC2D_GEOM_FN __aicore__ inline
#define FC2D_GEOM_CE __aicore__ constexpr
#else
#define FC2D_GEOM_FN inline
#define FC2D_GEOM_CE constexpr
#endif

namespace FusedMultiConv2dShape {

constexpr int L0A_BYTES = 64 * 1024;
constexpr int L0A_SLOT_BYTES = L0A_BYTES / 2;
constexpr int BT_BYTES = 4 * 1024;
constexpr int BT_SLOT_ELEMS = 512;
constexpr int BT_SLOT1_BYTE_OFF = 2048;
constexpr int MMAD_M0 = 16;
constexpr int MAX_M_TILES = 64;
constexpr int FIX_SHIFT_LEN_A16W16 = 58;

FC2D_GEOM_CE int MinI(int a, int b) { return a < b ? a : b; }
FC2D_GEOM_CE int MaxI(int a, int b) { return a > b ? a : b; }
FC2D_GEOM_CE int CeilDiv(int a, int b) { return (a + b - 1) / b; }
FC2D_GEOM_CE int Align(int a, int m) { return (a + m - 1) / m * m; }

struct TileSpec {
    int n;
    int base;
    int extra;
    int gran;
};

// 将 total 个位置均匀划分，单块不超过 maxRows，块长按 gran 对齐。
FC2D_GEOM_CE TileSpec MakeTileSpec(int total, int maxRows, int gran)
{
    TileSpec s = {0, 0, 0, gran};
    if (total <= 0 || gran <= 0 || maxRows < gran || (total % gran) != 0) {
        return s;
    }
    const int units = total / gran;
    const int maxUnits = maxRows / gran;
    const int n = CeilDiv(units, maxUnits);
    if (n > MAX_M_TILES) {
        return s;
    }
    s.n = n;
    s.base = units / n;
    s.extra = units % n;
    return s;
}

FC2D_GEOM_CE int TileRows(const TileSpec& s, int i) { return (s.base + (i < s.extra ? 1 : 0)) * s.gran; }
FC2D_GEOM_CE int TileRow0(const TileSpec& s, int i) { return (s.base * i + MinI(i, s.extra)) * s.gran; }

struct FmLoadSpec {
    int n;
    int firstC;
};

// 选择输入通道分段搬运方式及首段通道数。
FC2D_GEOM_CE FmLoadSpec MakeFmLoadSpec(int ci, int c0, int tileK1, int l0bChunks1, int nwseg, int conv1MTiles)
{
    FmLoadSpec s = {1, ci};
    if (nwseg > 1 && l0bChunks1 == 1 && conv1MTiles == 1 && tileK1 >= c0 && tileK1 < ci && (tileK1 % c0) == 0) {
        s.n = 2;
        s.firstC = tileK1;
    }
    return s;
}

struct FlatGeom {
    int n, ci, hi, wi, cout1, cout2, kh1, kw1, kh2, kw2, stride1, stride2;
    int padH1, padW1, padH2, padW2, elemBytes;
    int weightElemBytes, midElemBytes, biasElemBytes;

    int c0, weightC0, midC0, ho1, wo1, ho2, wo2, k1, k2;
    int hb, nchunk, chunkTotal, chunksPerCore;
    int wseg, nwseg;
    int midRows;
    int mMax1, mMax2;
    int tileK1, tileK2;
    int l0bChunks1, l0bChunkK1, tilesPerChunk1;
    int l0bChunks2, l0bChunkK2, tilesPerChunk2;
    int l0bPP1, l0bPP2;
    int l0bSlot1Elems, l0bSlot2Elems;
    int l0bElems, l0cElems, l0cStride;
    int w1Stage, w2Stage;

    int fmAddr, fmElems, midAddr, midElems, w1Addr, w1Elems, w2Addr, w2Elems, b1Addr, b2Addr;
    int dq2Addr;
    int q1Addr;
    int q2Addr;

    int xPlane, yPlane, yPlaneM;
};

#define FC2D_FLAT_FIELDS(X)             \
    X(n, batch)                         \
    X(ci, cin)                          \
    X(hi, hin)                          \
    X(wi, win)                          \
    X(cout1, cout1)                     \
    X(cout2, cout2)                     \
    X(kh1, kh1)                         \
    X(kw1, kw1)                         \
    X(kh2, kh2)                         \
    X(kw2, kw2)                         \
    X(stride1, stride1)                 \
    X(stride2, stride2)                 \
    X(padH1, padH1)                     \
    X(padW1, padW1)                     \
    X(padH2, padH2)                     \
    X(padW2, padW2)                     \
    X(elemBytes, elemBytes)             \
    X(weightElemBytes, weightElemBytes) \
    X(midElemBytes, midElemBytes)       \
    X(biasElemBytes, biasElemBytes)     \
    X(c0, c0)                           \
    X(weightC0, weightC0)               \
    X(midC0, midC0)                     \
    X(ho1, ho1)                         \
    X(wo1, wo1)                         \
    X(ho2, ho2)                         \
    X(wo2, wo2)                         \
    X(k1, k1)                           \
    X(k2, k2)                           \
    X(hb, hb)                           \
    X(nchunk, nchunk)                   \
    X(wseg, wseg)                       \
    X(nwseg, nwseg)                     \
    X(chunkTotal, chunkTotal)           \
    X(chunksPerCore, chunksPerCore)     \
    X(midRows, midRows)                 \
    X(mMax1, mMax1)                     \
    X(mMax2, mMax2)                     \
    X(tileK1, tileK1)                   \
    X(tileK2, tileK2)                   \
    X(l0bChunks1, l0bChunks1)           \
    X(l0bChunkK1, l0bChunkK1)           \
    X(tilesPerChunk1, tilesPerChunk1)   \
    X(l0bChunks2, l0bChunks2)           \
    X(l0bChunkK2, l0bChunkK2)           \
    X(tilesPerChunk2, tilesPerChunk2)   \
    X(l0bPP1, l0bPP1)                   \
    X(l0bPP2, l0bPP2)                   \
    X(l0bSlot1Elems, l0bSlot1Elems)     \
    X(l0bSlot2Elems, l0bSlot2Elems)     \
    X(l0bElems, l0bElems)               \
    X(l0cElems, l0cElems)               \
    X(l0cStride, l0cStride)             \
    X(w1Stage, w1Stage)                 \
    X(w2Stage, w2Stage)                 \
    X(fmAddr, fmAddr)                   \
    X(fmElems, fmElems)                 \
    X(midAddr, midAddr)                 \
    X(midElems, midElems)               \
    X(w1Addr, w1Addr)                   \
    X(w1Elems, w1Elems)                 \
    X(w2Addr, w2Addr)                   \
    X(w2Elems, w2Elems)                 \
    X(b1Addr, b1Addr)                   \
    X(b2Addr, b2Addr)                   \
    X(dq2Addr, dq2Addr)                 \
    X(q1Addr, q1Addr)                   \
    X(q2Addr, q2Addr)                   \
    X(xPlane, xPlane)                   \
    X(yPlane, yPlane)                   \
    X(yPlaneM, yPlaneM)

struct BandLite {
    int aMid;
    int midReal;
    int padT2, padB2;
    int xRow0, xRows, padT1, padB1;
    int outRow0;

    int outCol0, outCols;
    int midCol0, wSub;
    int padL2, padR2;
    int xCol0, wIn;
    int padL1, padR1;
    int conv1MPerBand;

    int rowsPerRun, mRun, nRun;
    TileSpec conv1Tile;
    TileSpec conv2Tile;
};

// 根据行带和列段索引计算当前输入窗口及补边。
FC2D_GEOM_FN void MakeBandLite(const FlatGeom& f, int band, int woSegIdx, BandLite& b)
{
    b.outRow0 = band * f.hb;

    const int raw = f.stride2 * f.hb * band - f.padH2;
    b.aMid = MaxI(0, raw);
    b.padT2 = b.aMid - raw;
    const int wantRows = f.midRows - b.padT2;
    b.midReal = MinI(wantRows, f.ho1 - b.aMid);
    b.padB2 = f.midRows - b.padT2 - b.midReal;

    const int xRaw = f.stride1 * b.aMid - f.padH1;
    const int xSpan = f.stride1 * (b.midReal - 1) + f.kh1;
    b.xRow0 = MaxI(0, xRaw);
    b.padT1 = b.xRow0 - xRaw;
    const int xEnd = MinI(f.hi, xRaw + xSpan);
    b.xRows = xEnd - b.xRow0;
    b.padB1 = xRaw + xSpan - xEnd;

    b.outCol0 = woSegIdx * f.wseg;
    b.outCols = MinI(f.wseg, f.wo2 - b.outCol0);

    const int mcRaw0 = b.outCol0 * f.stride2 - f.padW2;
    const int mcRaw1 = (b.outCol0 + b.outCols - 1) * f.stride2 - f.padW2 + f.kw2;
    b.midCol0 = MaxI(0, mcRaw0);
    const int mcEnd = MinI(f.wo1, mcRaw1);
    b.padL2 = b.midCol0 - mcRaw0;
    b.padR2 = mcRaw1 - mcEnd;
    b.wSub = mcEnd - b.midCol0;

    const int icRaw0 = b.midCol0 * f.stride1 - f.padW1;
    const int icRaw1 = (mcEnd - 1) * f.stride1 - f.padW1 + f.kw1;
    b.xCol0 = MaxI(0, icRaw0);
    const int icEnd = MinI(f.wi, icRaw1);
    b.padL1 = b.xCol0 - icRaw0;
    b.padR1 = icRaw1 - icEnd;
    b.wIn = icEnd - b.xCol0;

    b.conv1MPerBand = b.midReal * b.wSub;
    b.conv1Tile = MakeTileSpec(b.conv1MPerBand, f.mMax1, 1);

    b.rowsPerRun = (b.outCols == f.wo2) ? f.hb : 1;
    b.mRun = b.rowsPerRun * b.outCols;
    b.nRun = f.hb / b.rowsPerRun;
    b.conv2Tile = MakeTileSpec(b.mRun, f.mMax2, 1);
}

} // namespace FusedMultiConv2dShape

#endif
