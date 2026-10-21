/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstring>
#include <vector>
#include <limits>
#include "../fused_multi_conv2d_attrs.h"
#include "../fused_multi_conv2d_tiling.h"

#include "../../op_kernel/arch35/fused_multi_conv2d_geometry.h"

#include "op_common/log/log.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"

#include "platform/soc_spec.h"

namespace FusedMultiConv2dShape {

#define FC2D_GEOM_REV "geom13"

constexpr int L0B_BYTES = 64 * 1024;
constexpr int L0B_SLOT_BYTES = L0B_BYTES / 2;
constexpr int L0C_BYTES = 256 * 1024;
constexpr int L0C_ELEMS = L0C_BYTES / 4;
constexpr int L1_SEG_ALIGN = 512;
constexpr int MTE1_BYTES_PER_CYC = 190;
constexpr int MTE2_BYTES_PER_CYC = 120;
constexpr int MTE2_ROW_REQ_CYC = 8;
constexpr int FIX_L1_BYTES_PER_CYC = 290;
constexpr int FIX_GM_BYTES_PER_CYC = 105;
constexpr int FIX_GM_REQ_CYC_X2 = 19;
constexpr int SCALAR_TILE_CYC = 420;
constexpr int SCALAR_BASE_CYC = 4000;

constexpr int BiasElemBytes(int elemBytes) { return elemBytes == 2 ? 2 : 4; }

struct Params {
    int n;
    int ci;
    int hi;
    int wi;
    int cout1;
    int cout2;

    int kh1;
    int kw1;
    int stride1;
    int stride2;

    int padH1, padW1;
    int padH2, padW2;
    int elemBytes;

    int hasDeqScale2 = 0;

    int weightElemBytes = 0;
    int midElemBytes = 0;
    int biasElemBytes = 0;
    int hasQuantScale1 = 0;
    int hasQuantScale2 = 0;

    int kh2 = 0;
    int kw2 = 0;
};

constexpr int WeightElemBytes(const Params& p) { return p.weightElemBytes == 0 ? p.elemBytes : p.weightElemBytes; }
constexpr int MidElemBytes(const Params& p) { return p.midElemBytes == 0 ? p.elemBytes : p.midElemBytes; }
constexpr int ParamBiasElemBytes(const Params& p)
{
    return p.biasElemBytes == 0 ? BiasElemBytes(p.elemBytes) : p.biasElemBytes;
}

constexpr int Kh2(const Params& p) { return p.kh2 == 0 ? p.kh1 : p.kh2; }
constexpr int Kw2(const Params& p) { return p.kw2 == 0 ? p.kw1 : p.kw2; }

enum Reject {
    RJ_OK = 0,
    RJ_ELEM_BYTES,
    RJ_SHAPE_POSITIVE,
    RJ_CHANNEL_C0,
    RJ_OUT_EMPTY,
    RJ_HB_DIVIDE,
    RJ_MIDROWS,
    RJ_TILE_K,
    RJ_M_TILES,
    RJ_L0C,
    RJ_L0B,
    RJ_BT,
    RJ_L1,
    RJ_U16,
    RJ_NO_HB,
    RJ_WSEG,
};

// 将几何校验返回码转换为错误说明。
inline const char* RejectText(int r)
{
    switch (r) {
        case RJ_OK:
            return "ok";
        case RJ_ELEM_BYTES:
            return "elemBytes 只能是 1(int8) 或 2(fp16)";
        case RJ_SHAPE_POSITIVE:
            return "形状里有非正数";
        case RJ_CHANNEL_C0:
            return "ci 和 cout1 必须是 C0 的整数倍（C0 = 32/elemBytes）";
        case RJ_OUT_EMPTY:
            return "卷积输出为空（kernel 比补零后的输入还大）";
        case RJ_HB_DIVIDE:
            return "band 高度不整除 ho2";
        case RJ_MIDROWS:
            return "一个 band 需要的 conv1 行数超过了 ho1";
        case RJ_TILE_K:
            return "找不到既整除 K 又装得进 L0A 的 K 切分";
        case RJ_M_TILES:
            return "M 方向的块数超过 MAX_M_TILES";
        case RJ_L0C:
            return "一个 M 子块装不进 L0C";
        case RJ_L0B:
            return "权重按 K 折之后仍然装不进 L0B";
        case RJ_BT:
            return "bias 的通道数超过一个 BT 槽（512）";
        case RJ_L1:
            return "L1 装不下 fm + mid + w1 + w2";
        case RJ_U16:
            return "指令字段只有 16 位：m1Max（min(midRows,ho1)*wSubMax）或 staging 的位置数（xRows*wInMax）超过 65535";
        case RJ_NO_HB:
            return "没有任何 band 高度能同时满足全部约束";
        case RJ_WSEG:
            return "列分段数不合法（必须在 1..wo2 之间）";
        default:
            return "未知";
    }
}

struct Geometry {
    Params p;

    int c0, weightC0, midC0, c1, midC1;
    int ho1, wo1, ho2, wo2;
    int k1, k2;

    int hb, nchunk;

    int wseg, nwseg;
    int wSubMax, wInMax;
    int chunkTotal;

    int midRows;
    int xRows;
    int m1Max;

    int tileK1, tileK2;
    int mMax1, mMax2;
    int l0bChunks1, l0bChunkK1, tilesPerChunk1;
    int l0bChunks2, l0bChunkK2, tilesPerChunk2;
    int l0bPP1, l0bPP2;
    int l0bSlot1Elems, l0bSlot2Elems;

    int l0bElems;
    int l0cElems;

    int l0cStride;

    int w1Stage, w2Stage;

    int fmElems, midElems, w1Elems, w2Elems;
    int fmAddr, midAddr, w1Addr, w2Addr, b1Addr, b2Addr;
    int b1Bytes, b2Bytes;
    int dq2Addr, dq2Bytes;
    int q1Addr, q1Bytes;
    int q2Addr, q2Bytes;
    int l1Used;

    int xPlane, yPlane;

    int fz1K, fz1N, fz2K, fz2N;
};

struct KChoice {
    int tileK;
    int mMax;
    int nTiles;
    bool ok;
};

// 在片上容量约束内选择 K 分块和 M 上限。
inline KChoice PickTileK(int k, int c0, int elemBytes, int cout, int totalM, int weightBytes)
{
    KChoice best;
    best.tileK = 0;
    best.mMax = 0;
    best.nTiles = 0;
    best.ok = false;
    if (k <= 0 || c0 <= 0 || cout <= 0 || totalM <= 0 || weightBytes <= 0) {
        return best;
    }

    const int mCapC = L0C_ELEMS / Align(cout, MMAD_M0);

    const int ckMax = L0B_BYTES / (Align(cout, MMAD_M0) * weightBytes);
    for (int tk = c0; tk <= k; tk += c0) {
        if ((k % tk) != 0) {
            continue;
        }
        if (tk > ckMax) {
            continue;
        }

        const int mCapA = L0A_SLOT_BYTES / (tk * elemBytes);

        int mMax = MinI(mCapA, mCapC) / MMAD_M0 * MMAD_M0;
        if (mMax <= 0) {
            continue;
        }
        if (mMax > totalM) {
            mMax = totalM;
        }
        const int nT = CeilDiv(totalM, mMax);
        if (nT > MAX_M_TILES) {
            continue;
        }

        if (!best.ok || nT < best.nTiles || (nT == best.nTiles && tk > best.tileK)) {
            best.tileK = tk;
            best.mMax = mMax;
            best.nTiles = nT;
            best.ok = true;
        }
    }
    return best;
}

// 在 budget 字节内选择整分 K 的权重段数及段长。
inline bool PickL0bChunksIn(int cout, int k, int elemBytes, int tileK, int budget, int& chunks, int& chunkK)
{
    const int coutA = Align(cout, MMAD_M0);
    for (int c = 1; c <= k / tileK; ++c) {
        if ((k % c) != 0) {
            continue;
        }
        const int ck = k / c;
        if ((ck % tileK) != 0) {
            continue;
        }
        if (coutA * ck * elemBytes <= budget) {
            chunks = c;
            chunkK = ck;
            return true;
        }
    }
    return false;
}

// 选择 L0B 权重分段，优先使用 ping/pong 缓冲。
inline bool PickL0bChunks(int cout, int k, int elemBytes, int tileK, int& chunks, int& chunkK, int& pingpong)
{
    if (PickL0bChunksIn(cout, k, elemBytes, tileK, L0B_SLOT_BYTES, chunks, chunkK)) {
        pingpong = 1;
        return true;
    }
    pingpong = 0;
    return PickL0bChunksIn(cout, k, elemBytes, tileK, L0B_BYTES, chunks, chunkK);
}

// 将几何和每核分块数写入 tiling 共用的扁平结构。
inline void Flatten(const Geometry& g, int chunksPerCore, FlatGeom& f)
{
    f.n = g.p.n;
    f.ci = g.p.ci;
    f.hi = g.p.hi;
    f.wi = g.p.wi;
    f.cout1 = g.p.cout1;
    f.cout2 = g.p.cout2;
    f.kh1 = g.p.kh1;
    f.kw1 = g.p.kw1;
    f.kh2 = Kh2(g.p);
    f.kw2 = Kw2(g.p);
    f.stride1 = g.p.stride1;
    f.stride2 = g.p.stride2;
    f.padH1 = g.p.padH1;
    f.padW1 = g.p.padW1;
    f.padH2 = g.p.padH2;
    f.padW2 = g.p.padW2;
    f.elemBytes = g.p.elemBytes;
    f.weightElemBytes = WeightElemBytes(g.p);
    f.midElemBytes = MidElemBytes(g.p);
    f.biasElemBytes = ParamBiasElemBytes(g.p);

    f.c0 = g.c0;
    f.weightC0 = g.weightC0;
    f.midC0 = g.midC0;
    f.ho1 = g.ho1;
    f.wo1 = g.wo1;
    f.ho2 = g.ho2;
    f.wo2 = g.wo2;
    f.k1 = g.k1;
    f.k2 = g.k2;

    f.hb = g.hb;
    f.nchunk = g.nchunk;
    f.wseg = g.wseg;
    f.nwseg = g.nwseg;
    f.chunkTotal = g.chunkTotal;
    f.chunksPerCore = chunksPerCore;

    f.midRows = g.midRows;
    f.mMax1 = g.mMax1;
    f.mMax2 = g.mMax2;
    f.tileK1 = g.tileK1;
    f.tileK2 = g.tileK2;
    f.l0bChunks1 = g.l0bChunks1;
    f.l0bChunkK1 = g.l0bChunkK1;
    f.tilesPerChunk1 = g.tilesPerChunk1;
    f.l0bChunks2 = g.l0bChunks2;
    f.l0bChunkK2 = g.l0bChunkK2;
    f.tilesPerChunk2 = g.tilesPerChunk2;
    f.l0bPP1 = g.l0bPP1;
    f.l0bPP2 = g.l0bPP2;
    f.l0bSlot1Elems = g.l0bSlot1Elems;
    f.l0bSlot2Elems = g.l0bSlot2Elems;
    f.l0bElems = g.l0bElems;
    f.l0cElems = g.l0cElems;
    f.l0cStride = g.l0cStride;
    f.w1Stage = g.w1Stage;
    f.w2Stage = g.w2Stage;

    f.fmAddr = g.fmAddr;
    f.fmElems = g.fmElems;
    f.midAddr = g.midAddr;
    f.midElems = g.midElems;
    f.w1Addr = g.w1Addr;
    f.w1Elems = g.w1Elems;
    f.w2Addr = g.w2Addr;
    f.w2Elems = g.w2Elems;
    f.b1Addr = g.b1Addr;
    f.b2Addr = g.b2Addr;
    f.dq2Addr = g.dq2Addr;
    f.q1Addr = g.q1Addr;
    f.q2Addr = g.q2Addr;

    f.xPlane = g.xPlane;
    f.yPlane = g.yPlane;
    f.yPlaneM = g.ho2 * g.wo2;
}

// 按元素宽度和权重驻留方式分配 L1 缓冲地址。
inline void LayOutL1(const Params& p, Geometry& g, int xBytes, int midBytes, int weightBytes, int biasBytes)
{
    g.fmAddr = 0;
    g.midAddr = Align(g.fmAddr + g.fmElems * xBytes, L1_SEG_ALIGN);
    g.w1Addr = Align(g.midAddr + g.midElems * midBytes, L1_SEG_ALIGN);
    g.w2Addr = Align(g.w1Addr + g.w1Elems * weightBytes, L1_SEG_ALIGN);
    g.b1Addr = Align(g.w2Addr + g.w2Elems * weightBytes, L1_SEG_ALIGN);
    g.b1Bytes = Align(p.cout1 * biasBytes, L1_SEG_ALIGN);
    g.b2Addr = g.b1Addr + g.b1Bytes;
    g.b2Bytes = Align(p.cout2 * biasBytes, L1_SEG_ALIGN);

    g.dq2Addr = g.b2Addr + g.b2Bytes;
    g.dq2Bytes = (p.hasDeqScale2 != 0) ? Align(p.cout2 * (int)sizeof(long long), L1_SEG_ALIGN) : 0;
    g.q1Addr = g.dq2Addr + g.dq2Bytes;
    g.q1Bytes = (p.hasQuantScale1 != 0) ? Align(p.cout1 * (int)sizeof(long long), L1_SEG_ALIGN) : 0;
    g.q2Addr = g.q1Addr + g.q1Bytes;
    g.q2Bytes = (p.hasQuantScale2 != 0) ? Align(p.cout2 * (int)sizeof(long long), L1_SEG_ALIGN) : 0;
    g.l1Used = g.q2Addr + g.q2Bytes;
}

// 由行带高 hb、列段数 nwseg 和 L1 字节预算计算几何。
inline int DeriveWith(const Params& p, int hb, int nwseg, int l1Budget, Geometry& g)
{
    const int xBytes = p.elemBytes;
    const int weightBytes = WeightElemBytes(p);
    const int midBytes = MidElemBytes(p);
    const int biasBytes = ParamBiasElemBytes(p);
    if ((xBytes != 1 && xBytes != 2) || (weightBytes != 1 && weightBytes != 2) || (midBytes != 1 && midBytes != 2) ||
        (biasBytes != 2 && biasBytes != 4)) {
        return RJ_ELEM_BYTES;
    }
    if (p.n <= 0 || p.ci <= 0 || p.hi <= 0 || p.wi <= 0 || p.cout1 <= 0 || p.cout2 <= 0 || p.kh1 <= 0 || p.kw1 <= 0 ||
        Kh2(p) <= 0 || Kw2(p) <= 0 || p.stride1 <= 0 || p.stride2 <= 0 || p.padH1 < 0 || p.padW1 < 0 || p.padH2 < 0 ||
        p.padW2 < 0 || hb <= 0) {
        return RJ_SHAPE_POSITIVE;
    }

    g.p = p;
    g.c0 = 32 / xBytes;
    g.weightC0 = 32 / weightBytes;
    g.midC0 = 32 / midBytes;

    if ((p.ci % g.c0) != 0 || (p.ci % g.weightC0) != 0 || (p.cout1 % g.midC0) != 0 || (p.cout1 % g.weightC0) != 0) {
        return RJ_CHANNEL_C0;
    }

    g.c1 = p.ci / g.weightC0;
    g.midC1 = p.cout1 / g.weightC0;

    const int kh1 = p.kh1;
    const int kw1 = p.kw1;
    const int kh2 = Kh2(p);
    const int kw2 = Kw2(p);

    g.ho1 = (p.hi + 2 * p.padH1 - kh1) / p.stride1 + 1;
    g.wo1 = (p.wi + 2 * p.padW1 - kw1) / p.stride1 + 1;
    if (g.ho1 <= 0 || g.wo1 <= 0) {
        return RJ_OUT_EMPTY;
    }
    g.ho2 = (g.ho1 + 2 * p.padH2 - kh2) / p.stride2 + 1;
    g.wo2 = (g.wo1 + 2 * p.padW2 - kw2) / p.stride2 + 1;
    if (g.ho2 <= 0 || g.wo2 <= 0) {
        return RJ_OUT_EMPTY;
    }

    g.k1 = p.ci * kh1 * kw1;
    g.k2 = p.cout1 * kh2 * kw2;
    g.fz1K = g.c1 * kh1 * kw1;
    g.fz1N = CeilDiv(p.cout1, MMAD_M0);
    g.fz2K = g.midC1 * kh2 * kw2;
    g.fz2N = CeilDiv(p.cout2, MMAD_M0);

    if ((g.ho2 % hb) != 0) {
        return RJ_HB_DIVIDE;
    }
    if (nwseg <= 0 || nwseg > g.wo2) {
        return RJ_WSEG;
    }
    g.hb = hb;
    g.nchunk = g.ho2 / hb;

    g.wseg = CeilDiv(g.wo2, nwseg);
    g.nwseg = CeilDiv(g.wo2, g.wseg);
    g.chunkTotal = p.n * g.nchunk * g.nwseg;

    g.midRows = p.stride2 * (hb - 1) + kh2;

    const int midRowsCap = MinI(g.midRows, g.ho1);

    g.wSubMax = MinI(g.wo1, (g.wseg - 1) * p.stride2 + kw2);
    g.wInMax = MinI(p.wi, (g.wSubMax - 1) * p.stride1 + kw1);
    g.m1Max = midRowsCap * g.wSubMax;
    g.xRows = MinI(p.stride1 * (midRowsCap - 1) + kh1, p.hi);

    if (g.m1Max > 65535 || (long long)g.xRows * g.wInMax > 65535) {
        return RJ_U16;
    }

    const int mRunMax = (g.nwseg == 1) ? (hb * g.wo2) : g.wseg;
    const int kBlock1 = MaxI(g.c0, g.weightC0);
    const int kBlock2 = MaxI(g.midC0, g.weightC0);

    if (Align(p.cout1, MMAD_M0) * kBlock1 * weightBytes > L0B_BYTES ||
        Align(p.cout2, MMAD_M0) * kBlock2 * weightBytes > L0B_BYTES) {
        return RJ_L0B;
    }
    const KChoice kc1 = PickTileK(g.k1, kBlock1, xBytes, p.cout1, g.m1Max, weightBytes);
    const KChoice kc2 = PickTileK(g.k2, kBlock2, midBytes, p.cout2, mRunMax, weightBytes);
    if (!kc1.ok || !kc2.ok) {
        return RJ_TILE_K;
    }
    g.tileK1 = kc1.tileK;
    g.mMax1 = kc1.mMax;
    g.tileK2 = kc2.tileK;
    g.mMax2 = kc2.mMax;

    if (!PickL0bChunks(p.cout1, g.k1, weightBytes, g.tileK1, g.l0bChunks1, g.l0bChunkK1, g.l0bPP1) ||
        !PickL0bChunks(p.cout2, g.k2, weightBytes, g.tileK2, g.l0bChunks2, g.l0bChunkK2, g.l0bPP2)) {
        return RJ_L0B;
    }

    if (nwseg > 1 && g.l0bPP1 != 0) {
        int c1 = 0, ck1 = 0;
        if (PickL0bChunksIn(p.cout1, g.k1, weightBytes, g.tileK1, L0B_BYTES, c1, ck1) && c1 == 1) {
            g.l0bChunks1 = c1;
            g.l0bChunkK1 = ck1;
        }
    }

    if (g.l0bChunks1 == 1) {
        g.l0bPP1 = 0;
    }
    if (g.l0bChunks2 == 1) {
        g.l0bPP2 = 0;
    }
    g.tilesPerChunk1 = g.l0bChunkK1 / g.tileK1;
    g.tilesPerChunk2 = g.l0bChunkK2 / g.tileK2;

    for (int c = 0; c < g.nchunk; ++c) {
        const int raw = p.stride2 * hb * c - p.padH2;
        const int a = MaxI(0, raw);
        const int padT2 = a - raw;
        const int midReal = MinI(g.midRows - padT2, g.ho1 - a);
        if (midReal <= 0) {
            return RJ_MIDROWS;
        }
        if (MakeTileSpec(midReal * g.wSubMax, g.mMax1, 1).n == 0) {
            return RJ_M_TILES;
        }
    }
    if (MakeTileSpec(mRunMax, g.mMax2, 1).n == 0) {
        return RJ_M_TILES;
    }

    const int l0a1 = Align(g.mMax1, MMAD_M0) * g.tileK1 * xBytes;
    const int l0a2 = Align(g.mMax2, MMAD_M0) * g.tileK2 * midBytes;
    if (l0a1 > L0A_SLOT_BYTES || l0a2 > L0A_SLOT_BYTES) {
        return RJ_TILE_K;
    }

    const int l0b1 = Align(p.cout1, MMAD_M0) * g.l0bChunkK1 * weightBytes;
    const int l0b2 = Align(p.cout2, MMAD_M0) * g.l0bChunkK2 * weightBytes;
    const int use1 = l0b1 * (g.l0bPP1 != 0 ? 2 : 1);
    const int use2 = l0b2 * (g.l0bPP2 != 0 ? 2 : 1);
    const int l0bMax = MaxI(use1, use2);
    if (l0bMax > L0B_BYTES) {
        return RJ_L0B;
    }
    g.l0bElems = l0bMax / weightBytes;

    g.l0bSlot1Elems = (g.l0bPP1 != 0) ? l0b1 / weightBytes : 0;
    g.l0bSlot2Elems = (g.l0bPP2 != 0) ? l0b2 / weightBytes : 0;

    const int l0c1 = Align(g.mMax1, MMAD_M0) * Align(p.cout1, MMAD_M0);
    const int l0c2 = Align(g.mMax2, MMAD_M0) * Align(p.cout2, MMAD_M0);

    if (MaxI(l0c1, l0c2) > L0C_ELEMS) {
        return RJ_L0C;
    }

    g.l0cStride = (2 * l0c1 <= L0C_ELEMS) ? l0c1 : 0;
    g.l0cElems = MaxI(g.l0cStride + l0c1, l0c2);

    if (p.cout1 > BT_SLOT_ELEMS || p.cout2 > BT_SLOT_ELEMS) {
        return RJ_BT;
    }

    g.fmElems = g.xRows * g.wInMax * p.ci;
    g.midElems = g.m1Max * p.cout1;
    const int w1Full = Align(p.cout1, MMAD_M0) * g.k1;
    const int w2Full = Align(p.cout2, MMAD_M0) * g.k2;

    const int w1Ring = 2 * Align(p.cout1, MMAD_M0) * g.l0bChunkK1;
    const int w2Ring = 2 * Align(p.cout2, MMAD_M0) * g.l0bChunkK2;
    const bool w1CanStage = (g.l0bChunks1 > 1) && (w1Ring < w1Full);
    const bool w2CanStage = (g.l0bChunks2 > 1) && (w2Ring < w2Full);

    const bool w2Bigger = (w2Full - w2Ring) >= (w1Full - w1Ring);
    int modes[4];
    modes[0] = 0;
    modes[1] = w2Bigger ? 2 : 1;
    modes[2] = w2Bigger ? 1 : 2;
    modes[3] = 3;

    const int budget = (l1Budget > 0) ? l1Budget : 0x7fffffff;
    int used = -1;
    for (int mi = 0; mi < 4; ++mi) {
        const int mode = modes[mi];
        const int s1 = (mode & 1) != 0 ? 1 : 0;
        const int s2 = (mode & 2) != 0 ? 1 : 0;
        if ((s1 != 0 && !w1CanStage) || (s2 != 0 && !w2CanStage)) {
            continue;
        }
        g.w1Stage = s1;
        g.w2Stage = s2;
        g.w1Elems = (s1 != 0) ? w1Ring : w1Full;
        g.w2Elems = (s2 != 0) ? w2Ring : w2Full;
        LayOutL1(p, g, xBytes, midBytes, weightBytes, biasBytes);
        if (g.l1Used <= budget) {
            used = mode;
            break;
        }
    }
    if (used < 0) {
        return RJ_L1;
    }

    g.xPlane = p.ci * p.hi * p.wi;
    g.yPlane = p.cout2 * g.ho2 * g.wo2;
    return RJ_OK;
}

// 估算最忙核心的计算和搬运周期。
inline long long CoreCostCycles(const Geometry& g, int chunksPerCore)
{
    FlatGeom f;
    Flatten(g, chunksPerCore, f);
    const int cout1A = Align(g.p.cout1, MMAD_M0);
    const int cout2A = Align(g.p.cout2, MMAD_M0);
    const int xBytes = g.p.elemBytes;
    const int midBytes = MidElemBytes(g.p);
    const int wBytes = WeightElemBytes(g.p);

    const int yBytes = g.p.hasDeqScale2 ? 2 : midBytes;
    const int kPerMmad1 = (xBytes == 2) ? 16 : 32;
    const int kPerMmad2 = (midBytes == 2) ? 16 : 32;

    int bands[3] = {0, g.nchunk / 2, g.nchunk - 1};
    int wsegs[3] = {0, g.nwseg / 2, g.nwseg - 1};
    long long wCube = 0, wMte1 = 0, wMte2 = 0, wFix = 0, wScalar = 0;
    for (int bi = 0; bi < 3; ++bi) {
        for (int wj = 0; wj < 3; ++wj) {
            const int band = bands[bi];
            const int woSegIdx = wsegs[wj];
            if (band < 0 || woSegIdx < 0) {
                continue;
            }
            BandLite b;
            MakeBandLite(f, band, woSegIdx, b);
            long long cube = 0;
            for (int i = 0; i < b.conv1Tile.n; ++i) {
                cube += (long long)(Align(TileRows(b.conv1Tile, i), MMAD_M0) / MMAD_M0) * (cout1A / MMAD_M0) *
                        (g.k1 / kPerMmad1);
            }
            for (int r = 0; r < b.nRun; ++r) {
                for (int q = 0; q < b.conv2Tile.n; ++q) {
                    cube += (long long)(Align(TileRows(b.conv2Tile, q), MMAD_M0) / MMAD_M0) * (cout2A / MMAD_M0) *
                            (g.k2 / kPerMmad2);
                }
            }
            long long mte1Bytes = (long long)b.conv1MPerBand * g.k1 * xBytes +
                                  (long long)b.nRun * b.mRun * g.k2 * midBytes;
            mte1Bytes += (g.l0bChunks1 == 1) ? (long long)cout1A * g.k1 * wBytes :
                                               (long long)b.conv1Tile.n * cout1A * g.k1 * wBytes;
            mte1Bytes += (g.l0bChunks2 == 1) ? (long long)cout2A * g.k2 * wBytes :
                                               (long long)b.nRun * b.conv2Tile.n * cout2A * g.k2 * wBytes;
            const long long mte1 = mte1Bytes / MTE1_BYTES_PER_CYC;

            const long long fmBytes = (long long)b.xRows * b.wIn * g.p.ci * xBytes;
            long long mte2 = fmBytes / MTE2_BYTES_PER_CYC;
            if (b.wIn != g.p.wi) {
                mte2 += (long long)b.xRows * g.p.ci * MTE2_ROW_REQ_CYC;
            }

            long long fix = (long long)b.conv1MPerBand * cout1A * 4 / FIX_L1_BYTES_PER_CYC;
            const long long gmReq = (long long)b.nRun * b.conv2Tile.n * cout2A;
            const long long gmBytes = (long long)b.nRun * b.mRun * cout2A * yBytes;
            fix += gmReq * FIX_GM_REQ_CYC_X2 / 2 + gmBytes / FIX_GM_BYTES_PER_CYC;

            long long wRing = 0;
            if (g.w1Stage != 0) {
                wRing += (long long)b.conv1Tile.n * cout1A * g.k1 * wBytes;
            }
            if (g.w2Stage != 0) {
                wRing += (long long)b.nRun * b.conv2Tile.n * cout2A * g.k2 * wBytes;
            }
            mte2 += wRing / MTE2_BYTES_PER_CYC;
            const long long scalar = (long long)(b.conv1Tile.n + b.nRun * b.conv2Tile.n) * SCALAR_TILE_CYC;
            if (cube > wCube) {
                wCube = cube;
            }
            if (mte1 > wMte1) {
                wMte1 = mte1;
            }
            if (mte2 > wMte2) {
                wMte2 = mte2;
            }
            if (fix > wFix) {
                wFix = fix;
            }
            if (scalar > wScalar) {
                wScalar = scalar;
            }
        }
    }

    long long wtBytes = 0;
    if (g.w1Stage == 0) {
        wtBytes += (long long)cout1A * g.k1 * wBytes;
    }
    if (g.w2Stage == 0) {
        wtBytes += (long long)cout2A * g.k2 * wBytes;
    }
    return (long long)chunksPerCore * (wCube + wMte1 + wMte2 + wFix + wScalar) + wtBytes / MTE2_BYTES_PER_CYC +
           SCALAR_BASE_CYC;
}

// 搜索行带高和列段数，选择估算周期最小的有效几何。
inline int PickHb(const Params& p, int aicNum, int l1Budget, Geometry& g)
{
    if (aicNum <= 0) {
        aicNum = 1;
    }
    Geometry probe;

    if (p.elemBytes != 1 && p.elemBytes != 2) {
        return RJ_ELEM_BYTES;
    }
    if (p.n <= 0 || p.ci <= 0 || p.hi <= 0 || p.wi <= 0 || p.cout1 <= 0 || p.cout2 <= 0 || p.kh1 <= 0 || p.kw1 <= 0 ||
        Kh2(p) <= 0 || Kw2(p) <= 0 || p.stride1 <= 0 || p.stride2 <= 0 || p.padH1 < 0 || p.padW1 < 0 || p.padH2 < 0 ||
        p.padW2 < 0) {
        return RJ_SHAPE_POSITIVE;
    }
    const int ho1 = (p.hi + 2 * p.padH1 - p.kh1) / p.stride1 + 1;
    if (ho1 <= 0) {
        return RJ_OUT_EMPTY;
    }
    const int ho2 = (ho1 + 2 * p.padH2 - Kh2(p)) / p.stride2 + 1;
    if (ho2 <= 0) {
        return RJ_OUT_EMPTY;
    }

    const int wo1 = (p.wi + 2 * p.padW1 - p.kw1) / p.stride1 + 1;
    if (wo1 <= 0) {
        return RJ_OUT_EMPTY;
    }
    const int wo2 = (wo1 + 2 * p.padW2 - Kw2(p)) / p.stride2 + 1;
    if (wo2 <= 0) {
        return RJ_OUT_EMPTY;
    }

    int bestHb = 0;
    long long bestCost = 0;
    int bestStage = 3;
    int firstReal = RJ_NO_HB;
    for (int hb = 1; hb <= ho2; ++hb) {
        if ((ho2 % hb) != 0) {
            continue;
        }
        const int rc = DeriveWith(p, hb, 1, l1Budget, probe);
        if (rc != RJ_OK) {
            if (firstReal == RJ_NO_HB && rc != RJ_HB_DIVIDE) {
                firstReal = rc;
            }
            continue;
        }
        const long long rounds = CeilDiv(probe.chunkTotal, aicNum);
        const long long cost = rounds * (long long)probe.midRows;

        const int stg = probe.w1Stage + probe.w2Stage;
        if (bestHb == 0 || stg < bestStage ||
            (stg == bestStage && (cost < bestCost || (cost == bestCost && hb > bestHb)))) {
            bestHb = hb;
            bestCost = cost;
            bestStage = stg;
        }
    }

    if (bestHb != 0) {
        const long long ct1 = (long long)p.n * (ho2 / bestHb);
        if (ct1 >= (long long)aicNum && (ct1 % (long long)aicNum) == 0) {
            return DeriveWith(p, bestHb, 1, l1Budget, g);
        }
    }

    int bestHb2 = 0;
    int bestNw = 1;
    const int nwMax = MinI(aicNum, wo2);

    long long bn1[4] = {-1, -1, -1, -1};
    long long bng[4] = {-1, -1, -1, -1};
    for (int hb = 1; hb <= ho2; ++hb) {
        if ((ho2 % hb) != 0) {
            continue;
        }
        for (int nw = 1; nw <= nwMax; ++nw) {
            const int rc = DeriveWith(p, hb, nw, l1Budget, probe);
            if (rc != RJ_OK) {
                if (firstReal == RJ_NO_HB && rc != RJ_HB_DIVIDE && rc != RJ_WSEG) {
                    firstReal = rc;
                }
                continue;
            }
            const int bdCap = (aicNum < probe.chunkTotal) ? aicNum : probe.chunkTotal;
            const int chunksPerCore = CeilDiv(probe.chunkTotal, bdCap);
            const long long cost = CoreCostCycles(probe, chunksPerCore);
            const int stg = probe.w1Stage + probe.w2Stage;
            if (nw == 1) {
                if (bn1[stg] < 0 || cost < bn1[stg]) {
                    bn1[stg] = cost;
                }
            } else {
                if (bng[stg] < 0 || cost < bng[stg]) {
                    bng[stg] = cost;
                }
            }
        }
    }

    int useStage = -1;
    for (int st = 0; st < 4; ++st) {
        if (bn1[st] >= 0 || bng[st] >= 0) {
            useStage = st;
            break;
        }
    }
    if (useStage >= 0) {
        const long long nw1Best = bn1[useStage];
        const long long nwgBest = bng[useStage];

        const bool nwgOk = (nwgBest >= 0) && (nw1Best < 0 || nwgBest * 5 <= nw1Best * 4);
        long long adminMin = -1;
        if (nw1Best >= 0) {
            adminMin = nw1Best;
        }
        if (nwgOk && (adminMin < 0 || nwgBest < adminMin)) {
            adminMin = nwgBest;
        }

        const long long cutoff = adminMin + adminMin / 50;

        int keyChunksPerCore = 0, keyNw = 0, keyHb = 0;
        for (int hb = 1; hb <= ho2; ++hb) {
            if ((ho2 % hb) != 0) {
                continue;
            }
            for (int nw = 1; nw <= nwMax; ++nw) {
                if (DeriveWith(p, hb, nw, l1Budget, probe) != RJ_OK) {
                    continue;
                }
                if (probe.w1Stage + probe.w2Stage != useStage) {
                    continue;
                }
                if (nw > 1 && !nwgOk) {
                    continue;
                }
                const int bdCap = (aicNum < probe.chunkTotal) ? aicNum : probe.chunkTotal;
                const int chunksPerCore = CeilDiv(probe.chunkTotal, bdCap);
                if (CoreCostCycles(probe, chunksPerCore) > cutoff) {
                    continue;
                }
                if (bestHb2 == 0 || chunksPerCore < keyChunksPerCore ||
                    (chunksPerCore == keyChunksPerCore && (nw < keyNw || (nw == keyNw && hb > keyHb)))) {
                    bestHb2 = hb;
                    bestNw = nw;
                    keyChunksPerCore = chunksPerCore;
                    keyNw = nw;
                    keyHb = hb;
                }
            }
        }
    }
    if (bestHb2 == 0) {
        if (bestHb == 0) {
            return firstReal;
        }
        return DeriveWith(p, bestHb, 1, l1Budget, g);
    }
    return DeriveWith(p, bestHb2, bestNw, l1Budget, g);
}

} // namespace FusedMultiConv2dShape

namespace {
namespace S = FusedMultiConv2dShape;

using namespace FusedMultiConv2dAttrs;

constexpr int64_t RELU_NO = 0;
constexpr int64_t RELU_NORMAL = 1;
constexpr int64_t RELU_SCALAR = 2;
constexpr int64_t RELU_VECTOR = 3;

constexpr size_t IR_X = 0;
constexpr size_t IR_FILTERS = 1;
constexpr size_t IR_BIAS = 2;
constexpr size_t IR_SCALE = 3;
constexpr size_t IR_RELU_WEIGHT = 4;

constexpr size_t NUM_CONVS = 2;

// 检查输入列表是否包含两个卷积实例。
inline bool ExpectedInstanceNum(const char* name, size_t got, const char* nodeName)
{
    if (got == NUM_CONVS) {
        return true;
    }
    OP_LOGE(nodeName,
            "fused_multi_conv2d: %s 这个 DYNAMIC list 必须正好 %zu 个实例（每层一个），实际 %zu。"
            "实例数不能随「有几个是真的」变 —— DYNAMIC 输入的实例数不允许为 0"
            "（atc 报 EZ3002 the quantity of dynamic input should be larger than zero），"
            "所以恒长，哪些是真的由 bias_mask 属性和 dtype 组合决定",
            name, NUM_CONVS, got);
    return false;
}

// 读取整型属性，缺省时使用 dflt。
inline int64_t ReadIntAttr(const gert::RuntimeAttrs* attrs, size_t idx, int64_t dflt)
{
    if (attrs == nullptr || attrs->GetAttrNum() <= idx) {
        return dflt;
    }
    const int64_t* p = attrs->GetInt(idx);
    return (p == nullptr) ? dflt : *p;
}

enum class ReqKind { kInt, kListInt, kListBool };
// 检查必填属性是否存在。
inline bool RequiredAttrsPresent(const gert::RuntimeAttrs* attrs, const char* nodeName)
{
    struct Req {
        size_t idx;
        const char* name;
        ReqKind kind;
    };
    static const Req kReq[] = {

        {ATTR_BIAS_MASK, "bias_mask", ReqKind::kListBool},
    };
    for (const Req& r : kReq) {
        bool missing = (attrs == nullptr) || (attrs->GetAttrNum() <= r.idx);
        if (!missing) {
            switch (r.kind) {
                case ReqKind::kInt:
                    missing = (attrs->GetInt(r.idx) == nullptr);
                    break;
                case ReqKind::kListInt:
                    missing = (attrs->GetListInt(r.idx) == nullptr);
                    break;
                case ReqKind::kListBool:
                    missing = (attrs->GetAttrPointer<gert::ContinuousVector>(r.idx) == nullptr);
                    break;
                default:
                    missing = true;
                    break;
            }
        }
        if (missing) {
            OP_LOGE(nodeName,
                    "fused_multi_conv2d: 属性 %s 是必填的，节点上没有。"
                    "它没有可用的缺省值 —— 回落到缺省会静默编出一个几何或通路全错的 om，"
                    "只在板上表现为数值不对（属性总数 %zu，它的下标是 %zu）",
                    r.name, attrs == nullptr ? static_cast<size_t>(0) : attrs->GetAttrNum(), r.idx);
            return false;
        }
    }
    return true;
}

// 检查公开属性、SDK 保留槽和私有定标属性的布局。
inline bool CheckPrivateAttrsLayout(const gert::RuntimeAttrs* attrs, const char* nodeName)
{
    const size_t count = attrs == nullptr ? 0 : attrs->GetAttrNum();

    if (count >= RUNTIME_ATTR_COUNT) {
        return true;
    }
    OP_LOGE(nodeName,
            "fused_multi_conv2d: invalid RuntimeAttrs layout (%zu attrs): expected %zu public + "
            "1 compiler-injected ascendc_op_para_size + 1 private fixed_shift_value (at least %zu total)",
            count, static_cast<size_t>(PUBLIC_ATTR_COUNT), static_cast<size_t>(RUNTIME_ATTR_COUNT));
    return false;
}

// 读取每层一个的整型列表，缺省时使用给定默认值。
inline bool ReadPerConvInts(const gert::RuntimeAttrs* attrs, size_t idx, const char* name, int64_t dflt,
                            const char* nodeName, int64_t out[NUM_CONVS])
{
    for (size_t c = 0; c < NUM_CONVS; ++c) {
        out[c] = dflt;
    }
    if (attrs == nullptr || attrs->GetAttrNum() <= idx) {
        return true;
    }

    const auto* v = attrs->GetListInt(idx);
    if (v == nullptr) {
        return true;
    }
    if (v->GetSize() != NUM_CONVS) {
        OP_LOGE(nodeName,
                "fused_multi_conv2d: 属性 %s 给了就必须正好 %zu 个（每层一个），实际 %zu 个。"
                "短列表**不会**被补成缺省 —— 那样你给的值会被悄悄丢掉，而这个属性"
                "写错不报任何错，只表现为数值不对",
                name, NUM_CONVS, static_cast<size_t>(v->GetSize()));
        return false;
    }
    const int64_t* p = v->GetData();
    for (size_t c = 0; c < NUM_CONVS; ++c) {
        out[c] = p[c];
    }
    return true;
}

// 读取每层一个的布尔列表，缺省时使用给定默认值。
inline bool ReadPerConvBools(const gert::RuntimeAttrs* attrs, size_t idx, const char* name, const char* nodeName,
                             bool out[NUM_CONVS])
{
    for (size_t c = 0; c < NUM_CONVS; ++c) {
        out[c] = false;
    }
    if (attrs == nullptr || attrs->GetAttrNum() <= idx) {
        OP_LOGE(nodeName, "fused_multi_conv2d: 属性 %s 是必填的，节点上没有", name);
        return false;
    }
    const auto* v = attrs->GetAttrPointer<gert::ContinuousVector>(idx);
    if (v == nullptr) {
        OP_LOGE(nodeName, "fused_multi_conv2d: 属性 %s 必须是 ListBool（每层一个布尔）", name);
        return false;
    }
    if (v->GetSize() != NUM_CONVS) {
        OP_LOGE(nodeName,
                "fused_multi_conv2d: 属性 %s 必须正好 %zu 个（每层一个），实际 %zu 个。"
                "短列表**不会**被补成缺省 —— 那样你给的值会被悄悄丢掉，而这个属性"
                "写错不报任何错，只表现为数值不对",
                name, NUM_CONVS, static_cast<size_t>(v->GetSize()));
        return false;
    }
    const auto* p = static_cast<const bool*>(v->GetData());
    for (size_t c = 0; c < NUM_CONVS; ++c) {
        out[c] = p[c];
    }
    return true;
}

// 检查当前仅支持默认值的卷积属性。
inline bool CheckReservedAttrs(const gert::RuntimeAttrs* attrs, const char* nodeName)
{
    if (attrs == nullptr) {
        return true;
    }
    struct ListReq {
        size_t idx;
        const char* name;
        size_t count;
        int64_t value;
    };
    static const ListReq kLists[] = {
        {ATTR_DILATIONS, "dilations", 8, 1},           {ATTR_GROUPS, "groups", NUM_CONVS, 1},
        {ATTR_OFFSET_X, "offset_x", NUM_CONVS, 0},     {ATTR_DATA_FORMAT, "data_format", NUM_CONVS, 0},
        {ATTR_ROUND_MODE, "round_mode", NUM_CONVS, 0}, {ATTR_PAD_MODE, "pad_mode", NUM_CONVS, 0},
    };
    for (const auto& req : kLists) {
        if (attrs->GetAttrNum() <= req.idx) {
            continue;
        }
        const auto* values = attrs->GetListInt(req.idx);
        if (values == nullptr) {
            continue;
        }
        if (values->GetSize() != req.count) {
            OP_LOGE(nodeName, "fused_multi_conv2d: %s requires %zu entries", req.name, req.count);
            return false;
        }
        for (size_t i = 0; i < req.count; ++i) {
            if (values->GetData()[i] != req.value) {
                if (MappedEnumAttrIndex(req.name) != PUBLIC_ATTR_COUNT) {
                    const char* mapped = MappedEnumValueName(req.idx, values->GetData()[i]);
                    OP_LOGE(nodeName, "fused_multi_conv2d: %s[%zu]=%ld (%s) is %s; only 0 (%s) is supported", req.name,
                            i, values->GetData()[i], mapped == nullptr ? "unknown" : mapped,
                            mapped == nullptr ? "an invalid enum code" : "not implemented",
                            MappedEnumValueName(req.idx, 0));
                } else {
                    OP_LOGE(nodeName, "fused_multi_conv2d: %s[%zu] must be %ld", req.name, i, req.value);
                }
                return false;
            }
        }
    }
    if (attrs->GetAttrNum() > ATTR_ENABLE_HF32) {
        const auto* v = attrs->GetAttrPointer<gert::ContinuousVector>(ATTR_ENABLE_HF32);
        if (v != nullptr) {
            if (v->GetSize() != NUM_CONVS) {
                OP_LOGE(nodeName, "fused_multi_conv2d: enable_hf32 requires two entries");
                return false;
            }
            const bool* values = static_cast<const bool*>(v->GetData());
            if (values[0] || values[1]) {
                OP_LOGE(nodeName, "fused_multi_conv2d: enable_hf32 only supports [false,false]");
                return false;
            }
        }
    }
    return true;
}

int64_t DimOr(const gert::StorageShape* s, size_t i)
{
    return i < s->GetStorageShape().GetDimNum() ? s->GetStorageShape().GetDim(i) : -1;
}
size_t NDims(const gert::StorageShape* s) { return s->GetStorageShape().GetDimNum(); }

// 将每层 [上,下,左,右] 的 padding 转为对称高、宽补边。
bool ReadPads(const gert::RuntimeAttrs* attrs, const char* nodeName, int& ph1, int& pw1, int& ph2, int& pw2)
{
    ph1 = pw1 = ph2 = pw2 = 0;
    if (attrs == nullptr || attrs->GetAttrNum() <= ATTR_PADS) {
        return true;
    }
    const auto* v = attrs->GetListInt(ATTR_PADS);
    if (v == nullptr) {
        return true;
    }
    if (v->GetSize() != 8) {
        OP_LOGE(nodeName, "fused_multi_conv2d: pads requires eight entries [T1,B1,L1,R1,T2,B2,L2,R2]");
        return false;
    }
    const int64_t* q = v->GetData();
    for (size_t i = 0; i < 8; ++i) {
        if (q[i] < 0 || q[i] > std::numeric_limits<int>::max()) {
            OP_LOGE(nodeName, "fused_multi_conv2d: pads[%zu] must be a nonnegative int", i);
            return false;
        }
    }
    for (size_t i = 0; i < 8; i += 2) {
        if (q[i] != q[i + 1]) {
            OP_LOGE(nodeName, "fused_multi_conv2d: pads must be symmetric: entries %zu and %zu differ", i, i + 1);
            return false;
        }
    }
    ph1 = static_cast<int>(q[0]);
    pw1 = static_cast<int>(q[2]);
    ph2 = static_cast<int>(q[4]);
    pw2 = static_cast<int>(q[6]);
    return true;
}

struct LogicalFilter {
    int64_t cout = 0;
    int64_t ci = 0;
    int64_t kh = 0;
    int64_t kw = 0;
};

// 按 filter 原始格式读取输出通道、输入通道和卷积核高宽。
bool ReadLogicalFilter(const gert::Shape* shape, const gert::CompileTimeTensorDesc* desc, const char* nodeName,
                       size_t layer, LogicalFilter& out)
{
    if (shape == nullptr || desc == nullptr || shape->GetDimNum() != 4) {
        OP_LOGE(nodeName, "fused_multi_conv2d: filter%zu requires a four-dimensional logical origin shape", layer);
        return false;
    }
    size_t n = 0, c = 1, h = 2, w = 3;
    switch (static_cast<ge::Format>(ge::GetPrimaryFormat(desc->GetOriginFormat()))) {
        case ge::FORMAT_NCHW:
            break;
        case ge::FORMAT_NHWC:
            c = 3;
            h = 1;
            w = 2;
            break;
        case ge::FORMAT_HWCN:
            n = 3;
            c = 2;
            h = 0;
            w = 1;
            break;
        default:
            OP_LOGE(nodeName, "fused_multi_conv2d: filter%zu origin format must be NCHW, NHWC or HWCN, got %d", layer,
                    static_cast<int>(desc->GetOriginFormat()));
            return false;
    }
    out = {shape->GetDim(n), shape->GetDim(c), shape->GetDim(h), shape->GetDim(w)};
    for (int64_t d : {out.cout, out.ci, out.kh, out.kw}) {
        if (d <= 0 || d > std::numeric_limits<int>::max()) {
            OP_LOGE(nodeName, "fused_multi_conv2d: filter%zu requires positive static logical dimensions in int range",
                    layer);
            return false;
        }
    }
    return true;
}

// 读取 [H1,W1,H2,W2]，返回每层相等的高宽步长。
bool ReadStrides(const gert::RuntimeAttrs* attrs, const char* nodeName, int& o0, int& o1)
{
    o0 = o1 = 1;
    if (attrs == nullptr || attrs->GetAttrNum() <= ATTR_STRIDES) {
        return true;
    }
    const auto* v = attrs->GetListInt(ATTR_STRIDES);
    if (v == nullptr) {
        return true;
    }
    if (v->GetSize() != 4) {
        OP_LOGE(nodeName, "fused_multi_conv2d: strides requires four entries [H1,W1,H2,W2]");
        return false;
    }
    const int64_t* p = v->GetData();
    for (size_t i = 0; i < 4; ++i) {
        if (p[i] <= 0 || p[i] > std::numeric_limits<int>::max()) {
            OP_LOGE(nodeName, "fused_multi_conv2d: strides[%zu] must be a positive int", i);
            return false;
        }
    }
    if (p[0] != p[1] || p[2] != p[3]) {
        OP_LOGE(nodeName, "fused_multi_conv2d: each convolution requires equal height and width strides");
        return false;
    }
    o0 = static_cast<int>(p[0]);
    o1 = static_cast<int>(p[2]);
    return true;
}

// 计算单轴卷积输出长度，并检查尺寸范围。
bool CheckedConvExtent(int64_t input, int kernel, int stride, int pad, const char* nodeName, int64_t& output)
{
    const int64_t padded = input + 2LL * pad;
    if (input <= 0 || kernel <= 0 || stride <= 0 || pad < 0 || padded < kernel ||
        padded > std::numeric_limits<int>::max()) {
        OP_LOGE(nodeName, "fused_multi_conv2d: padded convolution extent must contain its kernel and fit int");
        return false;
    }
    output = (padded - kernel) / stride + 1;
    return output > 0 && output <= std::numeric_limits<int>::max();
}

} // namespace

namespace optiling {

// 校验输入和属性，选择分块并序列化 kernel 所需参数。
static ge::graphStatus TilingForFusedMultiConv2d(gert::TilingContext* context)
{
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());

    if (platform.GetCurNpuArch() != NpuArch::DAV_5102) {
        return ge::GRAPH_FAILED;
    }

    uint32_t aicNum = platform.GetCoreNumAic();
    if (aicNum == 0) {
        return ge::GRAPH_FAILED;
    }

    const auto* filtersInfo = context->GetIrInputInstanceInfo(IR_FILTERS);
    if (filtersInfo == nullptr || filtersInfo->GetInstanceNum() != NUM_CONVS) {
        OP_LOGE(context->GetNodeName(),
                "fused_multi_conv2d: filters 这个 DYNAMIC list 必须正好 2 个实例（conv1/conv2），实际 %zu",
                filtersInfo == nullptr ? static_cast<size_t>(0) : filtersInfo->GetInstanceNum());
        return ge::GRAPH_FAILED;
    }
    const auto* xDesc = context->GetRequiredInputDesc(IR_X);
    const auto* f1Desc = context->GetDynamicInputDesc(IR_FILTERS, 0);
    const auto* f2Desc = context->GetDynamicInputDesc(IR_FILTERS, 1);
    if (xDesc == nullptr || f1Desc == nullptr || f2Desc == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const ge::DataType xDtype = xDesc->GetDataType();
    const ge::DataType f1Dtype = f1Desc->GetDataType();
    const ge::DataType f2Dtype = f2Desc->GetDataType();
    if (xDtype != ge::DT_FLOAT16 && xDtype != ge::DT_INT8) {
        return ge::GRAPH_FAILED;
    }
    const int elemBytes = (xDtype == ge::DT_FLOAT16) ? 2 : 1;

    const auto* yDesc = context->GetOutputDesc(0);
    if (yDesc == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const ge::DataType yDtype = yDesc->GetDataType();

    const gert::StorageShape* xShape = context->GetRequiredInputShape(IR_X);
    const gert::StorageShape* f1Shape = context->GetDynamicInputShape(IR_FILTERS, 0);
    const gert::StorageShape* f2Shape = context->GetDynamicInputShape(IR_FILTERS, 1);

    const auto* biasInfo = context->GetIrInputInstanceInfo(IR_BIAS);
    const auto* scaleInfo = context->GetIrInputInstanceInfo(IR_SCALE);
    const auto* reluWeightInfo = context->GetIrInputInstanceInfo(IR_RELU_WEIGHT);
    const size_t biasNum = (biasInfo == nullptr) ? 0U : biasInfo->GetInstanceNum();
    const size_t scaleNum = (scaleInfo == nullptr) ? 0U : scaleInfo->GetInstanceNum();
    const size_t reluWeightNum = (reluWeightInfo == nullptr) ? 0U : reluWeightInfo->GetInstanceNum();
    if (!ExpectedInstanceNum("bias", biasNum, context->GetNodeName()) ||
        !ExpectedInstanceNum("scale", scaleNum, context->GetNodeName()) ||
        !ExpectedInstanceNum("relu_weight", reluWeightNum, context->GetNodeName())) {
        return ge::GRAPH_FAILED;
    }

    const bool allFp16 = xDtype == ge::DT_FLOAT16 && f1Dtype == ge::DT_FLOAT16 && f2Dtype == ge::DT_FLOAT16 &&
                         yDtype == ge::DT_FLOAT16;
    const bool allInt8 = xDtype == ge::DT_INT8 && f1Dtype == ge::DT_INT8 && f2Dtype == ge::DT_INT8 &&
                         yDtype == ge::DT_INT8;
    const bool s8f16 = xDtype == ge::DT_INT8 && f1Dtype == ge::DT_INT8 && f2Dtype == ge::DT_INT8 &&
                       yDtype == ge::DT_FLOAT16;
    const bool a16w8 = xDtype == ge::DT_FLOAT16 && f1Dtype == ge::DT_INT8 && f2Dtype == ge::DT_INT8 &&
                       yDtype == ge::DT_FLOAT16;
    if (!allFp16 && !allInt8 && !s8f16 && !a16w8) {
        OP_LOGE(context->GetNodeName(),
                "fused_multi_conv2d: unsupported dtype combination x=%d filter1=%d filter2=%d y=%d。"
                "合法的四条是 fp16/fp16->fp16、int8/int8->int8、int8/int8->fp16、fp16/int8->fp16"
                "（y 的 dtype 由 dtype 属性决定）",
                static_cast<int>(xDtype), static_cast<int>(f1Dtype), static_cast<int>(f2Dtype),
                static_cast<int>(yDtype));
        return ge::GRAPH_FAILED;
    }

    const bool hasQuantScale1 = !allFp16;
    const bool hasQuantScale2 = allInt8;
    const bool hasDeqScale2 = s8f16 || a16w8;

    const auto* biasAttrsEarly = context->GetAttrs();
    bool biasFlags[NUM_CONVS];
    if (!ReadPerConvBools(biasAttrsEarly, ATTR_BIAS_MASK, "bias_mask", context->GetNodeName(), biasFlags)) {
        return ge::GRAPH_FAILED;
    }
    const bool hasBias1 = biasFlags[0];
    const bool hasBias2 = biasFlags[1];

    const gert::StorageShape* b1Shape = hasBias1 ? context->GetDynamicInputShape(IR_BIAS, 0) : nullptr;
    const gert::StorageShape* b2Shape = hasBias2 ? context->GetDynamicInputShape(IR_BIAS, 1) : nullptr;

    const gert::StorageShape* q1Shape = hasQuantScale1 ? context->GetDynamicInputShape(IR_SCALE, 0) : nullptr;
    const gert::StorageShape* q2Shape = hasQuantScale2 ? context->GetDynamicInputShape(IR_SCALE, 1) : nullptr;
    const gert::StorageShape* dq2Shape = hasDeqScale2 ? context->GetDynamicInputShape(IR_SCALE, 1) : nullptr;
    const gert::StorageShape* yShape = context->GetOutputShape(0);
    if (xShape == nullptr || f1Shape == nullptr || f2Shape == nullptr || yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const ge::DataType wantBias = allFp16 ? ge::DT_FLOAT16 : ge::DT_INT32;
    const auto* b1Desc = hasBias1 ? context->GetDynamicInputDesc(IR_BIAS, 0) : nullptr;
    const auto* b2Desc = hasBias2 ? context->GetDynamicInputDesc(IR_BIAS, 1) : nullptr;
    if ((b1Desc != nullptr && b1Desc->GetDataType() != wantBias) ||
        (b2Desc != nullptr && b2Desc->GetDataType() != wantBias)) {
        OP_LOGE(context->GetNodeName(), "fused_multi_conv2d: bias dtype must be %d for this path",
                static_cast<int>(wantBias));
        return ge::GRAPH_FAILED;
    }

    auto attrs = context->GetAttrs();

    if (attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (!RequiredAttrsPresent(attrs, context->GetNodeName())) {
        return ge::GRAPH_FAILED;
    }

    if (!CheckReservedAttrs(attrs, context->GetNodeName())) {
        return ge::GRAPH_FAILED;
    }
    if (!CheckPrivateAttrsLayout(attrs, context->GetNodeName())) {
        return ge::GRAPH_FAILED;
    }

    int64_t fixedShift[NUM_CONVS];
    if (!ReadPerConvInts(attrs, ATTR_FIXED_SHIFT, FIXED_SHIFT_ATTR, DEFAULT_FIXED_SHIFT, context->GetNodeName(),
                         fixedShift)) {
        return ge::GRAPH_FAILED;
    }
    const int64_t fs1v = fixedShift[0];
    const int64_t fs2v = fixedShift[1];
    const int64_t useFs1 = fs1v;
    const int64_t fs1Limit = a16w8 ? 29 : S::FIX_SHIFT_LEN_A16W16;
    if (useFs1 < 0 || useFs1 > fs1Limit || fs2v < 0 || fs2v > S::FIX_SHIFT_LEN_A16W16) {
        OP_LOGE(context->GetNodeName(),
                "fused_multi_conv2d: fixed_shift_value requires first entry in [0,%ld], second in [0,58]", fs1Limit);
        return ge::GRAPH_FAILED;
    }

    int64_t reluModes[NUM_CONVS];
    if (!ReadPerConvInts(attrs, ATTR_ENABLE_RELU, "enable_relu", RELU_NORMAL, context->GetNodeName(), reluModes)) {
        return ge::GRAPH_FAILED;
    }
    for (size_t c = 0; c < NUM_CONVS; ++c) {
        if (reluModes[c] == RELU_SCALAR || reluModes[c] == RELU_VECTOR) {
            OP_LOGE(context->GetNodeName(),
                    "fused_multi_conv2d: relu[%zu] = %ld（%s）目前不支持。斜率表 relu_weight 这个"
                    "输入已经在原型里声明了，但 kernel 侧还没落地 —— 硬件是支持的"
                    "（dav_m510 的 preReluMode，而且全仓只有 MC62 支持），落地时还要处理"
                    "reluEn 必须同时置 false、以及 VECTOR_RELU 会强制 fixpipe 的 n 方向"
                    "切分这两件事。合法值目前是 0（关）和 1（普通 relu）",
                    c, static_cast<long>(reluModes[c]), reluModes[c] == RELU_SCALAR ? "SCALAR_RELU" : "VECTOR_RELU");
            return ge::GRAPH_FAILED;
        }
        if (reluModes[c] != RELU_NO && reluModes[c] != RELU_NORMAL) {
            OP_LOGE(context->GetNodeName(),
                    "fused_multi_conv2d: relu[%zu] = %ld 不是合法的 ReluMode。合法值是 "
                    "0=NO_RELU 1=NORMAL_RELU 2=SCALAR_RELU 3=VECTOR_RELU，其中 2/3 "
                    "目前还不支持",
                    c, static_cast<long>(reluModes[c]));
            return ge::GRAPH_FAILED;
        }
    }

    const bool relu1 = reluModes[0] != RELU_NO;
    const bool relu2 = reluModes[1] != RELU_NO;

    LogicalFilter filter1, filter2;
    if (!ReadLogicalFilter(&f1Shape->GetOriginShape(), f1Desc, context->GetNodeName(), 1, filter1) ||
        !ReadLogicalFilter(&f2Shape->GetOriginShape(), f2Desc, context->GetNodeName(), 2, filter2)) {
        return ge::GRAPH_FAILED;
    }
    if (ge::GetPrimaryFormat(xDesc->GetStorageFormat()) != ge::FORMAT_NCHW ||
        ge::GetPrimaryFormat(yDesc->GetStorageFormat()) != ge::FORMAT_NCHW ||
        ge::GetPrimaryFormat(f1Desc->GetStorageFormat()) != ge::FORMAT_FRACTAL_Z ||
        ge::GetPrimaryFormat(f2Desc->GetStorageFormat()) != ge::FORMAT_FRACTAL_Z) {
        OP_LOGE(context->GetNodeName(), "fused_multi_conv2d: storage formats must be NCHW/FRACTAL_Z/FRACTAL_Z/NCHW");
        return ge::GRAPH_FAILED;
    }
    int kh1 = static_cast<int>(filter1.kh), kw1 = static_cast<int>(filter1.kw);
    int kh2 = static_cast<int>(filter2.kh), kw2 = static_cast<int>(filter2.kw);
    int stride1 = 0, stride2 = 0;
    int padH1 = 0, padW1 = 0, padH2 = 0, padW2 = 0;
    if (!ReadStrides(attrs, context->GetNodeName(), stride1, stride2) ||
        !ReadPads(attrs, context->GetNodeName(), padH1, padW1, padH2, padW2)) {
        return ge::GRAPH_FAILED;
    }

    if (NDims(xShape) != 4 || NDims(f1Shape) != 4 || NDims(f2Shape) != 4 || NDims(yShape) != 4) {
        OP_LOGE(context->GetNodeName(), "fused_multi_conv2d: x / filter1 / filter2 / y 都必须是 4 维");
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < 4; ++i) {
        const int64_t d = DimOr(xShape, i);
        if (d <= 0 || d > std::numeric_limits<int>::max()) {
            OP_LOGE(context->GetNodeName(), "fused_multi_conv2d: x requires positive static dimensions in int range");
            return ge::GRAPH_FAILED;
        }
    }
    const int weightElemBytes = (f1Dtype == ge::DT_FLOAT16) ? 2 : 1;
    const int64_t c0 = 32 / weightElemBytes;
    const int64_t cout1 = filter1.cout;
    const int64_t cout2 = filter2.cout;
    if (filter1.ci != DimOr(xShape, 1) || filter2.ci != cout1) {
        OP_LOGE(context->GetNodeName(),
                "fused_multi_conv2d: filter logical Cin must match x channels and preceding Cout");
        return ge::GRAPH_FAILED;
    }

    S::Params p;
    p.hasDeqScale2 = hasDeqScale2 ? 1 : 0;
    p.n = static_cast<int>(DimOr(xShape, 0));
    p.ci = static_cast<int>(DimOr(xShape, 1));
    p.hi = static_cast<int>(DimOr(xShape, 2));
    p.wi = static_cast<int>(DimOr(xShape, 3));
    p.cout1 = static_cast<int>(cout1);
    p.cout2 = static_cast<int>(cout2);
    p.kh1 = kh1;
    p.kw1 = kw1;
    p.kh2 = kh2;
    p.kw2 = kw2;
    p.stride1 = stride1;
    p.stride2 = stride2;
    p.padH1 = padH1;
    p.padW1 = padW1;
    p.padH2 = padH2;
    p.padW2 = padW2;
    p.elemBytes = elemBytes;
    p.weightElemBytes = weightElemBytes;
    p.midElemBytes = allFp16 ? 2 : 1;
    p.biasElemBytes = allFp16 ? 2 : 4;
    p.hasQuantScale1 = hasQuantScale1 ? 1 : 0;
    p.hasQuantScale2 = hasQuantScale2 ? 1 : 0;

    uint64_t l1Size = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1Size);
    const int l1Budget = (l1Size == 0) ? (1024 * 1024) : static_cast<int>(l1Size);

    int64_t ho1 = 0, wo1 = 0, ho2 = 0, wo2 = 0;
    if (!CheckedConvExtent(p.hi, p.kh1, p.stride1, p.padH1, context->GetNodeName(), ho1) ||
        !CheckedConvExtent(p.wi, p.kw1, p.stride1, p.padW1, context->GetNodeName(), wo1) ||
        !CheckedConvExtent(ho1, p.kh2, p.stride2, p.padH2, context->GetNodeName(), ho2) ||
        !CheckedConvExtent(wo1, p.kw2, p.stride2, p.padW2, context->GetNodeName(), wo2)) {
        return ge::GRAPH_FAILED;
    }

    S::Geometry g;
    const int rc = S::PickHb(p, static_cast<int>(aicNum), l1Budget, g);
    if (rc != S::RJ_OK) {
        OP_LOGE(context->GetNodeName(),
                "fused_multi_conv2d[%s]: 这个形状服务不了 —— %s。"
                "x=[%d,%d,%d,%d] cout1=%d cout2=%d k=%dx%d/%dx%d stride=%d/%d pad=%d,%d/%d,%d elemBytes=%d，"
                "L1 预算 %d 字节。"
                "这个算子要求 conv1 的一个 band 连同两套权重全部装进 L1（中间结果不落 GM）。",
                FC2D_GEOM_REV, S::RejectText(rc), p.n, p.ci, p.hi, p.wi, p.cout1, p.cout2, p.kh1, p.kw1, S::Kh2(p),
                S::Kw2(p), p.stride1, p.stride2, p.padH1, p.padW1, p.padH2, p.padW2, p.elemBytes, l1Budget);
        return ge::GRAPH_FAILED;
    }

    const bool ok = p.n >= 1 && p.ci >= 1 && p.hi >= 1 && p.wi >= 1 && DimOr(f1Shape, 0) == g.fz1K &&
                    DimOr(f1Shape, 1) == g.fz1N && DimOr(f1Shape, 2) == 16 && DimOr(f1Shape, 3) == c0 && cout2 >= 1 &&
                    DimOr(f2Shape, 0) == g.fz2K && DimOr(f2Shape, 1) == g.fz2N && DimOr(f2Shape, 2) == 16 &&
                    DimOr(f2Shape, 3) == c0 && (!hasBias1 || DimOr(b1Shape, 0) == p.cout1) &&
                    (!hasBias2 || DimOr(b2Shape, 0) == p.cout2) && (!hasDeqScale2 || DimOr(dq2Shape, 0) == p.cout2) &&
                    (!hasQuantScale1 || DimOr(q1Shape, 0) == p.cout1) &&
                    (!hasQuantScale2 || DimOr(q2Shape, 0) == p.cout2) && DimOr(yShape, 0) == p.n &&
                    DimOr(yShape, 1) == p.cout2 && DimOr(yShape, 2) == g.ho2 && DimOr(yShape, 3) == g.wo2;
    if (!ok) {
        OP_LOGE(context->GetNodeName(),
                "fused_multi_conv2d: shape 对不上。期望 filter1=[%d,%d,16,%ld] filter2=[%d,%d,16,%ld] "
                "bias1=[%d] bias2=[%d] y=[%d,%d,%d,%d]；实际 filter1=[%ld,%ld,%ld,%ld] filter2=[%ld,%ld,%ld,%ld] "
                "y=[%ld,%ld,%ld,%ld]",
                g.fz1K, g.fz1N, static_cast<long>(c0), g.fz2K, g.fz2N, static_cast<long>(c0), p.cout1, p.cout2, p.n,
                p.cout2, g.ho2, g.wo2, static_cast<long>(DimOr(f1Shape, 0)), static_cast<long>(DimOr(f1Shape, 1)),
                static_cast<long>(DimOr(f1Shape, 2)), static_cast<long>(DimOr(f1Shape, 3)),
                static_cast<long>(DimOr(f2Shape, 0)), static_cast<long>(DimOr(f2Shape, 1)),
                static_cast<long>(DimOr(f2Shape, 2)), static_cast<long>(DimOr(f2Shape, 3)),
                static_cast<long>(DimOr(yShape, 0)), static_cast<long>(DimOr(yShape, 1)),
                static_cast<long>(DimOr(yShape, 2)), static_cast<long>(DimOr(yShape, 3)));
        return ge::GRAPH_FAILED;
    }

    const uint32_t total = static_cast<uint32_t>(g.chunkTotal);
    uint32_t blockDim = aicNum < total ? aicNum : total;
    uint32_t chunksPerCore = (total + blockDim - 1) / blockDim;

    blockDim = (total + chunksPerCore - 1) / chunksPerCore;

    S::FlatGeom flat;
    S::Flatten(g, static_cast<int>(chunksPerCore), flat);

    FusedMultiConv2dTilingData tilingData;

#define FC2D_SET_FIELD(member, name) tilingData.set_##name(static_cast<uint32_t>(flat.member));
    FC2D_FLAT_FIELDS(FC2D_SET_FIELD)
#undef FC2D_SET_FIELD

    tilingData.set_blockDim(blockDim);
    tilingData.set_fixedShift1(static_cast<uint32_t>(useFs1));
    tilingData.set_fixedShift2(static_cast<uint32_t>(fs2v));
    tilingData.set_hasBias1(hasBias1 ? 1U : 0U);
    tilingData.set_hasBias2(hasBias2 ? 1U : 0U);
    tilingData.set_relu1(relu1 ? 1U : 0U);
    tilingData.set_relu2(relu2 ? 1U : 0U);
    OP_LOGI(context->GetNodeName(),
            "fused_multi_conv2d tiling[%s]: hb=%d nchunk=%d wseg=%d nwseg=%d chunkTotal=%u blockDim=%u/%u | "
            "mid %d 行 x %d 列, staging %d 行 x %d 列 | tileK %d/%d, M 子块上限 %d/%d 个位置, "
            "L0B 折 %d/%d 段, 权重摆法 %d/%d | L0C 槽跨距 %d | L1 %d/%d 字节",
            FC2D_GEOM_REV, g.hb, g.nchunk, g.wseg, g.nwseg, total, blockDim, aicNum, g.midRows, g.wSubMax, g.xRows,
            g.wInMax, g.tileK1, g.tileK2, g.mMax1, g.mMax2, g.l0bChunks1, g.l0bChunks2, g.w1Stage, g.w2Stage,
            g.l0cStride, g.l1Used, l1Budget);

    context->SetBlockDim(blockDim);
    context->SetTilingKey(0);
    tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());

    size_t* workspaces = context->GetWorkspaceSizes(1);
    if (workspaces == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspaces[0] = static_cast<size_t>(16 * 1024 * 1024);

    return ge::GRAPH_SUCCESS;
}

// 准备算子编译期信息。
static ge::graphStatus TilingPrepareForFusedMultiConv2d(gert::TilingParseContext* context) { return ge::GRAPH_SUCCESS; }

IMPL_OP_OPTILING(FusedMultiConv2d).Tiling(TilingForFusedMultiConv2d).TilingParse<int>(TilingPrepareForFusedMultiConv2d);
} // namespace optiling

namespace ops {
// 根据两张 filter 的逻辑形状和卷积属性推导输出形状。
static ge::graphStatus InferShapeForFusedMultiConv2d(gert::InferShapeContext* context)
{
    const auto* filtersInfo = context->GetIrInputInstanceInfo(IR_FILTERS);
    const size_t filtersNum = (filtersInfo == nullptr) ? 0U : filtersInfo->GetInstanceNum();
    const gert::Shape* xShape = context->GetRequiredInputShape(IR_X);
    const gert::Shape* f1Shape = context->GetDynamicInputShape(IR_FILTERS, 0);
    const gert::Shape* f2Shape = context->GetDynamicInputShape(IR_FILTERS, 1);
    gert::Shape* yShape = context->GetOutputShape(0);

    if (filtersNum != 2U) {
        OP_LOGE(context->GetNodeName(),
                "infershape: filters 这个 DYNAMIC list 必须正好 2 个实例（conv1/conv2），实际 %zu", filtersNum);
        return ge::GRAPH_FAILED;
    }
    if (xShape == nullptr || f1Shape == nullptr || f2Shape == nullptr || yShape == nullptr) {
        OP_LOGE(context->GetNodeName(), "infershape: 取形状失败 x=%d filters0=%d filters1=%d y=%d（1=拿到了）",
                xShape != nullptr, f1Shape != nullptr, f2Shape != nullptr, yShape != nullptr);
        return ge::GRAPH_FAILED;
    }
    const auto* xDesc = context->GetRequiredInputDesc(IR_X);
    const auto* f1Desc = context->GetDynamicInputDesc(IR_FILTERS, 0);
    const auto* f2Desc = context->GetDynamicInputDesc(IR_FILTERS, 1);
    LogicalFilter filter1, filter2;
    if (xDesc == nullptr || ge::GetPrimaryFormat(xDesc->GetOriginFormat()) != ge::FORMAT_NCHW ||
        xShape->GetDimNum() != 4 || !ReadLogicalFilter(f1Shape, f1Desc, context->GetNodeName(), 1, filter1) ||
        !ReadLogicalFilter(f2Shape, f2Desc, context->GetNodeName(), 2, filter2)) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < 4; ++i) {
        const int64_t d = xShape->GetDim(i);
        if (d <= 0 || d > std::numeric_limits<int>::max()) {
            OP_LOGE(context->GetNodeName(), "infershape: x requires positive static dimensions in int range");
            return ge::GRAPH_FAILED;
        }
    }
    if (filter1.ci != xShape->GetDim(1) || filter2.ci != filter1.cout) {
        OP_LOGE(context->GetNodeName(), "infershape: logical filter Cin does not match preceding tensor channels");
        return ge::GRAPH_FAILED;
    }
    auto attrs = context->GetAttrs();
    int kh1 = static_cast<int>(filter1.kh), kw1 = static_cast<int>(filter1.kw);
    int kh2 = static_cast<int>(filter2.kh), kw2 = static_cast<int>(filter2.kw);
    int stride1 = 0, stride2 = 0;
    int padH1 = 0, padW1 = 0, padH2 = 0, padW2 = 0;
    if (!ReadStrides(attrs, context->GetNodeName(), stride1, stride2) ||
        !ReadPads(attrs, context->GetNodeName(), padH1, padW1, padH2, padW2)) {
        return ge::GRAPH_FAILED;
    }
    if (kh1 <= 0 || kw1 <= 0 || kh2 <= 0 || kw2 <= 0 || stride1 <= 0 || stride2 <= 0 || padH1 < 0 || padW1 < 0 ||
        padH2 < 0 || padW2 < 0) {
        OP_LOGE(context->GetNodeName(),
                "infershape: 属性非法 k1=%dx%d k2=%dx%d strides=%d/%d pads=%d,%d/%d,%d"
                "（全 0 一般是属性没读到，不是真传了 0；attrs=%d）",
                kh1, kw1, kh2, kw2, stride1, stride2, padH1, padW1, padH2, padW2, attrs != nullptr);
        return ge::GRAPH_FAILED;
    }

    const int64_t n = xShape->GetDim(0);
    const int64_t hi = xShape->GetDim(2);
    const int64_t wi = xShape->GetDim(3);
    const int64_t cout2 = filter2.cout;
    int64_t ho1 = 0, wo1 = 0, ho2 = 0, wo2 = 0;
    if (!CheckedConvExtent(hi, kh1, stride1, padH1, context->GetNodeName(), ho1) ||
        !CheckedConvExtent(wi, kw1, stride1, padW1, context->GetNodeName(), wo1) ||
        !CheckedConvExtent(ho1, kh2, stride2, padH2, context->GetNodeName(), ho2) ||
        !CheckedConvExtent(wo1, kw2, stride2, padW2, context->GetNodeName(), wo2)) {
        return ge::GRAPH_FAILED;
    }

    yShape->SetDimNum(4);
    yShape->SetDim(0, n);
    yShape->SetDim(1, cout2);
    yShape->SetDim(2, ho2);
    yShape->SetDim(3, wo2);
    OP_LOGD(context->GetNodeName(), "infershape: y = [%ld, %ld, %ld, %ld]（filters 实例数 %zu）", n, cout2, ho2, wo2,
            filtersNum);
    return ge::GRAPH_SUCCESS;
}

// 根据 dtype 属性或输入类型确定输出数据类型。
static ge::graphStatus InferDataTypeForFusedMultiConv2d(gert::InferDataTypeContext* context)
{
    const auto* attrs = context->GetAttrs();
    int64_t outDt = ReadIntAttr(attrs, ATTR_DTYPE, -1);
    if (outDt == -1) {
        outDt = static_cast<int64_t>(context->GetInputDataType(0));
    }
    if (outDt != static_cast<int64_t>(ge::DT_FLOAT16) && outDt != static_cast<int64_t>(ge::DT_INT8)) {
        OP_LOGE(context->GetNodeName(), "fused_multi_conv2d: dtype 只支持 DT_FLOAT16(%d) 和 DT_INT8(%d)，实际 %lld",
                static_cast<int>(ge::DT_FLOAT16), static_cast<int>(ge::DT_INT8), static_cast<long long>(outDt));
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, static_cast<ge::DataType>(outDt));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(FusedMultiConv2d)
    .InferShape(InferShapeForFusedMultiConv2d)
    .InferDataType(InferDataTypeForFusedMultiConv2d)

    .PrivateAttr(FusedMultiConv2dAttrs::FIXED_SHIFT_ATTR,
                 std::vector<int64_t>{FusedMultiConv2dAttrs::DEFAULT_FIXED_SHIFT,
                                      FusedMultiConv2dAttrs::DEFAULT_FIXED_SHIFT});
} // namespace ops
