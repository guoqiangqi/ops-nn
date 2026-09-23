/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// RepeatInterleave SIMT 连续段批量主拷贝 host 仿真:
//   1) 镜像 kernel 侧 CalcContigSegCopyInfo(连续段识别)
//   2) 镜像 CopyMainContigSeg 的 chunk 划分 + CopyContigSegPart 坐标分解
//   3) 镜像 CopyContigSegBytes 的宽度阶梯/头部对齐/整 warp 轮/尾部收尾(逐 lane 模拟)
//   4) 逐字节写计数校验: 本核范围内每字节恰写 1 次, 范围外 0 次
//   5) 与朴素参考实现逐字节比对
#include <bits/stdc++.h>
using namespace std;

using i64 = long long;
using u64 = unsigned long long;

static int ELEM_BYTES = 4;
static const int WARP = 32;
static const int MAX_RANK = 4;

struct Case {
    int rank;
    int axis;
    i64 inDims[MAX_RANK];
    i64 outDims[MAX_RANK];
    i64 xStrides[MAX_RANK];
    i64 outStrides[MAX_RANK];
    vector<i64> repeats; // 长度 = inDims[axis]
    i64 totalOut;
    i64 storageElems;
    i64 viewOffset;
    // 连续段识别结果
    i64 segElemNum = 0;
    int segStartDim = 0;
};

// ---- 镜像 kernel: 连续段识别 ----
static void CalcContigSeg(Case& c)
{
    int rank = c.rank, axis = c.axis;
    int segStartDim = rank;
    i64 seg = 1;
    for (int dim = rank - 1; dim > axis; dim--) {
        i64 dimSize = c.outStrides[dim - 1] / c.outStrides[dim];
        if (dimSize == 1) {
            segStartDim = dim;
            continue;
        }
        if (c.xStrides[dim] != seg) {
            break;
        }
        seg *= dimSize;
        segStartDim = dim;
    }
    if (segStartDim >= rank || seg * ELEM_BYTES < 64) {
        c.segElemNum = 0;
        c.segStartDim = 0;
        return;
    }
    c.segElemNum = seg;
    c.segStartDim = segStartDim;
}

static u64 g_widthCnt[17] = {0};
static u64 g_headCnt = 0;
static u64 g_segPartCnt = 0;

// ---- 镜像 kernel: CopyContigSegBytes(逐 lane 模拟 + 写计数) ----
static void CopyContigSegBytes(const char* srcBase, char* dstBase, i64 srcOff, i64 dstOff, uint32_t elemNum,
                               vector<int>& writeCnt, i64 dstBufOrigin)
{
    uint32_t byteNum = elemNum * (uint32_t)ELEM_BYTES;
    const char* src = srcBase + srcOff;
    char* dst = dstBase + dstOff;
    u64 addrDiff = (u64)(uintptr_t)src - (u64)(uintptr_t)dst;
    uint32_t width = 1;
    if ((addrDiff & 0xF) == 0) {
        width = 16;
    } else if ((addrDiff & 0x7) == 0) {
        width = 8;
    } else if ((addrDiff & 0x3) == 0) {
        width = 4;
    } else if ((addrDiff & 0x1) == 0) {
        width = 2;
    }
    g_widthCnt[width]++;
    uint32_t headNum = (width - (uint32_t)((uintptr_t)dst & (width - 1))) & (width - 1);
    if (headNum > byteNum) {
        headNum = byteNum;
    }
    if (headNum > 0) {
        g_headCnt++;
    }
    auto put = [&](uint32_t off) {
        dst[off] = src[off];
        writeCnt[(i64)(dst - dstBase) + off]++;
    };
    (void)dstBufOrigin;
    for (uint32_t lane = 0; lane < WARP; lane++) {
        if (lane < headNum) {
            put(lane);
        }
    }
    dst += headNum;
    src += headNum;
    byteNum -= headNum;
    uint32_t roundNum = byteNum / (WARP * width);
    for (uint32_t r = 0; r < roundNum; r++) {
        for (uint32_t lane = 0; lane < WARP; lane++) {
            uint32_t off = r * WARP * width + lane * width;
            for (uint32_t b = 0; b < width; b++) {
                put(off + b);
            }
        }
    }
    uint32_t tailBegin = roundNum * WARP * width;
    uint32_t wideTailNum = (byteNum - tailBegin) / width * width;
    for (uint32_t lane = 0; lane < WARP; lane++) {
        if (lane * width < wideTailNum) {
            for (uint32_t b = 0; b < width; b++) {
                put(tailBegin + lane * width + b);
            }
        }
    }
    for (uint32_t b = tailBegin + wideTailNum; b < byteNum; b++) {
        for (uint32_t lane = 0; lane < WARP; lane++) {
            if (b == tailBegin + wideTailNum + lane) {
                put(b);
            }
        }
    }
}

// ---- 镜像 kernel: CopyContigSegPart(对段内起始输出下标做一次元素坐标分解) ----
static void CopyContigSegPart(const Case& c, const vector<int32_t>& srcRowTab, const char* xBase, char* yBase,
                              i64 outIdx, uint32_t elemNum, vector<int>& writeCnt, i64 dstBufOrigin)
{
    g_segPartCnt++;
    i64 rem = outIdx;
    i64 srcOff = 0;
    for (int dim = 0; dim + 1 < c.rank; dim++) {
        i64 dimIdx = rem / c.outStrides[dim];
        rem -= dimIdx * c.outStrides[dim];
        srcOff += (dim == c.axis ? (i64)srcRowTab[dimIdx] : dimIdx) * c.xStrides[dim];
    }
    srcOff += (c.rank - 1 == c.axis ? (i64)srcRowTab[rem] : rem) * c.xStrides[c.rank - 1];
    CopyContigSegBytes(xBase, yBase, srcOff * ELEM_BYTES, outIdx * ELEM_BYTES, elemNum, writeCnt, dstBufOrigin);
}

// ---- 镜像 kernel: CopyMainContigSeg 的 chunk 循环(每 warp 逐 chunk, 段内全 lane 协作) ----
static void VfContigSeg(const Case& c, const vector<int32_t>& srcRowTab, const char* xBase, char* yBase, i64 coreOffset,
                        i64 outEnd, int blockDim, vector<int>& writeCnt, i64 dstBufOrigin)
{
    int warpNum = (blockDim + WARP - 1) / WARP;
    uint32_t segChunk = WARP * (16 / (uint32_t)ELEM_BYTES);
    if ((i64)segChunk > c.segElemNum) {
        segChunk = (uint32_t)c.segElemNum;
    }
    i64 chunkNum = (outEnd - coreOffset + segChunk - 1) / segChunk;
    for (int warp = 0; warp < warpNum; warp++) {
        for (i64 chunk = warp; chunk < chunkNum; chunk += warpNum) {
            i64 chunkBegin = coreOffset + chunk * segChunk;
            i64 chunkEnd = min(chunkBegin + segChunk, outEnd);
            i64 segInnerOff = chunkBegin - (chunkBegin / c.segElemNum) * c.segElemNum;
            uint32_t copyElemNum = (uint32_t)(chunkEnd - chunkBegin);
            i64 segRemain = c.segElemNum - segInnerOff;
            if ((i64)copyElemNum > segRemain) {
                copyElemNum = (uint32_t)segRemain;
            }
            CopyContigSegPart(c, srcRowTab, xBase, yBase, chunkBegin, copyElemNum, writeCnt, dstBufOrigin);
            i64 nextBegin = chunkBegin + copyElemNum;
            if (nextBegin < chunkEnd) {
                CopyContigSegPart(c, srcRowTab, xBase, yBase, nextBegin, (uint32_t)(chunkEnd - nextBegin), writeCnt,
                                  dstBufOrigin);
            }
        }
    }
}

// ---- 参考实现: 朴素 repeat_interleave ----
static vector<int32_t> BuildSrcRowTab(const Case& c)
{
    vector<int32_t> tab(c.totalOut);
    i64 r = 0;
    for (int i = 0; i < (int)c.repeats.size(); i++) {
        for (i64 k = 0; k < c.repeats[i]; k++) {
            tab[r++] = i;
        }
    }
    return tab;
}

static vector<char> RefOutput(const Case& c, const vector<char>& xStorage, i64 xOrigin)
{
    vector<char> y(c.totalOut * ELEM_BYTES, 0);
    auto tab = BuildSrcRowTab(c);
    for (i64 out = 0; out < c.totalOut; out++) {
        i64 rem = out;
        i64 src = 0;
        for (int dim = 0; dim + 1 < c.rank; dim++) {
            i64 idx = rem / c.outStrides[dim];
            rem -= idx * c.outStrides[dim];
            src += (dim == c.axis ? (i64)tab[idx] : idx) * c.xStrides[dim];
        }
        src += (c.rank - 1 == c.axis ? (i64)tab[rem] : rem) * c.xStrides[c.rank - 1];
        memcpy(y.data() + out * ELEM_BYTES, xStorage.data() + xOrigin + src * ELEM_BYTES, ELEM_BYTES);
    }
    return y;
}

static u64 rngState = 88172645463325252ull;
static u64 Rnd()
{
    rngState ^= rngState << 13;
    rngState ^= rngState >> 7;
    rngState ^= rngState << 17;
    return rngState;
}
static i64 RndRange(i64 lo, i64 hi) { return lo + (i64)(Rnd() % (u64)(hi - lo + 1)); }

// 用户视图族 demo: 3D 行连续子块(storage 切块), 打印连续段识别结果
static void Demo()
{
    struct Item {
        int rank, axis;
        i64 inDims[MAX_RANK];
        i64 strides[MAX_RANK];
        int elemBytes;
        i64 offset;
    };
    // storage [4,7,32] 切 [3,5,32] (dim0/dim1 都切) / 只切 dim0 / 列跳取
    Item items[] = {
        {3, 0, {3, 5, 32}, {7 * 32, 32, 1}, 4, 2}, // axis=0, 段长=5*32=160
        {3, 0, {3, 5, 32}, {7 * 32, 32, 1}, 2, 2}, // fp16
        {3, 1, {3, 5, 32}, {7 * 32, 32, 1}, 4, 2}, // axis=1, 段长=32
        {3, 2, {3, 5, 32}, {7 * 32, 32, 1}, 4, 2}, // axis=2(末维): 无连续段
        {3, 0, {3, 5, 16}, {7 * 32, 32, 2}, 4, 1}, // 列跳取: 尾维不连续 → 无连续段
        {3, 0, {3, 5, 8}, {7 * 32, 32, 1}, 1, 0},  // int8 段长=40B < 64B → 回退
    };
    for (auto& it : items) {
        Case c;
        c.rank = it.rank;
        c.axis = it.axis;
        for (int d = 0; d < c.rank; d++) {
            c.inDims[d] = it.inDims[d];
            c.xStrides[d] = it.strides[d];
        }
        ELEM_BYTES = it.elemBytes;
        c.repeats.assign(c.inDims[c.axis], 2);
        i64 R = 2 * c.inDims[c.axis];
        for (int d = 0; d < c.rank; d++) {
            c.outDims[d] = (d == c.axis) ? R : c.inDims[d];
        }
        c.outStrides[c.rank - 1] = 1;
        for (int d = c.rank - 2; d >= 0; d--) {
            c.outStrides[d] = c.outStrides[d + 1] * c.outDims[d + 1];
        }
        c.totalOut = 1;
        for (int d = 0; d < c.rank; d++) {
            c.totalOut *= c.outDims[d];
        }
        c.viewOffset = it.offset;
        CalcContigSeg(c);
        printf("rank=%d axis=%d elem=%dB inDims=[%lld %lld %lld] xStrides=[%lld %lld %lld] -> 段长=%lld(%lldB) %s\n",
               c.rank, c.axis, ELEM_BYTES, (long long)c.inDims[0], (long long)c.inDims[1], (long long)c.inDims[2],
               (long long)c.xStrides[0], (long long)c.xStrides[1], (long long)c.xStrides[2], (long long)c.segElemNum,
               (long long)(c.segElemNum * ELEM_BYTES), c.segElemNum != 0 ? "走连续段批量" : "回退逐元素表版");
    }
}

int main(int argc, char** argv)
{
    if (argc > 1 && string(argv[1]) == "demo") {
        Demo();
        return 0;
    }
    int iters = argc > 1 ? atoi(argv[1]) : 20000;
    u64 seed = argc > 2 ? strtoull(argv[2], nullptr, 10) : 12345;
    rngState = seed;
    int fail = 0, runSeg = 0, runFallback = 0;
    for (int it = 0; it < iters; it++) {
        ELEM_BYTES = (int)(1 << RndRange(0, 3)); // 1/2/4/8B
        Case c;
        c.rank = (int)RndRange(1, MAX_RANK);
        c.axis = (int)RndRange(0, c.rank - 1);
        // 随机输入各维大小(1..8 / 大形状偏置), 输出 axis 维 = sum(repeats)
        bool bigShape = (Rnd() % 2) == 0;
        for (int d = 0; d < c.rank; d++) {
            c.inDims[d] = bigShape ? RndRange(1, 24) : RndRange(1, 8);
        }
        c.repeats.resize(c.inDims[c.axis]);
        i64 R = 0;
        for (auto& r : c.repeats) {
            r = RndRange(0, 3);
            R += r;
        }
        if (R == 0) {
            c.repeats[0] = 1;
            R = 1;
        }
        for (int d = 0; d < c.rank; d++) {
            c.outDims[d] = (d == c.axis) ? R : c.inDims[d];
        }
        // 构造视图 strides: 50% 行连续子块(含切块偏移), 50% 随机合法非连续
        i64 storageElems = 1;
        if (Rnd() % 2 == 0) {
            // 行连续子块: 从更大的 storage 切一块(尾轴可能整体保留或切片, 但保持尾维连续)
            for (int d = 0; d < c.rank; d++) {
                c.xStrides[d] = 1;
            }
            for (int d = c.rank - 2; d >= 0; d--) {
                c.xStrides[d] = c.xStrides[d + 1] * (c.inDims[d + 1] + RndRange(0, 3));
            }
            // 尾轴: 以一定概率切成"跳取"(破坏连续段)或整体保留
            if (Rnd() % 4 == 0) {
                c.xStrides[c.rank - 1] = RndRange(1, 3);
                for (int d = c.rank - 2; d >= 0; d--) {
                    c.xStrides[d] = c.xStrides[d + 1] * (c.inDims[d + 1] + RndRange(1, 3));
                }
            }
            i64 span = 1;
            for (int d = 0; d < c.rank; d++) {
                span += (c.inDims[d] - 1) * c.xStrides[d];
            }
            storageElems = span + RndRange(0, 4);
            c.viewOffset = RndRange(0, 3);
        } else {
            // 随机合法 strides: 每维 stride = 前一维 stride*大小*(1..3) 的乱序排列
            i64 dims[MAX_RANK];
            for (int d = 0; d < c.rank; d++) {
                dims[d] = c.inDims[d];
            }
            i64 s = 1;
            for (int d = c.rank - 1; d >= 0; d--) {
                c.xStrides[d] = s;
                s *= dims[d] + RndRange(0, 2);
            }
            for (int d = 0; d < c.rank; d++) { // 随机交换两维 stride 造非连续(仍不重叠)
                if (Rnd() % 2 == 0 && d + 1 < c.rank) {
                    swap(c.xStrides[d], c.xStrides[d + 1]);
                }
            }
            i64 span = 1;
            for (int d = 0; d < c.rank; d++) {
                span += (c.inDims[d] - 1) * c.xStrides[d];
            }
            storageElems = span + RndRange(0, 4);
            c.viewOffset = RndRange(0, 3);
        }
        // 输出行主序 strides
        c.outStrides[c.rank - 1] = 1;
        for (int d = c.rank - 2; d >= 0; d--) {
            c.outStrides[d] = c.outStrides[d + 1] * c.outDims[d + 1];
        }
        c.totalOut = 1;
        for (int d = 0; d < c.rank; d++) {
            c.totalOut *= c.outDims[d];
        }
        c.storageElems = storageElems;
        CalcContigSeg(c);

        // 缓冲: 前面留随机 pad 以覆盖各种对齐组合
        i64 xPad = RndRange(0, 15);
        i64 yPad = RndRange(0, 15);
        vector<char> xBuf((size_t)(xPad + storageElems * ELEM_BYTES + 64), 0);
        vector<char> yBuf((size_t)(yPad + c.totalOut * ELEM_BYTES + 64), 0);
        for (i64 i = 0; i < storageElems * ELEM_BYTES; i++) {
            xBuf[xPad + i] = (char)(Rnd() & 0xFF);
        }
        const char* xBase = xBuf.data() + xPad;
        char* yBase = yBuf.data() + yPad;
        auto ref = RefOutput(c, xBuf, xPad);
        auto tab = BuildSrcRowTab(c);

        // 分核: 镜像 tiling former/tail 与 copyThreads
        int usedCore = (int)min<i64>(RndRange(1, 12), c.totalOut);
        i64 former = (c.totalOut + usedCore - 1) / usedCore;
        usedCore = (int)((c.totalOut + former - 1) / former);
        i64 tail = c.totalOut - former * (usedCore - 1);
        vector<int> writeCnt((size_t)c.totalOut * ELEM_BYTES, 0);
        for (int core = 0; core < usedCore; core++) {
            i64 coreOut = (core == usedCore - 1) ? tail : former;
            i64 coreOffset = (i64)core * former;
            if (coreOut <= 0) {
                continue;
            }
            int threads = (int)min<i64>(coreOut, 2048);
            threads = ((threads + WARP - 1) / WARP) * WARP;
            if (c.segElemNum == 0) {
                continue; // 本用例不走连续段路径(调用方会回退逐元素, 这里只测段路径)
            }
            VfContigSeg(c, tab, xBase, yBase, coreOffset, coreOffset + coreOut, threads, writeCnt, yPad);
        }
        if (c.segElemNum == 0) {
            runFallback++;
            continue;
        }
        runSeg++;
        // 校验: 输出逐字节等于参考, 写计数恰 1
        bool ok = true;
        for (i64 i = 0; i < c.totalOut * ELEM_BYTES; i++) {
            if (yBuf[yPad + i] != ref[i] || writeCnt[i] != 1) {
                ok = false;
                break;
            }
        }
        if (!ok) {
            fail++;
            printf(
                "[FAIL] it=%d elemBytes=%d rank=%d axis=%d seg=%lld startDim=%d totalOut=%lld usedCore=%d former=%lld "
                "tail=%lld xPad=%lld yPad=%lld viewOffset=%lld\n",
                it, ELEM_BYTES, c.rank, c.axis, (long long)c.segElemNum, c.segStartDim, (long long)c.totalOut, usedCore,
                (long long)former, (long long)tail, (long long)xPad, (long long)yPad, (long long)c.viewOffset);
            printf("  inDims=[");
            for (int d = 0; d < c.rank; d++)
                printf("%lld ", (long long)c.inDims[d]);
            printf("] outDims=[");
            for (int d = 0; d < c.rank; d++)
                printf("%lld ", (long long)c.outDims[d]);
            printf("] xStrides=[");
            for (int d = 0; d < c.rank; d++)
                printf("%lld ", (long long)c.xStrides[d]);
            printf("] outStrides=[");
            for (int d = 0; d < c.rank; d++)
                printf("%lld ", (long long)c.outStrides[d]);
            printf("] repeats=[");
            for (auto r : c.repeats)
                printf("%lld ", (long long)r);
            printf("]\n");
            for (i64 i = 0; i < c.totalOut * ELEM_BYTES; i++) {
                if (yBuf[yPad + i] != ref[i] || writeCnt[i] != 1) {
                    printf("  first bad byte i=%lld outElem=%lld got=%d exp=%d cnt=%d\n", (long long)i,
                           (long long)(i / ELEM_BYTES), (int)(unsigned char)yBuf[yPad + i], (int)(unsigned char)ref[i],
                           writeCnt[i]);
                    break;
                }
            }
            if (fail > 3) {
                return 1;
            }
        }
    }
    printf("done: iters=%d seg-path=%d fallback=%d fail=%d\n", iters, runSeg, runFallback, fail);
    printf("  segPart=%llu head-peel=%llu width:", (unsigned long long)g_segPartCnt, (unsigned long long)g_headCnt);
    for (int w = 1; w <= 16; w *= 2) {
        printf(" %dB=%llu", w, (unsigned long long)g_widthCnt[w]);
    }
    printf("\n");
    return fail == 0 ? 0 : 1;
}
