/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#if !defined(__NPU_ARCH__) || (__NPU_ARCH__ != 5102)
#error \
    "fused_multi_conv2d is MC62-only: this header requires __NPU_ARCH__ == 5102 (device arch dav-510r2). Build with --soc=mc62."
#endif

#include "kernel_operator.h"
#include <type_traits>

using namespace AscendC;

#define PIPE_FIX (pipe_t)10

// 返回 src 到 dst 流水之间的硬件事件类型。
__aicore__ constexpr HardEvent GetHardEventByPipe(pipe_t src, pipe_t dst)
{
    if (src == PIPE_MTE2) {
        if (dst == PIPE_MTE1) {
            return HardEvent::MTE2_MTE1;
        } else if (dst == PIPE_V) {
            return HardEvent::MTE2_V;
        } else if (dst == PIPE_MTE3) {
            return HardEvent::MTE2_MTE3;
        }
    } else if (src == PIPE_MTE1) {
        if (dst == PIPE_MTE2) {
            return HardEvent::MTE1_MTE2;
        } else if (dst == PIPE_M) {
            return HardEvent::MTE1_M;
        } else if (dst == PIPE_FIX) {
            return HardEvent::MTE1_FIX;
        }
    } else if (src == PIPE_M) {
        if (dst == PIPE_MTE1) {
            return HardEvent::M_MTE1;
        } else if (dst == PIPE_FIX) {
            return HardEvent::M_FIX;
        }
    } else if (src == PIPE_FIX) {
        if (dst == PIPE_M) {
            return HardEvent::FIX_M;
        } else if (dst == PIPE_MTE1) {
            return HardEvent::FIX_MTE1;
        }
    } else if (src == PIPE_V) {
        if (dst == PIPE_MTE2) {
            return HardEvent::V_MTE2;
        } else if (dst == PIPE_MTE3) {
            return HardEvent::V_MTE3;
        }
    } else if (src == PIPE_MTE3) {
        if (dst == PIPE_V) {
            return HardEvent::MTE3_V;
        } else if (dst == PIPE_MTE2) {
            return HardEvent::MTE3_MTE2;
        }
    }
    return HardEvent::MTE3_MTE2;
}

template <typename T1, typename T2>
__aicore__ inline T1 Min(T1 a, T2 b)
{
    return (a < b) ? a : b;
}

// 在指定片上字节地址构造包含 elems 个元素的张量。
template <TPosition pos, typename T>
__aicore__ inline LocalTensor<T> TensorAt(int byteAddr, int elems)
{
    return LocalTensor<T>(pos, (uint32_t)byteAddr, (uint32_t)elems);
}

template <typename T, TPosition pos>
class DBuff {
public:
    __aicore__ inline DBuff() {}

    __aicore__ inline void InitAt(int byteAddr, int len)
    {
        tsr1 = LocalTensor<T>(pos, (uint32_t)byteAddr, (uint32_t)len);
        tsr2 = LocalTensor<T>(pos, (uint32_t)(byteAddr + len * (int)sizeof(T)), (uint32_t)len);
    }

    __aicore__ inline LocalTensor<T> get(int i)
    {
        if (i % 2 == 0) {
            return tsr1;
        } else {
            return tsr2;
        }
    }

private:
    LocalTensor<T> tsr1, tsr2;
};

template <pipe_t p1, pipe_t p2, bool preset, int ID>
class SEvent {
public:
    __aicore__ inline SEvent()
    {
#if FC2D_FIXED_EVID
        id1 = (event_t)ID;
#else
        id1 = (event_t)GetTPipePtr()->AllocEventID<GetHardEventByPipe(p1, p2)>();
#endif
        if constexpr (preset) {
            setall();
        }
    }
    __aicore__ inline ~SEvent()
    {
        if constexpr (preset) {
            release();
        }
    }
    __aicore__ inline void wait() { wait_flag(p1, p2, id1); }
    __aicore__ inline void set() { set_flag(p1, p2, id1); }
    __aicore__ inline void setall() { set(); }
    __aicore__ inline void release() { wait(); }

private:
    event_t id1;
};

template <pipe_t p1, pipe_t p2, bool preset, int ID0, int ID1>
class DEvent {
public:
    __aicore__ inline DEvent()
    {
#if FC2D_FIXED_EVID
        id1 = (event_t)ID0;
        id2 = (event_t)ID1;
#else
        id1 = (event_t)GetTPipePtr()->AllocEventID<GetHardEventByPipe(p1, p2)>();
        id2 = (event_t)GetTPipePtr()->AllocEventID<GetHardEventByPipe(p1, p2)>();
#endif
        if constexpr (preset) {
            setall();
        }
    }
    __aicore__ inline ~DEvent()
    {
        if constexpr (preset) {
            release();
        }
    }
    __aicore__ inline void wait()
    {
        if (wait_cnt % 2 == 0) {
            wait_flag(p1, p2, id1);
        } else {
            wait_flag(p1, p2, id2);
        }
        wait_cnt++;
    }
    __aicore__ inline void set()
    {
        if (set_cnt % 2 == 0) {
            set_flag(p1, p2, id1);
        } else {
            set_flag(p1, p2, id2);
        }
        set_cnt++;
    }
    __aicore__ inline void setall()
    {
        set();
        set();
    }
    __aicore__ inline void release()
    {
        for (int i = wait_cnt; i < set_cnt; ++i) {
            wait();
        }
    }

private:
    event_t id1, id2;
    int wait_cnt = 0;
    int set_cnt = 0;
};

// 将 GM 数据分段搬入 L1，burstLen 和 stride 以 32 字节块计。
template <typename T>
__aicore__ inline void GM2L1(LocalTensor<T> dst, GlobalTensor<T> src, int nBurst, int burstLen, int srcStride,
                             int dstStride)
{
    constexpr int MAX_BLOCKS = 2047;
    if (nBurst == 1 && burstLen > MAX_BLOCKS) {
        int done = 0;
        while (done < burstLen) {
            const int chunk = (burstLen - done) > MAX_BLOCKS ? MAX_BLOCKS : (burstLen - done);
            DataCopyParams seg;
            seg.blockCount = 1;
            seg.blockLen = (uint16_t)chunk;
            seg.srcStride = 0;
            seg.dstStride = 0;

            const int elemsPerBlock = 32 / (int)sizeof(T);
            DataCopy(dst[done * elemsPerBlock], src[done * elemsPerBlock], seg);
            done += chunk;
        }
        return;
    }
    DataCopyParams param;
    param.blockCount = nBurst;
    param.blockLen = burstLen;
    param.srcStride = srcStride;
    param.dstStride = dstStride;
    DataCopy(dst, src, param);
}

// 将 GM 数据搬入 L1 并补零，源长度和源跨距以字节计。
template <typename T>
__aicore__ inline void GM2L1PAD(LocalTensor<T> dst, GlobalTensor<T> src, int nBurst, int burstLenByte,
                                int srcStrideByte, int dstStride)
{
    DataCopyExtParams param;
    param.blockCount = nBurst;
    param.blockLen = burstLenByte;
    param.srcStride = srcStrideByte;
    param.dstStride = dstStride;

    DataCopyPadExtParams<T> padparam;
    padparam.isPad = false;
    padparam.leftPadding = 0;
    padparam.rightPadding = 0;
    DataCopyPad<T, PaddingMode::Normal>(dst, src, param, padparam);
}

template <typename T>
struct Load3DCtx {
    Load3DBitModeParam bp;

    int khkw;
    int kFracPerWeightFrac;
};

// 配置 Load3D 的输入尺寸、卷积窗口、补边和步长。
template <typename T>
__aicore__ inline void LOAD3D_BEGIN(Load3DCtx<T>& ctx, int h, int w, int c, int kh, int kw, int padL, int padR,
                                    int padT, int padB, int strideH, int strideW, int dilationH, int dilationW,
                                    int kFracPerWeightFrac = 1)
{
    ctx.khkw = kh * kw;
    ctx.kFracPerWeightFrac = kFracPerWeightFrac;
    uint8_t padArr[4] = {(uint8_t)padL, (uint8_t)padR, (uint8_t)padT, (uint8_t)padB};
    SetFmatrix((uint16_t)h, (uint16_t)w, padArr, FmatrixMode::FMATRIX_LEFT);
    SetLoadDataPaddingValue<T>((T)0);

    LoadDataRepeatParam rptParam;
    rptParam.repeatStride = (uint16_t)0;
    rptParam.repeatTime = (uint8_t)1;
    rptParam.repeatMode = (uint8_t)0;
    SetLoadDataRepeat(rptParam);

    LoadData3DParamsV2<T> p;
    p.padList[0] = (uint8_t)padL;
    p.padList[1] = (uint8_t)padR;
    p.padList[2] = (uint8_t)padT;
    p.padList[3] = (uint8_t)padB;
    p.l1H = (uint16_t)h;
    p.l1W = (uint16_t)w;
    p.channelSize = (uint16_t)c;

    p.kExtension = (uint16_t)(32 / sizeof(T));
    p.mExtension = 0;
    p.kStartPt = 0;
    p.mStartPt = 0;
    p.strideW = (uint8_t)strideW;
    p.strideH = (uint8_t)strideH;
    p.filterW = (uint8_t)kw;
    p.filterH = (uint8_t)kh;
    p.dilationFilterW = (uint8_t)dilationW;
    p.dilationFilterH = (uint8_t)dilationH;
    p.enTranspose = false;
    p.enSmallK = false;
    p.padValue = (T)0;
    p.filterSizeW = false;
    p.filterSizeH = false;
    p.fMatrixCtrl = false;
    ctx.bp = Load3DBitModeParam(p);
}

// 从 m0、k0 起搬入 mExt × kExt 的卷积矩阵块到 L0A。
template <typename T>
__aicore__ inline void LOAD3D_RUN(Load3DCtx<T>& ctx, LocalTensor<T> dst, LocalTensor<T> src, int k0, int m0, int kExt,
                                  int mExt)
{
    constexpr int C0 = 32 / sizeof(T);
    const int dstKFracStride = ((mExt + 15) / 16 * 16) * C0;
    const int nChunk = (kExt + C0 - 1) / C0;
    ctx.bp.SetMExtension((uint16_t)mExt);
    ctx.bp.SetMStartPt((uint16_t)m0);
    const int r = ctx.kFracPerWeightFrac;
    if (r == 1) {
        for (int i = 0; i < nChunk; i++) {
            ctx.bp.SetKStartPt((uint16_t)(k0 + i * C0));
            LoadData<TPosition::A2, TPosition::A1, T>(dst[i * dstKFracStride], src, ctx.bp);
        }
        return;
    }

    int fr = k0 / (C0 * r);
    int c1w = fr / ctx.khkw;
    int tap = fr - c1w * ctx.khkw;
    int h = 0;
    for (int i = 0; i < nChunk; i++) {
        ctx.bp.SetKStartPt((uint16_t)(((c1w * r + h) * ctx.khkw + tap) * C0));
        LoadData<TPosition::A2, TPosition::A1, T>(dst[i * dstKFracStride], src, ctx.bp);
        if (++h == r) {
            h = 0;
            if (++tap == ctx.khkw) {
                tap = 0;
                ++c1w;
            }
        }
    }
}

// 将 FRACTAL_Z 权重从 L1 搬入 L0B，mdst 为对齐后的输出通道数。
template <typename T>
__aicore__ inline void L0NZ2NZ(LocalTensor<T> dst, LocalTensor<T> src, int mdst, int ndst, int msrc, int nsrc)
{
    LoadData2DParamsV2 param;
    param.mStep = (mdst + 15) / 16;
    param.kStep = (ndst + 32 / sizeof(T) - 1) / (32 / sizeof(T));
    param.srcStride = (msrc + 15) / 16;
    param.dstStride = (mdst + 15) / 16;
    LoadData(dst, src, param);
}

// 将 n 个偏置从 L1 搬入 BT；fixShiftVal 指定定点偏置的定标。
template <typename TDst, typename TSrc>
__aicore__ inline void L1_TO_BT(LocalTensor<TDst> dstC2, LocalTensor<TSrc> srcL1, int n, uint8_t fixShiftVal = 0)
{
    constexpr int oneDataLen = (sizeof(TDst) == sizeof(TSrc)) ? 2 : 1;
    uint16_t lenBurst = (uint16_t)(((n * oneDataLen * 2) + 31) / 32);
    if (sizeof(TDst) == sizeof(TSrc)) {
        lenBurst = (uint16_t)(((lenBurst + 1) / 2) * 2);
    }
    DataCopyParams btParams{(uint16_t)1, lenBurst, (uint16_t)0, (uint16_t)0};

    btParams.fixShiftVal = fixShiftVal;
    DataCopy(dstC2, srcL1, btParams);
}

// 按 scaleL1 逐通道重量化 L0C，并以 NZ 布局写入 L1。
template <typename T, typename T2>
__aicore__ inline void L0C2L1_VREQ8(LocalTensor<T> dst, LocalTensor<T2> src, LocalTensor<uint64_t> scaleL1, int m,
                                    int n, int dst_M, int nz_M, bool reluEn = false, uint8_t unitFlag = 0,
                                    int nzStride = 0)
{
    static_assert(sizeof(T) == 1 && std::is_integral<T>::value,
                  "L0C2L1_VREQ8: VREQ8 is the int32 -> 8-bit requant; the L1 destination must be int8_t or uint8_t");
    static_assert(std::is_integral<T2>::value && sizeof(T2) == 4,
                  "L0C2L1_VREQ8: the L0C source must be an int32 accumulator (the 5102 cube has no other kind)");
    FixpipeParamsArch3510<CO2Layout::NZ> p;
    p.nSize = (uint16_t)n;
    p.mSize = (uint16_t)m;
    p.srcStride = (uint16_t)((nz_M + 15) / 16 * 16);

    p.dstStride = (uint32_t)((nzStride != 0 ? nzStride : (dst_M + 15) / 16 * 16) * (32 / (int)sizeof(T)));
    p.quantPre = QuantMode_t::VREQ8;
    p.preReluMode = ReluMode::NO_RELU;
    p.preClipReluMode = ClipReluMode::NOCLIP_RELU;
    p.reluEn = reluEn;
    p.unitFlag = unitFlag;
    p.isChannelSplit = false;
    Fixpipe<T, T2, CFG_NZ>(dst, src, scaleL1, p);
}

// 按 scaleL1 逐通道重量化 L0C，并以 NCHW 布局写入 GM。
template <typename T, typename T2>
__aicore__ inline void L0C2GM_NZ2DN_VREQ8(GlobalTensor<T> dst, LocalTensor<T2> src, LocalTensor<uint64_t> scaleL1,
                                          int m, int n, int N, int nz_M, bool reluEn = false, uint8_t unitFlag = 0)
{
    static_assert(sizeof(T) == 1 && std::is_integral<T>::value,
                  "L0C2GM_NZ2DN_VREQ8: VREQ8 destination must be int8_t or uint8_t");
    static_assert(std::is_integral<T2>::value && sizeof(T2) == 4,
                  "L0C2GM_NZ2DN_VREQ8: source must be an int32 accumulator");
    FixpipeParamsArch3510<CO2Layout::COLUMN_MAJOR> p;
    p.nSize = (uint16_t)n;
    p.mSize = (uint16_t)m;
    p.srcStride = (uint16_t)((nz_M + 15) / 16 * 16);
    p.dstStride = (uint32_t)N;
    p.quantPre = QuantMode_t::VREQ8;
    p.preReluMode = ReluMode::NO_RELU;
    p.preClipReluMode = ClipReluMode::NOCLIP_RELU;
    p.reluEn = reluEn;
    p.unitFlag = unitFlag;
    p.isChannelSplit = false;
    p.params.dnNum = 1;
    p.params.srcNzMatrixStride = 0;
    p.params.dstDnMatrixStride = 0;
    p.params.srcNzC0Stride = 1;
    Fixpipe<T, T2, CFG_COLUMN_MAJOR>(dst, src, scaleL1, p);
}

// 按 scaleL1 逐通道反量化 L0C 为 FLOAT16，并写入 GM。
template <typename T, typename T2>
__aicore__ inline void L0C2GM_NZ2DN_VDEQF16(GlobalTensor<T> dst, LocalTensor<T2> src, LocalTensor<uint64_t> scaleL1,
                                            int m, int n, int N, int nz_M, bool reluEn = false, uint8_t unitFlag = 0)
{
    static_assert(sizeof(T) == 2, "L0C2GM_NZ2DN_VDEQF16: VDEQF16 的目标必须是 16 位浮点(half)");
    static_assert(std::is_integral<T2>::value && sizeof(T2) == 4, "L0C2GM_NZ2DN_VDEQF16: L0C 源必须是 int32 累加器");
    FixpipeParamsArch3510<CO2Layout::COLUMN_MAJOR> p;
    p.nSize = (uint16_t)n;
    p.mSize = (uint16_t)m;
    p.srcStride = (uint16_t)((nz_M + 15) / 16 * 16);
    p.dstStride = (uint32_t)N;
    p.quantPre = QuantMode_t::VDEQF16;
    p.preReluMode = ReluMode::NO_RELU;
    p.preClipReluMode = ClipReluMode::NOCLIP_RELU;
    p.reluEn = reluEn;
    p.unitFlag = unitFlag;
    p.isChannelSplit = false;

    p.params.dnNum = 1;
    p.params.srcNzMatrixStride = 0;
    p.params.dstDnMatrixStride = 0;
    p.params.srcNzC0Stride = 1;
    Fixpipe<T, T2, CFG_COLUMN_MAJOR>(dst, src, scaleL1, p);
}

// 构造矩阵乘参数；cmatrixInitVal 控制清零，cmatrixSource 选择 BT 初值。
__aicore__ inline MmadParams MakeMmadParams(uint16_t m, uint16_t k, uint16_t n, bool cmatrixInitVal, bool cmatrixSource,
                                            uint8_t fixShiftVal, uint8_t unitFlag)
{
    MmadParams p;
    p.m = (uint16_t)((m + 15) / 16 * 16);
    p.n = n;
    p.k = k;
    p.cmatrixInitVal = cmatrixInitVal;
    p.cmatrixSource = cmatrixSource;
    p.unitFlag = unitFlag;
    p.fixShiftVal = fixShiftVal;
    return p;
}

// 执行矩阵乘累加，cmatrixInitVal 控制是否初始化 L0C。
template <typename T1, typename T2, typename T3>
__aicore__ inline void MMAD(LocalTensor<T1> dst, LocalTensor<T2> src0, LocalTensor<T3> src1, uint16_t m, uint16_t k,
                            uint16_t n, bool cmatrixInitVal, uint8_t fixShiftVal = 0, uint8_t unitFlag = 0)
{
    static_assert(
        !std::is_floating_point<T1>::value && !std::is_same<T1, half>::value && !std::is_same<T1, bfloat16_t>::value,
        "MMAD requires an int32 L0C accumulator on MC62.");

    MmadParams param = MakeMmadParams(m, k, n, cmatrixInitVal, false, fixShiftVal, unitFlag);
    Mmad(dst, src0, src1, param);
}

// 以 BT 偏置初始化 L0C 并执行首个矩阵乘。
template <typename T1, typename T2, typename T3, typename TB>
__aicore__ inline void MMAD_BIAS(LocalTensor<T1> dst, LocalTensor<T2> src0, LocalTensor<T3> src1, LocalTensor<TB> bias,
                                 uint16_t m, uint16_t k, uint16_t n, uint8_t fixShiftVal = 0, uint8_t unitFlag = 0)
{
    static_assert(
        !std::is_floating_point<T1>::value && !std::is_same<T1, half>::value && !std::is_same<T1, bfloat16_t>::value,
        "MMAD_BIAS requires an int32 L0C accumulator on MC62.");

    MmadParams param = MakeMmadParams(m, k, n, false, true, fixShiftVal, unitFlag);
    Mmad(dst, src0, src1, bias, param);
}

constexpr uint64_t FIXED_POINT_ONE = 1065353216ULL;

constexpr FixpipeConfig CFG_NZ_FIXED = {CO2Layout::NZ, false, true};
constexpr FixpipeConfig CFG_COLUMN_MAJOR_FIXED = {CO2Layout::COLUMN_MAJOR, false, true};

// 将 NCHW 输入搬入 L1 的 NC1HWC0 布局，positions 为本次空间位置数。
template <typename T>
__aicore__ inline void GM2L1_DN2NZ(LocalTensor<T> dst, GlobalTensor<T> src, int channels, int positions, int srcPlane,
                                   int dstNzC0Stride = 0)
{
    Dn2NzParams p;
    p.dnNum = 1;
    p.nValue = (uint16_t)positions;
    p.dValue = (uint32_t)channels;
    p.srcDnMatrixStride = 0;
    p.srcDValue = (uint64_t)srcPlane;
    p.dstNzC0Stride = (uint16_t)(dstNzC0Stride != 0 ? dstNzC0Stride : positions);
    p.dstNzNStride = 1;
    p.dstNzMatrixStride = 0;

    DataCopy(dst, src, p);
}

// 按定点 shift 将 L0C 转为 FLOAT16，并以 NZ 布局写入 L1。
template <typename T, typename T2>
__aicore__ inline void L0C2L1_DEQF16(LocalTensor<T> dst, LocalTensor<T2> src, int m, int n, int dst_M, int nz_M,
                                     uint8_t fixShiftVal, bool reluEn = false, uint8_t unitFlag = 0, int nzStride = 0)
{
    static_assert(std::is_same<T, half>::value, "L0C2L1_DEQF16: DEQF16 的目的必须是 half");
    static_assert(std::is_integral<T2>::value && sizeof(T2) == 4,
                  "L0C2L1_DEQF16: L0C 源必须是 int32 累加器（5102 的 cube 没有别的）");
    FixpipeParamsArch3510<CO2Layout::NZ> p;
    p.nSize = (uint16_t)n;
    p.mSize = (uint16_t)m;
    p.srcStride = (uint16_t)((nz_M + 15) / 16 * 16);

    p.dstStride = (uint32_t)((nzStride != 0 ? nzStride : (dst_M + 15) / 16 * 16) * (32 / (int)sizeof(T)));
    p.quantPre = QuantMode_t::DEQF16;
    p.deqScalar = FIXED_POINT_ONE;
    p.fixShiftVal = fixShiftVal;
    p.preReluMode = ReluMode::NO_RELU;
    p.preClipReluMode = ClipReluMode::NOCLIP_RELU;
    p.reluEn = reluEn;
    p.unitFlag = unitFlag;
    p.isChannelSplit = false;
    Fixpipe<T, T2, CFG_NZ_FIXED>(dst, src, p);
}

// 按定点 shift 将 L0C 转为 FLOAT16，并以 NCHW 布局写入 GM。
template <typename T, typename T2>
__aicore__ inline void L0C2GM_NZ2DN_DEQF16(GlobalTensor<T> dst, LocalTensor<T2> src, int m, int n, int N, int nz_M,
                                           uint8_t fixShiftVal, bool reluEn = false, uint8_t unitFlag = 0)
{
    static_assert(std::is_same<T, half>::value, "L0C2GM_NZ2DN_DEQF16: DEQF16 的目的必须是 half");
    FixpipeParamsArch3510<CO2Layout::COLUMN_MAJOR> p;
    p.nSize = (uint16_t)n;
    p.mSize = (uint16_t)m;
    p.srcStride = (uint16_t)((nz_M + 15) / 16 * 16);
    p.dstStride = (uint32_t)N;
    p.quantPre = QuantMode_t::DEQF16;
    p.deqScalar = FIXED_POINT_ONE;
    p.fixShiftVal = fixShiftVal;
    p.preReluMode = ReluMode::NO_RELU;
    p.preClipReluMode = ClipReluMode::NOCLIP_RELU;
    p.reluEn = reluEn;
    p.unitFlag = unitFlag;
    p.isChannelSplit = false;
    p.params.dnNum = 1;
    p.params.srcNzMatrixStride = 0;
    p.params.dstDnMatrixStride = 0;
    p.params.srcNzC0Stride = 1;
    Fixpipe<T, T2, CFG_COLUMN_MAJOR_FIXED>(dst, src, p);
}
