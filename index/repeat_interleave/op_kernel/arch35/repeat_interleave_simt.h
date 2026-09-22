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
 * \file repeat_interleave_simt.h
 * \brief RepeatInterleave SIMT kernel: 支持 rank≤4/任意 axis/任意非零 strides 的非连续视图输入
 *        无状态逐元素映射(输出全局下标 -> 输出坐标 -> srcRowTab查源行 -> stride点积)。
 *        坐标分解用魔数除法(借鉴 gather_elements: Simt::UintDiv 替代硬件整除, 魔数每核标量
 *        预计算驻 UB, 全程无符号域); coreOffset 烘焙进循环起点(全局编号直用);
 *        表版主拷贝 rank×axis 编译期特化(10 组合, 轴维谓词 if constexpr 折叠, LaunchAxis 阶梯分发)。
 *        四级路由: repeat 轴之后存在"源地址连续段"(行连续子块视图的稠密后缀)时走连续段批量主拷贝
 *        (每 warp 认领 chunk, 按段分解一次源基址 + 段内宽字节拷贝, 逐元素标量 → 按段批量);
 *        M == 1 走广播退化路径(prefix 恒 [0,R] 源行恒 0, 免前缀和/srcRowTab/全部
 *        SyncAll, 直跳无表广播特化主拷贝 CopyMainBroadcast: Init 将 xStrides[axis] 置零,
 *        轴维贡献恒 0, rank==1 退化纯填充); M > 1 前缀和引擎由 SIMT_PREFIX_ENGINE 常量选择
 *        (0=warp-scan / 1=SIMD-UB / 2=SIMD-GM, 0/1 仅 M≤2048 可用且自动回落 2, 详见常量处注释),
 *        三引擎下游共用 srcRowTab 物化 + gather 拷贝; prefixTileNum 恒下发, workspace 恒全布局。
 *        线程/bound: 各相位线程数按工作量自适应(scan/expand 按 M, copy 按本核 coreOutNum, 均 warp
 *        对齐封顶 2048); CopyMain 按 threads≤512 选低 LAUNCH_BOUND 档实例化(每线程寄存器 ×4)。
 *        索引宽度: R/M ≤ INT32_MAX 恒成立(srcRowTab int32), 扫描/展开路径全部 32 位;
 *        仅主拷贝的输出编号/坐标/地址经模板 IdxT 选宽(tiling key 301=int32/302=int64,
 *        由输出元素总数与 x 视图跨度是否 ≤ INT32_MAX 决定)。
 *        详见 docs/repeat_interleave_simt_无状态逐元素映射方案.md §5/§12/§13
 */

#ifndef REPEAT_INTERLEAVE_SIMT_H
#define REPEAT_INTERLEAVE_SIMT_H

#include "op_kernel/platform_util.h"
#include "kernel_operator.h"
#include "op_kernel/math_util.h"
#include "simt_api/asc_simt.h"
#include "simt_api/device_warp_functions.h" // asc_shfl_up(小M快速路径核内 warp 扫描, dav3510 架构门控)
#include "repeat_interleave_prefix_simd.h"  // 大M路径 SIMD 前缀和相位(移植自 PR #10057)

#include <type_traits>

namespace RepeatInterleave {
using namespace AscendC;

// 坐标分解无符号域(被除数/坐标/偏移恒非负, 魔数除法 Simt::UintDiv 仅支持 unsigned)
template <typename IdxT>
using SimtUDivT = typename std::make_unsigned<IdxT>::type;

#ifdef __DAV_FPGA__
constexpr uint32_t SIMT_THREAD_NUM_MAX = 512;
#else
constexpr uint32_t SIMT_THREAD_NUM_MAX = 2048;
#endif

constexpr uint32_t SIMT_MAX_DIM_NUM = 4;
// warp 宽度(与编译器内置 warpSize=32 一致, ballot 为 32 位亦印证)
constexpr uint32_t SIMT_WARP_SIZE = 32;
// CopyMain 寄存器分档 bound: 每线程寄存器预算 = 寄存器文件 / bound, 启用线程数 ≤ 低档值时
// 选低 bound 实例化(每线程寄存器 ×(2048/低档值)), 档位阈值待真机扫描调优
constexpr uint32_t SIMT_COPY_BOUND_LOW = 512;
// 连续段批量主拷贝的段长下限(字节): 段太短时"按段分解 + 宽拷"摊不薄开销, 保持逐元素主拷贝
constexpr uint32_t SIMT_CONTIG_SEG_MIN_BYTES = 64;

// 前缀和引擎 A/B 选择(研究态, 正式 MR 前移除): 改值重编译即切换 —— 普通 if 常量折叠消除未选
// 分支开销, 三分支源码均保留编译检查。引擎 0/1 需 M ≤ 2048(prefixInUb 门控)且各有限定,
// 不满足运行时自动回落引擎 2(任意 M 合法, 兜底)
//   0 = SIMT warp-scan: 每核冗余, 层级 warp-scans 扫描+展开单 VF 融合
//   1 = SIMD 矩阵扫描→UB: 每核冗余, DMA+一次性原位扫描(PR #10057 isCumSumInUb 同款)
//   2 = SIMD 矩阵扫描→GM: 多核分片+两遍式核间合并(大M默认)
constexpr uint32_t SIMT_PREFIX_ENGINE = 0;

// warp 对齐(相位线程数恒取 32 的整数倍)
__aicore__ inline uint32_t SimtAlignWarp(uint32_t n)
{
    return (n + SIMT_WARP_SIZE - 1) / SIMT_WARP_SIZE * SIMT_WARP_SIZE;
}

/*!
 * \brief 阶段4: srcRowTab 展开。按行粒度核间交错认领, 每源行 i 把区间 [prefix[i], prefix[i+1])
 *        内全部填 i; rep=0 空行区间为空自然跳过, 无需读 repeats
 */
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_THREAD_NUM_MAX) inline void RepeatInterleaveFillSrcRowTab(
    __gm__ uint32_t* prefix, __gm__ int32_t* srcRowTab, uint32_t coreIdx, uint32_t coreNum, uint32_t threadNum,
    uint32_t repeatAxisSize, uint32_t totalRepeatSum)
{
    // 行粒度交错认领: M 行摊给全部核×线程(发牌式), 相比块粒度认领, 展开负载不再集中于持块线程
    uint32_t gid = threadIdx.x * coreNum + coreIdx;
    uint32_t stride = coreNum * threadNum;
    for (uint32_t i = gid; i < repeatAxisSize; i += stride) {
        uint32_t base = prefix[i];
        uint32_t end = prefix[i + 1];
        for (uint32_t r = base; r < end; r++) {
            if (r < totalRepeatSum) { // 越界保护: 前提 outputSize == sum(repeats) 由调用方保证
                srcRowTab[r] = static_cast<int32_t>(i);
            }
        }
    }
}

/*!
 * \brief 小M SIMD 引擎变体(prefixInUb==2)的 srcRowTab 展开: 与 FillSrcRowTab 同构, 仅 prefix 源
 *        换 UB 且为包容式 —— 行 i 区间 = [i==0 ? 0 : incl[i-1], incl[i]), 免哨兵块换算
 */
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_THREAD_NUM_MAX) inline void RepeatInterleaveExpandSrcRowTabUb(
    __ubuf__ int32_t* inclPrefix, __gm__ int32_t* srcRowTab, uint32_t coreIdx, uint32_t coreNum, uint32_t threadNum,
    uint32_t repeatAxisSize, uint32_t totalRepeatSum)
{
    uint32_t gid = threadIdx.x * coreNum + coreIdx;
    uint32_t stride = coreNum * threadNum;
    for (uint32_t i = gid; i < repeatAxisSize; i += stride) {
        uint32_t base = (i == 0) ? 0 : static_cast<uint32_t>(inclPrefix[i - 1]);
        uint32_t end = static_cast<uint32_t>(inclPrefix[i]);
        for (uint32_t r = base; r < end; r++) {
            if (r < totalRepeatSum) { // 越界保护: 前提 outputSize == sum(repeats) 由调用方保证
                srcRowTab[r] = static_cast<int32_t>(i);
            }
        }
    }
}

/*!
 * \brief 小M快速路径(M ≤ 2048): 层级 warp-scans 核内前缀和 + srcRowTab 展开单 VF 融合。
 *        每线程 1 个元素(threadNum=2048 恒 ≥ M) → warp 内 5 轮 asc_shfl_up 扫描(纯寄存器零 barrier) →
 *        末 lane 写组总和 → 线程0 小扫描组基 → 各线程 prefix[t+1] = warp基 + inc 直接落 prefix →
 *        行粒度发牌展开 srcRowTab。prefix 每核冗余驻留 UB, 全程核内 3 次 asc_syncthreads 无跨核依赖,
 *        详见 docs/repeat_interleave_simt_无状态逐元素映射方案.md §12
 */
template <typename U>
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_THREAD_NUM_MAX) inline void RepeatInterleaveSmallMPrefixExpand(
    __gm__ U* repeatsGm, __gm__ int32_t* srcRowTab, __ubuf__ uint32_t* prefix, __ubuf__ uint32_t* groupSums,
    uint32_t coreIdx, uint32_t coreNum, uint32_t threadNum, uint32_t repeatAxisSize, uint32_t totalRepeatSum,
    uint32_t isRepeatScalar)
{
    uint32_t t = threadIdx.x;
    uint32_t warpNum = (threadNum + SIMT_WARP_SIZE - 1) / SIMT_WARP_SIZE;
    // ① 每线程 1 个元素(门控保证 M ≤ threadNum, 恒 chunk=1); 空线程 local=0 全员参与扫描
    uint32_t local = 0;
    if (t < repeatAxisSize) {
        local = isRepeatScalar != 0 ? static_cast<uint32_t>(repeatsGm[0]) : static_cast<uint32_t>(repeatsGm[t]);
    }
    // ② warp 内 Hillis-Steele: 5 轮 asc_shfl_up + lane>=d guard, 纯寄存器零 barrier
    uint32_t lane = t & (SIMT_WARP_SIZE - 1);
    uint32_t inc = local;
    for (uint32_t d = 1; d < SIMT_WARP_SIZE; d <<= 1) {
        uint32_t up = asc_shfl_up(inc, d);
        if (lane >= d) {
            inc += up;
        }
    }
    // ③ 各 warp 末 lane 写组总和(末 lane 的 inclusive 即组内总和)
    if (lane == SIMT_WARP_SIZE - 1) {
        groupSums[t / SIMT_WARP_SIZE] = inc;
    }
    asc_syncthreads();
    // ④ 线程0 小扫描组基(warpNum <= 64 项, 原位独占)
    if (t == 0) {
        uint32_t running = 0;
        for (uint32_t g = 0; g < warpNum; g++) {
            uint32_t v = groupSums[g];
            groupSums[g] = running;
            running += v;
        }
    }
    asc_syncthreads();
    // ⑤ prefix[t+1] = warp基 + inc: 本线程 inclusive 前缀和即到本元素为止的 prefix;
    //     prefix[0] 由线程0补, prefix[M]=R 由末线程自然落笔
    if (t == 0) {
        prefix[0] = 0;
    }
    if (t < repeatAxisSize) {
        prefix[t + 1] = groupSums[t / SIMT_WARP_SIZE] + inc;
    }
    asc_syncthreads();
    // ⑥ 行粒度发牌展开 srcRowTab(读 UB prefix, 与大M路径 FillSrcRowTab 同构)
    uint32_t gid = t * coreNum + coreIdx;
    uint32_t stride = coreNum * threadNum;
    for (uint32_t i = gid; i < repeatAxisSize; i += stride) {
        uint32_t base = prefix[i];
        uint32_t end = prefix[i + 1];
        for (uint32_t r = base; r < end; r++) {
            if (r < totalRepeatSum) { // 越界保护: 前提 outputSize == sum(repeats) 由调用方保证
                srcRowTab[r] = static_cast<int32_t>(i);
            }
        }
    }
}

/*!
 * \brief 阶段5: 主拷贝表版(M>1, rank×axis 编译期特化)。coreOffset 烘焙进循环起点(gather 模式),
 *        全局编号 out 直用于坐标分解(魔数除法 Simt::UintDiv 替代硬件整除, 魔数每核标量预计算驻 UB)
 *        与写出; repeat 轴查 srcRowTab 得源行, 输入地址 = Σ_{k≠axis} dimIdx[k]*xStrides[k] +
 *        i*xStrides[axis]。前 rank-1 维逐维 if constexpr 手动展开(≤3 轮): 轴维谓词编译期折叠,
 *        免运行时 k==axis 比较; 末维 rem 即坐标(免除法)。rank==1 简并: 分解全灭, 直查表。
 *        M==1 由启动入口分流至无表广播特化 CopyMainBroadcast, 本函数恒有表可查。
 *        IdxT: tiling 按输出元素总数/x 视图跨度是否 ≤ INT32_MAX 选 int32(key 301)/int64(key 302)
 * \param outStrides 输出各维步长表(UB, 无符号域 UDivT, 分解全程)
 * \param outMagic/outShift 魔数除法参数表(UB), 由 outStrides[k] 经 GetUintDivMagicAndShift
 *        每核标量预计算一次; Simt::UintDiv = umulhi+add+shift 替代硬件整除
 * \param kRank/kAxis 输出维数与 repeat 轴(tiling 门控 rank ≤ 4, axis < rank), 启动入口 LaunchAxis
 *        阶梯按运行时值分发到对应实例
 * \param kBound LAUNCH_BOUND 分档: 编译期寄存器预算按本档分配, 运行时 dim3 线程数须 ≤ 本档
 */
template <typename T, typename IdxT, uint32_t kRank, uint32_t kAxis, uint32_t kBound = SIMT_THREAD_NUM_MAX>
__simt_vf__ __aicore__ LAUNCH_BOUND(kBound) inline void RepeatInterleaveSimtCopyMain(
    __gm__ T* xGm, __gm__ int32_t* srcRowTab, __gm__ T* yGm, __ubuf__ SimtUDivT<IdxT>* outStrides,
    __ubuf__ SimtUDivT<IdxT>* outMagic, __ubuf__ SimtUDivT<IdxT>* outShift, __ubuf__ SimtUDivT<IdxT>* xStrides,
    SimtUDivT<IdxT> coreOffset, SimtUDivT<IdxT> outEnd)
{
    using UDivT = SimtUDivT<IdxT>;
    for (UDivT out = coreOffset + threadIdx.x; out < outEnd; out += blockDim.x) {
        UDivT rem = out;
        UDivT srcOffset = 0;
        if constexpr (kRank > 1) {
            UDivT dimIdx = Simt::UintDiv(rem, outMagic[0], outShift[0]);
            rem -= dimIdx * outStrides[0];
            if constexpr (kAxis == 0) {
                srcOffset += static_cast<UDivT>(srcRowTab[dimIdx]) * xStrides[0]; // repeat 轴查表换源行
            } else {
                srcOffset += dimIdx * xStrides[0];
            }
        }
        if constexpr (kRank > 2) {
            UDivT dimIdx = Simt::UintDiv(rem, outMagic[1], outShift[1]);
            rem -= dimIdx * outStrides[1];
            if constexpr (kAxis == 1) {
                srcOffset += static_cast<UDivT>(srcRowTab[dimIdx]) * xStrides[1];
            } else {
                srcOffset += dimIdx * xStrides[1];
            }
        }
        if constexpr (kRank > 3) {
            UDivT dimIdx = Simt::UintDiv(rem, outMagic[2], outShift[2]);
            rem -= dimIdx * outStrides[2];
            if constexpr (kAxis == 2) {
                srcOffset += static_cast<UDivT>(srcRowTab[dimIdx]) * xStrides[2];
            } else {
                srcOffset += dimIdx * xStrides[2];
            }
        }
        if constexpr (kAxis == kRank - 1) {
            srcOffset += static_cast<UDivT>(srcRowTab[rem]) * xStrides[kRank - 1]; // 末维为 repeat 轴
        } else {
            srcOffset += rem * xStrides[kRank - 1];
        }
        yGm[out] = xGm[srcOffset];
    }
}

/*!
 * \brief 阶段5: 主拷贝 M==1 广播特化版(独立 VF, 启动入口按 axisOne 分流)。repeat 轴唯一源行
 *        恒 0, Init 已将 xStrides[axis] 置零——轴维贡献 dimIdx*0 自动归零, 全程无表无谓词:
 *        srcRowTab 不进签名(未物化表结构上不可达), axis/axisOne 形参皆免。
 *        rank==1 时退化为纯填充 y[out] = x[0](rem*0 恒 0)
 */
template <typename T, typename IdxT, uint32_t kBound = SIMT_THREAD_NUM_MAX>
__simt_vf__ __aicore__ LAUNCH_BOUND(kBound) inline void RepeatInterleaveSimtCopyMainBroadcast(
    __gm__ T* xGm, __gm__ T* yGm, __ubuf__ SimtUDivT<IdxT>* outStrides, __ubuf__ SimtUDivT<IdxT>* outMagic,
    __ubuf__ SimtUDivT<IdxT>* outShift, __ubuf__ SimtUDivT<IdxT>* xStrides, SimtUDivT<IdxT> coreOffset,
    SimtUDivT<IdxT> outEnd, uint32_t rank)
{
    using UDivT = SimtUDivT<IdxT>;
    for (UDivT out = coreOffset + threadIdx.x; out < outEnd; out += blockDim.x) {
        UDivT rem = out;
        UDivT srcOffset = 0;
        for (uint32_t k = 0; k + 1 < rank; k++) {
            UDivT dimIdx = Simt::UintDiv(rem, outMagic[k], outShift[k]);
            rem -= dimIdx * outStrides[k];
            srcOffset += dimIdx * xStrides[k]; // axis 维零步长, 贡献恒 0
        }
        srcOffset += rem * xStrides[rank - 1]; // axis==末维时同理由零步长兜住
        yGm[out] = xGm[srcOffset];
    }
}

// 宽拷贝宽度 -> 无符号整数类型(16B=uint4, 8B=uint2, 4B=uint32, 2B=uint16, 1B=uint8)
template <uint32_t kWidthBytes>
struct SimtWideUIntT;
template <>
struct SimtWideUIntT<16> {
    using Type = uint4;
};
template <>
struct SimtWideUIntT<8> {
    using Type = uint2;
};
template <>
struct SimtWideUIntT<4> {
    using Type = unsigned int;
};
template <>
struct SimtWideUIntT<2> {
    using Type = unsigned short;
};
template <>
struct SimtWideUIntT<1> {
    using Type = unsigned char;
};

/*!
 * \brief 单次宽拷贝: 读走 L1 可缓存(源行可能被重复展开复用), 写绕过 L1(输出流式, 不占缓存);
 *        调用方保证两地址均按 kWidthBytes 对齐
 */
template <uint32_t kWidthBytes>
__simt_callee__ inline void CopyWideBytes(__gm__ uint8_t* dst, __gm__ uint8_t* src)
{
    using WideT = typename SimtWideUIntT<kWidthBytes>::Type;
    asc_stcg(reinterpret_cast<__gm__ WideT*>(dst), asc_ldca(reinterpret_cast<__gm__ WideT*>(src)));
}

/*!
 * \brief 已对齐部分的宽拷贝: 每 lane kWidthBytes 字节, 整 warp 轮(32×kWidthBytes 字节/轮);
 *        尾部不足一轮的部分每 lane 一档宽拷(连续覆盖), 最后不足一档的字节逐字节收尾
 */
template <uint32_t kWidthBytes>
__simt_callee__ inline void CopyContigSegAligned(__gm__ uint8_t* dst, __gm__ uint8_t* src, uint32_t byteNum,
                                                 uint32_t lane)
{
    uint32_t roundNum = byteNum / (SIMT_WARP_SIZE * kWidthBytes);
    for (uint32_t r = 0; r < roundNum; r++) {
        uint32_t off = r * SIMT_WARP_SIZE * kWidthBytes + lane * kWidthBytes;
        CopyWideBytes<kWidthBytes>(dst + off, src + off);
    }
    uint32_t tailBegin = roundNum * SIMT_WARP_SIZE * kWidthBytes;
    uint32_t wideTailNum = (byteNum - tailBegin) / kWidthBytes * kWidthBytes;
    uint32_t laneOff = lane * kWidthBytes;
    if (laneOff < wideTailNum) {
        CopyWideBytes<kWidthBytes>(dst + tailBegin + laneOff, src + tailBegin + laneOff);
    }
    for (uint32_t b = tailBegin + wideTailNum + lane; b < byteNum; b += SIMT_WARP_SIZE) {
        dst[b] = src[b];
    }
}

/*!
 * \brief 连续段批量字节拷贝: 源/目的同步逐字节前进, 按 16/8/4/2/1 字节阶梯选"两地址可同时对齐"
 *        的最大宽度; 头部逐字节对齐 → 主体整 warp 宽拷 → 尾部收尾。纯字节搬运与 dtype 无关
 *        (元素只在地址步进意义上存在), 全 warp 协作(lane ∈ [0,32))
 * \param elemNum 本次拷贝元素数(≤ 每 warp 一轮元素数, 恒远小于 2^32, 字节数不溢出)
 */
template <typename T>
__simt_callee__ inline void CopyContigSegBytes(__gm__ T* dstPtr, __gm__ T* srcPtr, uint32_t elemNum, uint32_t lane)
{
    uint32_t byteNum = elemNum * static_cast<uint32_t>(sizeof(T));
    __gm__ uint8_t* dst = reinterpret_cast<__gm__ uint8_t*>(dstPtr);
    __gm__ uint8_t* src = reinterpret_cast<__gm__ uint8_t*>(srcPtr);
    // 宽度选择: 地址差决定两地址能否同时按 16/8/4/2 字节对齐(元素地址至少按元素大小对齐)
    uint64_t addrDiff = reinterpret_cast<uint64_t>(src) - reinterpret_cast<uint64_t>(dst);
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
    // 头部: 逐字节搬到目的地址按 width 对齐(至多 width-1 字节)
    uint32_t headNum = (width - static_cast<uint32_t>(reinterpret_cast<uint64_t>(dst) & (width - 1))) & (width - 1);
    if (headNum > byteNum) {
        headNum = byteNum;
    }
    if (lane < headNum) {
        dst[lane] = src[lane];
    }
    dst += headNum;
    src += headNum;
    byteNum -= headNum;
    switch (width) {
        case 16:
            CopyContigSegAligned<16>(dst, src, byteNum, lane);
            break;
        case 8:
            CopyContigSegAligned<8>(dst, src, byteNum, lane);
            break;
        case 4:
            CopyContigSegAligned<4>(dst, src, byteNum, lane);
            break;
        case 2:
            CopyContigSegAligned<2>(dst, src, byteNum, lane);
            break;
        default:
            CopyContigSegAligned<1>(dst, src, byteNum, lane);
            break;
    }
}

/*!
 * \brief 连续段内一段的批量拷贝: 对段内起始输出下标做一次坐标分解(全部维, repeat 轴查 srcRowTab),
 *        段内后续元素的源地址逐元素 +1, 故只需一次分解 + 一段字节宽拷。
 *        注: 分解必须用元素下标(而非段号), 段空间的步长 = outStrides/段长
 */
template <typename T, typename IdxT>
__simt_callee__ inline void CopyContigSegPart(__gm__ T* xGm, __gm__ int32_t* srcRowTab, __gm__ T* yGm,
                                              __ubuf__ SimtUDivT<IdxT>* outStrides, __ubuf__ SimtUDivT<IdxT>* outMagic,
                                              __ubuf__ SimtUDivT<IdxT>* outShift, __ubuf__ SimtUDivT<IdxT>* xStrides,
                                              SimtUDivT<IdxT> outIdx, uint32_t elemNum, uint32_t rank, uint32_t axis,
                                              uint32_t lane)
{
    using UDivT = SimtUDivT<IdxT>;
    UDivT rem = outIdx;
    UDivT srcOffset = 0;
    for (uint32_t dim = 0; dim + 1 < rank; dim++) {
        UDivT dimIdx = Simt::UintDiv(rem, outMagic[dim], outShift[dim]);
        rem -= dimIdx * outStrides[dim];
        if (dim == axis) {
            srcOffset += static_cast<UDivT>(srcRowTab[dimIdx]) * xStrides[dim]; // repeat 轴查表换源行
        } else {
            srcOffset += dimIdx * xStrides[dim];
        }
    }
    if (rank - 1 == axis) {
        srcOffset += static_cast<UDivT>(srcRowTab[rem]) * xStrides[rank - 1];
    } else {
        srcOffset += rem * xStrides[rank - 1];
    }
    CopyContigSegBytes<T>(yGm + outIdx, xGm + srcOffset, elemNum, lane);
}

/*!
 * \brief 阶段5: 主拷贝连续段批量版(M>1 且存在源地址连续的段)。repeat 轴之后若存在"输入视图
 *        按行主序连续"的后缀维, 该后缀构成连续段(段内源地址逐元素 +1): 每 warp 认领 chunk
 *        (chunk ≤ 段长, 至多跨 1 个段边界), 每段只做一次坐标分解, 段内按字节宽拷。
 *        段长不足 SIMT_CONTIG_SEG_MIN_BYTES 或无连续段时由启动入口回退逐元素表版。
 *        行连续子块视图(storage 中切一块, 尾轴 > 64B)的主拷贝由此从"每元素标量"变"按段批量"。
 */
template <typename T, typename IdxT, uint32_t kBound = SIMT_THREAD_NUM_MAX>
__simt_vf__ __aicore__ LAUNCH_BOUND(kBound) inline void RepeatInterleaveSimtCopyMainContigSeg(
    __gm__ T* xGm, __gm__ int32_t* srcRowTab, __gm__ T* yGm, __ubuf__ SimtUDivT<IdxT>* outStrides,
    __ubuf__ SimtUDivT<IdxT>* outMagic, __ubuf__ SimtUDivT<IdxT>* outShift, __ubuf__ SimtUDivT<IdxT>* xStrides,
    SimtUDivT<IdxT> contigSegElemNum, SimtUDivT<IdxT> contigSegMagic, SimtUDivT<IdxT> contigSegShift,
    SimtUDivT<IdxT> coreOffset, SimtUDivT<IdxT> outEnd, uint32_t rank, uint32_t axis)
{
    using UDivT = SimtUDivT<IdxT>;
    uint32_t lane = threadIdx.x & (SIMT_WARP_SIZE - 1);
    uint32_t warpId = threadIdx.x / SIMT_WARP_SIZE;
    uint32_t warpNum = (blockDim.x + SIMT_WARP_SIZE - 1) / SIMT_WARP_SIZE;
    // 每 warp 一轮最多 32 × (16B / 元素大小) 个元素; 段更短时按段长取, 保证 chunk 至多跨 1 段
    uint32_t segChunkElemNum = SIMT_WARP_SIZE * (16 / static_cast<uint32_t>(sizeof(T)));
    if (static_cast<UDivT>(segChunkElemNum) > contigSegElemNum) {
        segChunkElemNum = static_cast<uint32_t>(contigSegElemNum);
    }
    UDivT chunkNum = (outEnd - coreOffset + segChunkElemNum - 1) / segChunkElemNum;
    for (UDivT chunk = warpId; chunk < chunkNum; chunk += warpNum) {
        UDivT chunkBegin = coreOffset + chunk * segChunkElemNum;
        UDivT chunkEnd = chunkBegin + segChunkElemNum;
        if (chunkEnd > outEnd) {
            chunkEnd = outEnd;
        }
        // chunk 内最多拷贝到本连续段末尾(段内源地址连续, 跨段则拆成两段分别分解)
        UDivT segInnerOff = chunkBegin - Simt::UintDiv(chunkBegin, contigSegMagic, contigSegShift) * contigSegElemNum;
        uint32_t copyElemNum = static_cast<uint32_t>(chunkEnd - chunkBegin);
        UDivT segRemainNum = contigSegElemNum - segInnerOff;
        if (static_cast<UDivT>(copyElemNum) > segRemainNum) {
            copyElemNum = static_cast<uint32_t>(segRemainNum);
        }
        CopyContigSegPart<T, IdxT>(xGm, srcRowTab, yGm, outStrides, outMagic, outShift, xStrides, chunkBegin,
                                   copyElemNum, rank, axis, lane);
        UDivT nextBegin = chunkBegin + copyElemNum;
        if (nextBegin < chunkEnd) {
            // 本 chunk 跨段边界: 后半段属下一段(chunk ≤ 段长, 至多跨 1 段)
            CopyContigSegPart<T, IdxT>(xGm, srcRowTab, yGm, outStrides, outMagic, outShift, xStrides, nextBegin,
                                       static_cast<uint32_t>(chunkEnd - nextBegin), rank, axis, lane);
        }
    }
}

/*!
 * \brief rank×axis 编译期分发阶梯: axis == kTry 时按 bound 两档启动 CopyMain<kRank, kTry>,
 *        否则编译期递归 kTry-1; 门控保证 axis < kRank, 阶梯必命中(kTry==0 为末档, 递归终止)
 */
template <uint32_t kRank, uint32_t kTry, typename T, typename IdxT>
__aicore__ inline void RepeatInterleaveLaunchAxis(
    uint32_t axis, uint32_t threads, __gm__ T* xGm, __gm__ int32_t* srcRowTab, __gm__ T* yGm,
    __ubuf__ SimtUDivT<IdxT>* outStrides, __ubuf__ SimtUDivT<IdxT>* outMagic, __ubuf__ SimtUDivT<IdxT>* outShift,
    __ubuf__ SimtUDivT<IdxT>* xStrides, SimtUDivT<IdxT> coreOffset, SimtUDivT<IdxT> outEnd)
{
    if (axis == kTry) {
        if (threads <= SIMT_COPY_BOUND_LOW) { // 每核处理元素小于512则启用512个线程即可
            asc_vf_call<RepeatInterleaveSimtCopyMain<T, IdxT, kRank, kTry, SIMT_COPY_BOUND_LOW>>(
                dim3(threads), xGm, srcRowTab, yGm, outStrides, outMagic, outShift, xStrides, coreOffset, outEnd);
        } else {
            asc_vf_call<RepeatInterleaveSimtCopyMain<T, IdxT, kRank, kTry, SIMT_THREAD_NUM_MAX>>(
                dim3(threads), xGm, srcRowTab, yGm, outStrides, outMagic, outShift, xStrides, coreOffset, outEnd);
        }
        return;
    }
    if constexpr (kTry > 0) {
        RepeatInterleaveLaunchAxis<kRank, kTry - 1, T, IdxT>(axis, threads, xGm, srcRowTab, yGm, outStrides, outMagic,
                                                             outShift, xStrides, coreOffset, outEnd);
    }
}

/*!
 * \brief CopyMain 统一启动入口: 广播(M==1, axis/rank 无关)直发; 连续段批量(存在源地址连续段时)
 *        直发; 表版按 rank 平铺四档进入 LaunchAxis 阶梯, axis 编译期特化(10 组合 × bound 2 档)。
 *        M==1 分流至无表广播特化(Init 将 xStrides[axis] 置零, 消 axis/axisOne 与谓词化 load);
 *        连续段批量在 repeat 轴之后存在"源地址连续段"时启用(段长 0 表示不启用, 回落逐元素表版);
 *        bound 档必须模板实例化——LAUNCH_BOUND 是编译期寄存器分配, 物理上不可运行时参数化
 *        (threads ≤ SIMT_COPY_BOUND_LOW 低档每线程寄存器 ×4, dim3 恒 ≤ 所选档,
 *        bound 为编译期上限运行时可低于)
 */
template <typename T, typename IdxT>
__aicore__ inline void RepeatInterleaveLaunchCopyMain(
    uint32_t axisOne, uint32_t threads, __gm__ T* xGm, __gm__ int32_t* srcRowTab, __gm__ T* yGm,
    __ubuf__ SimtUDivT<IdxT>* outStrides, __ubuf__ SimtUDivT<IdxT>* outMagic, __ubuf__ SimtUDivT<IdxT>* outShift,
    __ubuf__ SimtUDivT<IdxT>* xStrides, SimtUDivT<IdxT> coreOffset, SimtUDivT<IdxT> outEnd, uint32_t rank,
    uint32_t axis, SimtUDivT<IdxT> contigSegElemNum, SimtUDivT<IdxT> contigSegMagic, SimtUDivT<IdxT> contigSegShift)
{
    if (axisOne != 0) {
        if (threads <= SIMT_COPY_BOUND_LOW) { // 每核处理元素小于512则启用512个线程即可
            asc_vf_call<RepeatInterleaveSimtCopyMainBroadcast<T, IdxT, SIMT_COPY_BOUND_LOW>>(
                dim3(threads), xGm, yGm, outStrides, outMagic, outShift, xStrides, coreOffset, outEnd, rank);
        } else {
            asc_vf_call<RepeatInterleaveSimtCopyMainBroadcast<T, IdxT, SIMT_THREAD_NUM_MAX>>(
                dim3(threads), xGm, yGm, outStrides, outMagic, outShift, xStrides, coreOffset, outEnd, rank);
        }
        return;
    }
    if (contigSegElemNum != 0) { // 连续段批量: 段长 0 表示无连续段/段太短, 回落逐元素表版
        if (threads <= SIMT_COPY_BOUND_LOW) {
            asc_vf_call<RepeatInterleaveSimtCopyMainContigSeg<T, IdxT, SIMT_COPY_BOUND_LOW>>(
                dim3(threads), xGm, srcRowTab, yGm, outStrides, outMagic, outShift, xStrides, contigSegElemNum,
                contigSegMagic, contigSegShift, coreOffset, outEnd, rank, axis);
        } else {
            asc_vf_call<RepeatInterleaveSimtCopyMainContigSeg<T, IdxT, SIMT_THREAD_NUM_MAX>>(
                dim3(threads), xGm, srcRowTab, yGm, outStrides, outMagic, outShift, xStrides, contigSegElemNum,
                contigSegMagic, contigSegShift, coreOffset, outEnd, rank, axis);
        }
        return;
    }
    if (rank == 4) {
        RepeatInterleaveLaunchAxis<4, 3, T, IdxT>(axis, threads, xGm, srcRowTab, yGm, outStrides, outMagic, outShift,
                                                  xStrides, coreOffset, outEnd);
    } else if (rank == 3) {
        RepeatInterleaveLaunchAxis<3, 2, T, IdxT>(axis, threads, xGm, srcRowTab, yGm, outStrides, outMagic, outShift,
                                                  xStrides, coreOffset, outEnd);
    } else if (rank == 2) {
        RepeatInterleaveLaunchAxis<2, 1, T, IdxT>(axis, threads, xGm, srcRowTab, yGm, outStrides, outMagic, outShift,
                                                  xStrides, coreOffset, outEnd);
    } else {
        RepeatInterleaveLaunchAxis<1, 0, T, IdxT>(axis, threads, xGm, srcRowTab, yGm, outStrides, outMagic, outShift,
                                                  xStrides, coreOffset, outEnd);
    }
}
template <typename T, typename U, typename IdxT>
class RepeatInterleaveSimtImpl {
public:
    __aicore__ inline RepeatInterleaveSimtImpl(TPipe& pipe, const RepeatInterleaveTilingKernelDataSimt& tilingData)
        : pipe_(pipe), tilingData_(tilingData), cumSum_(pipe, tilingData){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR repeats, GM_ADDR y, GM_ADDR workspace);
    __aicore__ inline void Process();

private:
    // 引擎裁决: 选择常量 + 运行时合法性(0/1 需 prefixInUb!=0 即 M≤2048 且 UB 预算; 1 另需
    // U==int32(矩阵引擎限定, aclnn 已统一 cast) 与 R≤INT32_MAX(inclusive 值域)), 不合法回落 GM 引擎
    __aicore__ inline uint32_t PrefixEngine() const
    {
        if (SIMT_PREFIX_ENGINE != 2 && tilingData_.prefixInUb != 0 &&
            (SIMT_PREFIX_ENGINE == 0 ||
             (std::is_same_v<U, int32_t> && tilingData_.totalRepeatSum <= static_cast<uint32_t>(0x7fffffff)))) {
            return SIMT_PREFIX_ENGINE;
        }
        return 2;
    }
    __aicore__ inline void ScanSmallMSimd();
    __aicore__ inline void CalcContigSegCopyInfo();

private:
    TPipe& pipe_;
    TBuf<TPosition::VECCALC> outStrideBuf_;
    TBuf<TPosition::VECCALC> outMagicBuf_;
    TBuf<TPosition::VECCALC> outShiftBuf_;
    TBuf<TPosition::VECCALC> xStrideBuf_;
    AscendC::GlobalTensor<T> xGm_;
    AscendC::GlobalTensor<U> repeatsGm_;
    AscendC::GlobalTensor<T> yGm_; // 基址无偏移, 主拷贝以全局编号直写(coreOffset 烘焙进循环起点)
    const RepeatInterleaveTilingKernelDataSimt& tilingData_;
    CumSumSimd<U> cumSum_; // 大M路径 SIMD 前缀和相位
    __gm__ uint32_t* prefixAddr_ = nullptr;
    __gm__ int32_t* srcRowTabAddr_ = nullptr;
    __ubuf__ SimtUDivT<IdxT>* outStridesUb_ = nullptr;
    __ubuf__ SimtUDivT<IdxT>* outMagicUb_ = nullptr;
    __ubuf__ SimtUDivT<IdxT>* outShiftUb_ = nullptr;
    __ubuf__ SimtUDivT<IdxT>* xStridesUb_ = nullptr;
    // 小M快速路径: prefix 每核冗余驻留 UB([prefix: M+1 项][groupSums: W 项])
    TBuf<TPosition::VECCALC> prefixUbBuf_;
    __ubuf__ uint32_t* prefixUbAddr_ = nullptr;
    __ubuf__ uint32_t* groupSumsAddr_ = nullptr;
    // 小M SIMD 引擎变体(prefixInUb==2, A/B 开关): repeats DMA 双缓冲队列 + 矩阵扫描转置暂存,
    // 扫描后 inclusive prefix 原位驻留 repeats 队列缓冲(inclPrefixUb_ 指向它)
    TQue<QuePosition::VECIN, CUMSUM_BUFFER> repeatsUbQue_;
    TBuf<TPosition::VECCALC> scanTmpBuf_;
    __ubuf__ int32_t* inclPrefixUb_ = nullptr;
    IdxT outBase_ = 0;
    uint32_t rank_ = 0;
    uint32_t axis_ = 0;
    // 连续段批量主拷贝: 段元素数(0 = 不启用)与段长快除参数(段边界划分用)
    SimtUDivT<IdxT> contigSegElemNum_ = 0;
    SimtUDivT<IdxT> contigSegMagic_ = 0;
    SimtUDivT<IdxT> contigSegShift_ = 0;
};

template <typename T, typename U, typename IdxT>
__aicore__ inline void RepeatInterleaveSimtImpl<T, U, IdxT>::Init(GM_ADDR x, GM_ADDR repeats, GM_ADDR y,
                                                                  GM_ADDR workspace)
{
    xGm_.SetGlobalBuffer((__gm__ T*)x);
    repeatsGm_.SetGlobalBuffer((__gm__ U*)repeats);
    // 分核在 tiling 中完成(former/tail); outBase_ 作为主拷贝 coreOffset 直传 VF(循环起点烘焙),
    // y 基址不再烘焙核偏移, VF 内全局编号直写
    uint32_t coreIdx = static_cast<uint32_t>(GetBlockIdx());
    outBase_ = static_cast<IdxT>(coreIdx) * static_cast<IdxT>(tilingData_.formerCoreOutNum);
    yGm_.SetGlobalBuffer((__gm__ T*)y);

    __gm__ uint8_t* userWs = (__gm__ uint8_t*)workspace;
    prefixAddr_ = reinterpret_cast<__gm__ uint32_t*>(userWs + tilingData_.prefixOffset);
    srcRowTabAddr_ = reinterpret_cast<__gm__ int32_t*>(userWs + tilingData_.srcRowTabOffset);

    rank_ = tilingData_.rank;
    axis_ = tilingData_.axis;

    // tiling 预计算 strides 装入 UB: outStrides(输出步长)与快除参数 outMagic/outShift 三表分立
    // (魔数经 GetUintDivMagicAndShift 每核标量计算一次, 仅 k+1<rank 参与除法; UDivT 无符号域,
    // 坐标分解被除数恒非负)
    using UDivT = SimtUDivT<IdxT>;
    pipe_.InitBuffer(outStrideBuf_, SIMT_MAX_DIM_NUM * static_cast<uint32_t>(sizeof(IdxT)));
    pipe_.InitBuffer(outMagicBuf_, SIMT_MAX_DIM_NUM * static_cast<uint32_t>(sizeof(IdxT)));
    pipe_.InitBuffer(outShiftBuf_, SIMT_MAX_DIM_NUM * static_cast<uint32_t>(sizeof(IdxT)));
    pipe_.InitBuffer(xStrideBuf_, SIMT_MAX_DIM_NUM * static_cast<uint32_t>(sizeof(IdxT)));
    LocalTensor<UDivT> outStrideLocal = outStrideBuf_.Get<UDivT>();
    LocalTensor<UDivT> outMagicLocal = outMagicBuf_.Get<UDivT>();
    LocalTensor<UDivT> outShiftLocal = outShiftBuf_.Get<UDivT>();
    LocalTensor<UDivT> xStrideLocal = xStrideBuf_.Get<UDivT>();
    for (uint32_t k = 0; k < SIMT_MAX_DIM_NUM; k++) {
        outStrideLocal(k) = static_cast<UDivT>(tilingData_.outStrides[k]);
        xStrideLocal(k) = static_cast<UDivT>(tilingData_.xStrides[k]);
    }
    for (uint32_t k = 0; k + 1 < rank_; k++) {
        // LocalTensor operator() 返回代理类型无法直接绑 T&, 经局部变量中转(gather 同款模式)
        UDivT magic = 0;
        UDivT shift = 0;
        GetUintDivMagicAndShift(magic, shift, static_cast<UDivT>(tilingData_.outStrides[k]));
        outMagicLocal(k) = magic;
        outShiftLocal(k) = shift;
    }
    if (tilingData_.repeatAxisSize == 1) {
        // M==1 广播: repeat 轴源行恒 0, xStrides[axis] 置零使广播主拷贝轴维贡献恒 0(免表免谓词)
        xStrideLocal(tilingData_.axis) = 0;
    }
    DataSyncBarrier<MemDsbT::UB>();
    outStridesUb_ = (__ubuf__ UDivT*)(outStrideLocal.GetPhyAddr());
    outMagicUb_ = (__ubuf__ UDivT*)(outMagicLocal.GetPhyAddr());
    outShiftUb_ = (__ubuf__ UDivT*)(outShiftLocal.GetPhyAddr());
    xStridesUb_ = (__ubuf__ UDivT*)(xStrideLocal.GetPhyAddr());

    if (tilingData_.repeatAxisSize == 1) {
        // M==1 广播退化: 无前缀和/srcRowTab 机制, 不初始化任何 prefix 相位缓冲
        return;
    }
    // 连续段批量主拷贝识别(仅依赖 tiling 下发的 strides/维数, 无新 tiling 字段)
    CalcContigSegCopyInfo();
    // 前缀和引擎按 PrefixEngine() 裁决分配相位缓冲(workspace 恒全布局, 三引擎任意形状可用)
    uint32_t prefixEngine = PrefixEngine();
    if (prefixEngine == 0) {
        // 引擎0 warp-scan: prefix 冗余驻留 UB(prefix M+1 项 + groupSums W 项, W = threadNum/32 <= 64)
        uint32_t warpNum = (tilingData_.threadNum + SIMT_WARP_SIZE - 1) / SIMT_WARP_SIZE;
        uint32_t bufItems = tilingData_.ubPrefixN + warpNum;
        pipe_.InitBuffer(prefixUbBuf_, bufItems * sizeof(uint32_t));
        LocalTensor<uint32_t> ubLocal = prefixUbBuf_.Get<uint32_t>();
        prefixUbAddr_ = (__ubuf__ uint32_t*)(ubLocal.GetPhyAddr());
        groupSumsAddr_ = prefixUbAddr_ + tilingData_.ubPrefixN;
    } else if (prefixEngine == 1) {
        // 引擎1 SIMD-UB: repeats DMA 双缓冲 + 矩阵扫描转置暂存, inclusive 原位驻留
        uint32_t m = tilingData_.repeatAxisSize;
        pipe_.InitBuffer(repeatsUbQue_, static_cast<uint32_t>(CUMSUM_BUFFER), m * sizeof(int32_t));
        pipe_.InitBuffer(scanTmpBuf_, m * sizeof(int32_t));
    } else {
        // 引擎2 SIMD-GM: SIMD 前缀和相位缓冲(repeats 双缓冲 + VECOUT tile + coreSum 暂存)
        cumSum_.Init((__gm__ U*)(repeatsGm_.GetPhyAddr()), reinterpret_cast<__gm__ int32_t*>(prefixAddr_),
                     reinterpret_cast<__gm__ int32_t*>(userWs + tilingData_.coreSumOffset));
    }
}

/*!
 * \brief 连续段批量主拷贝识别: repeat 轴之后找最长的"输入视图按行主序连续"的后缀维, 该后缀构成
 *        一个连续段(段内源地址逐元素 +1, 主拷贝可按段批量宽拷)。主拷贝对每段起始输出下标做
 *        一次元素坐标分解(含 repeat 轴查 srcRowTab), 段内元素地址天然 +1 不再重算;
 *        无连续段或段长不足 SIMT_CONTIG_SEG_MIN_BYTES 时保持逐元素表版。
 *        例: 视图 [a,b,C] strides [B*C, C, 1]、axis=0 → 段长 b*C。
 */
template <typename T, typename U, typename IdxT>
__aicore__ inline void RepeatInterleaveSimtImpl<T, U, IdxT>::CalcContigSegCopyInfo()
{
    uint32_t rank = tilingData_.rank;
    uint32_t axis = tilingData_.axis;
    uint32_t segStartDim = rank; // 连续段起始维; 初值 rank 表示无连续段
    int64_t segElemNum = 1;      // 连续段元素数 = 段内各维大小之积(循环退出时的稠密步长)
    // 只需考察 repeat 轴之后的维度: repeat 轴在段外(段内不做重复展开, 段内源地址恒 +1)
    for (int32_t dim = static_cast<int32_t>(rank) - 1; dim > static_cast<int32_t>(axis); dim--) {
        // 输出第 dim 维大小(非 repeat 轴维与输入同维; 行主序 strides 相邻比即维长)
        int64_t dimSize = tilingData_.outStrides[dim - 1] / tilingData_.outStrides[dim];
        if (dimSize == 1) { // 大小为 1 的维恒连续, 不影响段长
            segStartDim = static_cast<uint32_t>(dim);
            continue;
        }
        if (tilingData_.xStrides[dim] != segElemNum) {
            break; // 该维源地址不连续, 连续段从下一维开始
        }
        segElemNum *= dimSize;
        segStartDim = static_cast<uint32_t>(dim);
    }
    if (segStartDim >= rank || segElemNum * static_cast<int64_t>(sizeof(T)) < SIMT_CONTIG_SEG_MIN_BYTES) {
        return; // 无连续段或段太短: 保持逐元素主拷贝
    }
    contigSegElemNum_ = static_cast<SimtUDivT<IdxT>>(segElemNum);
    GetUintDivMagicAndShift(contigSegMagic_, contigSegShift_, contigSegElemNum_);
}

template <typename T, typename U, typename IdxT>
__aicore__ inline void RepeatInterleaveSimtImpl<T, U, IdxT>::ScanSmallMSimd()
{
    // 引擎1(SIMD-UB)扫描: repeats DMA 进 UB 队列(EnQue/DeQue 建 MTE2→V 事件序) → MatrixScanVf
    // 原位包容式矩阵双扫描(引擎与 SIMD-GM 相位同源, scanTmpBuf_ 作转置暂存) → inclusive prefix
    // 驻留队列缓冲。PrefixEngine 门控保证 U == int32 与 R ≤ INT32_MAX;
    // 缓冲不再 FreeTensor, inclPrefixUb_ 原位接管(该队列无后续分配, 内存整相位有效)
    uint32_t m = tilingData_.repeatAxisSize;
    DataCopyPadExtParams<int32_t> padParams;
    padParams.isPad = false;
    padParams.leftPadding = 0;
    padParams.rightPadding = 0;
    padParams.paddingValue = 0;
    DataCopyExtParams inParams;
    inParams.blockCount = 1;
    inParams.blockLen = m * sizeof(int32_t);
    inParams.srcStride = 0;
    inParams.dstStride = 0;

    GlobalTensor<int32_t> repeatsGm32;
    repeatsGm32.SetGlobalBuffer((__gm__ int32_t*)(repeatsGm_.GetPhyAddr()));
    LocalTensor<int32_t> repeatsLocal = repeatsUbQue_.AllocTensor<int32_t>();
    DataCopyPad(repeatsLocal, repeatsGm32, inParams, padParams);
    repeatsUbQue_.EnQue(repeatsLocal);
    repeatsLocal = repeatsUbQue_.DeQue<int32_t>();
    // 原位扫描免独立 prefix 缓冲; 独头哨兵由展开侧 i==0 分支替代(免 PR 的前置零块)
    MatrixScanVf((__ubuf__ int32_t*)(repeatsLocal.GetPhyAddr()),
                 (__ubuf__ int32_t*)(scanTmpBuf_.Get<int32_t>().GetPhyAddr()), m);
    inclPrefixUb_ = (__ubuf__ int32_t*)(repeatsLocal.GetPhyAddr());
    DataSyncBarrier<MemDsbT::UB>(); // SIMD VF 落 UB 后再交 SIMT 展开 VF
}

template <typename T, typename U, typename IdxT>
__aicore__ inline void RepeatInterleaveSimtImpl<T, U, IdxT>::Process()
{
    if (GetBlockIdx() >= GetBlockNum()) {
        return;
    }
    uint32_t coreIdx = static_cast<uint32_t>(GetBlockIdx());
    uint32_t coreNum = tilingData_.usedCoreNum;
    uint32_t repeatAxisSize = tilingData_.repeatAxisSize;
    uint32_t totalRepeatSum = tilingData_.totalRepeatSum;
    uint32_t isRepeatScalar = tilingData_.isRepeatScalar;
    __gm__ U* repeatsAddr = (__gm__ U*)(repeatsGm_.GetPhyAddr()); // 小M快速路径直读 repeats

    if (repeatAxisSize != 1) {
        uint32_t prefixEngine = PrefixEngine();
        if (prefixEngine == 0) {
            // 引擎0 SIMT warp-scan: 核内层级 warp-scans 扫描 + srcRowTab 展开单 VF 融合(3 次
            // syncthreads); 线程数按 M warp 对齐缩放(每线程 1 元素), 消除空转线程
            uint32_t scanThreads = SimtAlignWarp(repeatAxisSize);
            asc_vf_call<RepeatInterleaveSmallMPrefixExpand<U>>(
                dim3(scanThreads), repeatsAddr, srcRowTabAddr_, prefixUbAddr_, groupSumsAddr_, coreIdx, coreNum,
                scanThreads, repeatAxisSize, totalRepeatSum, isRepeatScalar);
        } else if (prefixEngine == 1) {
            // 引擎1 SIMD-UB(每核冗余, PR #10057 isCumSumInUb 同款): DMA repeats 进 UB → 一次性
            // 矩阵双扫描(inclusive 原位驻留) → UB 版 srcRowTab 展开; 核间零依赖, 仅展开后一次 SyncAll
            ScanSmallMSimd();
            uint32_t expandThreads = SimtAlignWarp(repeatAxisSize);
            asc_vf_call<RepeatInterleaveExpandSrcRowTabUb>(dim3(expandThreads), inclPrefixUb_, srcRowTabAddr_, coreIdx,
                                                           coreNum, expandThreads, repeatAxisSize, totalRepeatSum);
        } else {
            // 引擎2 SIMD-GM(大M默认, 兜底): SIMD 前缀和相位(DMA 批量读 + 矩阵双扫描 + 两遍式核间
            // 合并, 产出 prefix[M+1] 驻 GM), 内部 SyncAll 仅扫描核数>1 时发生, 全员核到达
            cumSum_.Compute();
            SyncAll();
            // 阶段4: 按行粒度展开 srcRowTab (区间 [prefix[i], prefix[i+1]) 填 i); 发牌总量 = M 行, 线程数按 M 封顶缩放
            uint32_t expandThreads = SimtAlignWarp(repeatAxisSize < SIMT_THREAD_NUM_MAX ? repeatAxisSize :
                                                                                          SIMT_THREAD_NUM_MAX);
            asc_vf_call<RepeatInterleaveFillSrcRowTab>(dim3(expandThreads), prefixAddr_, srcRowTabAddr_, coreIdx,
                                                       coreNum, expandThreads, repeatAxisSize, totalRepeatSum);
        }
        SyncAll();
    }
    // M==1 广播退化路径: prefix 恒 [0,R]/全部输出行源行恒 0, 跳过前缀和与 srcRowTab 全部机制直落主拷贝,
    // 核间零依赖免 SyncAll; 启动入口分流至无表广播特化(Init 将 xStrides[axis] 置零, 轴维贡献恒 0)
    IdxT coreOutNum = (coreIdx == coreNum - 1) ? static_cast<IdxT>(tilingData_.tailCoreOutNum) :
                                                 static_cast<IdxT>(tilingData_.formerCoreOutNum);
    if (coreOutNum > 0) {
        // 主拷贝线程数按本核输出量缩放(warp 对齐, 封顶 2048); axisOne/bound 分档经统一启动入口分发
        IdxT cap = static_cast<IdxT>(SIMT_THREAD_NUM_MAX);
        uint32_t copyThreads = SimtAlignWarp(static_cast<uint32_t>(coreOutNum < cap ? coreOutNum : cap));
        __gm__ T* xAddr = (__gm__ T*)(xGm_.GetPhyAddr());
        __gm__ T* yAddr = (__gm__ T*)(yGm_.GetPhyAddr());
        RepeatInterleaveLaunchCopyMain<T, IdxT>(
            repeatAxisSize == 1, copyThreads, xAddr, srcRowTabAddr_, yAddr, outStridesUb_, outMagicUb_, outShiftUb_,
            xStridesUb_, static_cast<SimtUDivT<IdxT>>(outBase_), static_cast<SimtUDivT<IdxT>>(outBase_ + coreOutNum),
            rank_, axis_, contigSegElemNum_, contigSegMagic_, contigSegShift_);
    }
}
} // namespace RepeatInterleave

#endif // REPEAT_INTERLEAVE_SIMT_H
