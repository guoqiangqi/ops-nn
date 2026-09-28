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
 *        预计算驻 UB, 全程无符号域); coreOffset 烘焙进循环起点(全局编号直用)。
 *        主拷贝为单一通用 VF: rank/axis/M==1 全运行时(广播退化以 axisOne 三元承接), 无组合特化。
 *        路由: M == 1 走广播退化路径(prefix 恒 [0,R] 源行恒 0, 免前缀和/srcRowTab/全部
 *        SyncAll, 直落主拷贝); M > 1 前缀和恒 SIMD 矩阵扫描(实测优于 SIMT warp-scan, 后者已退役),
 *        按 M×dtype < 16KB 路由(PR #10057 同款门槛): SIMD-UB(每核冗余一次性原位扫描, prefix 驻 UB)
 *        / SIMD-GM(多核分片 + 两遍式核间合并, 任意 M/int64 兜底); 两版下游共用 srcRowTab 物化
 *        + gather 拷贝; prefixTileNum 恒下发, workspace 恒全布局。
 *        线程: expand 按 M warp 对齐封顶 2048, copy 按本核 coreOutNum 自适应。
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

constexpr uint32_t SIMT_THREAD_NUM_MAX = 2048;
constexpr uint32_t SIMT_MAX_DIM_NUM = 4;
constexpr uint32_t SIMT_WARP_SIZE = 32;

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
 * \brief SIMD-UB 前缀和版的 srcRowTab 展开: 与 FillSrcRowTab 同构, 仅 prefix 源换 UB 且为
 *        包容式 —— 行 i 区间 = [i==0 ? 0 : incl[i-1], incl[i]), 免哨兵块换算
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
 * \brief 阶段5: 主拷贝(通用版: rank/axis/M==1 全部运行时)。coreOffset 烘焙进循环起点(gather 模式),
 *        全局编号 out 直用于坐标分解(魔数除法 Simt::UintDiv 替代硬件整除, 魔数每核标量预计算驻 UB)
 *        与写出。每元素三步:
 *        ① 行主序坐标分解: 前 rank-1 维逐维 rem/stride 得 dimIdx(魔数快除), 末维 rem 即坐标(免除法);
 *        ② repeat 轴坐标查 srcRowTab 换源行, 非 repeat 轴坐标输出=输入直用;
 *        ③ stride 点积得源偏移, yGm[out] = xGm[srcOffset]。
 *        M==1 广播退化: 源行恒 0, axisOne 运行时参数三元短路保证 srcRowTab(未物化)不被读取。
 *        IdxT: tiling 按输出元素总数/x 视图跨度是否 ≤ INT32_MAX 选 int32(key 301)/int64(key 302)
 * \param outStrides 输出各维步长表(UB, 无符号域 UDivT, 分解全程)
 * \param outMagic/outShift 魔数除法参数表(UB), 由 outStrides[k] 经 GetUintDivMagicAndShift
 *        每核标量预计算一次; Simt::UintDiv = umulhi+add+shift 替代硬件整除
 */
template <typename T, typename IdxT>
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_THREAD_NUM_MAX) inline void RepeatInterleaveSimtCopyMain(
    __gm__ T* xGm, __gm__ int32_t* srcRowTab, __gm__ T* yGm, __ubuf__ SimtUDivT<IdxT>* outStrides,
    __ubuf__ SimtUDivT<IdxT>* outMagic, __ubuf__ SimtUDivT<IdxT>* outShift, __ubuf__ SimtUDivT<IdxT>* xStrides,
    SimtUDivT<IdxT> coreOffset, SimtUDivT<IdxT> outEnd, uint32_t rank, uint32_t axis, uint32_t axisOne)
{
    using UDivT = SimtUDivT<IdxT>;
    for (UDivT out = coreOffset + threadIdx.x; out < outEnd; out += blockDim.x) {
        UDivT rem = out;
        UDivT srcOffset = 0;
        for (uint32_t k = 0; k + 1 < rank; k++) {
            UDivT dimIdx = Simt::UintDiv(rem, outMagic[k], outShift[k]);
            rem -= dimIdx * outStrides[k];
            if (k == axis) {
                // repeat 轴查表换源行; M==1 广播源行恒 0, 三元短路免读未物化的 srcRowTab
                srcOffset += (axisOne != 0 ? 0 : static_cast<UDivT>(srcRowTab[dimIdx])) * xStrides[k];
            } else {
                srcOffset += dimIdx * xStrides[k];
            }
        }
        if (rank - 1 == axis) {
            srcOffset += (axisOne != 0 ? 0 : static_cast<UDivT>(srcRowTab[rem])) * xStrides[rank - 1];
        } else {
            srcOffset += rem * xStrides[rank - 1];
        }
        yGm[out] = xGm[srcOffset];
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
    __aicore__ inline void ScanSmallMSimd();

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
    // SIMD-UB 前缀和版: repeats DMA 双缓冲队列 + 矩阵扫描转置暂存,
    // 扫描后 inclusive prefix 原位驻留 repeats 队列缓冲(inclPrefixUb_ 指向它)
    TQue<QuePosition::VECIN, CUMSUM_BUFFER> repeatsUbQue_;
    TBuf<TPosition::VECCALC> scanTmpBuf_;
    __ubuf__ int32_t* inclPrefixUb_ = nullptr;
    IdxT outBase_ = 0;
    uint32_t rank_ = 0;
    uint32_t axis_ = 0;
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
    DataSyncBarrier<MemDsbT::UB>();
    outStridesUb_ = (__ubuf__ UDivT*)(outStrideLocal.GetPhyAddr());
    outMagicUb_ = (__ubuf__ UDivT*)(outMagicLocal.GetPhyAddr());
    outShiftUb_ = (__ubuf__ UDivT*)(outShiftLocal.GetPhyAddr());
    xStridesUb_ = (__ubuf__ UDivT*)(xStrideLocal.GetPhyAddr());

    if (tilingData_.repeatAxisSize == 1) {
        // M==1 广播退化: 无前缀和/srcRowTab 机制, 不初始化任何 prefix 相位缓冲
        return;
    }
    // 前缀和相位缓冲按路由分配(workspace 恒全布局, 两版任意形状可用)
    if (tilingData_.prefixInUb != 0) {
        // SIMD-UB 版: repeats DMA 双缓冲 + 矩阵扫描转置暂存, inclusive 原位驻留
        uint32_t m = tilingData_.repeatAxisSize;
        pipe_.InitBuffer(repeatsUbQue_, static_cast<uint32_t>(CUMSUM_BUFFER), m * sizeof(int32_t));
        pipe_.InitBuffer(scanTmpBuf_, m * sizeof(int32_t));
    } else {
        // SIMD-GM 版: 前缀和相位缓冲(repeats 双缓冲 + VECOUT tile + coreSum 暂存)
        cumSum_.Init((__gm__ U*)(repeatsGm_.GetPhyAddr()), reinterpret_cast<__gm__ int32_t*>(prefixAddr_),
                     reinterpret_cast<__gm__ int32_t*>(userWs + tilingData_.coreSumOffset));
    }
}

template <typename T, typename U, typename IdxT>
__aicore__ inline void RepeatInterleaveSimtImpl<T, U, IdxT>::ScanSmallMSimd()
{
    // SIMD-UB 版扫描: repeats DMA 进 UB 队列(EnQue/DeQue 建 MTE2→V 事件序) → MatrixScanVf
    // 原位包容式矩阵双扫描(引擎与 SIMD-GM 版同源, scanTmpBuf_ 作转置暂存) → inclusive prefix
    // 驻留队列缓冲。tiling 路由门控保证 U == int32(R ≤ INT32_MAX 由 DoSimtOpTiling 全局强制);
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

    if (repeatAxisSize != 1) {
        // 前缀和恒 SIMD 矩阵扫描(实测优于 SIMT warp-scan, 后者已退役), 按 M×dtype<16KB 路由两版;
        // 展开线程数按 M warp 对齐封顶 2048(发牌总量 = M 行)
        uint32_t expandThreads = SimtAlignWarp(repeatAxisSize < SIMT_THREAD_NUM_MAX ? repeatAxisSize :
                                                                                      SIMT_THREAD_NUM_MAX);
        if (tilingData_.prefixInUb != 0) {
            // SIMD-UB 版(每核冗余, PR #10057 isCumSumInUb 同款): DMA repeats 进 UB → 一次性矩阵
            // 双扫描(inclusive 原位驻留) → UB 版 srcRowTab 展开; 核间零依赖, 仅展开后一次 SyncAll
            ScanSmallMSimd();
            asc_vf_call<RepeatInterleaveExpandSrcRowTabUb>(dim3(expandThreads), inclPrefixUb_, srcRowTabAddr_, coreIdx,
                                                           coreNum, expandThreads, repeatAxisSize, totalRepeatSum);
        } else {
            // SIMD-GM 版(大M/int64 兜底): 多核分片矩阵双扫描 + 两遍式核间合并(产出 prefix[M+1] 驻 GM),
            // 内部 SyncAll 仅扫描核数>1 时发生, 全员核到达
            cumSum_.Compute();
            SyncAll();
            // 阶段4: 按行粒度展开 srcRowTab (区间 [prefix[i], prefix[i+1]) 填 i)
            asc_vf_call<RepeatInterleaveFillSrcRowTab>(dim3(expandThreads), prefixAddr_, srcRowTabAddr_, coreIdx,
                                                       coreNum, expandThreads, repeatAxisSize, totalRepeatSum);
        }
        SyncAll();
    }
    // M==1 广播退化路径: prefix 恒 [0,R]/全部输出行源行恒 0, 跳过前缀和与 srcRowTab 全部机制直落主拷贝,
    // 核间零依赖免 SyncAll; 主拷贝内 axisOne 运行时参数三元短路, srcRowTab(未物化)不被读取
    IdxT coreOutNum = (coreIdx == coreNum - 1) ? static_cast<IdxT>(tilingData_.tailCoreOutNum) :
                                                 static_cast<IdxT>(tilingData_.formerCoreOutNum);
    if (coreOutNum > 0) {
        // 主拷贝线程数按本核输出量缩放(warp 对齐, 封顶 2048)
        IdxT cap = static_cast<IdxT>(SIMT_THREAD_NUM_MAX);
        uint32_t copyThreads = SimtAlignWarp(static_cast<uint32_t>(coreOutNum < cap ? coreOutNum : cap));
        __gm__ T* xAddr = (__gm__ T*)(xGm_.GetPhyAddr());
        __gm__ T* yAddr = (__gm__ T*)(yGm_.GetPhyAddr());
        asc_vf_call<RepeatInterleaveSimtCopyMain<T, IdxT>>(
            dim3(copyThreads), xAddr, srcRowTabAddr_, yAddr, outStridesUb_, outMagicUb_, outShiftUb_, xStridesUb_,
            static_cast<SimtUDivT<IdxT>>(outBase_), static_cast<SimtUDivT<IdxT>>(outBase_ + coreOutNum), rank_, axis_,
            repeatAxisSize == 1);
    }
}
} // namespace RepeatInterleave

#endif // REPEAT_INTERLEAVE_SIMT_H
