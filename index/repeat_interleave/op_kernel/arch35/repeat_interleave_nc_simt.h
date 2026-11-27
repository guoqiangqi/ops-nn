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
 * \file repeat_interleave_nc_simt.h
 * \brief RepeatInterleave SIMT kernel: 支持 rank≤4/任意 axis/任意非零 strides 的非连续视图输入。
 *        无状态逐元素映射: 输出全局下标 -> 行主序坐标分解(魔数除法, 无符号域) -> repeat 轴换源行
 *        -> stride 点积。Process 两个入口: 标量 repeats 无前缀和无表, 源行 = 输出行 ÷ r0 现算
 *        (魔数除法, M==1 广播商恒 0 无特判), 直落主拷贝免同步; tensor repeats 走前缀和 + srcRowTab
 *        查表(展开区间 [prefix[i], prefix[i+1]), 末行以 totalRepeatSum 收尾)。
 *        tiling key = 宽度(bit0: 301/303=int32, 302/304=int64) × 路由(bit1: GM=apt 侧 CumSumExclusive
 *        产出前缀和, UB=本核冗余扫描复用 ComputeSingleLoopPrefixSumVf; 标量归入 UB 档)。宽度与路由
 *        均编译期定型(IdxT/kPrefixInUb), kernel 无运行时宽度/路由分支; 宽度触发条件见 tiling CalcUseInt64。
 */

#ifndef REPEAT_INTERLEAVE_SIMT_H
#define REPEAT_INTERLEAVE_SIMT_H

#include "op_kernel/platform_util.h"
#include "kernel_operator.h"
#include "op_kernel/math_util.h"
#include "simt_api/asc_simt.h"
#include "cum_sum_exclusive.h" // UB 路由扫描复用 ComputeSingleLoopPrefixSumVf

#include <type_traits>

namespace RepeatInterleave {
using namespace AscendC;

// 坐标分解无符号域(被除数/坐标/偏移恒非负, 魔数除法 Simt::UintDiv 仅支持 unsigned)
template <typename IdxT>
using SimtUDivT = typename std::make_unsigned<IdxT>::type;

constexpr uint32_t SIMT_THREAD_NUM_MAX = 2048;
constexpr uint32_t SIMT_MAX_DIM_NUM = 4;

/*!
 * \brief srcRowTab 展开: 每源行 i 把区间 [prefix[i], prefix[i+1]) 内填 i(rep=0 空区间自然跳过)。
 *        末行区间右端取 totalRepeatSum(排他前缀仅存 [0, M-1], 不依赖 prefix[M])。
 *        IdxT = prefix 与行号的统一宽度(key 301/303=int32, 302/304=int64)
 */
template <typename IdxT>
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_THREAD_NUM_MAX) inline void RepeatInterleaveExpandSrcRowTabGm(
    __gm__ IdxT* prefix, __gm__ IdxT* srcRowTab, uint32_t coreIdx, uint32_t coreNum, uint32_t threadNum,
    int64_t repeatAxisSize, int64_t totalRepeatSum)
{
    // 行粒度核间交错认领(发牌式), 展开负载不集中于持块线程
    uint32_t gid = threadIdx.x * coreNum + coreIdx;
    uint32_t stride = coreNum * threadNum;
    for (int64_t i = gid; i < repeatAxisSize; i += stride) {
        int64_t base = static_cast<int64_t>(prefix[i]);
        int64_t end = (i + 1 < repeatAxisSize) ? static_cast<int64_t>(prefix[i + 1]) : totalRepeatSum;
        for (int64_t r = base; r < end; r++) {
            srcRowTab[r] = static_cast<IdxT>(i);
        }
    }
}

/*!
 * \brief UB 路由(小 repeats)的 srcRowTab 展开: prefix 源为 UB 中的包容式前缀 ——
 *        行 i 区间 = [i==0 ? 0 : incl[i-1], incl[i])(末行右端 incl[M-1] 即总和)。
 *        IdxT = 前缀与行号的统一宽度
 */
template <typename IdxT>
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_THREAD_NUM_MAX) inline void RepeatInterleaveExpandSrcRowTabUb(
    __ubuf__ IdxT* inclPrefix, __gm__ IdxT* srcRowTab, uint32_t coreIdx, uint32_t coreNum, uint32_t threadNum,
    int64_t repeatAxisSize)
{
    uint32_t gid = threadIdx.x * coreNum + coreIdx;
    uint32_t stride = coreNum * threadNum;
    for (int64_t i = gid; i < repeatAxisSize; i += stride) {
        int64_t base = (i == 0) ? 0 : static_cast<int64_t>(inclPrefix[i - 1]);
        int64_t end = static_cast<int64_t>(inclPrefix[i]);
        for (int64_t r = base; r < end; r++) {
            srcRowTab[r] = static_cast<IdxT>(i);
        }
    }
}

/*!
 * \brief 主拷贝(tensor/标量两版合一): coreOffset 烘焙进循环起点, 全局编号直用于坐标分解与写出。
 *        每元素三步: 坐标分解(魔数快除) -> repeat 轴换源行(其余轴坐标直用) -> stride 点积。
 *        kScalarRepeat 仅分叉换源行方式: true=标量 repeats, 源行 = 输出行 ÷ r0(魔数除法, 免表免同步,
 *        M==1 广播商恒 0 无特判); false=tensor repeats, 查 srcRowTab(不变量 M>1, 表由展开相位物化)。
 *        两组参数各用一半, 未选分支被 constexpr 丢弃, 实例数/热循环与两 VF 分立时一致。
 * \param outMagic/outShift 坐标分解魔数参数表(UB), 由 outStrides[k] 每核标量预计算一次
 * \param r0Magic/r0Shift kScalarRepeat 时 r0 的魔数除法参数(空输出占位 0 不被使用)
 */
template <typename T, typename IdxT, bool kScalarRepeat, uint32_t kRank>
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_THREAD_NUM_MAX) inline void RepeatInterleaveSimtCopy(
    __gm__ T* xGm, __gm__ IdxT* srcRowTab, __gm__ T* yGm, __ubuf__ SimtUDivT<IdxT>* outStrides,
    __ubuf__ SimtUDivT<IdxT>* outMagic, __ubuf__ SimtUDivT<IdxT>* outShift, __ubuf__ SimtUDivT<IdxT>* xStrides,
    SimtUDivT<IdxT> coreOffset, SimtUDivT<IdxT> outEnd, uint32_t axis, SimtUDivT<IdxT> r0Magic, SimtUDivT<IdxT> r0Shift)
{
    static_assert(kRank >= 1 && kRank <= SIMT_MAX_DIM_NUM, "invalid simt rank");
    using UDivT = SimtUDivT<IdxT>;
    for (UDivT out = coreOffset + threadIdx.x; out < outEnd; out += blockDim.x) {
        UDivT rem = out;
        UDivT srcOffset = 0;
#pragma unroll
        for (uint32_t k = 0; k + 1 < kRank; k++) {
            UDivT dimIdx = Simt::UintDiv(rem, outMagic[k], outShift[k]);
            rem -= dimIdx * outStrides[k];
            if (k == axis) {
                if constexpr (kScalarRepeat) {
                    srcOffset += Simt::UintDiv(dimIdx, r0Magic, r0Shift) * xStrides[k];
                } else {
                    srcOffset += static_cast<UDivT>(srcRowTab[dimIdx]) * xStrides[k];
                }
            } else {
                srcOffset += dimIdx * xStrides[k];
            }
        }
        if (kRank - 1 == axis) {
            if constexpr (kScalarRepeat) {
                srcOffset += Simt::UintDiv(rem, r0Magic, r0Shift) * xStrides[kRank - 1];
            } else {
                srcOffset += static_cast<UDivT>(srcRowTab[rem]) * xStrides[kRank - 1];
            }
        } else {
            srcOffset += rem * xStrides[kRank - 1];
        }
        yGm[out] = xGm[srcOffset];
    }
}

// kPrefixInUb: 编译期路由位(key bit1)——true=UB 档(key 303/304, 本核扫描或标量), false=GM 档(key 301/302,
// apt 侧 CumSumExclusive 已产出前缀和)。标量 repeats 由运行时 isRepeatScalar 再分(scalar 与 tensor-UB 共档)
template <typename T, typename U, typename IdxT, bool kPrefixInUb>
class RepeatInterleaveSimtImpl {
public:
    __aicore__ inline RepeatInterleaveSimtImpl(TPipe& pipe, const RepeatInterleaveTilingKernelDataSimt& tilingData)
        : pipe_(pipe), tilingData_(tilingData){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR repeats, GM_ADDR y, GM_ADDR workspace);
    __aicore__ inline void Process();

private:
    template <typename V>
    __aicore__ inline void ScanPrefixUb();
    __aicore__ inline void ExpandSrcRowTab(uint32_t coreIdx, uint32_t coreNum);
    __aicore__ inline void CopyScalar(uint32_t coreIdx, uint32_t coreNum);
    __aicore__ inline void CopyTable(uint32_t coreIdx, uint32_t coreNum);
    template <bool kScalarRepeat, uint32_t kRank>
    __aicore__ inline void LaunchCopy(__gm__ IdxT* srcRowTab, SimtUDivT<IdxT> coreOffset, SimtUDivT<IdxT> outEnd,
                                      SimtUDivT<IdxT> r0Magic, SimtUDivT<IdxT> r0Shift, uint32_t copyThreads);
    template <bool kScalarRepeat>
    __aicore__ inline void DispatchCopy(__gm__ IdxT* srcRowTab, SimtUDivT<IdxT> coreOffset, SimtUDivT<IdxT> outEnd,
                                        SimtUDivT<IdxT> r0Magic, SimtUDivT<IdxT> r0Shift, uint32_t copyThreads);

private:
    TPipe& pipe_;
    TBuf<TPosition::VECCALC> outStrideBuf_;
    TBuf<TPosition::VECCALC> outMagicBuf_;
    TBuf<TPosition::VECCALC> outShiftBuf_;
    TBuf<TPosition::VECCALC> xStrideBuf_;
    TBuf<TPosition::VECCALC> repeatsUbBuf_;
    TBuf<TPosition::VECCALC> scanTmpUbBuf_;
    TBuf<TPosition::VECCALC> prefixUbBuf_; // U≠V(cast)时独立前缀缓冲
    AscendC::GlobalTensor<T> xGm_;
    AscendC::GlobalTensor<U> repeatsGm_;
    AscendC::GlobalTensor<T> yGm_; // 基址无偏移, 主拷贝以全局编号直写
    const RepeatInterleaveTilingKernelDataSimt& tilingData_;
    __gm__ uint32_t* prefixAddr_ = nullptr; // GM 路由: CumSumExclusive 产出
    __gm__ int32_t* srcRowTabAddr_ = nullptr;
    __ubuf__ uint8_t* inclPrefixUb_ = nullptr; // UB 路由: 本核包容式前缀(原位驻留, int32/int64)
    __ubuf__ SimtUDivT<IdxT>* outStridesUb_ = nullptr;
    __ubuf__ SimtUDivT<IdxT>* outMagicUb_ = nullptr;
    __ubuf__ SimtUDivT<IdxT>* outShiftUb_ = nullptr;
    __ubuf__ SimtUDivT<IdxT>* xStridesUb_ = nullptr;
    IdxT outBase_ = 0;
    int64_t formerCoreOutNum_ = 0;
    int64_t tailCoreOutNum_ = 0;
    int64_t r0_ = 0;
    uint32_t rank_ = 0;
    uint32_t axis_ = 0;
};

template <typename T, typename U, typename IdxT, bool kPrefixInUb>
__aicore__ inline void RepeatInterleaveSimtImpl<T, U, IdxT, kPrefixInUb>::Init(GM_ADDR x, GM_ADDR repeats, GM_ADDR y,
                                                                               GM_ADDR workspace)
{
    xGm_.SetGlobalBuffer((__gm__ T*)x);
    repeatsGm_.SetGlobalBuffer((__gm__ U*)repeats);
    // 切核参数与标量 r0 由已下发字段在核内推导: former/tail 只依赖 totalOutSize/usedCoreNum,
    // 标量 r0 = R / M; 均每核算一次, 免占 tiling data
    int64_t usedCoreNum = tilingData_.usedCoreNum > 0 ? tilingData_.usedCoreNum : 1;
    formerCoreOutNum_ = (tilingData_.totalOutSize + usedCoreNum - 1) / usedCoreNum;
    tailCoreOutNum_ = tilingData_.totalOutSize - formerCoreOutNum_ * (usedCoreNum - 1);
    if (tilingData_.isRepeatScalar != 0 && tilingData_.repeatAxisSize > 0) {
        r0_ = tilingData_.totalRepeatSum / tilingData_.repeatAxisSize;
    }
    // outBase_ 作主拷贝 coreOffset 直传 VF, y 基址不烘焙核偏移
    uint32_t coreIdx = static_cast<uint32_t>(GetBlockIdx());
    outBase_ = static_cast<IdxT>(coreIdx) * static_cast<IdxT>(formerCoreOutNum_);
    yGm_.SetGlobalBuffer((__gm__ T*)y);

    // 前缀和区固定在 workspace 偏移 0(CumSumExclusive 约定), srcRowTab 紧随其后
    __gm__ uint8_t* userWs = (__gm__ uint8_t*)workspace;
    prefixAddr_ = reinterpret_cast<__gm__ uint32_t*>(userWs);
    srcRowTabAddr_ = reinterpret_cast<__gm__ int32_t*>(userWs + tilingData_.srcRowTabOffset);

    rank_ = tilingData_.rank;
    axis_ = tilingData_.axis;

    // strides 与魔数快除参数装入 UB(仅 k+1<rank 参与除法)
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
        // LocalTensor operator() 返回代理类型无法直接绑 T&, 经局部变量中转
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

    if constexpr (kPrefixInUb) {
        // UB 路由(小 repeats): repeats 源 + 扫描暂存按统一宽度 V=IdxT 分配; U≠V(int32→int64 cast)另有前缀缓冲。
        // 标量 repeats 同档但无扫描, 免分配(M 无 8K 上限, 不可按 M 分配)
        if (tilingData_.isRepeatScalar == 0) {
            uint32_t m = static_cast<uint32_t>(tilingData_.repeatAxisSize);
            constexpr uint32_t vBytes = static_cast<uint32_t>(sizeof(IdxT));
            uint32_t uBytes = static_cast<uint32_t>(sizeof(U));
            pipe_.InitBuffer(repeatsUbBuf_, Ops::Base::CeilAlign(m * uBytes, static_cast<uint32_t>(32)) + 32);
            pipe_.InitBuffer(scanTmpUbBuf_, Ops::Base::CeilAlign(m * vBytes, static_cast<uint32_t>(32)) + 32);
            if constexpr (!std::is_same_v<U, int64_t> && sizeof(IdxT) == 8) { // cast 场景(U=int32, V=int64)
                pipe_.InitBuffer(prefixUbBuf_, Ops::Base::CeilAlign(m * vBytes, static_cast<uint32_t>(32)) + 32);
            }
        }
    }
}

template <typename T, typename U, typename IdxT, bool kPrefixInUb>
template <typename V>
__aicore__ inline void RepeatInterleaveSimtImpl<T, U, IdxT, kPrefixInUb>::ScanPrefixUb()
{
    // UB 路由(小 repeats): DMA 进 UB -> 复用 cumsum 的 ComputeSingleLoopPrefixSumVf 原位矩阵双扫描
    // -> 本核包容式前缀驻留 UB, 核间零依赖。
    // U==V: 原位扫描 repeats 缓冲; U≠V(int32→int64 cast): 先扩宽到独立前缀缓冲再原位扫描
    uint32_t srcRowNum = static_cast<uint32_t>(tilingData_.repeatAxisSize); // 源行数 M(= repeats 元素个数)
    DataCopyPadExtParams<U> padParams;
    padParams.isPad = false;
    padParams.leftPadding = 0;
    padParams.rightPadding = 0;
    padParams.paddingValue = 0;
    DataCopyExtParams inParams;
    inParams.blockCount = 1;
    inParams.blockLen = srcRowNum * static_cast<uint32_t>(sizeof(U));
    inParams.srcStride = 0;
    inParams.dstStride = 0;

    LocalTensor<U> repeatsLocal = repeatsUbBuf_.Get<U>();
    DataCopyPad(repeatsLocal, repeatsGm_, inParams, padParams);
    auto vWaitMTEEventID = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
    SetFlag<HardEvent::MTE2_V>(vWaitMTEEventID);
    WaitFlag<HardEvent::MTE2_V>(vWaitMTEEventID);

    auto repeatsAddr = (__ubuf__ U*)repeatsLocal.GetPhyAddr();
    __ubuf__ V* prefixAddr = nullptr;
    if constexpr (std::is_same_v<U, V>) {
        prefixAddr = reinterpret_cast<__ubuf__ V*>(repeatsAddr);
    } else {
        prefixAddr = (__ubuf__ V*)prefixUbBuf_.Get<V>().GetPhyAddr();
    }
    auto tmpAddr = (__ubuf__ V*)scanTmpUbBuf_.Get<V>().GetPhyAddr();

    // 矩阵双扫描布局: M 个源行数排成 rows×cols 矩阵(rows=VF 通道数)。colScanCnt=cols: 列扫逐列部分和的
    // 趟数; rowScanTileCnt/tailCnt: 行扫按 vfLen 列分块传播进位的整块数与尾列数(整除时并入末块);
    // widenLoopCnt: U≠V 扩宽搬运按 64 位通道的批数。命名对应上游 VF 签名的 size0/size1/tailSize1/loopB64
    uint32_t vfLen = Ops::Base::GetVRegSize() / sizeof(int32_t);
    uint32_t vfLenB64 = Ops::Base::GetVRegSize() / sizeof(int64_t);
    uint32_t rows = vfLen;
    uint32_t cols = (srcRowNum + vfLen - 1) / vfLen;
    uint32_t widenLoopCnt = (srcRowNum + vfLenB64 - 1) / vfLenB64;
    uint16_t colScanCnt = static_cast<uint16_t>(cols);
    uint16_t rowScanTileCnt = static_cast<uint16_t>(cols / vfLen);
    uint16_t rowScanTailCnt = static_cast<uint16_t>(cols - rowScanTileCnt * vfLen);
    if (rowScanTailCnt == 0) {
        rowScanTileCnt--;
        rowScanTailCnt = static_cast<uint16_t>(vfLen);
    }
    ComputeSingleLoopPrefixSumVf<U, V>(repeatsAddr, prefixAddr, tmpAddr, vfLen, rows, cols, colScanCnt, rowScanTileCnt,
                                       rowScanTailCnt, vfLenB64, static_cast<uint16_t>(widenLoopCnt));
    inclPrefixUb_ = reinterpret_cast<__ubuf__ uint8_t*>(prefixAddr);
    DataSyncBarrier<MemDsbT::UB>(); // SIMD 扫描落 UB 后再交 SIMT 展开 VF
}

template <typename T, typename U, typename IdxT, bool kPrefixInUb>
__aicore__ inline void RepeatInterleaveSimtImpl<T, U, IdxT, kPrefixInUb>::ExpandSrcRowTab(uint32_t coreIdx,
                                                                                          uint32_t coreNum)
{
    // tensor repeats 前缀和 + srcRowTab 展开(不变量: M>1)。
    // GM 档前缀和已由 apt 侧 CumSumExclusive 产出排他前缀并 SyncAll, 仅展开;
    // UB 档本核冗余扫描(核间零依赖)。仅主拷贝核参与(前缀和相位多出的扫描核空转, 在尾部 SyncAll 汇合)
    int64_t repeatAxisSize = tilingData_.repeatAxisSize;
    int64_t totalRepeatSum = tilingData_.totalRepeatSum;
    // 展开线程数按 M 封顶 2048(LAUNCH_BOUND 上限)
    uint32_t expandThreads = repeatAxisSize < SIMT_THREAD_NUM_MAX ? repeatAxisSize : SIMT_THREAD_NUM_MAX;
    if (coreIdx < coreNum) {
        if constexpr (kPrefixInUb) {
            ScanPrefixUb<IdxT>();
            asc_vf_call<RepeatInterleaveExpandSrcRowTabUb<IdxT>>(
                dim3(expandThreads), reinterpret_cast<__ubuf__ IdxT*>(inclPrefixUb_),
                reinterpret_cast<__gm__ IdxT*>(srcRowTabAddr_), coreIdx, coreNum, expandThreads, repeatAxisSize);
        } else {
            asc_vf_call<RepeatInterleaveExpandSrcRowTabGm<IdxT>>(
                dim3(expandThreads), reinterpret_cast<__gm__ IdxT*>(prefixAddr_),
                reinterpret_cast<__gm__ IdxT*>(srcRowTabAddr_), coreIdx, coreNum, expandThreads, repeatAxisSize,
                totalRepeatSum);
        }
    }
    SyncAll(); // srcRowTab 就绪后再主拷贝
}

template <typename T, typename U, typename IdxT, bool kPrefixInUb>
template <bool kScalarRepeat, uint32_t kRank>
__aicore__ inline void RepeatInterleaveSimtImpl<T, U, IdxT, kPrefixInUb>::LaunchCopy(
    __gm__ IdxT* srcRowTab, SimtUDivT<IdxT> coreOffset, SimtUDivT<IdxT> outEnd, SimtUDivT<IdxT> r0Magic,
    SimtUDivT<IdxT> r0Shift, uint32_t copyThreads)
{
    asc_vf_call<RepeatInterleaveSimtCopy<T, IdxT, kScalarRepeat, kRank>>(
        dim3(copyThreads), (__gm__ T*)(xGm_.GetPhyAddr()), srcRowTab, (__gm__ T*)(yGm_.GetPhyAddr()), outStridesUb_,
        outMagicUb_, outShiftUb_, xStridesUb_, coreOffset, outEnd, axis_, r0Magic, r0Shift);
}

template <typename T, typename U, typename IdxT, bool kPrefixInUb>
template <bool kScalarRepeat>
__aicore__ inline void RepeatInterleaveSimtImpl<T, U, IdxT, kPrefixInUb>::DispatchCopy(
    __gm__ IdxT* srcRowTab, SimtUDivT<IdxT> coreOffset, SimtUDivT<IdxT> outEnd, SimtUDivT<IdxT> r0Magic,
    SimtUDivT<IdxT> r0Shift, uint32_t copyThreads)
{
    switch (rank_) {
        case 1:
            LaunchCopy<kScalarRepeat, 1>(srcRowTab, coreOffset, outEnd, r0Magic, r0Shift, copyThreads);
            break;
        case 2:
            LaunchCopy<kScalarRepeat, 2>(srcRowTab, coreOffset, outEnd, r0Magic, r0Shift, copyThreads);
            break;
        case 3:
            LaunchCopy<kScalarRepeat, 3>(srcRowTab, coreOffset, outEnd, r0Magic, r0Shift, copyThreads);
            break;
        default:
            LaunchCopy<kScalarRepeat, 4>(srcRowTab, coreOffset, outEnd, r0Magic, r0Shift, copyThreads);
            break;
    }
}

template <typename T, typename U, typename IdxT, bool kPrefixInUb>
__aicore__ inline void RepeatInterleaveSimtImpl<T, U, IdxT, kPrefixInUb>::CopyScalar(uint32_t coreIdx, uint32_t coreNum)
{
    // 标量 repeats: 源行 = 输出行 ÷ r0 直算, 免前缀和/免 srcRowTab/免同步, 不区分 M==1(商恒 0)。
    // r0 由 Init 以 R/M 推导, 免每核搬运 repeats[0]; r0=0 空输出时 coreOutNum=0,
    // 不进 VF(魔数占位 0 不被使用)
    int64_t r0 = r0_;
    SimtUDivT<IdxT> r0Magic = 0;
    SimtUDivT<IdxT> r0Shift = 0;
    if (r0 > 0) {
        GetUintDivMagicAndShift(r0Magic, r0Shift, static_cast<SimtUDivT<IdxT>>(r0));
    }
    if (coreIdx >= coreNum) { // 防御: scalar 的 blockDim==usedCoreNum, 恒不触发
        return;
    }
    IdxT coreOutNum = (coreIdx == coreNum - 1) ? static_cast<IdxT>(tailCoreOutNum_) :
                                                 static_cast<IdxT>(formerCoreOutNum_);
    if (coreOutNum <= 0) {
        return;
    }
    // 主拷贝线程数按本核输出量缩放(封顶 2048)
    uint32_t copyThreads = coreOutNum < SIMT_THREAD_NUM_MAX ? coreOutNum : SIMT_THREAD_NUM_MAX;
    DispatchCopy<true>(nullptr, static_cast<SimtUDivT<IdxT>>(outBase_),
                       static_cast<SimtUDivT<IdxT>>(outBase_ + coreOutNum), r0Magic, r0Shift, copyThreads);
}

template <typename T, typename U, typename IdxT, bool kPrefixInUb>
__aicore__ inline void RepeatInterleaveSimtImpl<T, U, IdxT, kPrefixInUb>::CopyTable(uint32_t coreIdx, uint32_t coreNum)
{
    // tensor repeats 主拷贝: 查 srcRowTab 换源行(M 必然>1, 无广播分支); 调用前 SyncAll 已保证表就绪
    IdxT coreOutNum = (coreIdx == coreNum - 1) ? static_cast<IdxT>(tailCoreOutNum_) :
                                                 static_cast<IdxT>(formerCoreOutNum_);
    if (coreOutNum <= 0) {
        return;
    }
    uint32_t copyThreads = coreOutNum < SIMT_THREAD_NUM_MAX ? coreOutNum : SIMT_THREAD_NUM_MAX;
    DispatchCopy<false>(reinterpret_cast<__gm__ IdxT*>(srcRowTabAddr_), static_cast<SimtUDivT<IdxT>>(outBase_),
                        static_cast<SimtUDivT<IdxT>>(outBase_ + coreOutNum), 0, 0, copyThreads);
}

template <typename T, typename U, typename IdxT, bool kPrefixInUb>
__aicore__ inline void RepeatInterleaveSimtImpl<T, U, IdxT, kPrefixInUb>::Process()
{
    uint32_t coreIdx = GetBlockIdx();
    uint32_t coreNum = tilingData_.usedCoreNum;

    // 空输出(任一输出维为 0, 含全零 repeats): 表/前缀无消费者, 整核空跑
    // (全核 tiling 一致同时返回, 不涉及 SyncAll; 亦兜底 totalOutSize 蕴含 R 的宽度判断)
    if (tilingData_.totalOutSize == 0) {
        return;
    }

    // 入口一: 标量 repeats —— 无前缀和相位, 直落主拷贝(核间零依赖, 免 SyncAll)
    if (tilingData_.isRepeatScalar != 0) {
        CopyScalar(coreIdx, coreNum);
        return;
    }
    // 入口二(tensor repeats, 不变量 M>1): 相位一 前缀和+srcRowTab 展开(含 SyncAll);
    // 相位二 查表主拷贝。前缀和相位多出的扫描核在相位一后退出
    ExpandSrcRowTab(coreIdx, coreNum);
    if (coreIdx >= coreNum) {
        return;
    }
    CopyTable(coreIdx, coreNum);
}
} // namespace RepeatInterleave

#endif // REPEAT_INTERLEAVE_SIMT_H
