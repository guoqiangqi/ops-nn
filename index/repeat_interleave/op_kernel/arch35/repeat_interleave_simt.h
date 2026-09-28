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
 * \brief RepeatInterleave SIMT kernel: 支持 rank≤4/任意 axis/任意非零 strides 的非连续视图输入。
 *        无状态逐元素映射: 输出全局下标 -> 行主序坐标分解(魔数除法, 无符号域) -> repeat 轴换源行
 *        -> stride 点积。M==1 广播退化免前缀和/srcRowTab。换源行两途: tensor repeats 查 srcRowTab 表;
 *        标量 repeats 无前缀和也无表, 按 源行 = 输出行 ÷ r0 现算(魔数除法), 免展开相位与同步。
 *        前缀和按 repeats 大小路由(cumsum 同款): 小 repeats 走 UB(每核冗余, 复用
 *        ComputeSingleLoopPrefixSumVf 原位扫描), 大 repeats 由 apt 侧 CumSumExclusive 产出排他前缀
 *        [prefix[0..M-1]] 后 SyncAll; 标量 repeats 无前缀和, 直接免表(见上)。
 *        srcRowTab 展开区间 [prefix[i], prefix[i+1]), 末行以 totalRepeatSum 收尾(不再依赖 prefix[M])。
 *        宽度: tiling 单点决策(key 301=全 int32 / 302=全 int64)——输出总数/源跨度/M/R/repeats dtype
 *        任一超 int32 即整条路径 int64(V=RowT=IdxT), kernel 按 IdxT 编译期二选一, 无运行时宽度路由。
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
constexpr uint32_t SIMT_WARP_SIZE = 32;

// warp 对齐(相位线程数恒取 32 的整数倍)
__aicore__ inline uint32_t SimtAlignWarp(uint32_t n)
{
    return (n + SIMT_WARP_SIZE - 1) / SIMT_WARP_SIZE * SIMT_WARP_SIZE;
}

/*!
 * \brief srcRowTab 展开: 每源行 i 把区间 [prefix[i], prefix[i+1]) 内填 i(rep=0 空区间自然跳过)。
 *        末行区间右端取 totalRepeatSum(排他前缀仅存 [0, M-1], 不依赖 prefix[M])。
 *        V = prefix 元素宽度, RowT = 行号宽度
 */
template <typename V, typename RowT>
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_THREAD_NUM_MAX) inline void RepeatInterleaveFillSrcRowTab(
    __gm__ V* prefix, __gm__ RowT* srcRowTab, uint32_t coreIdx, uint32_t coreNum, uint32_t threadNum,
    int64_t repeatAxisSize, int64_t totalRepeatSum)
{
    // 行粒度核间交错认领(发牌式), 展开负载不集中于持块线程
    uint32_t gid = threadIdx.x * coreNum + coreIdx;
    uint32_t stride = coreNum * threadNum;
    for (int64_t i = gid; i < repeatAxisSize; i += stride) {
        int64_t base = static_cast<int64_t>(prefix[i]);
        int64_t end = (i + 1 < repeatAxisSize) ? static_cast<int64_t>(prefix[i + 1]) : totalRepeatSum;
        for (int64_t r = base; r < end; r++) {
            if (r < totalRepeatSum) { // 越界保护: 前提 outputSize == sum(repeats) 由调用方保证
                srcRowTab[r] = static_cast<RowT>(i);
            }
        }
    }
}

/*!
 * \brief UB 路由(小 repeats)的 srcRowTab 展开: prefix 源为 UB 中的包容式前缀 ——
 *        行 i 区间 = [i==0 ? 0 : incl[i-1], incl[i]), 末行右端取 totalRepeatSum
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
 * \brief UB 路由的 int64 版展开: 同 int32 版, inclPrefix 与行号同为 int64(R/M 任一超 INT32_MAX)
 */
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_THREAD_NUM_MAX) inline void RepeatInterleaveExpandSrcRowTabUb64(
    __ubuf__ int64_t* inclPrefix, __gm__ int64_t* srcRowTab, uint32_t coreIdx, uint32_t coreNum, uint32_t threadNum,
    int64_t repeatAxisSize, int64_t totalRepeatSum)
{
    uint32_t gid = threadIdx.x * coreNum + coreIdx;
    uint32_t stride = coreNum * threadNum;
    for (int64_t i = gid; i < repeatAxisSize; i += stride) {
        int64_t base = (i == 0) ? 0 : inclPrefix[i - 1];
        int64_t end = inclPrefix[i];
        for (int64_t r = base; r < end; r++) {
            if (r < totalRepeatSum) { // 越界保护: 前提 outputSize == sum(repeats) 由调用方保证
                srcRowTab[r] = static_cast<int64_t>(i);
            }
        }
    }
}

/*!
 * \brief 主拷贝: coreOffset 烘焙进循环起点, 全局编号直用于坐标分解与写出。每元素三步:
 *        坐标分解(魔数快除) -> repeat 轴换源行(其余轴坐标直用) -> stride 点积。
 *        kAffine=false: 查 srcRowTab 表; true: 标量 repeats 源行 = 输出行 ÷ r0(魔数除法, 免表免同步)。
 *        M==1 广播退化由 axisOne 短路承接, 不读表也不做除法。
 * \param outMagic/outShift 魔数除法参数表(UB), 由 outStrides[k] 每核标量预计算一次
 * \param r0Magic/r0Shift kAffine 时 r0 的魔数除法参数, 每核标量预计算一次(仅作短路的占位)
 */
template <typename T, typename IdxT, typename RowT, bool kAffine = false>
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_THREAD_NUM_MAX) inline void RepeatInterleaveSimtCopyMain(
    __gm__ T* xGm, __gm__ RowT* srcRowTab, __gm__ T* yGm, __ubuf__ SimtUDivT<IdxT>* outStrides,
    __ubuf__ SimtUDivT<IdxT>* outMagic, __ubuf__ SimtUDivT<IdxT>* outShift, __ubuf__ SimtUDivT<IdxT>* xStrides,
    SimtUDivT<IdxT> coreOffset, SimtUDivT<IdxT> outEnd, uint32_t rank, uint32_t axis, uint32_t axisOne,
    SimtUDivT<IdxT> r0Magic, SimtUDivT<IdxT> r0Shift)
{
    using UDivT = SimtUDivT<IdxT>;
    for (UDivT out = coreOffset + threadIdx.x; out < outEnd; out += blockDim.x) {
        UDivT rem = out;
        UDivT srcOffset = 0;
        for (uint32_t k = 0; k + 1 < rank; k++) {
            UDivT dimIdx = Simt::UintDiv(rem, outMagic[k], outShift[k]);
            rem -= dimIdx * outStrides[k];
            if (k == axis) {
                UDivT srcRow = 0;
                if (axisOne == 0) {
                    if constexpr (kAffine) {
                        srcRow = Simt::UintDiv(dimIdx, r0Magic, r0Shift);
                    } else {
                        srcRow = static_cast<UDivT>(srcRowTab[dimIdx]);
                    }
                }
                srcOffset += srcRow * xStrides[k];
            } else {
                srcOffset += dimIdx * xStrides[k];
            }
        }
        if (rank - 1 == axis) {
            UDivT srcRow = 0;
            if (axisOne == 0) {
                if constexpr (kAffine) {
                    srcRow = Simt::UintDiv(rem, r0Magic, r0Shift);
                } else {
                    srcRow = static_cast<UDivT>(srcRowTab[rem]);
                }
            }
            srcOffset += srcRow * xStrides[rank - 1];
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
        : pipe_(pipe), tilingData_(tilingData){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR repeats, GM_ADDR y, GM_ADDR workspace);
    __aicore__ inline void Process();

private:
    __aicore__ inline int64_t ReadScalarRepeat();
    template <typename V>
    __aicore__ inline void ScanSmallMUb();
    __aicore__ inline void ExpandSrcRowTabGm(uint32_t expandThreads, uint32_t coreIdx, uint32_t coreNum,
                                             int64_t repeatAxisSize, int64_t totalRepeatSum);

private:
    TPipe& pipe_;
    TBuf<TPosition::VECCALC> outStrideBuf_;
    TBuf<TPosition::VECCALC> outMagicBuf_;
    TBuf<TPosition::VECCALC> outShiftBuf_;
    TBuf<TPosition::VECCALC> xStrideBuf_;
    TBuf<TPosition::VECCALC> scalarBuf_; // 标量 repeats 读取暂存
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
    uint32_t rank_ = 0;
    uint32_t axis_ = 0;
};

template <typename T, typename U, typename IdxT>
__aicore__ inline void RepeatInterleaveSimtImpl<T, U, IdxT>::Init(GM_ADDR x, GM_ADDR repeats, GM_ADDR y,
                                                                  GM_ADDR workspace)
{
    xGm_.SetGlobalBuffer((__gm__ T*)x);
    repeatsGm_.SetGlobalBuffer((__gm__ U*)repeats);
    // outBase_ 作主拷贝 coreOffset 直传 VF, y 基址不烘焙核偏移
    uint32_t coreIdx = static_cast<uint32_t>(GetBlockIdx());
    outBase_ = static_cast<IdxT>(coreIdx) * static_cast<IdxT>(tilingData_.formerCoreOutNum);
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
    pipe_.InitBuffer(scalarBuf_, 32); // 标量 repeats 读取暂存(1 元素 + 对齐)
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

    if (tilingData_.isRepeatScalar == 0 && tilingData_.prefixInUb != 0 && tilingData_.repeatAxisSize != 1) {
        // UB 路由(小 repeats): repeats 源 + 扫描暂存按统一宽度 V=IdxT 分配; U≠V(int32→int64 cast)另有前缀缓冲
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

template <typename T, typename U, typename IdxT>
__aicore__ inline int64_t RepeatInterleaveSimtImpl<T, U, IdxT>::ReadScalarRepeat()
{
    // 标量 repeats 读取 r0(所有核各读一次, 单元素)
    LocalTensor<U> repLocal = scalarBuf_.Get<U>();
    DataCopyPadExtParams<U> padParams;
    padParams.isPad = false;
    padParams.leftPadding = 0;
    padParams.rightPadding = 0;
    padParams.paddingValue = 0;
    DataCopyExtParams inParams;
    inParams.blockCount = 1;
    inParams.blockLen = static_cast<uint32_t>(sizeof(U));
    inParams.srcStride = 0;
    inParams.dstStride = 0;
    DataCopyPad(repLocal, repeatsGm_, inParams, padParams);
    auto sWaitMTEEventID = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
    SetFlag<HardEvent::MTE2_S>(sWaitMTEEventID);
    WaitFlag<HardEvent::MTE2_S>(sWaitMTEEventID);
    return static_cast<int64_t>(repLocal.GetValue(0));
}

template <typename T, typename U, typename IdxT>
template <typename V>
__aicore__ inline void RepeatInterleaveSimtImpl<T, U, IdxT>::ScanSmallMUb()
{
    // UB 路由(小 repeats): DMA 进 UB -> 复用 cumsum 的 ComputeSingleLoopPrefixSumVf 原位矩阵双扫描
    // -> 本核包容式前缀驻留 UB, 核间零依赖。
    // U==V: 原位扫描 repeats 缓冲; U≠V(int32→int64 cast): 先扩宽到独立前缀缓冲再原位扫描
    uint32_t m = static_cast<uint32_t>(tilingData_.repeatAxisSize);
    DataCopyPadExtParams<U> padParams;
    padParams.isPad = false;
    padParams.leftPadding = 0;
    padParams.rightPadding = 0;
    padParams.paddingValue = 0;
    DataCopyExtParams inParams;
    inParams.blockCount = 1;
    inParams.blockLen = m * static_cast<uint32_t>(sizeof(U));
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

    uint32_t vfLen = Ops::Base::GetVRegSize() / sizeof(int32_t);
    uint32_t vfLenB64 = Ops::Base::GetVRegSize() / sizeof(int64_t);
    uint32_t rows = vfLen;
    uint32_t cols = (m + vfLen - 1) / vfLen;
    uint32_t loopB64 = (m + vfLenB64 - 1) / vfLenB64;
    uint16_t size0 = static_cast<uint16_t>(cols);
    uint16_t size1 = static_cast<uint16_t>(cols / vfLen);
    uint16_t tailSize1 = static_cast<uint16_t>(cols - size1 * vfLen);
    if (tailSize1 == 0) {
        size1--;
        tailSize1 = static_cast<uint16_t>(vfLen);
    }
    ComputeSingleLoopPrefixSumVf<U, V>(repeatsAddr, prefixAddr, tmpAddr, vfLen, rows, cols, size0, size1, tailSize1,
                                       vfLenB64, static_cast<uint16_t>(loopB64));
    inclPrefixUb_ = reinterpret_cast<__ubuf__ uint8_t*>(prefixAddr);
    DataSyncBarrier<MemDsbT::UB>(); // SIMD 扫描落 UB 后再交 SIMT 展开 VF
}

template <typename T, typename U, typename IdxT>
__aicore__ inline void RepeatInterleaveSimtImpl<T, U, IdxT>::ExpandSrcRowTabGm(uint32_t expandThreads, uint32_t coreIdx,
                                                                               uint32_t coreNum, int64_t repeatAxisSize,
                                                                               int64_t totalRepeatSum)
{
    // srcRowTab 展开: 统一宽度 V=RowT=IdxT, 编译期二选一
    if constexpr (std::is_same_v<IdxT, int64_t>) {
        asc_vf_call<RepeatInterleaveFillSrcRowTab<int64_t, int64_t>>(
            dim3(expandThreads), reinterpret_cast<__gm__ int64_t*>(prefixAddr_),
            reinterpret_cast<__gm__ int64_t*>(srcRowTabAddr_), coreIdx, coreNum, expandThreads, repeatAxisSize,
            totalRepeatSum);
    } else {
        asc_vf_call<RepeatInterleaveFillSrcRowTab<int32_t, int32_t>>(
            dim3(expandThreads), reinterpret_cast<__gm__ int32_t*>(prefixAddr_), srcRowTabAddr_, coreIdx, coreNum,
            expandThreads, repeatAxisSize, totalRepeatSum);
    }
}

template <typename T, typename U, typename IdxT>
__aicore__ inline void RepeatInterleaveSimtImpl<T, U, IdxT>::Process()
{
    uint32_t coreIdx = GetBlockIdx();
    uint32_t coreNum = tilingData_.usedCoreNum;
    int64_t repeatAxisSize = tilingData_.repeatAxisSize;
    int64_t totalRepeatSum = tilingData_.totalRepeatSum;

    // 标量 repeats: 主拷贝源行 = 输出行 ÷ r0 直算, 免 srcRowTab 表/免展开相位/免同步, 只预取 r0 魔数
    SimtUDivT<IdxT> r0Magic = 0;
    SimtUDivT<IdxT> r0Shift = 0;
    if (repeatAxisSize != 1) {
        if (tilingData_.isRepeatScalar != 0) {
            int64_t r0 = ReadScalarRepeat();
            if (r0 > 0) { // r0=0 时输出为空, 主拷贝空跑不除
                GetUintDivMagicAndShift(r0Magic, r0Shift, static_cast<SimtUDivT<IdxT>>(r0));
            }
        } else {
            // 展开线程数按 M warp 对齐封顶 2048
            uint32_t expandThreads = SimtAlignWarp(static_cast<uint32_t>(
                repeatAxisSize < SIMT_THREAD_NUM_MAX ? repeatAxisSize : static_cast<int64_t>(SIMT_THREAD_NUM_MAX)));
            if (coreIdx < coreNum) {
                // tensor repeats: GM 路由前缀和已由 apt 侧 CumSumExclusive 完成并 SyncAll;
                // UB 路由(小 repeats)本核冗余扫描, 核间零依赖。
                // 仅主拷贝核参与展开(前缀和相位多出的扫描核在拷贝相位空转)
                if (tilingData_.prefixInUb != 0) {
                    if constexpr (std::is_same_v<IdxT, int64_t>) {
                        ScanSmallMUb<int64_t>();
                        asc_vf_call<RepeatInterleaveExpandSrcRowTabUb64>(
                            dim3(expandThreads), reinterpret_cast<__ubuf__ int64_t*>(inclPrefixUb_),
                            reinterpret_cast<__gm__ int64_t*>(srcRowTabAddr_), coreIdx, coreNum, expandThreads,
                            repeatAxisSize, totalRepeatSum);
                    } else {
                        ScanSmallMUb<int32_t>();
                        asc_vf_call<RepeatInterleaveExpandSrcRowTabUb>(
                            dim3(expandThreads), reinterpret_cast<__ubuf__ int32_t*>(inclPrefixUb_), srcRowTabAddr_,
                            coreIdx, coreNum, expandThreads, static_cast<uint32_t>(repeatAxisSize),
                            static_cast<uint32_t>(totalRepeatSum));
                    }
                } else {
                    ExpandSrcRowTabGm(expandThreads, coreIdx, coreNum, repeatAxisSize, totalRepeatSum);
                }
            }
            SyncAll(); // srcRowTab 就绪后再主拷贝(前缀和相位多出的扫描核在此汇合)
        }
    }
    // M==1 广播退化: 跳过前缀和与 srcRowTab 直落主拷贝, 核间零依赖免 SyncAll
    if (coreIdx >= coreNum) {
        return; // 前缀和相位多出的扫描核到此结束
    }
    IdxT coreOutNum = (coreIdx == coreNum - 1) ? static_cast<IdxT>(tilingData_.tailCoreOutNum) :
                                                 static_cast<IdxT>(tilingData_.formerCoreOutNum);
    if (coreOutNum > 0) {
        // 主拷贝线程数按本核输出量缩放(封顶 2048)
        IdxT cap = static_cast<IdxT>(SIMT_THREAD_NUM_MAX);
        uint32_t copyThreads = SimtAlignWarp(static_cast<uint32_t>(coreOutNum < cap ? coreOutNum : cap));
        __gm__ T* xAddr = (__gm__ T*)(xGm_.GetPhyAddr());
        __gm__ T* yAddr = (__gm__ T*)(yGm_.GetPhyAddr());
        const SimtUDivT<IdxT> coreOffset = static_cast<SimtUDivT<IdxT>>(outBase_);
        const SimtUDivT<IdxT> outEnd = static_cast<SimtUDivT<IdxT>>(outBase_ + coreOutNum);
        if (tilingData_.isRepeatScalar != 0) {
            asc_vf_call<RepeatInterleaveSimtCopyMain<T, IdxT, int32_t, true>>(
                dim3(copyThreads), xAddr, nullptr, yAddr, outStridesUb_, outMagicUb_, outShiftUb_, xStridesUb_,
                coreOffset, outEnd, rank_, axis_, repeatAxisSize == 1, r0Magic, r0Shift);
        } else if constexpr (std::is_same_v<IdxT, int64_t>) {
            asc_vf_call<RepeatInterleaveSimtCopyMain<T, IdxT, int64_t>>(
                dim3(copyThreads), xAddr, reinterpret_cast<__gm__ int64_t*>(srcRowTabAddr_), yAddr, outStridesUb_,
                outMagicUb_, outShiftUb_, xStridesUb_, coreOffset, outEnd, rank_, axis_, repeatAxisSize == 1, 0, 0);
        } else {
            asc_vf_call<RepeatInterleaveSimtCopyMain<T, IdxT, int32_t>>(
                dim3(copyThreads), xAddr, srcRowTabAddr_, yAddr, outStridesUb_, outMagicUb_, outShiftUb_, xStridesUb_,
                coreOffset, outEnd, rank_, axis_, repeatAxisSize == 1, 0, 0);
        }
    }
}
} // namespace RepeatInterleave

#endif // REPEAT_INTERLEAVE_SIMT_H
