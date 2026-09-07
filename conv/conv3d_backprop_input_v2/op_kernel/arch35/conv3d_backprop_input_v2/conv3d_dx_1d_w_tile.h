/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CONV3D_BACKPROP_INPUT_1D_W_TILE_H
#define CONV3D_BACKPROP_INPUT_1D_W_TILE_H

#include <type_traits>

#include "kernel_operator.h"
#include "../convolution_3d_backprop/conv3d_bp_config_base.h"

namespace AscendC {

// legacy 与 dense FullK 子分支共用事件编号；不同流水方向使用独立 HardEvent 类型隔离。
constexpr event_t ONE_DIM_W_TILE_L1_READY_EVENT = static_cast<event_t>(0);
constexpr event_t ONE_DIM_W_TILE_L1_FREE_EVENT = static_cast<event_t>(1);
constexpr event_t ONE_DIM_W_TILE_L0_READY_EVENT = static_cast<event_t>(2);
constexpr event_t ONE_DIM_W_TILE_L0_FREE_EVENT = static_cast<event_t>(3);
constexpr event_t ONE_DIM_W_TILE_C0_READY_EVENT = static_cast<event_t>(4);
constexpr event_t ONE_DIM_W_TILE_C0_FREE_EVENT = static_cast<event_t>(5);
constexpr event_t ONE_DIM_W_TILE_DENSE_B_EVENT = static_cast<event_t>(2);
constexpr uint64_t ONE_DIM_W_TILE_DQ_SCALAR_ONE = 0x3F800000;
constexpr uint64_t ONE_DIM_W_TILE_DQ_SCALAR_QF_ONE = 0x37800000;
constexpr uint8_t ONE_DIM_W_TILE_SHIFT_VALUE_LEN = 58;
constexpr uint32_t ONE_DIM_W_TILE_BIAS_ALIGN_BYTES = 64;

struct OneDimWTileWorkCoord {
    uint32_t batch = 0;
    uint32_t group = 0;
    uint32_t wIdx = 0;
};

struct OneDimWTileGeometry {
    uint64_t wStart = 0;
    uint32_t curW = 0;
    uint32_t localA1W = 0;
    uint32_t innerMStart = 0;
    uint32_t curM = 0;
    uint32_t mAlign = 0;
    uint32_t curN = 0;
    uint32_t nAlign = 0;
};

// dense FullK 任务按 (batch, N tile, W tile) 唯一切分，输出区间互不重叠。
struct OneDimWTileDenseWorkCoord {
    uint32_t batch = 0;
    uint32_t nIdx = 0;
    uint32_t wIdx = 0;
};

// 单个 dense work item 的有效区间和尾块信息。
struct OneDimWTileDenseGeometry {
    uint64_t wStart = 0;
    uint32_t curW = 0;
    uint32_t localA1W = 0;
    uint32_t nStart = 0;
    uint32_t curN = 0;
    uint32_t nAlign = 0;
    uint32_t curCout = 0;
    uint32_t curCoutAlign = 0;
    uint32_t innerMStart = 0;
    uint32_t curM = 0;
    uint32_t mAlign = 0;
    int64_t planeStart = 0;
};

template <typename filterType, int filterFormat, typename dedyType, int dedyFormat, typename yType, int yFormat>
class Conv3dDxOneDimWTile {
public:
    using L0cT = typename Convolution3DBackprop::GetDstType<dedyType>::Type;

    __aicore__ inline Conv3dDxOneDimWTile() {}

    __aicore__ inline void Init(GM_ADDR filter, GM_ADDR dedy, GM_ADDR y, GM_ADDR workSpace,
                                const Conv3DBackpropInputArch35TilingData& tilingData, GM_ADDR bias = nullptr)
    {
        (void)workSpace;
        tiling_ = &tilingData;
        hasBias_ = bias != nullptr;
        filterGm_.SetGlobalBuffer(reinterpret_cast<__gm__ filterType*>(filter));
        dedyGm_.SetGlobalBuffer(reinterpret_cast<__gm__ dedyType*>(dedy));
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ yType*>(y));
        if (hasBias_) {
            biasGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bias));
        }
    }

    __aicore__ inline void Process()
    {
        if constexpr (SUPPORTED_KERNEL) {
            ProcessSupported();
        }
    }

private:
    static constexpr bool SAME_DTYPE = std::is_same<filterType, dedyType>::value &&
                                       std::is_same<dedyType, yType>::value;
    static constexpr bool FP32_DTYPE = std::is_same<dedyType, float>::value;
    static constexpr bool FP16_DTYPE = std::is_same<dedyType, half>::value;
    static constexpr bool BF16_DTYPE = std::is_same<dedyType, bfloat16_t>::value;
    static constexpr bool HIF8_DTYPE = std::is_same<dedyType, hifloat8_t>::value;
    static constexpr bool FP8_DTYPE = std::is_same<dedyType, fp8_e4m3fn_t>::value;
    static constexpr bool SUPPORTED_DTYPE = SAME_DTYPE &&
                                            (FP32_DTYPE || FP16_DTYPE || BF16_DTYPE || HIF8_DTYPE || FP8_DTYPE);
    static constexpr bool NCDHW_IO = dedyFormat == FORMAT_NCDHW && yFormat == FORMAT_NCDHW;
    static constexpr bool NDHWC_IO = dedyFormat == FORMAT_NDHWC && yFormat == FORMAT_NDHWC;
    static constexpr bool SUPPORTED_FILTER_FORMAT = filterFormat == FORMAT_NCDHW || filterFormat == FORMAT_NDHWC ||
                                                    filterFormat == FORMAT_DHWCN;
    static constexpr bool SUPPORTED_KERNEL = SUPPORTED_DTYPE && (NCDHW_IO || NDHWC_IO) &&
                                             SUPPORTED_FILTER_FORMAT &&
                                             (!(HIF8_DTYPE || FP8_DTYPE) ||
                                              (NCDHW_IO && filterFormat == FORMAT_NCDHW));
    // dense FullK 仅在编译期生成 BF16/NCDHW 实例，其他 dtype/format 不进入该分支。
    static constexpr bool DENSE_FULLK_KERNEL = BF16_DTYPE && NCDHW_IO && filterFormat == FORMAT_NCDHW;

    const Conv3DBackpropInputArch35TilingData* tiling_ = nullptr;
    GlobalTensor<filterType> filterGm_;
    GlobalTensor<dedyType> dedyGm_;
    GlobalTensor<yType> yGm_;
    GlobalTensor<float> biasGm_;
    bool hasBias_ = false;

    __aicore__ inline static uint32_t MinU32(uint32_t left, uint32_t right)
    {
        return left < right ? left : right;
    }

    __aicore__ inline static uint32_t AlignUp16(uint32_t value)
    {
        return (value + 15U) & ~15U;
    }

    __aicore__ inline static uint32_t AlignUp(uint32_t value, uint32_t alignment)
    {
        return (value + alignment - 1U) / alignment * alignment;
    }

    __aicore__ inline static uint64_t CeilDivU64(uint64_t value, uint64_t divisor)
    {
        return value / divisor + static_cast<uint64_t>(value % divisor != 0U);
    }

    __aicore__ inline bool ValidateLegacyContract() const
    {
        return !hasBias_ && tiling_->batch != 0U && tiling_->group != 0U && tiling_->di == 1U && tiling_->hi == 1U &&
               tiling_->dout == 1U && tiling_->ho == 1U && tiling_->dk == 1U && tiling_->hk == 1U &&
               tiling_->cinG != 0U && tiling_->cinG <= 16U && tiling_->coutG != 0U &&
               tiling_->coutG <= tiling_->c0 && tiling_->c0 * sizeof(dedyType) == ONE_BLK_SIZE &&
               tiling_->c0 * sizeof(filterType) == ONE_BLK_SIZE && tiling_->baseM != 0U &&
               tiling_->baseN == 16U && tiling_->baseK == GetAlignedCout() * tiling_->wk &&
               tiling_->singleCoreM != 0U && tiling_->al1Pbuffer == 2U && tiling_->wk > 1U &&
               tiling_->wk <= 255U && tiling_->dilationW != 0U && tiling_->dilationW <= 255U &&
               tiling_->strideW != 0U && tiling_->strideW <= 65535U;
    }

    __aicore__ inline bool ValidateDenseFullKContract() const
    {
        // Kernel 再次校验 host 写入的资源与几何字段，异常 tiling 直接拒绝执行，避免越界。
        if constexpr (!DENSE_FULLK_KERNEL) {
            return false;
        }
        const uint32_t alignedCout = AlignUp16(tiling_->cout);
        const uint64_t fullK = static_cast<uint64_t>(alignedCout) * tiling_->wk;
        return hasBias_ && tiling_->isBiasFullLoad == 1U && tiling_->batch != 0U && tiling_->group == 1U &&
               tiling_->cinG == tiling_->cin && tiling_->coutG == tiling_->cout && tiling_->di == 1U &&
               tiling_->hi == 1U && tiling_->dout == 1U && tiling_->ho == 1U && tiling_->dk == 1U &&
               tiling_->hk == 1U && tiling_->c0 == 16U && tiling_->baseM != 0U &&
               (tiling_->baseM & 15U) == 0U && tiling_->baseN != 0U && (tiling_->baseN & 15U) == 0U &&
               tiling_->singleCoreCin == tiling_->baseN && tiling_->baseK == fullK && fullK <= 4095U &&
               tiling_->singleCoreM != 0U && tiling_->singleCoreM % tiling_->baseM == 0U &&
               (tiling_->al1Pbuffer == 1U || tiling_->al1Pbuffer == 2U) && tiling_->bl1Pbuffer == 1U &&
               tiling_->al0Pbuffer == 1U && tiling_->bl0Pbuffer == 1U && tiling_->cl0Pbuffer == 2U &&
               tiling_->wk > 1U && tiling_->wk <= 255U && tiling_->dilationW == 1U && tiling_->strideW != 0U &&
               tiling_->strideW <= 65535U && tiling_->padLeft == 0U && tiling_->padRight == 0U &&
               tiling_->backpropPadLeft == static_cast<int32_t>(tiling_->wk - 1U);
    }

    __aicore__ inline void ProcessSupported()
    {
        if ASCEND_IS_AIV_SHOULD_RETURN {
            return;
        }
        const uint64_t usedCoreNum = tiling_->coreNum;
        const uint64_t blockIdx = GetAicBlockIdx();
        if (blockIdx >= usedCoreNum || usedCoreNum == 0U) {
            return;
        }

        if constexpr (DENSE_FULLK_KERNEL) {
            if (ValidateDenseFullKContract()) {
                // dense+bias 使用 FullK/W/N 切分；legacy group/no-bias 仍走下方原实现。
                ProcessDenseFullK(blockIdx, usedCoreNum);
                return;
            }
        }
        if (!ValidateLegacyContract()) {
            return;
        }

        SetFlag<HardEvent::MTE1_MTE2>(ONE_DIM_W_TILE_L1_FREE_EVENT);
        SetFlag<HardEvent::M_MTE1>(ONE_DIM_W_TILE_L0_FREE_EVENT);
        SetFlag<HardEvent::FIX_M>(ONE_DIM_W_TILE_C0_FREE_EVENT);

        const uint64_t wTileCount = CeilDivU64(tiling_->wi, tiling_->singleCoreM);
        const uint64_t workItems = static_cast<uint64_t>(tiling_->batch) * tiling_->group * wTileCount;
        uint64_t rounds = workItems / usedCoreNum;
        const uint64_t tailCount = workItems - rounds * usedCoreNum;
        if (blockIdx < tailCount) {
            ++rounds;
        }
        uint64_t basic = blockIdx;
        for (uint64_t round = 0; round < rounds; ++round) {
            OneDimWTileWorkCoord work;
            DecodeWork(basic, wTileCount, work);
            ComputeWork(work);
            basic += usedCoreNum;
        }

        WaitFlag<HardEvent::MTE1_MTE2>(ONE_DIM_W_TILE_L1_FREE_EVENT);
        WaitFlag<HardEvent::M_MTE1>(ONE_DIM_W_TILE_L0_FREE_EVENT);
        WaitFlag<HardEvent::FIX_M>(ONE_DIM_W_TILE_C0_FREE_EVENT);
    }

    __aicore__ inline uint32_t GetDenseAlignedCout() const
    {
        return AlignUp16(tiling_->cout);
    }

    __aicore__ inline uint32_t GetDenseA1BankBytes() const
    {
        const uint64_t localA1W = tiling_->singleCoreM + tiling_->kwDilation - 1U;
        return static_cast<uint32_t>(localA1W * GetDenseAlignedCout() * sizeof(dedyType));
    }

    __aicore__ inline uint32_t GetDenseB1Bytes() const
    {
        return tiling_->baseN * GetDenseAlignedCout() * tiling_->wk * sizeof(filterType);
    }

    __aicore__ inline uint32_t GetDenseB1OffsetBytes() const
    {
        return tiling_->al1Pbuffer * GetDenseA1BankBytes();
    }

    __aicore__ inline uint32_t GetDenseBiasL1Bytes() const
    {
        return AlignUp(tiling_->baseN * sizeof(float), ONE_DIM_W_TILE_BIAS_ALIGN_BYTES);
    }

    __aicore__ inline uint32_t GetDenseBiasL1OffsetBytes() const
    {
        return AlignUp(GetDenseB1OffsetBytes() + GetDenseB1Bytes(), ONE_DIM_W_TILE_BIAS_ALIGN_BYTES);
    }

    __aicore__ inline void DecodeDenseWork(uint64_t basic, uint64_t wTileCount, uint64_t nTileCount,
                                           OneDimWTileDenseWorkCoord& work) const
    {
        work.wIdx = static_cast<uint32_t>(basic % wTileCount);
        const uint64_t nBatch = basic / wTileCount;
        work.nIdx = static_cast<uint32_t>(nBatch % nTileCount);
        work.batch = static_cast<uint32_t>(nBatch / nTileCount);
    }

    __aicore__ inline void DeriveDenseGeometry(const OneDimWTileDenseWorkCoord& work,
                                               OneDimWTileDenseGeometry& geometry) const
    {
        geometry.wStart = static_cast<uint64_t>(work.wIdx) * tiling_->singleCoreM;
        geometry.curW = MinU32(static_cast<uint32_t>(tiling_->singleCoreM),
                               static_cast<uint32_t>(tiling_->wi - geometry.wStart));
        geometry.localA1W = AlignUp16(geometry.curW) + tiling_->kwDilation - 1U;
        geometry.nStart = work.nIdx * tiling_->baseN;
        geometry.curN = MinU32(tiling_->baseN, tiling_->cin - geometry.nStart);
        geometry.nAlign = AlignUp16(geometry.curN);
        geometry.curCout = tiling_->cout;
        geometry.curCoutAlign = GetDenseAlignedCout();
        // backpropPadLeft=Wk-1，把输出 W tile 映射到插零后的 out_backprop 平面；相邻 tile 只重复读取 halo。
        geometry.planeStart =
            static_cast<int64_t>(geometry.wStart) - static_cast<int64_t>(tiling_->backpropPadLeft);
    }

    __aicore__ inline void LoadDenseDedyToA1(const OneDimWTileDenseWorkCoord& work,
                                             const OneDimWTileDenseGeometry& geometry,
                                             LocalTensor<dedyType>& a1) const
    {
        const int64_t planeEnd = geometry.planeStart + static_cast<int64_t>(geometry.localA1W) - 1;
        const int64_t validStart = geometry.planeStart > 0 ? geometry.planeStart : 0;
        const int64_t maxExpanded = static_cast<int64_t>(tiling_->woExpand) - 1;
        const int64_t validEnd = planeEnd < maxExpanded ? planeEnd : maxExpanded;
        if (validStart > validEnd) {
            return;
        }
        const uint32_t owStart =
            static_cast<uint32_t>(CeilDivU64(static_cast<uint64_t>(validStart), tiling_->strideW));
        const uint32_t owEnd = MinU32(tiling_->wo - 1U, static_cast<uint32_t>(validEnd / tiling_->strideW));
        if (owStart > owEnd) {
            return;
        }
        const uint32_t srcCols = owEnd - owStart + 1U;
        const uint32_t dstCol = static_cast<uint32_t>(
            static_cast<int64_t>(owStart) * tiling_->strideW - geometry.planeStart);
        const uint64_t srcOffset = static_cast<uint64_t>(work.batch) * tiling_->cout * tiling_->wo + owStart;
        Dn2NzParams params;
        params.dnNum = 1;
        params.nValue = static_cast<uint16_t>(srcCols);
        params.dValue = geometry.curCout;
        params.srcDnMatrixStride = tiling_->wo;
        params.srcDValue = tiling_->wo;
        params.dstNzMatrixStride = geometry.localA1W * tiling_->c0;
        params.dstNzC0Stride = static_cast<uint16_t>(geometry.localA1W);
        params.dstNzNStride = static_cast<uint16_t>(tiling_->strideW);
        DataCopy(a1[dstCol * tiling_->c0], dedyGm_[srcOffset], params);
    }

    __aicore__ inline void LoadDenseFilterToB1(const OneDimWTileDenseGeometry& geometry,
                                               LocalTensor<filterType>& b1) const
    {
        // 从 NCDHW filter 的当前 Cin 区间直接搬成 B1 NZ 布局，K 维保持 [Cout, Wk] 完整展开。
        const uint64_t srcOffset = static_cast<uint64_t>(geometry.nStart) * tiling_->wk;
        Dn2NzParams params;
        params.dnNum = static_cast<uint16_t>(geometry.curN);
        params.nValue = static_cast<uint16_t>(tiling_->wk);
        params.dValue = geometry.curCout;
        params.srcDnMatrixStride = tiling_->wk;
        params.srcDValue = static_cast<uint64_t>(tiling_->cin) * tiling_->wk;
        params.dstNzMatrixStride = tiling_->c0;
        params.dstNzC0Stride = static_cast<uint16_t>(tiling_->wk * geometry.nAlign);
        params.dstNzNStride = static_cast<uint16_t>(geometry.nAlign);
        DataCopy(b1, filterGm_[srcOffset], params);
    }

    __aicore__ inline void LoadDenseBiasToL1(const OneDimWTileDenseGeometry& geometry,
                                             LocalTensor<float>& biasL1) const
    {
        if (geometry.curN != geometry.nAlign) {
            ZeroL1Tensor(biasL1);
        }
        const uint16_t blockBytes = static_cast<uint16_t>(geometry.curN * sizeof(float));
        DataCopyParams copyParams(1, blockBytes, 0, 0);
        const uint8_t rightPadding = static_cast<uint8_t>(
            CeilDivU64(blockBytes, ONE_BLK_SIZE) * ONE_BLK_SIZE / sizeof(float) - geometry.curN);
        DataCopyPadParams padParams(true, 0, rightPadding, 0);
        DataCopyPad<float>(biasL1, biasGm_[geometry.nStart], copyParams, padParams);
    }

    __aicore__ inline void LoadDenseA1ToA2(const OneDimWTileDenseGeometry& geometry,
                                           LocalTensor<dedyType>& a1, LocalTensor<dedyType>& a2) const
    {
        LoadData3DParamsV2<dedyType> params;
        params.filterH = 1;
        params.filterW = static_cast<uint8_t>(tiling_->wk);
        params.filterSizeH = false;
        params.filterSizeW = false;
        params.dilationFilterH = 1;
        params.dilationFilterW = 1;
        params.channelSize = static_cast<uint16_t>(geometry.curCoutAlign);
        params.l1H = 1;
        params.l1W = static_cast<uint16_t>(geometry.localA1W);
        params.padList[0] = 0;
        params.padList[1] = 0;
        params.padList[2] = 0;
        params.padList[3] = 255;
        params.strideH = 1;
        params.strideW = 1;
        params.mStartPt = static_cast<uint16_t>(geometry.innerMStart);
        params.mExtension = static_cast<uint16_t>(geometry.mAlign);
        params.kStartPt = 0;
        params.kExtension = static_cast<uint16_t>(tiling_->baseK);
        params.enTranspose = false;
        params.enSmallK = false;
        params.fMatrixCtrl = false;
        LoadDataRepeatParamWithStride repeat;
        repeat.repeatStride = 0;
        repeat.repeatTime = 1;
        repeat.repeatMode = 0;
        repeat.dstStride = static_cast<uint16_t>(CeilDivU64(geometry.mAlign, 16U));
        SetLoadDataRepeatWithStride(repeat);
        LoadDataWithStride(a2, a1, params);
    }

    __aicore__ inline void LoadDenseB1ToB2(const OneDimWTileDenseGeometry& geometry,
                                           LocalTensor<filterType>& b1, LocalTensor<filterType>& b2) const
    {
        // B1→B2 搬运时按 Wk 逆序，得到反向输入 MMAD 所需的卷积核顺序。
        const uint32_t blockBaseN = geometry.nAlign / 16U;
        const uint32_t blockSize = tiling_->c0 * 16U;
        const uint32_t coutBlocks = geometry.curCoutAlign / tiling_->c0;
        LoadData2DParamsV2 params;
        params.ifTranspose = false;
        params.srcStride = -static_cast<int32_t>(blockBaseN);
        params.mStep = static_cast<uint16_t>(blockBaseN);
        params.dstStride = static_cast<uint16_t>(blockBaseN);
        params.mStartPosition = (tiling_->wk - 1U) * blockBaseN;
        params.kStep = static_cast<uint16_t>(tiling_->wk);
        uint32_t dstOffset = 0;
        for (uint32_t coutBlock = 0; coutBlock < coutBlocks; ++coutBlock) {
            params.kStartPosition = coutBlock * tiling_->wk;
            LoadData(b2[dstOffset], b1, params);
            dstOffset += tiling_->wk * blockBaseN * blockSize;
        }
    }

    __aicore__ inline void LoadDenseBiasToBT(const OneDimWTileDenseGeometry& geometry,
                                             LocalTensor<float>& biasL1, LocalTensor<L0cT>& biasBT) const
    {
        const uint32_t blockCount =
            static_cast<uint32_t>(CeilDivU64(geometry.nAlign * sizeof(float), ONE_DIM_W_TILE_BIAS_ALIGN_BYTES)) << 1U;
        DataCopyParams params(1, static_cast<uint16_t>(blockCount), 0, 0);
        DataCopy(biasBT, biasL1, params);
    }

    __aicore__ inline void MmadDenseFullK(const OneDimWTileDenseGeometry& geometry,
                                          LocalTensor<dedyType>& a2, LocalTensor<filterType>& b2,
                                          LocalTensor<L0cT>& biasBT, LocalTensor<L0cT>& c0) const
    {
        MmadParams params;
        params.m = static_cast<uint16_t>(geometry.mAlign);
        params.n = static_cast<uint16_t>(geometry.nAlign);
        params.k = static_cast<uint16_t>(tiling_->baseK);
        // 四操作数 Mmad 以 BT 中的 bias 初始化 C0；FullK 仅执行一次，不存在后续 K 累加。
        params.cmatrixInitVal = false;
        params.cmatrixSource = true;
        Mmad(c0, a2, b2, biasBT, params);
    }

    __aicore__ inline void StoreDenseResult(const OneDimWTileDenseWorkCoord& work,
                                            const OneDimWTileDenseGeometry& geometry,
                                            LocalTensor<L0cT>& c0) const
    {
        FixpipeParamsC310<CO2Layout::COLUMN_MAJOR> params;
        params.params.dnNum = 1;
        params.params.srcNzMatrixStride = 0;
        params.params.dstDnMatrixStride = 0;
        params.params.srcNzC0Stride = 1;
        params.mSize = static_cast<uint16_t>(geometry.curM);
        params.nSize = static_cast<uint16_t>(geometry.curN);
        params.srcStride = static_cast<uint16_t>(geometry.mAlign);
        params.dstStride = tiling_->wi;
        SetFixpipeQuant(params);
        const uint64_t dstOffset = static_cast<uint64_t>(work.batch) * tiling_->cin * tiling_->wi +
                                   static_cast<uint64_t>(geometry.nStart) * tiling_->wi + geometry.wStart +
                                   geometry.innerMStart;
        Fixpipe<yType, L0cT, CFG_COLUMN_MAJOR>(yGm_[dstOffset], c0, params);
    }

    __aicore__ inline void ComputeDenseFullKWork(const OneDimWTileDenseWorkCoord& work, uint32_t workOrdinal) const
    {
        OneDimWTileDenseGeometry geometry;
        DeriveDenseGeometry(work, geometry);
        const uint32_t innerCount = static_cast<uint32_t>(CeilDivU64(geometry.curW, tiling_->baseM));
        const uint32_t a1Bank = workOrdinal % tiling_->al1Pbuffer;
        const event_t a1Event = static_cast<event_t>(a1Bank);
        const uint32_t a1BankBytes = GetDenseA1BankBytes();
        const uint32_t b1Bytes = GetDenseB1Bytes();
        const uint32_t biasL1Bytes = GetDenseBiasL1Bytes();
        const uint32_t c0BankBytes = tiling_->baseM * tiling_->baseN * sizeof(L0cT);
        LocalTensor<dedyType> a1(TPosition::A1, a1Bank * a1BankBytes, a1BankBytes / sizeof(dedyType));
        LocalTensor<filterType> b1(TPosition::B1, GetDenseB1OffsetBytes(), b1Bytes / sizeof(filterType));
        LocalTensor<float> biasL1(TPosition::C1, GetDenseBiasL1OffsetBytes(), biasL1Bytes / sizeof(float));
        LocalTensor<filterType> b2(TPosition::B2, 0, b1Bytes / sizeof(filterType));
        LocalTensor<L0cT> biasBT(TPosition::C2, 0, biasL1Bytes / sizeof(L0cT));

        WaitFlag<HardEvent::MTE1_MTE2>(a1Event);
        WaitFlag<HardEvent::MTE1_MTE2>(ONE_DIM_W_TILE_DENSE_B_EVENT);
        ZeroL1Tensor(a1);
        // 完整 N/Cout 块会被 Dn2Nz 全覆盖，跳过 B1 清零；只有尾块才清零补齐无效区域。
        if (geometry.curN != geometry.nAlign || geometry.curCout != geometry.curCoutAlign) {
            ZeroL1Tensor(b1);
        }
        LoadDenseDedyToA1(work, geometry, a1);
        LoadDenseFilterToB1(geometry, b1);
        LoadDenseBiasToL1(geometry, biasL1);
        PipeBarrier<PIPE_MTE2>();
        SetFlag<HardEvent::MTE2_MTE1>(a1Event);
        SetFlag<HardEvent::MTE2_MTE1>(ONE_DIM_W_TILE_DENSE_B_EVENT);
        WaitFlag<HardEvent::MTE2_MTE1>(a1Event);
        WaitFlag<HardEvent::MTE2_MTE1>(ONE_DIM_W_TILE_DENSE_B_EVENT);

        WaitFlag<HardEvent::M_MTE1>(ONE_DIM_W_TILE_DENSE_B_EVENT);
        // B2 与 biasBT 在 inner-M 循环外只装载一次，供同一 W tile 的所有 M 子块复用。
        LoadDenseB1ToB2(geometry, b1, b2);
        LoadDenseBiasToBT(geometry, biasL1, biasBT);
        SetFlag<HardEvent::MTE1_MTE2>(ONE_DIM_W_TILE_DENSE_B_EVENT);
        SetFlag<HardEvent::MTE1_M>(ONE_DIM_W_TILE_DENSE_B_EVENT);
        WaitFlag<HardEvent::MTE1_M>(ONE_DIM_W_TILE_DENSE_B_EVENT);

        for (uint32_t inner = 0; inner < innerCount; ++inner) {
            geometry.innerMStart = inner * tiling_->baseM;
            geometry.curM = MinU32(tiling_->baseM, geometry.curW - geometry.innerMStart);
            geometry.mAlign = AlignUp16(geometry.curM);
            // 两个 C0 bank 交替计算和 Fixpipe，避免相邻 inner-M 串行等待同一 C0。
            const event_t c0Event = static_cast<event_t>(inner & 1U);
            LocalTensor<dedyType> a2(TPosition::A2, 0, tiling_->baseM * tiling_->baseK);
            LocalTensor<L0cT> c0(TPosition::CO1, (inner & 1U) * c0BankBytes,
                                  c0BankBytes / sizeof(L0cT));
            WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
            LoadDenseA1ToA2(geometry, a1, a2);
            if (inner + 1U == innerCount) {
                SetFlag<HardEvent::MTE1_MTE2>(a1Event);
            }
            SetFlag<HardEvent::MTE1_M>(static_cast<event_t>(0));
            WaitFlag<HardEvent::MTE1_M>(static_cast<event_t>(0));
            WaitFlag<HardEvent::FIX_M>(c0Event);
            MmadDenseFullK(geometry, a2, b2, biasBT, c0);
            SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
            if (inner + 1U == innerCount) {
                SetFlag<HardEvent::M_MTE1>(ONE_DIM_W_TILE_DENSE_B_EVENT);
            }
            SetFlag<HardEvent::M_FIX>(c0Event);
            WaitFlag<HardEvent::M_FIX>(c0Event);
            StoreDenseResult(work, geometry, c0);
            SetFlag<HardEvent::FIX_M>(c0Event);
        }
    }

    __aicore__ inline void ProcessDenseFullK(uint64_t blockIdx, uint64_t usedCoreNum) const
    {
        // 初始化 A1/B1、L0A/B2 和双 C0 的可写状态，末尾逐项 drain，保证跨 work 不提前覆写。
        for (uint32_t bank = 0; bank < tiling_->al1Pbuffer; ++bank) {
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(bank));
        }
        SetFlag<HardEvent::MTE1_MTE2>(ONE_DIM_W_TILE_DENSE_B_EVENT);
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        SetFlag<HardEvent::M_MTE1>(ONE_DIM_W_TILE_DENSE_B_EVENT);
        SetFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
        SetFlag<HardEvent::FIX_M>(static_cast<event_t>(1));

        const uint64_t wTileCount = CeilDivU64(tiling_->wi, tiling_->singleCoreM);
        const uint64_t nTileCount = CeilDivU64(tiling_->cin, tiling_->baseN);
        const uint64_t workItems = static_cast<uint64_t>(tiling_->batch) * nTileCount * wTileCount;
        // block-stride 分配保证每个 work item 恰好执行一次，并允许任务数超过物理 AIC 数。
        uint64_t rounds = workItems / usedCoreNum;
        const uint64_t tailCount = workItems - rounds * usedCoreNum;
        if (blockIdx < tailCount) {
            ++rounds;
        }
        uint64_t basic = blockIdx;
        for (uint32_t round = 0; round < rounds; ++round) {
            OneDimWTileDenseWorkCoord work;
            DecodeDenseWork(basic, wTileCount, nTileCount, work);
            ComputeDenseFullKWork(work, round);
            basic += usedCoreNum;
        }

        for (uint32_t bank = 0; bank < tiling_->al1Pbuffer; ++bank) {
            WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(bank));
        }
        WaitFlag<HardEvent::MTE1_MTE2>(ONE_DIM_W_TILE_DENSE_B_EVENT);
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        WaitFlag<HardEvent::M_MTE1>(ONE_DIM_W_TILE_DENSE_B_EVENT);
        WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
        WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(1));
    }

    __aicore__ inline void DecodeWork(uint64_t basic, uint64_t wTileCount, OneDimWTileWorkCoord& work) const
    {
        work.wIdx = static_cast<uint32_t>(basic % wTileCount);
        const uint64_t batchGroup = basic / wTileCount;
        work.group = static_cast<uint32_t>(batchGroup % tiling_->group);
        work.batch = static_cast<uint32_t>(batchGroup / tiling_->group);
    }

    __aicore__ inline void DeriveGeometry(const OneDimWTileWorkCoord& work, OneDimWTileGeometry& geometry) const
    {
        geometry.wStart = static_cast<uint64_t>(work.wIdx) * tiling_->singleCoreM;
        geometry.curW = MinU32(static_cast<uint32_t>(tiling_->singleCoreM),
                               static_cast<uint32_t>(tiling_->wi - geometry.wStart));
        geometry.localA1W = AlignUp16(geometry.curW) + tiling_->kwDilation - 1U;
        geometry.curN = tiling_->cinG;
        geometry.nAlign = tiling_->baseN;
    }

    __aicore__ inline uint32_t GetAlignedCout() const
    {
        return AlignUp(tiling_->coutG, tiling_->c0);
    }

    __aicore__ inline uint32_t GetA1ElementCount() const
    {
        const uint64_t maxA1W = tiling_->singleCoreM + tiling_->kwDilation - 1U;
        return static_cast<uint32_t>(maxA1W * GetAlignedCout());
    }

    __aicore__ inline uint32_t GetB1ElementCount() const
    {
        return tiling_->baseN * GetAlignedCout() * tiling_->wk;
    }

    __aicore__ inline uint32_t GetB1OffsetBytes() const
    {
        return tiling_->al1Pbuffer * GetA1ElementCount() * sizeof(dedyType);
    }

    template <typename dataType>
    __aicore__ inline void ZeroL1Tensor(const LocalTensor<dataType>& tensor) const
    {
        const uint32_t len = tensor.GetSize() * sizeof(dataType);
        if constexpr (std::is_same<dataType, hifloat8_t>::value ||
                      std::is_same<dataType, fp8_e4m3fn_t>::value) {
            Fill(tensor.template ReinterpretCast<uint16_t>(),
                 {1, static_cast<uint16_t>(len / ONE_BLK_SIZE), 0, 0});
        } else {
            InitConstValueParams<dataType> params;
            params.repeatTimes = 1;
            params.blockNum = static_cast<uint16_t>(len / ONE_BLK_SIZE);
            params.dstGap = 0;
            params.initValue = static_cast<dataType>(0);
            Fill(tensor, params);
        }
    }

    __aicore__ inline void ZeroL1(LocalTensor<dedyType>& a1, LocalTensor<filterType>& b1) const
    {
        ZeroL1Tensor(a1);
        ZeroL1Tensor(b1);
        PipeBarrier<PIPE_MTE2>();
    }

    __aicore__ inline void LoadDedyToA1(const OneDimWTileWorkCoord& work, const OneDimWTileGeometry& geometry,
                                        LocalTensor<dedyType>& a1) const
    {
        const int64_t planeStart =
            static_cast<int64_t>(geometry.wStart) - static_cast<int64_t>(tiling_->backpropPadLeft);
        const int64_t planeEnd = planeStart + static_cast<int64_t>(geometry.localA1W) - 1;
        const int64_t validStart = planeStart > 0 ? planeStart : 0;
        const int64_t maxExpanded = static_cast<int64_t>(tiling_->woExpand) - 1;
        const int64_t validEnd = planeEnd < maxExpanded ? planeEnd : maxExpanded;
        if (validStart > validEnd) {
            return;
        }

        const uint32_t owStart =
            static_cast<uint32_t>(CeilDivU64(static_cast<uint64_t>(validStart), tiling_->strideW));
        const uint32_t owEnd = MinU32(tiling_->wo - 1U, static_cast<uint32_t>(validEnd / tiling_->strideW));
        if (owStart > owEnd) {
            return;
        }
        const uint32_t srcCols = owEnd - owStart + 1U;
        const uint32_t dstCol =
            static_cast<uint32_t>(static_cast<int64_t>(owStart) * tiling_->strideW - planeStart);
        const uint32_t globalCoutStart = work.group * tiling_->coutG;
        const uint32_t dstOffset = dstCol * tiling_->c0;

        if constexpr (NCDHW_IO) {
            const uint64_t srcOffset = static_cast<uint64_t>(work.batch) * tiling_->cout * tiling_->wo +
                                       static_cast<uint64_t>(globalCoutStart) * tiling_->wo + owStart;
            Dn2NzParams params;
            params.dnNum = 1;
            params.nValue = static_cast<uint16_t>(srcCols);
            params.dValue = tiling_->coutG;
            params.srcDnMatrixStride = tiling_->wo;
            params.srcDValue = tiling_->wo;
            params.dstNzMatrixStride = geometry.localA1W * tiling_->c0;
            params.dstNzC0Stride = static_cast<uint16_t>(geometry.localA1W);
            params.dstNzNStride = static_cast<uint16_t>(tiling_->strideW);
            DataCopy(a1[dstOffset], dedyGm_[srcOffset], params);
        } else {
            const uint64_t srcOffset = static_cast<uint64_t>(work.batch) * tiling_->wo * tiling_->cout +
                                       static_cast<uint64_t>(owStart) * tiling_->cout + globalCoutStart;
            Nd2NzParams params;
            params.ndNum = 1;
            params.nValue = static_cast<uint16_t>(srcCols);
            params.dValue = tiling_->coutG;
            params.srcNdMatrixStride = tiling_->wo * tiling_->cout;
            params.srcDValue = tiling_->cout;
            params.dstNzMatrixStride = geometry.localA1W * tiling_->c0;
            params.dstNzC0Stride = static_cast<uint16_t>(geometry.localA1W);
            params.dstNzNStride = static_cast<uint16_t>(tiling_->strideW);
            DataCopy(a1[dstOffset], dedyGm_[srcOffset], params);
        }
    }

    __aicore__ inline void LoadFilterToB1(const OneDimWTileWorkCoord& work, const OneDimWTileGeometry& geometry,
                                          LocalTensor<filterType>& b1) const
    {
        const uint32_t globalCoutStart = work.group * tiling_->coutG;
        if constexpr (filterFormat == FORMAT_NCDHW) {
            const uint64_t srcOffset = static_cast<uint64_t>(globalCoutStart) * tiling_->cinG * tiling_->wk;
            Dn2NzParams params;
            params.dnNum = static_cast<uint16_t>(geometry.curN);
            params.nValue = static_cast<uint16_t>(tiling_->wk);
            params.dValue = tiling_->coutG;
            params.srcDnMatrixStride = tiling_->wk;
            params.srcDValue = static_cast<uint64_t>(tiling_->cinG) * tiling_->wk;
            params.dstNzMatrixStride = tiling_->c0;
            params.dstNzC0Stride = static_cast<uint16_t>(tiling_->wk * geometry.nAlign);
            params.dstNzNStride = static_cast<uint16_t>(geometry.nAlign);
            DataCopy(b1, filterGm_[srcOffset], params);
        } else if constexpr (filterFormat == FORMAT_NDHWC) {
            const uint64_t srcOffset = static_cast<uint64_t>(globalCoutStart) * tiling_->wk * tiling_->cinG;
            Dn2NzParams params;
            params.dnNum = static_cast<uint16_t>(tiling_->wk);
            params.nValue = static_cast<uint16_t>(geometry.curN);
            params.dValue = tiling_->coutG;
            params.srcDnMatrixStride = tiling_->cinG;
            params.srcDValue = static_cast<uint64_t>(tiling_->wk) * tiling_->cinG;
            params.dstNzMatrixStride = geometry.nAlign * tiling_->c0;
            params.dstNzC0Stride = static_cast<uint16_t>(tiling_->wk * geometry.nAlign);
            params.dstNzNStride = 1;
            DataCopy(b1, filterGm_[srcOffset], params);
        } else {
            const uint64_t srcOffset = globalCoutStart;
            Nd2NzParams params;
            params.ndNum = static_cast<uint16_t>(tiling_->wk);
            params.nValue = static_cast<uint16_t>(geometry.curN);
            params.dValue = tiling_->coutG;
            params.srcNdMatrixStride = static_cast<uint64_t>(tiling_->cinG) * tiling_->cout;
            params.srcDValue = tiling_->cout;
            params.dstNzMatrixStride = geometry.nAlign * tiling_->c0;
            params.dstNzC0Stride = static_cast<uint16_t>(tiling_->wk * geometry.nAlign);
            params.dstNzNStride = 1;
            DataCopy(b1, filterGm_[srcOffset], params);
        }
    }

    __aicore__ inline void LoadA1ToA2(const OneDimWTileGeometry& geometry, LocalTensor<dedyType>& a1,
                                      LocalTensor<dedyType>& a2) const
    {
        const uint32_t fullK = GetAlignedCout() * tiling_->wk;
        LoadData3DParamsV2<dedyType> params;
        params.filterH = 1;
        params.filterW = static_cast<uint8_t>(tiling_->wk);
        params.filterSizeH = false;
        params.filterSizeW = false;
        params.dilationFilterH = 1;
        params.dilationFilterW = static_cast<uint8_t>(tiling_->dilationW);
        params.channelSize = static_cast<uint16_t>(GetAlignedCout());
        params.l1H = 1;
        params.l1W = static_cast<uint16_t>(geometry.localA1W);
        params.padList[0] = 0;
        params.padList[1] = 0;
        params.padList[2] = 0;
        params.padList[3] = 255;
        params.strideH = 1;
        params.strideW = 1;
        params.mStartPt = static_cast<uint16_t>(geometry.innerMStart);
        params.mExtension = static_cast<uint16_t>(geometry.mAlign);
        params.kStartPt = 0;
        params.kExtension = static_cast<uint16_t>(fullK);
        params.enTranspose = false;
        params.enSmallK = false;
        params.fMatrixCtrl = false;

        LoadDataRepeatParamWithStride repeat;
        repeat.repeatStride = 0;
        repeat.repeatTime = 1;
        repeat.repeatMode = 0;
        repeat.dstStride = static_cast<uint16_t>(CeilDivU64(geometry.mAlign, 16U));
        SetLoadDataRepeatWithStride(repeat);
        LoadDataWithStride(a2, a1, params);
    }

    __aicore__ inline void LoadB1ToB2(const OneDimWTileGeometry& geometry, LocalTensor<filterType>& b1,
                                      LocalTensor<filterType>& b2) const
    {
        const uint32_t blockBaseN = geometry.nAlign / 16U;
        const uint32_t blockSize = tiling_->c0 * 16U;
        const uint32_t coutBlocks = GetAlignedCout() / tiling_->c0;
        uint32_t dstOffset = 0;
        LoadData2DParamsV2 params;
        params.ifTranspose = false;
        params.srcStride = -static_cast<int32_t>(blockBaseN);
        params.mStep = static_cast<uint16_t>(blockBaseN);
        params.dstStride = static_cast<uint16_t>(blockBaseN);
        for (uint32_t coutBlock = 0; coutBlock < coutBlocks; ++coutBlock) {
            const uint32_t groupBegin = coutBlock * tiling_->wk;
            params.kStartPosition = groupBegin;
            params.mStartPosition = (tiling_->wk - 1U) * blockBaseN;
            params.kStep = static_cast<uint16_t>(tiling_->wk);
            LoadData(b2[dstOffset], b1, params);
            dstOffset += tiling_->wk * blockBaseN * blockSize;
        }
    }

    __aicore__ inline void MmadTile(const OneDimWTileGeometry& geometry, LocalTensor<dedyType>& a2,
                                    LocalTensor<filterType>& b2, LocalTensor<L0cT>& c0) const
    {
        MmadParams params;
        params.m = static_cast<uint16_t>(geometry.mAlign);
        params.n = static_cast<uint16_t>(geometry.nAlign);
        params.k = static_cast<uint16_t>(GetAlignedCout() * tiling_->wk);
        params.cmatrixSource = false;
        params.cmatrixInitVal = true;
        params.isBias = false;
#if __FIXED_POINT_ONLY_CUBE_TO_L0C__
        if constexpr (FP16_DTYPE) {
            params.fixShiftVal = tiling_->fixedShiftVal;
        }
#endif
        Mmad(c0, a2, b2, params);
    }

    template <CO2Layout layout>
    __aicore__ inline void SetFixpipeQuant(FixpipeParamsC310<layout>& params) const
    {
#if __FIXED_POINT_ONLY_CUBE_TO_L0C__
        if constexpr (FP16_DTYPE) {
            params.fixShiftVal = ONE_DIM_W_TILE_SHIFT_VALUE_LEN - static_cast<uint8_t>(tiling_->fixedShiftVal);
        }
#endif
        if constexpr (BF16_DTYPE) {
            params.quantPre = QuantMode_t::F322BF16;
        } else if constexpr (FP16_DTYPE && std::is_same<L0cT, int32_t>::value) {
            params.quantPre = QuantMode_t::DEQF16;
            params.deqScalar = ONE_DIM_W_TILE_DQ_SCALAR_QF_ONE;
        } else if constexpr (FP16_DTYPE) {
            params.quantPre = QuantMode_t::F322F16;
        } else if constexpr (HIF8_DTYPE) {
            params.quantPre = QuantMode_t::QF322HIF8_PRE;
            params.deqScalar = ONE_DIM_W_TILE_DQ_SCALAR_ONE;
        } else if constexpr (FP8_DTYPE) {
            params.quantPre = QuantMode_t::QF322FP8_PRE;
            params.deqScalar = ONE_DIM_W_TILE_DQ_SCALAR_ONE;
        } else {
            params.quantPre = QuantMode_t::NoQuant;
        }
    }

    __aicore__ inline void StoreResult(const OneDimWTileWorkCoord& work, const OneDimWTileGeometry& geometry,
                                       LocalTensor<L0cT>& c0) const
    {
        const uint32_t globalCinStart = work.group * tiling_->cinG;
        if constexpr (NCDHW_IO) {
            FixpipeParamsC310<CO2Layout::COLUMN_MAJOR> params;
            params.params.dnNum = 1;
            params.params.srcNzMatrixStride = 0;
            params.params.dstDnMatrixStride = 0;
            params.params.srcNzC0Stride = 1;
            params.mSize = static_cast<uint16_t>(geometry.curM);
            params.nSize = static_cast<uint16_t>(geometry.curN);
            params.srcStride = static_cast<uint16_t>(geometry.mAlign);
            params.dstStride = tiling_->wi;
            SetFixpipeQuant(params);
            const uint64_t dstOffset = static_cast<uint64_t>(work.batch) * tiling_->cin * tiling_->wi +
                                       static_cast<uint64_t>(globalCinStart) * tiling_->wi + geometry.wStart +
                                       geometry.innerMStart;
            Fixpipe<yType, L0cT, CFG_COLUMN_MAJOR>(yGm_[dstOffset], c0, params);
        } else {
            FixpipeParamsC310<CO2Layout::ROW_MAJOR> params;
            params.params.ndNum = 1;
            params.mSize = static_cast<uint16_t>(geometry.curM);
            params.nSize = static_cast<uint16_t>(geometry.curN);
            params.srcStride = static_cast<uint16_t>(geometry.mAlign);
            params.dstStride = tiling_->cin;
            SetFixpipeQuant(params);
            const uint64_t dstOffset = static_cast<uint64_t>(work.batch) * tiling_->wi * tiling_->cin +
                                       (geometry.wStart + geometry.innerMStart) * tiling_->cin + globalCinStart;
            Fixpipe<yType, L0cT, CFG_ROW_MAJOR>(yGm_[dstOffset], c0, params);
        }
    }

    __aicore__ inline void ComputeWork(const OneDimWTileWorkCoord& work) const
    {
        OneDimWTileGeometry geometry;
        DeriveGeometry(work, geometry);

        const uint32_t a1ElementCount = GetA1ElementCount();
        const uint32_t b1ElementCount = GetB1ElementCount();
        const uint32_t fullK = GetAlignedCout() * tiling_->wk;
        LocalTensor<dedyType> a1(TPosition::A1, 0, a1ElementCount);
        LocalTensor<filterType> b1(TPosition::B1, GetB1OffsetBytes(), b1ElementCount);
        LocalTensor<dedyType> a2(TPosition::A2, 0, tiling_->baseM * fullK);
        LocalTensor<filterType> b2(TPosition::B2, 0, tiling_->baseN * fullK);
        LocalTensor<L0cT> c0(TPosition::CO1, 0, tiling_->baseM * tiling_->baseN);

        WaitFlag<HardEvent::MTE1_MTE2>(ONE_DIM_W_TILE_L1_FREE_EVENT);
        ZeroL1(a1, b1);
        LoadDedyToA1(work, geometry, a1);
        LoadFilterToB1(work, geometry, b1);
        SetFlag<HardEvent::MTE2_MTE1>(ONE_DIM_W_TILE_L1_READY_EVENT);
        WaitFlag<HardEvent::MTE2_MTE1>(ONE_DIM_W_TILE_L1_READY_EVENT);

        for (uint32_t inner = 0; inner < geometry.curW; inner += tiling_->baseM) {
            geometry.innerMStart = inner;
            geometry.curM = MinU32(tiling_->baseM, geometry.curW - inner);
            geometry.mAlign = AlignUp16(geometry.curM);

            WaitFlag<HardEvent::M_MTE1>(ONE_DIM_W_TILE_L0_FREE_EVENT);
            LoadA1ToA2(geometry, a1, a2);
            LoadB1ToB2(geometry, b1, b2);
            if (inner + tiling_->baseM >= geometry.curW) {
                SetFlag<HardEvent::MTE1_MTE2>(ONE_DIM_W_TILE_L1_FREE_EVENT);
            }
            SetFlag<HardEvent::MTE1_M>(ONE_DIM_W_TILE_L0_READY_EVENT);
            WaitFlag<HardEvent::MTE1_M>(ONE_DIM_W_TILE_L0_READY_EVENT);

            WaitFlag<HardEvent::FIX_M>(ONE_DIM_W_TILE_C0_FREE_EVENT);
            MmadTile(geometry, a2, b2, c0);
            SetFlag<HardEvent::M_MTE1>(ONE_DIM_W_TILE_L0_FREE_EVENT);
            SetFlag<HardEvent::M_FIX>(ONE_DIM_W_TILE_C0_READY_EVENT);
            WaitFlag<HardEvent::M_FIX>(ONE_DIM_W_TILE_C0_READY_EVENT);
            StoreResult(work, geometry, c0);
            SetFlag<HardEvent::FIX_M>(ONE_DIM_W_TILE_C0_FREE_EVENT);
        }
    }
};

} // namespace AscendC

#endif // CONV3D_BACKPROP_INPUT_1D_W_TILE_H
