/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CONV3D_BACKPROP_INPUT_SMALL_KERNEL_ADVANCE_H
#define CONV3D_BACKPROP_INPUT_SMALL_KERNEL_ADVANCE_H

#include "../../../inc/macro.h"

namespace AscendC {

// ==================== small kernel 常量 ====================
constexpr uint64_t CONV3D_DX_SMALL_DQ_SCALAR_QF_ONE = 0x37800000;
constexpr uint32_t SMALL_KERNEL_L0_AB_BUF_SIZE = 64 * 1024;
constexpr uint32_t SMALL_KERNEL_L0C_BUF_SIZE = 256 * 1024;
constexpr uint8_t SHIFT_VALUE_LEN = 58;
constexpr uint8_t FILTER_SIZE_BIT_SHIFT = 8;
constexpr uint8_t FILTER_SIZE_BIT_MASK = 0xFF;
constexpr uint32_t SMALL_KERNEL_MN_PIPE_BARRIER_THRESHOLD = 2560;
constexpr uint8_t PAD_LIST_IDX_LEFT = 0;
constexpr uint8_t PAD_LIST_IDX_RIGHT = 1;
constexpr uint8_t PAD_LIST_IDX_UP = 2;
constexpr uint8_t PAD_LIST_IDX_DOWN = 3;
constexpr uint8_t LOAD3D_PAD_DOWN_VALUE = 255;
// Bias 在 L1 中需按 64B 对齐存放：紧随其后的缩放因子数据起始地址要求 64B 对齐，否则触发 AIC 异常。
// 32B（ONE_BLK_SIZE）对齐无法满足该约束，故偏置区长度按 64B 向上取整。
constexpr uint32_t SMALL_KERNEL_BIAS_L1_ALIGN_BYTES = 64;
constexpr uint32_t SMALL_KERNEL_GROUP_HALF_UB_SIZE = (TOTAL_UB_SIZE - VECTOR_REG_WIDTH) / 2;
constexpr uint8_t SMALL_KERNEL_RESIDENT_B0_MASK = 0x1;
constexpr uint8_t SMALL_KERNEL_B1_RESIDENT_MASK = 0x2;
static_assert(SMALL_KERNEL_GROUP_HALF_UB_SIZE % ONE_BLK_SIZE == 0, "group static UB buffers must be 32-byte aligned");
static_assert(2 * SMALL_KERNEL_GROUP_HALF_UB_SIZE + VECTOR_REG_WIDTH <= TOTAL_UB_SIZE,
              "group static UB layout must fit");

// ==================== small-kernel 静态事件号表（按 HardEvent 流水对独立编址） ====================
// A1/L0/C0 use 0/1, AUX uses 2, and tiled B1 owns 3/4.  Cross-core flags use a separate scoreboard.
// 事件号只在同一 HardEvent 对内唯一；不同对之间同号互不相干。
//
//   pipe 流水与事件拓扑（group=1 主路径）：
//
//   MTE2 ──A1 ready(0/1)──> MTE1 ──L0 ready(0/1)──> M ──M_FIX(0/1)──> FIX ──FIX_M(0/1)──> (回 M)
//     ^                       ^ |  \─ResB0(2)────────┘ |                  |
//     └──────A1 free(0/1)──────┘ └─B1 serial(2)────────┼──channel-wise───┘
//                                (nIdx 切换前 B1 读净)    (MTE2_FIX/FIX_MTE2: 0)
//
//   A1 pack 双缓冲：MTE2 装载 ping(0)，M 消费的同时装载 pong(1)，交替进行；
//   serial(2) 仅在 B1 将被 MTE2 覆盖（nIdx 切换）前等待最后一个 K 块 Mmad 读净 B1。
//   L0A/L0B bank 乒乓：free(0/1) 由 M 释放、MTE1 消费；ready(0/1) 由 MTE1 置位、M 消费。
//   L0C 双 bank：M_FIX/FIX_M 按 bank 独立握手，Mmad 与 Fixpipe 跨子块流水；
//   非双 bank 时两对退化为单号（BANK0），与 bank0 共用。
constexpr event_t LOCAL_EVT_SLOT0 = static_cast<event_t>(0);
constexpr event_t LOCAL_EVT_SLOT1 = static_cast<event_t>(1);
constexpr event_t LOCAL_EVT_AUX = static_cast<event_t>(2);
constexpr event_t LOCAL_EVT_B1_SLOT0 = static_cast<event_t>(3);
constexpr event_t LOCAL_EVT_B1_SLOT1 = static_cast<event_t>(4);
constexpr uint8_t GROUP_B1_READY_FLAG0 = 6;
constexpr uint8_t GROUP_B1_READY_FLAG1 = 8;
constexpr uint8_t GROUP_B1_FREE_FLAG0 = 7;
constexpr uint8_t GROUP_B1_FREE_FLAG1 = 9;

template <typename filterType, int filterFormat, typename dedyType, int dedyFormat, typename yType, int yFormat,
          typename biasType, int biasFormat, uint8_t b2Condition, uint8_t kernelSplitMode, uint8_t groupMode,
          uint8_t b1Condition = TPL_GM_TO_L1, bool enableC04Flag = false, typename scale0Type = uint64_t,
          int scale0Format = FORMAT_MAX, typename y1Type = yType, typename scale1Type = scale0Type,
          int scale1Format = scale0Format>
class Conv3dDxSmallKernel {
public:
    using L0cT = typename Convolution3DBackprop::GetDstType<dedyType>::Type;
    using GroupGatherIndexT = typename AscendC::Conditional<AscendC::IsSameType<filterType, float>::value, uint32_t,
                                                            uint16_t>::type;

    __aicore__ inline Conv3dDxSmallKernel() {}

    __aicore__ inline void Init(GM_ADDR filter, GM_ADDR dedy, GM_ADDR y, GM_ADDR workSpace,
                                const Conv3DBackpropInputArch35TilingData& tilingData, GM_ADDR bias = nullptr,
                                GM_ADDR scale0 = nullptr, GM_ADDR y1 = nullptr, GM_ADDR scale1 = nullptr)
    {
        hasBias_ = bias != nullptr;
        (void)workSpace;
        tiling_ = &tilingData;
        filterGm_.SetGlobalBuffer((__gm__ filterType*)filter);
        dedyGm_.SetGlobalBuffer((__gm__ dedyType*)dedy);
        yGm_.SetGlobalBuffer((__gm__ yType*)y);
        if (tilingData.dualOutput != 0 && y1 != nullptr) {
            y1Gm_.SetGlobalBuffer((__gm__ y1Type*)y1);
            hasSecondOutput_ = true;
        }
        if (unlikely(hasBias_)) {
            biasGm_.SetGlobalBuffer((__gm__ biasType*)bias);
        }
        if constexpr (GetScaleFormat(scale0Format) != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
            scale0Gm_.SetGlobalBuffer((__gm__ scale0Type*)scale0);
        }
        if constexpr (GetScaleFormat(scale1Format) != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
            if (scale1 != nullptr) {
                scale1Gm_.SetGlobalBuffer((__gm__ scale1Type*)scale1);
            }
        }
        ComputeScalarTiling();
    }

    __aicore__ inline void Process()
    {
        if constexpr (groupMode == TPL_GROUP_MODE_ENLARGE) {
            if ASCEND_IS_AIV_SCALAR {
                if (GetSubBlockIdx() == 0 && GetAicBlockIdx() < usedCoreNum_) {
                    ProcessGroupVector();
                }
                return;
            }
        }
        if ASCEND_IS_AIV_SHOULD_RETURN {
            return;
        }

        if (GetAicBlockIdx() >= usedCoreNum_) {
            return;
        }

        CalSmallBlock();
    }

protected:
#include "../convolution_3d_backprop/conv3d_bp_small_kernel_func.h"

    const Conv3DBackpropInputArch35TilingData* tiling_ = nullptr;
    GlobalTensor<filterType> filterGm_;
    GlobalTensor<dedyType> dedyGm_;
    GlobalTensor<yType> yGm_;
    GlobalTensor<y1Type> y1Gm_;
    GlobalTensor<biasType> biasGm_;
    GlobalTensor<scale0Type> scale0Gm_;
    GlobalTensor<scale1Type> scale1Gm_;

    // ---------- L1 / L0 布局派生量 ----------
    // L1 布局（顺序固定，B1 起始 = a1Pbuffer_ 份 A1 pack 之后）：
    //
    //   +-----------+-----------+--------+--------+--------+---------+--------+
    //   | A1 ping   | A1 pong   | B1 ... | bias   | scale0 | (scale1)| AIV UB |
    //   | (pack)    | (可选)    | 窗口×n | 64B对齐|        |         | group用 |
    //   +-----------+-----------+--------+--------+--------+---------+--------+
    //   B1 驻留时窗口区扩展为 nCnt 份（窗口 w = 基址 + w*b1ElemCount_）；
    //   非驻留时仅当前 nIdx 一份，切换 nIdx 由 MTE2 覆盖重装。
    bool hasBias_ = false;
    bool hasSecondOutput_ = false;
    uint64_t hiWi_ = 0;
    uint64_t diHiWi_ = 0;
    uint64_t doHoWo_ = 0;
    uint64_t hoExpand_ = 0;
    uint64_t woExpand_ = 0;
    uint64_t hkWk_ = 0;
    uint64_t mCnt_ = 0;
    uint64_t nCnt_ = 0;
    uint64_t usedCoreNum_ = 0;
    uint64_t calRound_ = 0;
    uint64_t tailCnt_ = 0;
    uint32_t coutAlign_ = 0;
    uint32_t kTotal_ = 0;
    uint32_t kIter_ = 0;
    uint32_t a1ElemCount_ = 0;
    uint32_t a1BufBytes_ = 0;
    uint32_t a1Pbuffer_ = 1;
    uint32_t b1OffBytes_ = 0;
    uint32_t b1ElemCount_ = 0;
    uint32_t b1Pbuffer_ = 1;
    uint32_t al0BufBytes_ = 0;
    uint32_t bl0BufBytes_ = 0;
    uint32_t l0Pbuffer_ = 1;
    uint32_t a0Pbuffer_ = 1;
    uint32_t b0Pbuffer_ = 1;
    // ---------- 模式开关（Host tiling 决策，Kernel 仅校验/派生） ----------
    // resident B0：全量 B0 [kTotal, baseN] 常驻 L0B 单 bank，nIdx 不变即零重装。
    bool residentB0_ = false;
    uint32_t residentB0NIdx_ = UINT32_MAX;
    uint32_t fullB0ElemCount_ = 0;
    // B1 驻留（smallKernelFlags bit1，由 Host 容量判定下发）：B1 采用窗口化布局，
    // 第 w 个 N 窗口位于 B1 基址 + w*b1ElemCount_，窗口内部与 per-nIdx 重装模式逐字节一致，
    // LoadBL0/bias/scale 寻址无需感知。按需装载 + b1LoadedMask_ 位图去重，装后驻留不覆盖。
    bool b1FullLoad_ = false;
    uint32_t b1LoadedMask_ = 0;
    uint32_t b1FullElemCount_ = 0;

    // ---------- L0C 双 bank ----------
    // 单个子块 L0C tile 两份能放进 L0C 时启用；Mmad 与 Fixpipe 按 bank 乒乓，消除子块间 FIX 等待。
    bool l0cDb_ = false;
    uint32_t l0cBankBytes_ = 0;
    bool l0cBankFirstUse_[2];
    uint64_t l0cBlockIdx_ = 0;

    // ==================== 公共 / Normal ====================
    __aicore__ inline void ComputeScalarTiling()
    {
        hiWi_ = static_cast<uint64_t>(tiling_->hi) * tiling_->wi;
        diHiWi_ = static_cast<uint64_t>(tiling_->di) * hiWi_;
        uint64_t hoWo = static_cast<uint64_t>(tiling_->ho) * tiling_->wo;
        doHoWo_ = static_cast<uint64_t>(tiling_->dout) * hoWo;
        hoExpand_ = (static_cast<uint64_t>(tiling_->ho) - 1) * tiling_->strideH + 1;
        woExpand_ = (static_cast<uint64_t>(tiling_->wo) - 1) * tiling_->strideW + 1;
        hkWk_ = static_cast<uint64_t>(tiling_->hk) * tiling_->wk;
        uint32_t smallCout = tiling_->oriGroup > 1 ? tiling_->coutG : tiling_->cout;
        coutAlign_ = static_cast<uint32_t>(
            DivCeil(static_cast<uint64_t>(smallCout), static_cast<uint64_t>(tiling_->c0)) * tiling_->c0);
        kTotal_ = static_cast<uint32_t>(static_cast<uint64_t>(coutAlign_) * tiling_->hk * tiling_->wk);
        kIter_ = static_cast<uint32_t>(DivCeil(static_cast<uint64_t>(kTotal_), static_cast<uint64_t>(tiling_->baseK)));
        mCnt_ = DivCeil(hiWi_, tiling_->singleCoreM);
        nCnt_ = tiling_->oriGroup > 1 ?
                    1 :
                    DivCeil(static_cast<uint64_t>(tiling_->cin), static_cast<uint64_t>(tiling_->singleCoreCin));
        uint64_t groupCnt = tiling_->oriGroup > 1 ? tiling_->group : 1;
        uint64_t smallTotalCnt = static_cast<uint64_t>(tiling_->batch) * groupCnt * mCnt_ * nCnt_;
        usedCoreNum_ = min(smallTotalCnt, tiling_->coreNum);
        calRound_ = usedCoreNum_ == 0 ? 0 : smallTotalCnt / usedCoreNum_;
        tailCnt_ = usedCoreNum_ == 0 ? 0 : smallTotalCnt - calRound_ * usedCoreNum_;
        uint64_t localHoExpand = CalSmallKernelLocalHo(tiling_->singleCoreM, tiling_->wi, tiling_->hk,
                                                       tiling_->dilationH, hoExpand_);
        a1ElemCount_ = static_cast<uint32_t>(localHoExpand * woExpand_ * coutAlign_);
        a1Pbuffer_ = tiling_->al1Pbuffer == 0 ? 1 : tiling_->al1Pbuffer;
        a1BufBytes_ = a1ElemCount_ * sizeof(dedyType);
        b1OffBytes_ = a1Pbuffer_ * a1BufBytes_;
        b1ElemCount_ = static_cast<uint32_t>(hkWk_ * coutAlign_ * tiling_->baseN);
        b1Pbuffer_ = tiling_->bl1Pbuffer == 0 ? 1 : tiling_->bl1Pbuffer;
        l0Pbuffer_ = min(tiling_->al0Pbuffer, tiling_->bl0Pbuffer);
        if (l0Pbuffer_ == 0) {
            l0Pbuffer_ = 1;
        }
        uint64_t fullB0Elems = static_cast<uint64_t>(kTotal_) * tiling_->baseN;
        uint64_t fullB0Bytes = fullB0Elems * sizeof(filterType);
        bool residentFormat = false;
        if constexpr (filterFormat == FORMAT_NDHWC) {
            residentFormat = true;
        }
        residentB0_ = (tiling_->smallKernelFlags & SMALL_KERNEL_RESIDENT_B0_MASK) != 0 && tiling_->oriGroup == 1 &&
                      residentFormat && tiling_->al0Pbuffer == 2 && tiling_->bl0Pbuffer == 1 &&
                      tiling_->cl0Pbuffer == 1 && tiling_->al1Pbuffer <= 2 && tiling_->bl1Pbuffer == 1 &&
                      fullB0Elems <= UINT32_MAX && fullB0Bytes <= SMALL_KERNEL_L0_AB_BUF_SIZE;
        a0Pbuffer_ = residentB0_ ? 2 : l0Pbuffer_;
        b0Pbuffer_ = residentB0_ ? 1 : l0Pbuffer_;
        fullB0ElemCount_ = residentB0_ ? static_cast<uint32_t>(fullB0Elems) : 0;
        al0BufBytes_ = SMALL_KERNEL_L0_AB_BUF_SIZE / a0Pbuffer_;
        bl0BufBytes_ = SMALL_KERNEL_L0_AB_BUF_SIZE / b0Pbuffer_;
        b1FullLoad_ = (tiling_->smallKernelFlags & SMALL_KERNEL_B1_RESIDENT_MASK) != 0 && tiling_->oriGroup == 1 &&
                      tiling_->cin > tiling_->singleCoreCin;
        b1LoadedMask_ = 0;
        b1FullElemCount_ = 0;
        if (b1FullLoad_) {
            uint64_t nCntTotal = DivCeil(static_cast<uint64_t>(tiling_->cin),
                                         static_cast<uint64_t>(tiling_->singleCoreCin));
            b1FullElemCount_ = static_cast<uint32_t>(nCntTotal * b1ElemCount_);
        }

        // 单个子块 L0C tile（对齐后的 computeM × baseN × L0cT）两份能放进 L0C 时启用双 bank。
        uint32_t l0cTileBytes = Convolution3DBackpropFunc::AlignUp16(tiling_->baseM) * tiling_->baseN * sizeof(L0cT);
        l0cDb_ = tiling_->cl0Pbuffer == 2 && l0cTileBytes != 0 &&
                 static_cast<uint64_t>(l0cTileBytes) * 2 <= SMALL_KERNEL_L0C_BUF_SIZE;
        l0cBankBytes_ = SMALL_KERNEL_L0C_BUF_SIZE / (l0cDb_ ? 2 : 1);
        l0cBankFirstUse_[0] = true;
        l0cBankFirstUse_[1] = true;
        l0cBlockIdx_ = 0;
    }

    // ==================== 事件号访问 ====================
    __aicore__ inline event_t GetA1EventId(uint32_t a1Buf) const
    {
        return a1Buf == 0 ? LOCAL_EVT_SLOT0 : LOCAL_EVT_SLOT1;
    }

    __aicore__ inline event_t GetL0EventId(uint32_t l0Buf) const
    {
        return l0Buf == 0 ? LOCAL_EVT_SLOT0 : LOCAL_EVT_SLOT1;
    }

    __aicore__ inline event_t GetB1EventId(uint32_t b1Buf) const
    {
        return b1Buf == 0 ? LOCAL_EVT_B1_SLOT0 : LOCAL_EVT_B1_SLOT1;
    }

    __aicore__ inline uint32_t GetB1OffBytes(uint32_t b1Buf) const
    {
        return b1OffBytes_ + b1Buf * b1ElemCount_ * sizeof(filterType);
    }

    __aicore__ inline uint8_t GetGroupB1ReadyFlag(uint32_t b1Buf) const
    {
        return b1Buf == 0 ? GROUP_B1_READY_FLAG0 : GROUP_B1_READY_FLAG1;
    }

    __aicore__ inline uint8_t GetGroupB1FreeFlag(uint32_t b1Buf) const
    {
        return b1Buf == 0 ? GROUP_B1_FREE_FLAG0 : GROUP_B1_FREE_FLAG1;
    }

    // L0C 双 bank 时按 bank 取独立事件号；非双 bank 统一退化为单号（BANK0）。
    __aicore__ inline event_t GetBankMFixId(uint8_t bank) const
    {
        return (l0cDb_ && bank != 0U) ? LOCAL_EVT_SLOT1 : LOCAL_EVT_SLOT0;
    }

    __aicore__ inline event_t GetBankFixMId(uint8_t bank) const
    {
        return (l0cDb_ && bank != 0U) ? LOCAL_EVT_SLOT1 : LOCAL_EVT_SLOT0;
    }

    __aicore__ inline LocalTensor<L0cT> GetBankC0(uint8_t bank) const
    {
        uint32_t bankBytes = l0cDb_ ? l0cBankBytes_ : SMALL_KERNEL_L0C_BUF_SIZE;
        uint32_t bankOffset = (l0cDb_ && bank != 0U) ? l0cBankBytes_ : 0;
        return LocalTensor<L0cT>(TPosition::CO1, bankOffset, bankBytes / sizeof(L0cT));
    }

    __aicore__ inline void DrainSmallBlockC0Banks()
    {
        if (!l0cDb_) {
            return;
        }
        for (uint32_t bank = 0; bank < 2; ++bank) {
            if (!l0cBankFirstUse_[bank]) {
                WaitFlag<HardEvent::FIX_M>(GetBankFixMId(static_cast<uint8_t>(bank)));
                l0cBankFirstUse_[bank] = true;
            }
        }
    }

    // ==================== L1 布局 helpers ====================
    __aicore__ inline static uint64_t CalSmallKernelLocalHo(uint64_t maxM, uint64_t wi, uint64_t hk, uint64_t dilationH,
                                                            uint64_t hoExpand)
    {
        uint64_t hiCount = DivCeil(maxM + wi - 1, wi);
        uint64_t receptiveHo = hiCount + (hk - 1) * dilationH;
        return min(receptiveHo, hoExpand);
    }

    __aicore__ inline uint32_t GetBiasL1OffBytes() const
    {
        // b1FullLoad_ 时 B1 区域按全量 cin 计（b1FullElemCount_），否则按 baseN 窗口计。
        uint32_t b1Elems = b1FullLoad_ ? b1FullElemCount_ : b1Pbuffer_ * b1ElemCount_;
        uint32_t afterB1 = b1OffBytes_ + b1Elems * sizeof(filterType);
        return (afterB1 + ONE_BLK_SIZE - 1) / ONE_BLK_SIZE * ONE_BLK_SIZE;
    }

    __aicore__ inline uint32_t GetBiasL1SizeBytes() const
    {
        // Bias 按 64B 对齐，保证后续缩放因子起始地址 64B 对齐，避免 AIC 异常。
        return DivCeil(tiling_->baseN * sizeof(biasType), SMALL_KERNEL_BIAS_L1_ALIGN_BYTES) *
               SMALL_KERNEL_BIAS_L1_ALIGN_BYTES;
    }

    __aicore__ inline uint32_t GetBiasL1ElemCount() const { return GetBiasL1SizeBytes() / sizeof(biasType); }

    __aicore__ inline uint32_t GetScale0L1OffBytes() const
    {
        uint32_t biasL1OffBytes = GetBiasL1OffBytes();
        uint32_t afterBias = hasBias_ ? biasL1OffBytes + GetBiasL1SizeBytes() : biasL1OffBytes;
        return (afterBias + ONE_BLK_SIZE - 1) / ONE_BLK_SIZE * ONE_BLK_SIZE;
    }

    __aicore__ inline uint32_t GetScale1L1OffBytes() const
    {
        uint32_t afterScale0 = GetScale0L1OffBytes();
        if constexpr (GetScaleFormat(scale0Format) != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
            if (tiling_->quantMode0 == static_cast<uint8_t>(Convolution3DBackprop::QuantMode::VECTOR_QUANT)) {
                afterScale0 += tiling_->baseN * sizeof(scale0Type);
            }
        }
        return (afterScale0 + ONE_BLK_SIZE - 1) / ONE_BLK_SIZE * ONE_BLK_SIZE;
    }

    __aicore__ inline bool IsVectorQuantPath() const
    {
        bool quant = false;
        if constexpr (GetScaleFormat(scale0Format) != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
            quant = quant ||
                    tiling_->quantMode0 == static_cast<uint8_t>(Convolution3DBackprop::QuantMode::VECTOR_QUANT);
        }
        if constexpr (GetScaleFormat(scale1Format) != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
            quant = quant ||
                    (hasSecondOutput_ &&
                     tiling_->quantMode1 == static_cast<uint8_t>(Convolution3DBackprop::QuantMode::VECTOR_QUANT));
        }
        return quant;
    }

    // ==================== 装载层：A1/B1/bias 进 L1 ====================
    __aicore__ inline void LoadSmallBlockB1(uint32_t nIdx, uint32_t b1Buf)
    {
        uint32_t nStart = nIdx * tiling_->singleCoreCin;
        uint32_t curN = tiling_->singleCoreCin;
        if (nStart + curN > tiling_->cin) {
            curN = tiling_->cin - nStart;
        }
        if (b1FullLoad_) {
            // 窗口化驻留：第 nIdx 个窗口位于 基址 + nIdx*b1ElemCount_，首次访问才装载
            // （b1LoadedMask_ 去重），装后驻留不被覆盖；后续同窗口任务零装载。
            if (nIdx >= 32 || (b1LoadedMask_ & (1UL << nIdx)) == 0) {
                LocalTensor<filterType> b1(
                    TPosition::B1, b1OffBytes_ + static_cast<uint64_t>(nIdx) * b1ElemCount_ * sizeof(filterType),
                    b1ElemCount_);
                LoadWeightL1(b1, nStart, curN, tiling_->baseN);
                if (nIdx < 32) {
                    b1LoadedMask_ |= (1UL << nIdx);
                }
            }
        } else {
            LocalTensor<filterType> b1(TPosition::B1, GetB1OffBytes(b1Buf), b1ElemCount_);
            LoadWeightL1(b1, nStart, curN, tiling_->baseN);
        }
    }

    __aicore__ inline void LoadSmallBlockChannelWise(uint32_t nIdx)
    {
        uint32_t nStart = nIdx * tiling_->singleCoreCin;
        uint32_t curN = min(tiling_->singleCoreCin, tiling_->cin - nStart);
        // bias/scale 属于 channel-wise 小向量，仍按当前 nIdx 窗口重装。
        LoadBiasScaleL1(nStart, curN);
    }

    __aicore__ inline void InitStaticL1(uint32_t nIdx, uint32_t b1Buf = 0)
    {
        LoadSmallBlockB1(nIdx, b1Buf);
        LoadSmallBlockChannelWise(nIdx);
    }

    // ==================== 计算层：L0 装载与 Mmad 链 ====================
    __aicore__ inline void PrepareSmallBlockChannelWise()
    {
        bool needMte2ToFixSync = hasBias_;
        if constexpr (GetScaleFormat(scale0Format) != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
            needMte2ToFixSync = needMte2ToFixSync ||
                                tiling_->quantMode0 ==
                                    static_cast<uint8_t>(Convolution3DBackprop::QuantMode::VECTOR_QUANT);
        }
        if constexpr (GetScaleFormat(scale1Format) != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
            needMte2ToFixSync = needMte2ToFixSync ||
                                (hasSecondOutput_ &&
                                 tiling_->quantMode1 ==
                                     static_cast<uint8_t>(Convolution3DBackprop::QuantMode::VECTOR_QUANT));
        }
        if (needMte2ToFixSync) {
            // 自握手：确保 MTE2 的 L1 写入先于 FIX 侧读取（bias/scale 供 Fixpipe 使用）。
            SetFlag<HardEvent::MTE2_FIX>(LOCAL_EVT_SLOT0);
            WaitFlag<HardEvent::MTE2_FIX>(LOCAL_EVT_SLOT0);
        }
        if (hasBias_) {
            LoadBiasToBT(tiling_->baseN);
            // 独立事件号：bias/BT 就绪握手与 L0C bank 归还事件隔离。
            SetFlag<HardEvent::FIX_M>(LOCAL_EVT_AUX);
            WaitFlag<HardEvent::FIX_M>(LOCAL_EVT_AUX);
        }
    }

    __aicore__ inline void LoadSmallBlockL0(const LocalTensor<dedyType>& a1, const LocalTensor<filterType>& b1,
                                            uint32_t localHoSize, uint32_t localPadUp, uint32_t localMStart,
                                            uint32_t validM, uint32_t computeN, uint32_t kIter, event_t a1FreeEventId,
                                            event_t b1FreeEventId, bool needReuseA1, bool needReuseB1)
    {
        uint32_t kOff = kIter * tiling_->baseK;
        uint32_t curK = min(tiling_->baseK, kTotal_ - kOff);
        uint32_t buf = l0Pbuffer_ == 1 ? 0 : (kIter & 1U);
        LocalTensor<dedyType> a0(TPosition::A2, buf * al0BufBytes_, al0BufBytes_ / sizeof(dedyType));
        LocalTensor<filterType> b0(TPosition::B2, buf * bl0BufBytes_, bl0BufBytes_ / sizeof(filterType));
        WaitFlag<HardEvent::M_MTE1>(GetL0EventId(buf));
        LoadAL0(a0, a1, localHoSize, localPadUp, localMStart, validM, kOff, curK);
        LoadBL0(b0, b1, kOff, curK, computeN);
        SetFlag<HardEvent::MTE1_M>(GetL0EventId(buf));
        if (kIter + 1 == kIter_ && needReuseA1) {
            SetFlag<HardEvent::MTE1_MTE2>(a1FreeEventId);
        }
        if (kIter + 1 == kIter_ && needReuseB1) {
            SetFlag<HardEvent::MTE1_MTE2>(b1FreeEventId);
        }
    }

    __aicore__ inline void CalSmallBlockMmad(const LocalTensor<dedyType>& a1, const LocalTensor<filterType>& b1,
                                             LocalTensor<L0cT>& c0, uint32_t localHoSize, uint32_t localPadUp,
                                             uint32_t localMStart, uint32_t validM, uint32_t computeM,
                                             uint32_t computeN, event_t a1FreeEventId, event_t b1FreeEventId,
                                             bool needReuseA1, bool needReuseB1, bool releaseResidentB0)
    {
        if (residentB0_) {
            CalResidentSmallBlockMmad(a1, c0, localHoSize, localPadUp, localMStart, validM, computeM, computeN,
                                      a1FreeEventId, needReuseA1, false, releaseResidentB0);
            return;
        }
        MmadParams mmCommand;
        mmCommand.m = computeM;
        mmCommand.n = computeN;
        bool firstMmad = true;
#if __FIXED_POINT_ONLY_CUBE_TO_L0C__
        if constexpr (std::is_same<dedyType, half>::value) {
            mmCommand.fixShiftVal = tiling_->fixedShiftVal;
        }
#endif
        // 双缓冲先装载第一个 K 块；每轮 Mmad 前把下一块发往另一块 L0A/L0B，形成 MTE1 与 M 的真实重叠。
        // 单缓冲仍在每轮消费完成后复用同一块空间。
        if (l0Pbuffer_ > 1) {
            LoadSmallBlockL0(a1, b1, localHoSize, localPadUp, localMStart, validM, computeN, 0, a1FreeEventId,
                             b1FreeEventId, needReuseA1, needReuseB1);
        }
        for (uint32_t kIter = 0; kIter < kIter_; ++kIter) {
            uint32_t kOff = kIter * tiling_->baseK;
            uint32_t curK = min(tiling_->baseK, kTotal_ - kOff);
            uint32_t buf = l0Pbuffer_ == 1 ? 0 : (kIter & 1);
            LocalTensor<dedyType> a0(TPosition::A2, buf * al0BufBytes_, al0BufBytes_ / sizeof(dedyType));
            LocalTensor<filterType> b0(TPosition::B2, buf * bl0BufBytes_, bl0BufBytes_ / sizeof(filterType));
            if (l0Pbuffer_ == 1) {
                LoadSmallBlockL0(a1, b1, localHoSize, localPadUp, localMStart, validM, computeN, kIter, a1FreeEventId,
                                 b1FreeEventId, needReuseA1, needReuseB1);
            }
            WaitFlag<HardEvent::MTE1_M>(GetL0EventId(buf));
            if (l0Pbuffer_ > 1 && kIter + 1 < kIter_) {
                LoadSmallBlockL0(a1, b1, localHoSize, localPadUp, localMStart, validM, computeN, kIter + 1,
                                 a1FreeEventId, b1FreeEventId, needReuseA1, needReuseB1);
            }
            mmCommand.k = curK;
            if (firstMmad && hasBias_) {
                LocalTensor<L0cT> biasBT(TPosition::C2, 0, computeN);
                mmCommand.cmatrixInitVal = false;
                mmCommand.cmatrixSource = true;
                mmCommand.isBias = true;
                Mmad(c0, a0, b0, biasBT, mmCommand);
            } else {
                mmCommand.cmatrixInitVal = firstMmad;
                mmCommand.cmatrixSource = false;
                mmCommand.isBias = false;
                Mmad(c0, a0, b0, mmCommand);
            }
            if (computeM * computeN < SMALL_KERNEL_MN_PIPE_BARRIER_THRESHOLD) {
                PipeBarrier<PIPE_M>();
            }
            firstMmad = false;
            SetFlag<HardEvent::M_MTE1>(GetL0EventId(buf));
        }
    }

    __aicore__ inline void CalSmallBlock()
    {
        if (tiling_->oriGroup > 1) {
            CalSmallBlockGroup();
            return;
        }
        uint64_t blockIdx = GetAicBlockIdx();
        uint64_t curRound = calRound_ + (blockIdx < tailCnt_ ? 1 : 0);
        uint32_t batchIdx = 0;
        uint32_t mIdx = 0;
        uint32_t nIdx = 0;
        CalSmallBlockIdx(blockIdx, batchIdx, mIdx, nIdx);
        // 初始 A1 free token：MTE1 尚未消费，等价于 buffer 已空闲可供 MTE2 装载。
        SetFlag<HardEvent::MTE1_MTE2>(LOCAL_EVT_SLOT0);
        if (a1Pbuffer_ > 1 && curRound > 1) {
            SetFlag<HardEvent::MTE1_MTE2>(LOCAL_EVT_SLOT1);
        }
        if (residentB0_) {
            // 首个 key 尚无 consumer，由 M pipe 仅发一次初始 B_FREE 所有权许可。
            SetFlag<HardEvent::M_MTE1>(LOCAL_EVT_AUX);
        }
        if (!b1FullLoad_) {
            SetFlag<HardEvent::MTE1_MTE2>(GetB1EventId(0));
            if (b1Pbuffer_ > 1 && curRound > 1) {
                SetFlag<HardEvent::MTE1_MTE2>(GetB1EventId(1));
            }
            WaitFlag<HardEvent::MTE1_MTE2>(GetB1EventId(0));
        }
        InitStaticL1(nIdx, 0);
        if (!b1FullLoad_) {
            SetFlag<HardEvent::MTE2_MTE1>(GetB1EventId(0));
        }
        if (a1Pbuffer_ == 1) {
            CalSmallBlockSingleBuffer(curRound, blockIdx, batchIdx, mIdx, nIdx);
        } else {
            CalSmallBlockDoubleBuffer(curRound, blockIdx, batchIdx, mIdx, nIdx);
        }
        DrainSmallBlockC0Banks();
    }

    // ==================== group = 1 ====================
    __aicore__ inline void CalSmallBlockIdx(uint64_t basicBlockIdx, uint32_t& batchIdx, uint32_t& mIdx, uint32_t& nIdx)
    {
        uint64_t mnCnt = mCnt_ * nCnt_;
        batchIdx = static_cast<uint32_t>(basicBlockIdx / mnCnt);
        basicBlockIdx -= static_cast<uint64_t>(batchIdx) * mnCnt;
        mIdx = basicBlockIdx / nCnt_;
        basicBlockIdx -= static_cast<uint64_t>(mIdx) * nCnt_;
        nIdx = basicBlockIdx;
    }

    __aicore__ inline bool GetSmallBlockRange(uint32_t mIdx, uint32_t nIdx, uint32_t& mStart, uint32_t& nStart,
                                              uint32_t& curM, uint32_t& curN) const
    {
        mStart = mIdx * tiling_->singleCoreM;
        nStart = nIdx * tiling_->singleCoreCin;
        if (mStart >= hiWi_ || nStart >= tiling_->cin) {
            return false;
        }
        curM = static_cast<uint32_t>(tiling_->singleCoreM);
        if (mStart + curM > hiWi_) {
            curM = static_cast<uint32_t>(hiWi_ - mStart);
        }
        curN = static_cast<uint32_t>(tiling_->singleCoreCin);
        if (nStart + curN > tiling_->cin) {
            curN = tiling_->cin - nStart;
        }
        return true;
    }

    __aicore__ inline void PreloadSmallBlockA1(uint32_t batchIdx, uint32_t mIdx, uint32_t a1Buf)
    {
        uint32_t mStart = mIdx * tiling_->singleCoreM;
        // A1 局部窗口按实际 M 尾块推导，避免使用 baseM 将窗口扩展到无效 M 区域。
        uint32_t validM = min(static_cast<uint32_t>(tiling_->singleCoreM), static_cast<uint32_t>(hiWi_ - mStart));
        uint32_t localHoStart = 0;
        uint32_t localHoSize = 0;
        uint32_t localPadUp = 0;
        uint32_t localMStart = 0;
        CalcLocalA1Params(mStart, validM, localHoStart, localHoSize, localPadUp, localMStart);
        LocalTensor<dedyType> a1(TPosition::A1, a1Buf * a1BufBytes_, a1ElemCount_);
        LoadDedyL1(a1, batchIdx, localHoStart, localHoSize);
    }

    __aicore__ inline void SetSmallBlockL0FreeTokens()
    {
        SetFlag<HardEvent::M_MTE1>(LOCAL_EVT_SLOT0);
        // fallback 保持双 token 次序；resident 只为真实会使用的 A0 bank 建立所有权。
        if (!residentB0_ || kIter_ > 1) {
            SetFlag<HardEvent::M_MTE1>(LOCAL_EVT_SLOT1);
        }
    }

    __aicore__ inline void DrainSmallBlockL0FreeTokens()
    {
        WaitFlag<HardEvent::M_MTE1>(LOCAL_EVT_SLOT0);
        if (!residentB0_ || kIter_ > 1) {
            WaitFlag<HardEvent::M_MTE1>(LOCAL_EVT_SLOT1);
        }
    }

    __aicore__ inline void PrepareResidentB0(const LocalTensor<filterType>& b1, uint32_t nIdx)
    {
        if (!residentB0_ || residentB0NIdx_ == nIdx) {
            return;
        }
        // 初次 key 的 FREE 由 M pipe 初始化；后续 key 只能消费旧 key 最后一次真实 Mmad 发出的 FREE。
        WaitFlag<HardEvent::M_MTE1>(LOCAL_EVT_AUX);
        LocalTensor<filterType> b0Full(TPosition::B2, 0, fullB0ElemCount_);
        for (uint32_t kIdx = 0; kIdx < kIter_; ++kIdx) {
            uint32_t kOff = kIdx * tiling_->baseK;
            uint32_t curK = min(tiling_->baseK, kTotal_ - kOff);
            // LocalTensor 下标是元素偏移；full B0 的唯一合法布局为 [kOff, baseN]。
            LocalTensor<filterType> b0Segment = b0Full[kOff * tiling_->baseN];
            LoadBL0(b0Segment, b1, kOff, curK, tiling_->baseN);
        }
        SetFlag<HardEvent::MTE1_M>(LOCAL_EVT_AUX);
        // 新 key 的首个真实 Mmad 之前只消费一次 READY，后续 pack/sub 直接复用同一 full B0。
        WaitFlag<HardEvent::MTE1_M>(LOCAL_EVT_AUX);
        residentB0NIdx_ = nIdx;
    }

    __aicore__ inline void LoadResidentSmallBlockA0(const LocalTensor<dedyType>& a1, uint32_t localHoSize,
                                                    uint32_t localPadUp, uint32_t localMStart, uint32_t validM,
                                                    uint32_t kIter, event_t a1FreeEventId, bool needReuseA1,
                                                    bool syncMte1ToMte2)
    {
        uint32_t kOff = kIter * tiling_->baseK;
        uint32_t curK = min(tiling_->baseK, kTotal_ - kOff);
        uint32_t buf = kIter & 1U;
        LocalTensor<dedyType> a0(TPosition::A2, buf * al0BufBytes_, al0BufBytes_ / sizeof(dedyType));
        WaitFlag<HardEvent::M_MTE1>(GetL0EventId(buf));
        LoadAL0(a0, a1, localHoSize, localPadUp, localMStart, validM, kOff, curK);
        SetFlag<HardEvent::MTE1_M>(GetL0EventId(buf));
        if (kIter + 1 == kIter_ && needReuseA1) {
            SetFlag<HardEvent::MTE1_MTE2>(a1FreeEventId);
        }
        if (kIter + 1 == kIter_ && syncMte1ToMte2) {
            SetFlag<HardEvent::MTE1_MTE2>(LOCAL_EVT_AUX);
        }
    }

    __aicore__ inline void CalResidentSmallBlockMmad(const LocalTensor<dedyType>& a1, LocalTensor<L0cT>& c0,
                                                     uint32_t localHoSize, uint32_t localPadUp, uint32_t localMStart,
                                                     uint32_t validM, uint32_t computeM, uint32_t computeN,
                                                     event_t a1FreeEventId, bool needReuseA1, bool syncMte1ToMte2,
                                                     bool releaseResidentB0)
    {
        MmadParams mmCommand;
        mmCommand.m = computeM;
        mmCommand.n = computeN;
        bool firstMmad = true;
#if __FIXED_POINT_ONLY_CUBE_TO_L0C__
        if constexpr (std::is_same<dedyType, half>::value) {
            mmCommand.fixShiftVal = tiling_->fixedShiftVal;
        }
#endif
        // full B0 与 A0 的 bank 生命周期完全解耦：B0 固定从元素 kOff*baseN 消费，A0 继续双缓冲。
        LoadResidentSmallBlockA0(a1, localHoSize, localPadUp, localMStart, validM, 0, a1FreeEventId, needReuseA1,
                                 syncMte1ToMte2);
        LocalTensor<filterType> b0Full(TPosition::B2, 0, fullB0ElemCount_);
        for (uint32_t kIter = 0; kIter < kIter_; ++kIter) {
            uint32_t kOff = kIter * tiling_->baseK;
            uint32_t curK = min(tiling_->baseK, kTotal_ - kOff);
            uint32_t buf = kIter & 1U;
            LocalTensor<dedyType> a0(TPosition::A2, buf * al0BufBytes_, al0BufBytes_ / sizeof(dedyType));
            LocalTensor<filterType> b0 = b0Full[kOff * tiling_->baseN];
            WaitFlag<HardEvent::MTE1_M>(GetL0EventId(buf));
            if (kIter + 1 < kIter_) {
                LoadResidentSmallBlockA0(a1, localHoSize, localPadUp, localMStart, validM, kIter + 1, a1FreeEventId,
                                         needReuseA1, syncMte1ToMte2);
            }
            mmCommand.k = curK;
            if (firstMmad && hasBias_) {
                LocalTensor<L0cT> biasBT(TPosition::C2, 0, computeN);
                mmCommand.cmatrixInitVal = false;
                mmCommand.cmatrixSource = true;
                mmCommand.isBias = true;
                Mmad(c0, a0, b0, biasBT, mmCommand);
            } else {
                mmCommand.cmatrixInitVal = firstMmad;
                mmCommand.cmatrixSource = false;
                mmCommand.isBias = false;
                Mmad(c0, a0, b0, mmCommand);
            }
            if (computeM * computeN < SMALL_KERNEL_MN_PIPE_BARRIER_THRESHOLD) {
                PipeBarrier<PIPE_M>();
            }
            firstMmad = false;
            SetFlag<HardEvent::M_MTE1>(GetL0EventId(buf));
            if (releaseResidentB0 && kIter + 1 == kIter_) {
                // 只有存在下一不同 key 时，旧 key 最后一次真实 Mmad 才归还 full B0；终态不制造悬空 token。
                SetFlag<HardEvent::M_MTE1>(LOCAL_EVT_AUX);
            }
        }
    }

    // ==================== 子块主流程：pack 循环 + L0C bank 流水 ====================
    __aicore__ inline void CalSmallBlockCore(uint32_t batchIdx, uint32_t mIdx, uint32_t nIdx, uint32_t a1Buf,
                                             uint32_t b1Buf, bool needReuseA1, bool needReuseB1, bool releaseResidentB0)
    {
        uint32_t packStart = 0;
        uint32_t nStart = 0;
        uint32_t curPackM = 0;
        uint32_t curN = 0;
        if (!GetSmallBlockRange(mIdx, nIdx, packStart, nStart, curPackM, curN)) {
            return;
        }

        LocalTensor<dedyType> a1PackBase(TPosition::A1, a1Buf * a1BufBytes_, a1ElemCount_);
        // b1FullLoad_ 时各 nIdx 窗口已预装在 基址 + nIdx*b1ElemCount_，消费方直接取窗口视图。
        uint64_t b1WinOff = b1FullLoad_ ? static_cast<uint64_t>(nIdx) * b1ElemCount_ :
                                          static_cast<uint64_t>(b1Buf) * b1ElemCount_;
        LocalTensor<filterType> b1(TPosition::B1, b1OffBytes_ + b1WinOff * sizeof(filterType), b1ElemCount_);
        uint32_t computeN = tiling_->baseN;
        event_t a1FreeEventId = GetA1EventId(a1Buf);
        uint32_t packLocalHoStart = 0;
        uint32_t packLocalHoSize = 0;
        uint32_t packLocalPadUp = 0;
        uint32_t packLocalMStart = 0;
        CalcLocalA1Params(packStart, curPackM, packLocalHoStart, packLocalHoSize, packLocalPadUp, packLocalMStart);

        // 首个子块沿用既有令牌发射顺序；后续子块只能在前一子块 drain 后补发。
        SetSmallBlockL0FreeTokens();
        // producer ready 属于整个 A1 pack，只在第一个 baseM 子块前消费一次。
        WaitFlag<HardEvent::MTE2_MTE1>(GetA1EventId(a1Buf));
        if (!b1FullLoad_) {
            WaitFlag<HardEvent::MTE2_MTE1>(GetB1EventId(b1Buf));
        }
        PrepareResidentB0(b1, nIdx);
        if (residentB0_ && !b1FullLoad_ && needReuseB1) {
            SetFlag<HardEvent::MTE1_MTE2>(GetB1EventId(b1Buf));
            needReuseB1 = false;
        }
        uint32_t mL0Cnt = static_cast<uint32_t>(
            DivCeil(static_cast<uint64_t>(curPackM), static_cast<uint64_t>(tiling_->baseM)));
        // 非 vector-quant 场景，bias/BT 准备与 MTE2→FIX 就绪握手整 pack 只做一次。
        bool channelWiseHoisted = false;
        if (!IsVectorQuantPath()) {
            PrepareSmallBlockChannelWise();
            channelWiseHoisted = true;
        }
        const uint32_t baseM = tiling_->baseM;
        uint32_t remainingM = curPackM;
        uint32_t subStart = packStart;
        uint32_t mStartPt = packLocalMStart;
        for (uint32_t subIdx = 0; subIdx < mL0Cnt; ++subIdx) {
            bool isLastSub = subIdx + 1 == mL0Cnt;
            uint32_t curM = baseM;
            uint32_t computeM = baseM;
            if (isLastSub && remainingM < baseM) {
                curM = remainingM;
                computeM = Convolution3DBackpropFunc::AlignUp16(curM);
            }
            // A1 始终使用 pack 基址和 pack 高度/padding。sub 只通过 pack 坐标中的 mStartPt 前进；
            // 物理 H-row 偏移会破坏 [C1,H,W,C0] 的 C1 pitch，因此绝不能切 LocalTensor。

            // sub H 窗口包含关系及 logicalRowOffsetElems 已由 Host 对每个 8 核任务逐一校验；
            // Kernel 不重复计算不可观测的审计量，更不能把它用于 LocalTensor 物理偏移。

            // L0C bank 使用固定 CO1 字节区间；bank 复用前等待 FIX 归还。
            uint8_t bank = l0cDb_ ? static_cast<uint8_t>(l0cBlockIdx_ & 1U) : 0;
            ++l0cBlockIdx_;
            LocalTensor<L0cT> c0 = GetBankC0(bank);
            if (l0cDb_ && !l0cBankFirstUse_[bank]) {
                WaitFlag<HardEvent::FIX_M>(GetBankFixMId(bank));
            }
            l0cBankFirstUse_[bank] = false;

            if (subIdx > 0) {
                SetSmallBlockL0FreeTokens();
            }
            if (!channelWiseHoisted) {
                PrepareSmallBlockChannelWise();
            }
            CalSmallBlockMmad(a1PackBase, b1, c0, packLocalHoSize, packLocalPadUp, mStartPt, curM, computeM, computeN,
                              a1FreeEventId, GetB1EventId(b1Buf), isLastSub && needReuseA1, isLastSub && needReuseB1,
                              isLastSub && releaseResidentB0);

            DrainSmallBlockL0FreeTokens();
            // 双 bank：Mmad 完成即归还，FIX 异步消费；单 bank：FIX 消费完成才能被下一子块覆盖。
            SetFlag<HardEvent::M_FIX>(GetBankMFixId(bank));
            WaitFlag<HardEvent::M_FIX>(GetBankMFixId(bank));
            CopyOut(c0, batchIdx, subStart, nStart, curM, computeM, curN);
            SetFlag<HardEvent::FIX_M>(GetBankFixMId(bank));
            if (!l0cDb_) {
                WaitFlag<HardEvent::FIX_M>(GetBankFixMId(bank));
            }
            subStart += baseM;
            mStartPt += baseM;
            remainingM -= curM;
        }
    }

    // ==================== 调度层（group=1） ====================
    __aicore__ inline void CalSmallBlockSingleBuffer(uint64_t curRound, uint64_t basicIdx, uint32_t batchIdx,
                                                     uint32_t mIdx, uint32_t nIdx)
    {
        for (uint64_t roundIdx = 0; roundIdx < curRound; ++roundIdx) {
            bool hasNext = roundIdx + 1 < curRound;
            uint64_t nextBasicIdx = basicIdx + usedCoreNum_;
            uint32_t nextBatchIdx = 0;
            uint32_t nextMIdx = 0;
            uint32_t nextNIdx = 0;
            if (hasNext) {
                CalSmallBlockIdx(nextBasicIdx, nextBatchIdx, nextMIdx, nextNIdx);
            }
            bool releaseResidentB0 = residentB0_ && hasNext && nextNIdx != nIdx;
            // 上一轮 MTE1 已读净 A1（free），MTE2 才能装载本任务数据。
            WaitFlag<HardEvent::MTE1_MTE2>(GetA1EventId(0));
            PreloadSmallBlockA1(batchIdx, mIdx, 0);
            SetFlag<HardEvent::MTE2_MTE1>(GetA1EventId(0));
            CalSmallBlockCore(batchIdx, mIdx, nIdx, 0, 0, hasNext, hasNext && !b1FullLoad_, releaseResidentB0);
            if (hasNext) {
                if (!b1FullLoad_) {
                    WaitFlag<HardEvent::MTE1_MTE2>(GetB1EventId(0));
                    LoadSmallBlockB1(nextNIdx, 0);
                    SetFlag<HardEvent::MTE2_MTE1>(GetB1EventId(0));
                } else {
                    LoadSmallBlockB1(nextNIdx, 0);
                }
                LoadSmallBlockChannelWise(nextNIdx);
                basicIdx = nextBasicIdx;
                batchIdx = nextBatchIdx;
                mIdx = nextMIdx;
                nIdx = nextNIdx;
            }
        }
    }

    __aicore__ inline void CalSmallBlockDoubleBuffer(uint64_t curRound, uint64_t basicIdx, uint32_t batchIdx,
                                                     uint32_t mIdx, uint32_t nIdx)
    {
        WaitFlag<HardEvent::MTE1_MTE2>(GetA1EventId(0));
        PreloadSmallBlockA1(batchIdx, mIdx, 0);
        SetFlag<HardEvent::MTE2_MTE1>(GetA1EventId(0));
        for (uint64_t roundIdx = 0; roundIdx < curRound; ++roundIdx) {
            uint32_t curA1Buf = static_cast<uint32_t>(roundIdx & 1U);
            bool hasNext = roundIdx + 1 < curRound;
            bool needReuseA1 = roundIdx + 2 < curRound;
            uint32_t nextBatchIdx = 0;
            uint32_t nextMIdx = 0;
            uint32_t nextNIdx = 0;
            uint64_t nextBasicIdx = basicIdx + usedCoreNum_;
            if (hasNext) {
                CalSmallBlockIdx(nextBasicIdx, nextBatchIdx, nextMIdx, nextNIdx);
                const uint32_t nextA1Buf = curA1Buf ^ 1U;
                event_t nextA1EventId = GetA1EventId(nextA1Buf);
                WaitFlag<HardEvent::MTE1_MTE2>(nextA1EventId);
                PreloadSmallBlockA1(nextBatchIdx, nextMIdx, nextA1Buf);
                if (b1FullLoad_) {
                    LoadSmallBlockB1(nextNIdx, 0);
                } else if (b1Pbuffer_ > 1) {
                    WaitFlag<HardEvent::MTE1_MTE2>(GetB1EventId(nextA1Buf));
                    LoadSmallBlockB1(nextNIdx, nextA1Buf);
                    SetFlag<HardEvent::MTE2_MTE1>(GetB1EventId(nextA1Buf));
                }
                if (nextNIdx == nIdx) {
                    SetFlag<HardEvent::MTE2_MTE1>(nextA1EventId);
                }
            }
            bool switchN = hasNext && nextNIdx != nIdx;
            bool releaseResidentB0 = residentB0_ && switchN;
            const uint32_t curB1Buf = b1Pbuffer_ > 1 ? curA1Buf : 0;
            const bool needReuseB1 = !b1FullLoad_ && (b1Pbuffer_ > 1 ? roundIdx + 2 < curRound : hasNext);
            CalSmallBlockCore(batchIdx, mIdx, nIdx, curA1Buf, curB1Buf, needReuseA1, needReuseB1, releaseResidentB0);
            if (hasNext) {
                if (!b1FullLoad_ && b1Pbuffer_ == 1) {
                    WaitFlag<HardEvent::MTE1_MTE2>(GetB1EventId(0));
                    LoadSmallBlockB1(nextNIdx, 0);
                    SetFlag<HardEvent::MTE2_MTE1>(GetB1EventId(0));
                }
                if (switchN) {
                    LoadSmallBlockChannelWise(nextNIdx);
                    SetFlag<HardEvent::MTE2_MTE1>(GetA1EventId(curA1Buf ^ 1U));
                }
                basicIdx = nextBasicIdx;
                batchIdx = nextBatchIdx;
                mIdx = nextMIdx;
                nIdx = nextNIdx;
            }
        }
    }

    // ==================== group > 1 ====================
    // ==================== 调度层（group>1，含 AIV 权重变换） ====================
    __aicore__ inline void CalSmallBlockGroupIdx(uint64_t basicBlockIdx, uint32_t& batchIdx, uint32_t& groupIdx,
                                                 uint32_t& mIdx) const
    {
        uint64_t groupMCnt = static_cast<uint64_t>(tiling_->group) * mCnt_;
        batchIdx = static_cast<uint32_t>(basicBlockIdx / groupMCnt);
        basicBlockIdx -= static_cast<uint64_t>(batchIdx) * groupMCnt;
        groupIdx = static_cast<uint32_t>(basicBlockIdx / mCnt_);
        mIdx = static_cast<uint32_t>(basicBlockIdx - static_cast<uint64_t>(groupIdx) * mCnt_);
    }

    __aicore__ inline void PreloadSmallBlockGroupA1(uint32_t batchIdx, uint32_t groupIdx, uint32_t mIdx, uint32_t a1Buf)
    {
        uint32_t mStart = mIdx * tiling_->singleCoreM;
        uint32_t validM = min(static_cast<uint32_t>(tiling_->singleCoreM), static_cast<uint32_t>(hiWi_ - mStart));
        uint32_t localHoStart = 0;
        uint32_t localHoSize = 0;
        uint32_t localPadUp = 0;
        uint32_t localMStart = 0;
        CalcLocalA1Params(mStart, validM, localHoStart, localHoSize, localPadUp, localMStart);
        LocalTensor<dedyType> a1(TPosition::A1, a1Buf * a1BufBytes_, a1ElemCount_);
        LoadDedyL1Group(a1, batchIdx, groupIdx, localHoStart, localHoSize);
    }

    __aicore__ inline void LoadSmallBlockGroupB1(uint32_t groupIdx, uint32_t b1Buf)
    {
        if constexpr (groupMode == TPL_GROUP_MODE_ORIGIN) {
            LocalTensor<filterType> b1(TPosition::B1, GetB1OffBytes(b1Buf), b1ElemCount_);
            LoadWeightL1Group(b1, groupIdx);
        }
    }

    __aicore__ inline void PrepareSmallBlockGroupWeight(uint32_t groupIdx, uint32_t b1Buf)
    {
        LoadSmallBlockGroupB1(groupIdx, b1Buf);
        uint32_t nStart = groupIdx * tiling_->cinG;
        uint32_t curN = min(tiling_->cinG, tiling_->cin - nStart);
        LoadBiasScaleL1(nStart, curN);
    }

    __aicore__ inline void CalSmallBlockGroupCore(uint32_t batchIdx, uint32_t groupIdx, uint32_t mIdx, uint32_t a1Buf,
                                                  uint32_t b1Buf, bool needReuseA1, bool needReuseB1)
    {
        uint32_t packStart = mIdx * tiling_->singleCoreM;
        uint32_t curPackM = min(static_cast<uint32_t>(tiling_->singleCoreM), static_cast<uint32_t>(hiWi_ - packStart));
        uint32_t cinStart = groupIdx * tiling_->cinG;
        uint32_t curN = min(tiling_->cinG, tiling_->cin - cinStart);
        uint32_t computeN = tiling_->baseN;
        uint32_t packLocalHoStart = 0;
        uint32_t packLocalHoSize = 0;
        uint32_t packLocalPadUp = 0;
        uint32_t packLocalMStart = 0;
        CalcLocalA1Params(packStart, curPackM, packLocalHoStart, packLocalHoSize, packLocalPadUp, packLocalMStart);

        LocalTensor<dedyType> a1PackBase(TPosition::A1, a1Buf * a1BufBytes_, a1ElemCount_);
        LocalTensor<filterType> b1(TPosition::B1, GetB1OffBytes(b1Buf), b1ElemCount_);
        event_t a1FreeEventId = GetA1EventId(a1Buf);
        // 与 group=1 一致，首个子块在 pack ready 前先发出 L0 bank 初始令牌。
        SetFlag<HardEvent::M_MTE1>(LOCAL_EVT_SLOT0);
        SetFlag<HardEvent::M_MTE1>(LOCAL_EVT_SLOT1);
        // group-enlarge 的 AIV→AIC 权重就绪与 A1 ready 都属于整个 pack，只等待一次。
        WaitFlag<HardEvent::MTE2_MTE1>(GetA1EventId(a1Buf));
        if constexpr (groupMode == TPL_GROUP_MODE_ENLARGE) {
            CrossCoreWaitFlag<Convolution3DBackpropFunc::SYNC_MODE, PIPE_MTE1>(GetGroupB1ReadyFlag(b1Buf));
        } else {
            WaitFlag<HardEvent::MTE2_MTE1>(GetB1EventId(b1Buf));
        }
        // 非 vector-quant 场景，bias/BT 准备整 pack 只做一次。
        bool channelWiseHoisted = false;
        if (!IsVectorQuantPath()) {
            PrepareSmallBlockChannelWise();
            channelWiseHoisted = true;
        }

        uint32_t mL0Cnt = static_cast<uint32_t>(
            DivCeil(static_cast<uint64_t>(curPackM), static_cast<uint64_t>(tiling_->baseM)));
        const uint32_t baseM = tiling_->baseM;
        uint32_t remainingM = curPackM;
        uint32_t subStart = packStart;
        uint32_t mStartPt = packLocalMStart;
        for (uint32_t subIdx = 0; subIdx < mL0Cnt; ++subIdx) {
            bool isLastSub = subIdx + 1 == mL0Cnt;
            uint32_t curM = baseM;
            uint32_t computeM = baseM;
            if (isLastSub && remainingM < baseM) {
                curM = remainingM;
                computeM = Convolution3DBackpropFunc::AlignUp16(curM);
            }

            // group 路径复用同一 Host 审计合同，Kernel 同样只使用 pack 基址与 mStartPt。

            // L0C bank 使用固定 CO1 字节区间；bank 复用前等待 FIX 归还。
            uint8_t bank = l0cDb_ ? static_cast<uint8_t>(l0cBlockIdx_ & 1U) : 0;
            ++l0cBlockIdx_;
            LocalTensor<L0cT> c0 = GetBankC0(bank);
            if (l0cDb_ && !l0cBankFirstUse_[bank]) {
                WaitFlag<HardEvent::FIX_M>(GetBankFixMId(bank));
            }
            l0cBankFirstUse_[bank] = false;

            if (subIdx > 0) {
                SetFlag<HardEvent::M_MTE1>(LOCAL_EVT_SLOT0);
                SetFlag<HardEvent::M_MTE1>(LOCAL_EVT_SLOT1);
            }
            if (!channelWiseHoisted) {
                PrepareSmallBlockChannelWise();
            }
            CalSmallBlockMmad(a1PackBase, b1, c0, packLocalHoSize, packLocalPadUp, mStartPt, curM, computeM, computeN,
                              a1FreeEventId, GetB1EventId(b1Buf), isLastSub && needReuseA1,
                              isLastSub && needReuseB1 && groupMode == TPL_GROUP_MODE_ORIGIN, false);
            if constexpr (groupMode == TPL_GROUP_MODE_ENLARGE) {
                if (isLastSub && needReuseB1) {
                    CrossCoreSetFlag<Convolution3DBackpropFunc::SYNC_MODE, PIPE_MTE1>(GetGroupB1FreeFlag(b1Buf));
                }
            }
            WaitFlag<HardEvent::M_MTE1>(LOCAL_EVT_SLOT0);
            WaitFlag<HardEvent::M_MTE1>(LOCAL_EVT_SLOT1);
            // 双 bank：Mmad 完成即归还，FIX 异步消费；单 bank：FIX 消费完成才能被下一子块覆盖。
            SetFlag<HardEvent::M_FIX>(GetBankMFixId(bank));
            WaitFlag<HardEvent::M_FIX>(GetBankMFixId(bank));
            CopyOutGroup(c0, batchIdx, groupIdx, subStart, curM, computeM, curN);
            SetFlag<HardEvent::FIX_M>(GetBankFixMId(bank));
            if (!l0cDb_) {
                WaitFlag<HardEvent::FIX_M>(GetBankFixMId(bank));
            }
            subStart += baseM;
            mStartPt += baseM;
            remainingM -= curM;
        }
    }

    __aicore__ inline void CalSmallBlockGroupSingleBuffer(uint64_t curRound, uint64_t basicIdx, uint32_t batchIdx,
                                                          uint32_t groupIdx, uint32_t mIdx)
    {
        for (uint64_t roundIdx = 0; roundIdx < curRound; ++roundIdx) {
            bool hasNext = roundIdx + 1 < curRound;
            WaitFlag<HardEvent::MTE1_MTE2>(LOCAL_EVT_SLOT0);
            PreloadSmallBlockGroupA1(batchIdx, groupIdx, mIdx, 0);
            if constexpr (groupMode == TPL_GROUP_MODE_ORIGIN) {
                WaitFlag<HardEvent::MTE1_MTE2>(GetB1EventId(0));
                PrepareSmallBlockGroupWeight(groupIdx, 0);
                SetFlag<HardEvent::MTE2_MTE1>(GetB1EventId(0));
            } else {
                uint32_t nStart = groupIdx * tiling_->cinG;
                LoadBiasScaleL1(nStart, min(tiling_->cinG, tiling_->cin - nStart));
            }
            SetFlag<HardEvent::MTE2_MTE1>(LOCAL_EVT_SLOT0);
            CalSmallBlockGroupCore(batchIdx, groupIdx, mIdx, 0, 0, hasNext, hasNext);
            if (hasNext) {
                basicIdx += usedCoreNum_;
                CalSmallBlockGroupIdx(basicIdx, batchIdx, groupIdx, mIdx);
            }
        }
    }

    __aicore__ inline void CalSmallBlockGroupDoubleBuffer(uint64_t curRound, uint64_t basicIdx, uint32_t batchIdx,
                                                          uint32_t groupIdx, uint32_t mIdx)
    {
        WaitFlag<HardEvent::MTE1_MTE2>(LOCAL_EVT_SLOT0);
        PreloadSmallBlockGroupA1(batchIdx, groupIdx, mIdx, 0);
        if constexpr (groupMode == TPL_GROUP_MODE_ORIGIN) {
            WaitFlag<HardEvent::MTE1_MTE2>(GetB1EventId(0));
            PrepareSmallBlockGroupWeight(groupIdx, 0);
            SetFlag<HardEvent::MTE2_MTE1>(GetB1EventId(0));
        } else {
            uint32_t nStart = groupIdx * tiling_->cinG;
            LoadBiasScaleL1(nStart, min(tiling_->cinG, tiling_->cin - nStart));
        }
        SetFlag<HardEvent::MTE2_MTE1>(LOCAL_EVT_SLOT0);
        for (uint64_t roundIdx = 0; roundIdx < curRound; ++roundIdx) {
            uint32_t curA1Buf = a1Pbuffer_ > 1 ? static_cast<uint32_t>(roundIdx & 1U) : 0;
            uint32_t curB1Buf = b1Pbuffer_ > 1 ? static_cast<uint32_t>(roundIdx & 1U) : 0;
            bool hasNext = roundIdx + 1 < curRound;
            bool needReuseA1 = a1Pbuffer_ > 1 ? roundIdx + 2 < curRound : hasNext;
            bool needReuseB1 = b1Pbuffer_ > 1 ? roundIdx + 2 < curRound : hasNext;
            uint32_t nextBatchIdx = 0;
            uint32_t nextGroupIdx = 0;
            uint32_t nextMIdx = 0;
            if (hasNext) {
                uint64_t nextBasicIdx = basicIdx + usedCoreNum_;
                CalSmallBlockGroupIdx(nextBasicIdx, nextBatchIdx, nextGroupIdx, nextMIdx);
                if (a1Pbuffer_ > 1) {
                    const uint32_t nextA1Buf = curA1Buf ^ 1U;
                    WaitFlag<HardEvent::MTE1_MTE2>(GetA1EventId(nextA1Buf));
                    PreloadSmallBlockGroupA1(nextBatchIdx, nextGroupIdx, nextMIdx, nextA1Buf);
                }
                if constexpr (groupMode == TPL_GROUP_MODE_ORIGIN) {
                    if (b1Pbuffer_ > 1) {
                        uint32_t nextB1Buf = curB1Buf ^ 1U;
                        WaitFlag<HardEvent::MTE1_MTE2>(GetB1EventId(nextB1Buf));
                        LoadSmallBlockGroupB1(nextGroupIdx, nextB1Buf);
                        SetFlag<HardEvent::MTE2_MTE1>(GetB1EventId(nextB1Buf));
                    }
                }
                if (a1Pbuffer_ > 1 && nextGroupIdx == groupIdx) {
                    SetFlag<HardEvent::MTE2_MTE1>(GetA1EventId(curA1Buf ^ 1U));
                }
            }
            CalSmallBlockGroupCore(batchIdx, groupIdx, mIdx, curA1Buf, curB1Buf, needReuseA1, needReuseB1);
            if (hasNext) {
                if (a1Pbuffer_ == 1) {
                    WaitFlag<HardEvent::MTE1_MTE2>(GetA1EventId(0));
                    PreloadSmallBlockGroupA1(nextBatchIdx, nextGroupIdx, nextMIdx, 0);
                }
                if constexpr (groupMode == TPL_GROUP_MODE_ORIGIN) {
                    if (b1Pbuffer_ == 1) {
                        WaitFlag<HardEvent::MTE1_MTE2>(GetB1EventId(0));
                        LoadSmallBlockGroupB1(nextGroupIdx, 0);
                        SetFlag<HardEvent::MTE2_MTE1>(GetB1EventId(0));
                    }
                }
                const bool switchGroup = nextGroupIdx != groupIdx;
                if (switchGroup) {
                    uint32_t nStart = nextGroupIdx * tiling_->cinG;
                    LoadBiasScaleL1(nStart, min(tiling_->cinG, tiling_->cin - nStart));
                }
                if (a1Pbuffer_ == 1 || switchGroup) {
                    SetFlag<HardEvent::MTE2_MTE1>(GetA1EventId(a1Pbuffer_ > 1 ? curA1Buf ^ 1U : 0));
                }
                basicIdx += usedCoreNum_;
                batchIdx = nextBatchIdx;
                groupIdx = nextGroupIdx;
                mIdx = nextMIdx;
            }
        }
    }

    __aicore__ inline void CalSmallBlockGroup()
    {
        uint64_t blockIdx = GetAicBlockIdx();
        uint64_t curRound = calRound_ + (blockIdx < tailCnt_ ? 1 : 0);
        uint32_t batchIdx = 0;
        uint32_t groupIdx = 0;
        uint32_t mIdx = 0;
        CalSmallBlockGroupIdx(blockIdx, batchIdx, groupIdx, mIdx);
        // 初始 A1 free token：MTE1 尚未消费，等价于 buffer 已空闲可供 MTE2 装载。
        SetFlag<HardEvent::MTE1_MTE2>(LOCAL_EVT_SLOT0);
        if constexpr (groupMode == TPL_GROUP_MODE_ORIGIN) {
            SetFlag<HardEvent::MTE1_MTE2>(GetB1EventId(0));
        }
        if constexpr (groupMode == TPL_GROUP_MODE_ENLARGE) {
            CrossCoreSetFlag<Convolution3DBackpropFunc::SYNC_MODE, PIPE_MTE1>(GetGroupB1FreeFlag(0));
        }
        if (curRound > 1 && (a1Pbuffer_ > 1 || b1Pbuffer_ > 1)) {
            if (a1Pbuffer_ > 1) {
                SetFlag<HardEvent::MTE1_MTE2>(LOCAL_EVT_SLOT1);
            }
            if constexpr (groupMode == TPL_GROUP_MODE_ORIGIN) {
                if (b1Pbuffer_ > 1) {
                    SetFlag<HardEvent::MTE1_MTE2>(GetB1EventId(1));
                }
            } else {
                if (b1Pbuffer_ > 1) {
                    CrossCoreSetFlag<Convolution3DBackpropFunc::SYNC_MODE, PIPE_MTE1>(GetGroupB1FreeFlag(1));
                }
            }
            CalSmallBlockGroupDoubleBuffer(curRound, blockIdx, batchIdx, groupIdx, mIdx);
        } else {
            CalSmallBlockGroupSingleBuffer(curRound, blockIdx, batchIdx, groupIdx, mIdx);
        }
        DrainSmallBlockC0Banks();
    }

    __aicore__ inline void SetSmallKernelGroupGatherIndex()
    {
        LocalTensor<GroupGatherIndexT> index(TPosition::VECCALC, 2 * SMALL_KERNEL_GROUP_HALF_UB_SIZE,
                                             VECTOR_REG_WIDTH / sizeof(GroupGatherIndexT));
        GroupGatherIndexT value = 0;
        GroupGatherIndexT coutStride = static_cast<GroupGatherIndexT>(tiling_->baseN * hkWk_);
        for (uint8_t idx = 0; idx < 16; ++idx) {
            index.SetValue(idx, value);
            value = static_cast<GroupGatherIndexT>(value + coutStride);
        }
        SetFlag<HardEvent::S_V>(LOCAL_EVT_SLOT0);
        WaitFlag<HardEvent::S_V>(LOCAL_EVT_SLOT0);
        auto indexAddr = reinterpret_cast<__ubuf__ GroupGatherIndexT*>(index.GetPhyAddr());
        constexpr uint16_t valuesPerRegister = VECTOR_REG_WIDTH / sizeof(GroupGatherIndexT);
        constexpr uint16_t repeatTimes = valuesPerRegister / 16 - 1;
        Convolution3DBackpropFunc::ExpandGatherIdxByStride<GroupGatherIndexT>(indexAddr, repeatTimes, 16, 16, 16,
                                                                              static_cast<GroupGatherIndexT>(hkWk_));
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void SmallKernelGroupDn2Nz(const LocalTensor<filterType>& nd, const LocalTensor<filterType>& nz)
    {
        LocalTensor<GroupGatherIndexT> index(TPosition::VECCALC, 2 * SMALL_KERNEL_GROUP_HALF_UB_SIZE,
                                             VECTOR_REG_WIDTH / sizeof(GroupGatherIndexT));
        auto indexAddr = reinterpret_cast<__ubuf__ GroupGatherIndexT*>(index.GetPhyAddr());
        auto srcAddr = reinterpret_cast<__ubuf__ filterType*>(nd.GetPhyAddr());
        auto dstAddr = reinterpret_cast<__ubuf__ filterType*>(nz.GetPhyAddr());
        constexpr uint32_t coutValuesPerRegister = VECTOR_REG_WIDTH / (sizeof(GroupGatherIndexT) * 16);
        constexpr uint32_t coutLoops = 16 / coutValuesPerRegister;
        uint32_t computeN = tiling_->baseN;
        uint32_t srcCoutBlockStride = 16 * computeN * hkWk_;
        uint32_t srcCinIterStride = coutValuesPerRegister * hkWk_;
        uint32_t dstCoutBlockStride = hkWk_ * computeN * 16;
        uint32_t dstKStride = computeN * 16;
        uint32_t dstCinIterStride = coutValuesPerRegister * 16;
        Convolution3DBackpropFunc::GatherDn2Nz4Group<filterType, GroupGatherIndexT>(
            indexAddr, srcAddr, dstAddr, static_cast<uint16_t>(coutAlign_ / 16), static_cast<uint16_t>(hkWk_),
            static_cast<uint16_t>(computeN / 16 * coutLoops), srcCoutBlockStride, srcCinIterStride, dstCoutBlockStride,
            dstKStride, dstCinIterStride);
    }

    __aicore__ inline void TransformSmallKernelGroupWeight(uint64_t basicIdx, uint64_t roundIdx)
    {
        uint32_t batchIdx = 0;
        uint32_t groupIdx = 0;
        uint32_t mIdx = 0;
        CalSmallBlockGroupIdx(basicIdx, batchIdx, groupIdx, mIdx);
        (void)batchIdx;
        (void)mIdx;
        const uint32_t b1Buf = b1Pbuffer_ > 1 ? static_cast<uint32_t>(roundIdx & 1U) : 0;
        CrossCoreWaitFlag<Convolution3DBackpropFunc::SYNC_MODE, PIPE_V>(GetGroupB1FreeFlag(b1Buf));
        if (roundIdx > 0) {
            PipeBarrier<PIPE_V>();
        }
        LocalTensor<filterType> nd(TPosition::VECIN, 0, SMALL_KERNEL_GROUP_HALF_UB_SIZE / sizeof(filterType));
        LocalTensor<filterType> nz(TPosition::VECOUT, SMALL_KERNEL_GROUP_HALF_UB_SIZE,
                                   SMALL_KERNEL_GROUP_HALF_UB_SIZE / sizeof(filterType));
        Duplicate<filterType>(nd, static_cast<filterType>(0), b1ElemCount_);
        SetFlag<HardEvent::V_MTE2>(LOCAL_EVT_SLOT0);
        WaitFlag<HardEvent::V_MTE2>(LOCAL_EVT_SLOT0);

        uint32_t cinPerGroup = tiling_->cin / tiling_->oriGroup;
        uint32_t coutPerGroup = tiling_->cout / tiling_->oriGroup;
        uint32_t firstLogicalGroup = groupIdx * tiling_->enlarge;
        uint32_t validLogicalGroups = min(static_cast<uint32_t>(tiling_->enlarge),
                                          tiling_->oriGroup - firstLogicalGroup);
        uint32_t computeN = tiling_->baseN;
        uint64_t srcOffset = static_cast<uint64_t>(firstLogicalGroup) * coutPerGroup * hkWk_ * cinPerGroup;
        NdDmaParams<filterType, Convolution3DBackpropFunc::GROUP_NDDMA_DIM_NUM> copyParams;
        copyParams.loopInfo.loopSize[0] = cinPerGroup;
        copyParams.loopInfo.loopSrcStride[0] = 1;
        copyParams.loopInfo.loopDstStride[0] = hkWk_;
        copyParams.loopInfo.loopSize[1] = hkWk_;
        copyParams.loopInfo.loopSrcStride[1] = cinPerGroup;
        copyParams.loopInfo.loopDstStride[1] = 1;
        copyParams.loopInfo.loopSize[2] = coutPerGroup;
        copyParams.loopInfo.loopSrcStride[2] = cinPerGroup * hkWk_;
        copyParams.loopInfo.loopDstStride[2] = computeN * hkWk_;
        copyParams.loopInfo.loopSize[3] = validLogicalGroups;
        copyParams.loopInfo.loopSrcStride[3] = coutPerGroup * cinPerGroup * hkWk_;
        copyParams.loopInfo.loopDstStride[3] = coutPerGroup * computeN * hkWk_ + cinPerGroup * hkWk_;
        NdDmaDci();
        DataCopy<filterType, Convolution3DBackpropFunc::GROUP_NDDMA_DIM_NUM, Convolution3DBackpropFunc::nddmaConfig>(
            nd, filterGm_[srcOffset], copyParams);
        SetFlag<HardEvent::MTE2_V>(LOCAL_EVT_SLOT0);
        WaitFlag<HardEvent::MTE2_V>(LOCAL_EVT_SLOT0);
        SmallKernelGroupDn2Nz(nd, nz);
        SetFlag<HardEvent::V_MTE3>(LOCAL_EVT_SLOT0);
        WaitFlag<HardEvent::V_MTE3>(LOCAL_EVT_SLOT0);
        LocalTensor<filterType> b1(TPosition::B1, GetB1OffBytes(b1Buf), b1ElemCount_);
        DataCopy(b1, nz, b1ElemCount_);
        CrossCoreSetFlag<Convolution3DBackpropFunc::SYNC_MODE, PIPE_MTE3>(GetGroupB1ReadyFlag(b1Buf));
    }

    __aicore__ inline void ProcessGroupVector()
    {
        uint64_t blockIdx = GetAicBlockIdx();
        uint64_t curRound = calRound_ + (blockIdx < tailCnt_ ? 1 : 0);
        uint64_t basicIdx = blockIdx;
        SetSmallKernelGroupGatherIndex();
        for (uint64_t roundIdx = 0; roundIdx < curRound; ++roundIdx) {
            TransformSmallKernelGroupWeight(basicIdx, roundIdx);
            basicIdx += usedCoreNum_;
        }
    }
};

} // namespace AscendC

#endif // CONV3D_BACKPROP_INPUT_SMALL_KERNEL_ADVANCE_H
