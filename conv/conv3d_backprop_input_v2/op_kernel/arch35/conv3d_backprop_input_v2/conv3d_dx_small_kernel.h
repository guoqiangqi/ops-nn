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
constexpr uint32_t SMALL_KERNEL_CLS2_PHASE_COUNT = 4;
constexpr uint32_t SMALL_KERNEL_CLS2_L0C_ELEM_BYTES = sizeof(float);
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
constexpr uint8_t SMALL_KERNEL_CLS2_MASK = 0x4;
constexpr uint8_t SMALL_KERNEL_B1_RESIDENT_MASK = 0x2;

// LocalTensor(TPosition, addr, tileSize) uses a byte address but an element-count tileSize.
// Keep the two units separate and make the largest legal/first illegal four-slot layouts a
// compile-time contract as well as a Host-tiling contract.
__aicore__ inline bool IsSmallKernelCls2L0cLayoutValid(uint64_t slotElems, uint64_t elemBytes)
{
    return slotElems != 0 && elemBytes != 0 && slotElems <= UINT32_MAX && slotElems <= UINT32_MAX / elemBytes &&
           slotElems <= SMALL_KERNEL_L0C_BUF_SIZE / (SMALL_KERNEL_CLS2_PHASE_COUNT * elemBytes);
}

constexpr uint64_t SMALL_KERNEL_CLS2_MAX_L0C_SLOT_ELEMS = SMALL_KERNEL_L0C_BUF_SIZE /
                                                          (SMALL_KERNEL_CLS2_PHASE_COUNT *
                                                           SMALL_KERNEL_CLS2_L0C_ELEM_BYTES);
static_assert(SMALL_KERNEL_CLS2_MAX_L0C_SLOT_ELEMS * SMALL_KERNEL_CLS2_PHASE_COUNT * SMALL_KERNEL_CLS2_L0C_ELEM_BYTES <=
                  SMALL_KERNEL_L0C_BUF_SIZE,
              "cls2 maximum four-slot L0C layout must fit");
static_assert((SMALL_KERNEL_CLS2_MAX_L0C_SLOT_ELEMS + 1) * SMALL_KERNEL_CLS2_PHASE_COUNT *
                      SMALL_KERNEL_CLS2_L0C_ELEM_BYTES >
                  SMALL_KERNEL_L0C_BUF_SIZE,
              "cls2 first oversized four-slot L0C layout must be rejected");

// ==================== 通用路径同步事件号表（静态，按 HardEvent 流水对独立编址） ====================
// ClassSplit2 的 AIC 核内事件使用 AllocEventID/ReleaseEventID 动态管理；跨 AIC/AIV 的 flag 9
// 仍使用固定编号，不属于本表中的核内 HardEvent。
// 事件号只在同一 HardEvent 对内唯一；不同对之间同号互不相干。
//
//   pipe 流水与事件拓扑（group=1 主路径）：
//
//   MTE2 ──A1 ready(0/1)──> MTE1 ──L0 ready(6/7)──> M ──M_FIX(bank)──> FIX ──FIX_M(bank)──> (回 M)
//     ^                       ^ |  \─ResB0(5)────────┘ |                  |
//     └──────A1 free(0/1)──────┘ └─B1 serial(2)────────┼──channel-wise───┘
//                                (nIdx 切换前 B1 读净)    (MTE2_FIX/FIX_MTE2: 3)
//
//   A1 pack 双缓冲：MTE2 装载 ping(0)，M 消费的同时装载 pong(1)，交替进行；
//   serial(2) 仅在 B1 将被 MTE2 覆盖（nIdx 切换）前等待最后一个 K 块 Mmad 读净 B1。
//   L0A/L0B bank 乒乓：free(6/7) 由 M 释放、MTE1 消费；ready(6/7) 由 MTE1 置位、M 消费。
//   L0C 双 bank：M_FIX/FIX_M 按 bank 独立握手，Mmad 与 Fixpipe 跨子块流水；
//   非双 bank 时两对退化为单号（BANK0），与 bank0 共用。
constexpr event_t EVENT_ID_A1_PING = static_cast<event_t>(0); // MTE2_MTE1 / MTE1_MTE2
constexpr event_t EVENT_ID_A1_PONG = static_cast<event_t>(1); // MTE2_MTE1 / MTE1_MTE2
constexpr uint8_t EVENT_ID_A1_SERIAL = 2;                     // MTE1_MTE2：B1 覆盖前的读净守卫
constexpr uint8_t EVENT_ID_CHANNEL_WISE = 3;                  // MTE2_FIX / FIX_MTE2
constexpr uint8_t EVENT_ID_M_FIX = 5;                         // M_FIX：非双 bank（= bank0）
constexpr uint8_t EVENT_ID_M_FIX_BANK1 = 4;                   // M_FIX：双 bank 的 bank1
constexpr uint8_t EVENT_ID_FIX_M = 4;                         // FIX_M：非双 bank（= bank0）
constexpr uint8_t EVENT_ID_FIX_M_BANK1 = 5;                   // FIX_M：双 bank 的 bank1
constexpr uint8_t EVENT_ID_FIX_M_BIAS = 6;                    // FIX_M：bias/BT 就绪（与 bank 归还隔离）
constexpr uint8_t EVENT_ID_RESIDENT_B0 = 5;                   // M_MTE1 / MTE1_M：resident B0 所有权
constexpr uint8_t EVENT_ID_M_MTE1_0 = 6;                      // M_MTE1 / MTE1_M：L0A/B bank0
constexpr uint8_t EVENT_ID_M_MTE1_1 = 7;                      // M_MTE1 / MTE1_M：L0A/B bank1
// cls2（small-kernel-split）：AIC→AIV 跨核握手（AIC FIX 完成后置位，AIV MTE2 首指令前等待）
constexpr uint8_t CLS2_CROSS_FLAG_ID = 9;
constexpr uint8_t CLS2_CROSS_SYNC_MODE = 4;
template <typename RegT>
__simd_vf__ inline void Cls2InterleaveVf(__ubuf__ RegT* src0Ptr, __ubuf__ RegT* src1Ptr, __ubuf__ RegT* dst0Ptr,
                                         __ubuf__ RegT* dst1Ptr, uint32_t vfLen, uint32_t doubleVfLen,
                                         uint16_t repeatTimes)
{
    Reg::MaskReg preg = Reg::CreateMask<RegT, Reg::MaskPattern::ALL>();
    Reg::RegTensor<RegT> src0;
    Reg::RegTensor<RegT> src1;
    Reg::RegTensor<RegT> dst0;
    Reg::RegTensor<RegT> dst1;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        Reg::LoadAlign(src0, src0Ptr + i * vfLen);
        Reg::LoadAlign(src1, src1Ptr + i * vfLen);
        Reg::Interleave(dst0, dst1, src0, src1);
        Reg::StoreAlign(dst0Ptr + i * doubleVfLen, dst0, preg);
        Reg::StoreAlign(dst1Ptr + i * doubleVfLen, dst1, preg);
    }
}

template <typename filterType, int filterFormat, typename dedyType, int dedyFormat, typename yType, int yFormat,
          typename biasType, int biasFormat, uint8_t b2Condition, uint8_t kernelSplitMode, uint8_t groupMode,
          uint8_t b1Condition = TPL_GM_TO_L1, bool enableC04Flag = false, typename scale0Type = uint64_t,
          int scale0Format = FORMAT_MAX, typename y1Type = yType, typename scale1Type = scale0Type,
          int scale1Format = scale0Format>
class Conv3dDxSmallKernel {
public:
    using L0cT = typename Convolution3DBackprop::GetDstType<dedyType>::Type;
    static constexpr bool CLS2_TMPL = (b1Condition == 5);
    using GroupGatherIndexT = typename AscendC::Conditional<AscendC::IsSameType<filterType, float>::value, uint32_t,
                                                            uint16_t>::type;

    __aicore__ inline Conv3dDxSmallKernel() {}

    __aicore__ inline void Init(GM_ADDR filter, GM_ADDR dedy, GM_ADDR y, GM_ADDR workSpace,
                                const Conv3DBackpropInputArch35TilingData& tilingData, GM_ADDR bias = nullptr,
                                GM_ADDR scale0 = nullptr, GM_ADDR y1 = nullptr, GM_ADDR scale1 = nullptr)
    {
        hasBias_ = bias != nullptr;
        cs2WsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ yType*>(workSpace));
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
        if constexpr (CLS2_TMPL) {
            if ASCEND_IS_AIC {
                if (classSplit2_ && GetAicBlockIdx() < usedCoreNum_) {
                    AllocCls2AicEvents();
                }
            }
        }
        if (l0cDb_) {
            // L0C 双 bank 用 TBuf 显式管理（参照 conv_common_func_arch35 的 CO1 TBuf 先例）。
            pipe_.InitBuffer(l0cPingBuf_, l0cBankBytes_);
            pipe_.InitBuffer(l0cPongBuf_, l0cBankBytes_);
        }
        if constexpr (groupMode == TPL_GROUP_MODE_ENLARGE) {
            if ASCEND_IS_AIV_SCALAR {
                if (GetSubBlockIdx() == 0) {
                    pipe_.InitBuffer(ndVecBuf_, SMALL_KERNEL_GROUP_HALF_UB_SIZE);
                    pipe_.InitBuffer(nzVecBuf_, SMALL_KERNEL_GROUP_HALF_UB_SIZE);
                    pipe_.InitBuffer(idxVecBuf_, VECTOR_REG_WIDTH);
                }
            }
        }
        if ASCEND_IS_AIV_SCALAR {
            if constexpr (CLS2_TMPL) {
                if (classSplit2_ && GetSubBlockIdx() == 0) {
                    // AIV interleave 跨 n 合并批：单批 = cs2NBlk_ 通道 × cs2VecRows_ 行 × 相位 a。
                    // UB = 输入两相位平铺流 2×paddedTotal + 织出流 2×paddedTotal（fp16；
                    // paddedTotal = nBlk×行批×wo 向上取整到 vfLen）。预算取可用 UB 的一半，
                    // nBlk 同时受 cin 与单次 DataCopy burst 数（4095）约束。
                    const uint32_t vfLen = platform::GetVRegSize() / sizeof(yType);
                    const uint64_t batchL = static_cast<uint64_t>(cs2VecRows_) * cs2Wo_;
                    const uint64_t ubAvailable = TOTAL_UB_SIZE > VECTOR_REG_WIDTH ? TOTAL_UB_SIZE - VECTOR_REG_WIDTH :
                                                                                    0;
                    uint64_t nBlk = ubAvailable / 2 / (4ULL * batchL * sizeof(yType));
                    uint64_t nCap = static_cast<uint64_t>(tiling_->cin);
                    nCap = nCap < 4095ULL ? nCap : 4095ULL;
                    nBlk = nBlk < nCap ? nBlk : nCap;
                    cs2NBlk_ = nBlk == 0 ? 1 : static_cast<uint32_t>(nBlk);
                    const uint32_t paddedTotal = static_cast<uint32_t>(
                        DivCeil(static_cast<uint64_t>(cs2NBlk_) * batchL, vfLen) * vfLen);
                    pipe_.InitBuffer(cs2InBuf_, paddedTotal * 2 * sizeof(yType));
                    pipe_.InitBuffer(cs2OutBuf_, paddedTotal * 2 * sizeof(yType));
                }
            }
        }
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
        if constexpr (CLS2_TMPL) {
            if (!classSplit2_) {
                return;
            }
            if ASCEND_IS_AIV_SCALAR {
                if (GetSubBlockIdx() == 0 && GetAicBlockIdx() < usedCoreNum_) {
                    Cls2InterleaveAll();
                }
                return;
            }
            if (GetAicBlockIdx() >= usedCoreNum_) {
                return;
            }
            CalSplit2Blocks();
            return;
        }
        if ASCEND_IS_AIV_SHOULD_RETURN {
            return;
        }

        if (GetAicBlockIdx() >= usedCoreNum_) {
            return;
        }

        CalSmallBlock();
    }

private:
#include "../convolution_3d_backprop/conv3d_bp_small_kernel_func.h"

    const Conv3DBackpropInputArch35TilingData* tiling_ = nullptr;
    GlobalTensor<filterType> filterGm_;
    GlobalTensor<dedyType> dedyGm_;
    GlobalTensor<yType> yGm_;
    // ==================== cls2（small-kernel-split，s==k==2、pad==0） ====================
    // m'' 网格与 dedy ho×wo 1:1；A1 紧凑 canvas；A0 相位无关（1×1 子核）；4 相位 slot 并行；
    // AIC 直写 ws[slot][n][m'']，AIV interleave(+bias) 组装 y。
    bool classSplit2_ = false;
    uint32_t cs2Wo_ = 0;
    uint32_t cs2MTotal_ = 0;
    uint32_t cs2MStride_ = 0;
    uint32_t cs2Rows_ = 0;
    uint32_t cs2Scm_ = 0;
    uint32_t cs2MCnt_ = 0;
    uint32_t cs2BaseM_ = 0;
    uint32_t cs2VecRows_ = 1;  // AIV interleave 行批
    uint32_t cs2NBlk_ = 1;     // AIV interleave 跨 n 合并批的通道数
    uint32_t cs2CinAlign_ = 0; // workspace channel stride（Fixpipe 尾块写 computeN）
    GlobalTensor<yType> cs2WsGm_;
    TBuf<TPosition::VECIN> cs2InBuf_;
    TBuf<TPosition::VECOUT> cs2OutBuf_;
    event_t cs2EvtA1Ready_;
    event_t cs2EvtA1Free_;
    event_t cs2EvtL0Ready_[2];
    event_t cs2EvtL0Free_[2];
    event_t cs2EvtCReady_;
    event_t cs2EvtCFree_;
    event_t cs2EvtBiasReady_;
    bool cs2AicEventsAllocated_ = false;
    GlobalTensor<y1Type> y1Gm_;
    GlobalTensor<biasType> biasGm_;
    GlobalTensor<scale0Type> scale0Gm_;
    GlobalTensor<scale1Type> scale1Gm_;
    TPipe pipe_;
    TBuf<TPosition::VECIN> ndVecBuf_;
    TBuf<TPosition::VECOUT> nzVecBuf_;
    TBuf<TPosition::VECCALC> idxVecBuf_;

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
    TBuf<TPosition::CO1> l0cPingBuf_;
    TBuf<TPosition::CO1> l0cPongBuf_;

    __aicore__ inline void AllocCls2AicEvents()
    {
        cs2EvtA1Ready_ = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_MTE1>());
        cs2EvtA1Free_ = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE1_MTE2>());
        cs2EvtL0Ready_[0] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE1_M>());
        cs2EvtL0Ready_[1] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE1_M>());
        cs2EvtL0Free_[0] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::M_MTE1>());
        cs2EvtL0Free_[1] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::M_MTE1>());
        cs2EvtCReady_ = static_cast<event_t>(pipe_.AllocEventID<HardEvent::M_FIX>());
        cs2EvtCFree_ = static_cast<event_t>(pipe_.AllocEventID<HardEvent::FIX_M>());
        cs2EvtBiasReady_ = static_cast<event_t>(pipe_.AllocEventID<HardEvent::FIX_M>());
        cs2AicEventsAllocated_ = true;
    }

    __aicore__ inline void ReleaseCls2AicEvents()
    {
        if (!cs2AicEventsAllocated_) {
            return;
        }
        pipe_.ReleaseEventID<HardEvent::FIX_M>(cs2EvtBiasReady_);
        pipe_.ReleaseEventID<HardEvent::FIX_M>(cs2EvtCFree_);
        pipe_.ReleaseEventID<HardEvent::M_FIX>(cs2EvtCReady_);
        pipe_.ReleaseEventID<HardEvent::M_MTE1>(cs2EvtL0Free_[1]);
        pipe_.ReleaseEventID<HardEvent::M_MTE1>(cs2EvtL0Free_[0]);
        pipe_.ReleaseEventID<HardEvent::MTE1_M>(cs2EvtL0Ready_[1]);
        pipe_.ReleaseEventID<HardEvent::MTE1_M>(cs2EvtL0Ready_[0]);
        pipe_.ReleaseEventID<HardEvent::MTE1_MTE2>(cs2EvtA1Free_);
        pipe_.ReleaseEventID<HardEvent::MTE2_MTE1>(cs2EvtA1Ready_);
        cs2AicEventsAllocated_ = false;
    }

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

        classSplit2_ = false;
        if constexpr (CLS2_TMPL) {
            constexpr bool fp16 = IsSameType<dedyType, half>::value && IsSameType<filterType, half>::value &&
                                  IsSameType<yType, half>::value;
            constexpr bool a16w8Fp16 = IsSameType<dedyType, half>::value && IsSameType<filterType, int8_t>::value &&
                                       IsSameType<yType, half>::value;
            constexpr bool a8w8Fp16 = IsSameType<dedyType, int8_t>::value && IsSameType<filterType, int8_t>::value &&
                                      IsSameType<yType, half>::value;
            constexpr bool a8w8Int8 = IsSameType<dedyType, int8_t>::value && IsSameType<filterType, int8_t>::value &&
                                      IsSameType<yType, int8_t>::value;
            constexpr bool typeAndFormatSupported = (fp16 || a16w8Fp16 || a8w8Fp16 || a8w8Int8) &&
                                                    filterFormat == FORMAT_NDHWC && dedyFormat == FORMAT_NCDHW &&
                                                    yFormat == FORMAT_NCDHW;
            constexpr uint8_t expectedC0BitsA = sizeof(dedyType) == 1 ? 5 : 4;
            constexpr uint8_t expectedC0BitsB = sizeof(filterType) == 1 ? 5 : 4;
            constexpr uint32_t expectedC0A = 1U << expectedC0BitsA;
            constexpr uint32_t expectedC0 = 1U << expectedC0BitsB;
            constexpr bool biasTypeSupported = IsSameType<dedyType, int8_t>::value ?
                                                   IsSameType<biasType, int32_t>::value :
                                                   IsSameType<biasType, float>::value;
            const uint64_t mTotal = static_cast<uint64_t>(tiling_->ho) * tiling_->wo;
            const uint64_t cinAlign = DivCeil(static_cast<uint64_t>(tiling_->cin), BLOCK_CUBE) * BLOCK_CUBE;
            const uint64_t rows = tiling_->wo == 0 ? 0 : tiling_->singleCoreM / tiling_->wo;
            const bool hostFieldsValid = tiling_->wo != 0 && tiling_->coreNum != 0 && tiling_->singleCoreM != 0 &&
                                         tiling_->singleCoreM % tiling_->wo == 0 && tiling_->singleCoreM <= 16384 &&
                                         rows >= 1 && rows <= 4095 &&
                                         static_cast<uint64_t>(tiling_->wo) * expectedC0A <= 16384 &&
                                         tiling_->baseM >= 16 && tiling_->baseM <= 256 && tiling_->baseM % 16 == 0 &&
                                         tiling_->baseN >= 16 && tiling_->baseN <= 4095 && tiling_->baseN % 16 == 0 &&
                                         tiling_->singleCoreCin == tiling_->baseN && tiling_->c0 == expectedC0 &&
                                         tiling_->c0BitsA == expectedC0BitsA && tiling_->c0BitsB == expectedC0BitsB &&
                                         tiling_->al0Pbuffer == 2 && tiling_->bl0Pbuffer == 2 &&
                                         tiling_->cl0Pbuffer == 1 && tiling_->al1Pbuffer == 1 &&
                                         tiling_->bl1Pbuffer == 1 && mTotal != 0 && mTotal <= UINT32_MAX &&
                                         cinAlign != 0 && cinAlign <= UINT32_MAX;
            const bool exactGeometry = tiling_->oriGroup == 1 && tiling_->di == 1 && tiling_->dout == 1 &&
                                       tiling_->dk == 1 && tiling_->strideD == 1 && tiling_->strideH == 2 &&
                                       tiling_->strideW == 2 && tiling_->hk == 2 && tiling_->wk == 2 &&
                                       tiling_->dilationD == 1 && tiling_->dilationH == 1 && tiling_->dilationW == 1 &&
                                       tiling_->padFront == 0 && tiling_->padBack == 0 && tiling_->padUp == 0 &&
                                       tiling_->padDown == 0 && tiling_->padLeft == 0 && tiling_->padRight == 0 &&
                                       static_cast<uint64_t>(tiling_->hi) == 2ULL * tiling_->ho &&
                                       static_cast<uint64_t>(tiling_->wi) == 2ULL * tiling_->wo &&
                                       tiling_->wo % 16 == 0;
            const bool quantSupported = (fp16 ? tiling_->quantMode0 == 0 : tiling_->quantMode0 <= 2) &&
                                        tiling_->quantMode1 == 0 && (tiling_->quantMode0 != 2 || IsVectorQuantPath());
            classSplit2_ = typeAndFormatSupported && (!hasBias_ || biasTypeSupported) &&
                           (tiling_->smallKernelFlags & SMALL_KERNEL_CLS2_MASK) != 0 && exactGeometry &&
                           hostFieldsValid && tiling_->enableVecTrans == 0 && tiling_->hf32Flag == 0 && quantSupported;
            if (classSplit2_) {
                const uint32_t hostRows = static_cast<uint32_t>(rows);
                const uint64_t slotElems = static_cast<uint64_t>(tiling_->baseM) * tiling_->baseN;
                const uint32_t vfLen = platform::GetVRegSize() / sizeof(yType);
                const uint64_t ubAvailable = TOTAL_UB_SIZE > VECTOR_REG_WIDTH ? TOTAL_UB_SIZE - VECTOR_REG_WIDTH : 0;
                const uint64_t maxPaddedL = (ubAvailable / (4ULL * sizeof(yType)) / vfLen) * vfLen;
                if (hostRows == 0 || !IsSmallKernelCls2L0cLayoutValid(slotElems, sizeof(L0cT)) ||
                    maxPaddedL < tiling_->wo) {
                    classSplit2_ = false;
                } else {
                    residentB0_ = false;
                    b1FullLoad_ = false;
                    cs2Wo_ = tiling_->wo;
                    cs2MTotal_ = static_cast<uint32_t>(mTotal);
                    cs2MStride_ = static_cast<uint32_t>(
                        DivCeil(mTotal * sizeof(yType), static_cast<uint64_t>(ONE_BLK_SIZE)) * ONE_BLK_SIZE /
                        sizeof(yType));
                    cs2Rows_ = hostRows;
                    cs2Scm_ = static_cast<uint32_t>(tiling_->singleCoreM);
                    cs2MCnt_ = static_cast<uint32_t>(DivCeil(mTotal, tiling_->singleCoreM));
                    cs2BaseM_ = tiling_->baseM;
                    cs2CinAlign_ = static_cast<uint32_t>(cinAlign);
                    cs2VecRows_ = min(hostRows, static_cast<uint32_t>(maxPaddedL / tiling_->wo));
                    const uint64_t cls2Total = static_cast<uint64_t>(tiling_->batch) * cs2MCnt_ * nCnt_;
                    usedCoreNum_ = min(cls2Total, static_cast<uint64_t>(tiling_->coreNum));
                    calRound_ = usedCoreNum_ == 0 ? 0 : cls2Total / usedCoreNum_;
                    tailCnt_ = usedCoreNum_ == 0 ? 0 : cls2Total - calRound_ * usedCoreNum_;
                    a1ElemCount_ = static_cast<uint32_t>(tiling_->singleCoreM * coutAlign_);
                    a1Pbuffer_ = 1;
                    a1BufBytes_ = a1ElemCount_ * sizeof(dedyType);
                    b1OffBytes_ = a1BufBytes_;
                    a0Pbuffer_ = 2;
                    b0Pbuffer_ = 2;
                    al0BufBytes_ = SMALL_KERNEL_L0_AB_BUF_SIZE / 2;
                    bl0BufBytes_ = SMALL_KERNEL_L0_AB_BUF_SIZE / 2;
                }
            }
        }
        // 单个子块 L0C tile（对齐后的 computeM × baseN × L0cT）两份能放进 L0C 时启用双 bank。
        uint32_t l0cTileBytes = Convolution3DBackpropFunc::AlignUp16(tiling_->baseM) * tiling_->baseN * sizeof(L0cT);
        l0cDb_ = !CLS2_TMPL && (l0cTileBytes != 0) &&
                 (static_cast<uint64_t>(l0cTileBytes) * 2 <= SMALL_KERNEL_L0C_BUF_SIZE);
        l0cBankBytes_ = SMALL_KERNEL_L0C_BUF_SIZE / 2;
        l0cBankFirstUse_[0] = true;
        l0cBankFirstUse_[1] = true;
    }

    // ==================== 事件号访问 ====================
    __aicore__ inline event_t GetA1EventId(uint32_t a1Buf) const
    {
        return a1Buf == 0 ? EVENT_ID_A1_PING : EVENT_ID_A1_PONG;
    }

    __aicore__ inline event_t GetL0EventId(uint32_t l0Buf) const
    {
        return static_cast<event_t>(l0Buf == 0 ? EVENT_ID_M_MTE1_0 : EVENT_ID_M_MTE1_1);
    }
    // L0C 双 bank 时按 bank 取独立事件号；非双 bank 统一退化为单号（BANK0）。
    __aicore__ inline event_t GetBankMFixId(uint8_t bank) const
    {
        return static_cast<event_t>((l0cDb_ && bank != 0U) ? EVENT_ID_M_FIX_BANK1 : EVENT_ID_M_FIX);
    }

    __aicore__ inline event_t GetBankFixMId(uint8_t bank) const
    {
        return static_cast<event_t>((l0cDb_ && bank != 0U) ? EVENT_ID_FIX_M_BANK1 : EVENT_ID_FIX_M);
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
        uint32_t b1Elems = b1FullLoad_ ? b1FullElemCount_ : b1ElemCount_;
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

    // ==================== 装载层：A1/B1/bias 进 L1 ====================
    // ==================== cls2 kernel（AIC 侧） ====================
    // A0 采样：1×1 子核、stride 1、pad 0 —— m'' 网格与 canvas 1:1（纯 reshape，相位无关）。
    // l1H 必须与 PreloadSplit2A1 的实际 canvas 行数一致（尾任务半窗时 < cs2Rows_）：
    // A1 的 Dn2Nz dstNzC0Stride = 实际行数×wo，load3d 按 l1H 布局寻址 C0 平面，
    // 两者不一致 → A0 读错位（39/40 尾任务 8 行整段错的根因）。
    __aicore__ inline void LoadSplit2A0(LocalTensor<dedyType>& a0, const LocalTensor<dedyType>& a1, uint32_t validM,
                                        uint32_t mStartPt, uint32_t kOffC, uint32_t curK, uint32_t taskRows)
    {
        if constexpr (CLS2_TMPL) {
            LoadData3DParamsV2<dedyType> params;
            params.filterW = 1;
            params.filterH = 1;
            params.filterSizeW = 0;
            params.filterSizeH = 0;
            params.dilationFilterW = 1;
            params.dilationFilterH = 1;
            params.channelSize = coutAlign_;
            params.l1H = taskRows;
            params.l1W = cs2Wo_;
            params.padList[PAD_LIST_IDX_LEFT] = 0;
            params.padList[PAD_LIST_IDX_RIGHT] = 0;
            params.padList[PAD_LIST_IDX_UP] = 0;
            params.padList[PAD_LIST_IDX_DOWN] = LOAD3D_PAD_DOWN_VALUE;
            params.strideW = 1;
            params.strideH = 1;
            params.mStartPt = static_cast<uint16_t>(mStartPt);
            params.mExtension = validM;
            params.kStartPt = kOffC;
            params.kExtension = curK;
            params.enTranspose = 0;
            params.fMatrixCtrl = 0;
#if defined(ASC_DEVKIT_VERSION_NUM) && (ASC_DEVKIT_VERSION_NUM >= 90000000)
            LoadDataRepeatParamWithStride repeatParam = {0, 1, 0, static_cast<uint16_t>(DivCeil(validM, 16))};
            SetLoadDataRepeatWithStride(repeatParam);
            LoadDataWithStride(a0, a1, params);
#else
            LoadDataRepeatParam repeatParam = {0, 1, 0, static_cast<uint16_t>(DivCeil(validM, 16))};
            SetLoadDataRepeat(repeatParam);
            LoadData(a0, a1, params);
#endif
        }
    }

    // A1 紧凑 canvas：dedy 行 [h0, h0+rows) 1:1 Dn2Nz（无 stride 展开、无零填充）。
    __aicore__ inline void PreloadSplit2A1(uint32_t batchIdx, uint32_t m0Double)
    {
        if constexpr (CLS2_TMPL) {
            const uint32_t wo = cs2Wo_;
            const uint32_t h0 = m0Double / wo;
            uint32_t rows = cs2Rows_;
            if (static_cast<uint64_t>(h0) + rows > tiling_->ho) {
                rows = static_cast<uint32_t>(tiling_->ho) > h0 ? static_cast<uint32_t>(tiling_->ho) - h0 : 0;
            }
            if (rows == 0) {
                rows = 1;
            }
            LocalTensor<dedyType> a1(TPosition::A1, 0, a1ElemCount_);
            Dn2NzParams params;
            params.dnNum = rows;
            params.nValue = wo;
            params.dValue = coutAlign_;
            params.srcDnMatrixStride = wo;
            params.srcDValue = static_cast<uint32_t>(doHoWo_);
            params.dstNzC0Stride = rows * wo;
            params.dstNzNStride = 1;
            params.dstNzMatrixStride = wo << tiling_->c0BitsA;
            uint64_t srcOffset = static_cast<uint64_t>(batchIdx) * tiling_->cout * doHoWo_ +
                                 static_cast<uint64_t>(h0) * wo;
            DataCopy(a1, dedyGm_[srcOffset], params);
        }
    }

    // B1 原生 tap' 布局下相位 slot 的 k 偏移：tap = a·2+b（slot 编码），tap' = hkWk-1-tap。
    __aicore__ inline uint32_t tapKOff(uint32_t cblk, uint32_t slot) const
    {
        if constexpr (CLS2_TMPL) {
            const uint32_t tapPrime = static_cast<uint32_t>(hkWk_) - 1 - slot;
            return (cblk * static_cast<uint32_t>(hkWk_) + tapPrime) * tiling_->c0;
        } else {
            return 0;
        }
    }

    // 单 slot 单 m'' 块的 L0C → ws 直写。ws 全体区域 +128 元素（256B）：
    // ws 分配的绝对字节 [64,128) 存在 fixpipe 写毒点（两例实测），整体跳过。
    // bias 已在 Mmad 侧以 C2 BT 为 C 初值混入 L0C（fp32 累加域），fixpipe F322F16 直出
    // 即 golden 前置 RINT16(convF32+biasF32)——AIV 直织无需再加 bias（AIV 侧 fp16 域加
    // bias 的二次舍入在 TTK 紧容差 rtol-only 下 T74 超差；fixpipe float→float 与
    // VQF322F16_PRE quantTensor 路线在 dav_3510 分别实测 AIC trap 与写飞，均不可行）。
    __aicore__ inline void CopyOutSplit2Slot(uint32_t slot, uint32_t batchIdx, uint32_t nStart, uint32_t computeN,
                                             uint32_t computeM, uint32_t slotBytes, uint32_t m0, uint32_t validM)
    {
        if constexpr (CLS2_TMPL) {
            LocalTensor<L0cT> c0All(TPosition::CO1, 0, SMALL_KERNEL_L0C_BUF_SIZE / sizeof(L0cT));
            FixpipeParamsArch3510<CO2Layout::COLUMN_MAJOR> params;
            params.params.dnNum = 1;
            params.params.srcNzMatrixStride = 0;
            params.params.dstDnMatrixStride = 0;
            params.params.srcNzC0Stride = 1;
            params.mSize = validM;
            params.nSize = computeN;
            params.srcStride = computeM;
            params.dstStride = cs2MStride_;
            SetFixpipeQuant<yType>(params);
            static constexpr uint32_t CS2_WS_SKIP_ELEMS = 128;
            uint64_t dstOffset = CS2_WS_SKIP_ELEMS +
                                 (((static_cast<uint64_t>(slot) * tiling_->batch + batchIdx) * cs2CinAlign_ + nStart) *
                                  cs2MStride_) +
                                 m0;
            if (GetScaleFormat(scale0Format) != Convolution3DBackprop::CubeFormat::UNSUPPORT &&
                tiling_->quantMode0 == static_cast<uint8_t>(Convolution3DBackprop::QuantMode::VECTOR_QUANT)) {
                LocalTensor<scale0Type> scale0L1(TPosition::A1, GetScale0L1OffBytes(), tiling_->baseN);
                Fixpipe<yType, L0cT, CFG_COLUMN_MAJOR>(cs2WsGm_[dstOffset], c0All[(slot * slotBytes) / sizeof(L0cT)],
                                                       scale0L1, params);
            } else {
                Fixpipe<yType, L0cT, CFG_COLUMN_MAJOR>(cs2WsGm_[dstOffset], c0All[(slot * slotBytes) / sizeof(L0cT)],
                                                       params);
            }
        }
    }

    __aicore__ inline void CalSplit2Task(uint32_t batchIdx, uint32_t taskIdx, uint32_t nIdx)
    {
        if constexpr (CLS2_TMPL) {
            const uint64_t m0 = static_cast<uint64_t>(taskIdx) * cs2Scm_;
            if (m0 >= cs2MTotal_) {
                return;
            }
            uint32_t validTask = static_cast<uint32_t>(cs2MTotal_ - m0);
            validTask = validTask < cs2Scm_ ? validTask : cs2Scm_;
            const uint32_t nStart = nIdx * tiling_->singleCoreCin;
            uint32_t curN = tiling_->cin - nStart;
            curN = curN < tiling_->singleCoreCin ? curN : tiling_->singleCoreCin;
            const uint32_t computeN = Convolution3DBackpropFunc::AlignUp16(curN);
            const uint32_t ncblk = static_cast<uint32_t>(DivCeil(coutAlign_, static_cast<uint64_t>(tiling_->c0)));
            LocalTensor<dedyType> a1(TPosition::A1, 0, a1ElemCount_);
            LocalTensor<filterType> b1(TPosition::B1, b1OffBytes_, b1ElemCount_);
            const uint32_t maxComputeM = Convolution3DBackpropFunc::AlignUp16(validTask < cs2BaseM_ ? validTask :
                                                                                                      cs2BaseM_);
            const uint64_t slotElems64 = static_cast<uint64_t>(maxComputeM) * computeN;
            // The defensive mirror in Init proves both conversions and all four byte ranges fit.
            const uint32_t slotElems = static_cast<uint32_t>(slotElems64);
            const uint32_t slotBytes = static_cast<uint32_t>(slotElems64 * sizeof(L0cT));
            const uint32_t b0SlotElems = bl0BufBytes_ / sizeof(filterType) / 4;
            const uint32_t mBlkCnt = static_cast<uint32_t>(DivCeil(validTask, cs2BaseM_));

            // 等上一任务的 FIX_M 归还（L0C slot 区独占权）；首任务由 CalSplit2Blocks 预置 token。
            WaitFlag<HardEvent::FIX_M>(cs2EvtCFree_);
            SetFlag<HardEvent::M_MTE1>(cs2EvtL0Free_[0]);
            SetFlag<HardEvent::M_MTE1>(cs2EvtL0Free_[1]);
            WaitFlag<HardEvent::MTE2_MTE1>(cs2EvtA1Ready_);
            if (IsVectorQuantPath()) {
                SetFlag<HardEvent::MTE2_FIX>(EVENT_ID_CHANNEL_WISE);
                WaitFlag<HardEvent::MTE2_FIX>(EVENT_ID_CHANNEL_WISE);
            }
            // bias→C2 BT 装载（P1e PrepareSmallBlockChannelWise 同款：FIX_M_BIAS 自握手）。
            // 任务级一次（BT 被 Mmad 只读消费，跨 blk 复用）。
            if (hasBias_) {
                LoadBiasToBT(computeN);
                SetFlag<HardEvent::FIX_M>(cs2EvtBiasReady_);
                WaitFlag<HardEvent::FIX_M>(cs2EvtBiasReady_);
            }

            // 任务实际 canvas 行数（与 PreloadSplit2A1 同式）：尾任务半窗时 < cs2Rows_
            const uint32_t h0 = static_cast<uint32_t>(m0 / cs2Wo_);
            uint32_t taskRows = cs2Rows_;
            if (static_cast<uint64_t>(h0) + taskRows > tiling_->ho) {
                taskRows = static_cast<uint32_t>(tiling_->ho) > h0 ? static_cast<uint32_t>(tiling_->ho) - h0 : 1U;
            }
            if (taskRows == 0) {
                taskRows = 1;
            }

            for (uint32_t blk = 0; blk < mBlkCnt; ++blk) {
                const uint32_t blkOff = blk * cs2BaseM_;
                uint32_t validM = validTask - blkOff;
                validM = validM < cs2BaseM_ ? validM : cs2BaseM_;
                const uint32_t computeM = Convolution3DBackpropFunc::AlignUp16(validM);
                // step0 预装：A0(blk, cblk0，相位无关) + 4 相位 B0 → buf0
                {
                    LocalTensor<dedyType> a0p(TPosition::A2, 0, al0BufBytes_ / sizeof(dedyType));
                    LocalTensor<filterType> b0w(TPosition::B2, 0, bl0BufBytes_ / sizeof(filterType));
                    WaitFlag<HardEvent::M_MTE1>(cs2EvtL0Free_[0]);
                    LoadSplit2A0(a0p, a1, computeM, blkOff, 0, tiling_->c0, taskRows);
                    for (uint32_t slot = 0; slot < 4; ++slot) {
                        LocalTensor<filterType> b0seg = b0w[slot * b0SlotElems];
                        LoadBL0(b0seg, b1, tapKOff(0, slot), tiling_->c0, computeN);
                    }
                    SetFlag<HardEvent::MTE1_M>(cs2EvtL0Ready_[0]);
                }
                for (uint32_t cblk = 0; cblk < ncblk; ++cblk) {
                    const uint8_t buf = static_cast<uint8_t>(cblk & 1U);
                    event_t readyEvt = cs2EvtL0Ready_[buf];
                    event_t freeEvt = cs2EvtL0Free_[buf];
                    if (cblk + 1 < ncblk) {
                        const uint8_t nbuf = static_cast<uint8_t>((cblk + 1) & 1U);
                        event_t nextReadyEvt = cs2EvtL0Ready_[nbuf];
                        event_t nextFreeEvt = cs2EvtL0Free_[nbuf];
                        LocalTensor<dedyType> a0n(TPosition::A2, nbuf * al0BufBytes_, al0BufBytes_ / sizeof(dedyType));
                        LocalTensor<filterType> b0n(TPosition::B2, nbuf * bl0BufBytes_,
                                                    bl0BufBytes_ / sizeof(filterType));
                        WaitFlag<HardEvent::M_MTE1>(nextFreeEvt);
                        LoadSplit2A0(a0n, a1, computeM, blkOff, (cblk + 1) * tiling_->c0, tiling_->c0, taskRows);
                        for (uint32_t slot = 0; slot < 4; ++slot) {
                            LocalTensor<filterType> b0seg = b0n[slot * b0SlotElems];
                            LoadBL0(b0seg, b1, tapKOff(cblk + 1, slot), tiling_->c0, computeN);
                        }
                        SetFlag<HardEvent::MTE1_M>(nextReadyEvt);
                    }
                    LocalTensor<dedyType> a0(TPosition::A2, buf * al0BufBytes_, al0BufBytes_ / sizeof(dedyType));
                    LocalTensor<filterType> b0w(TPosition::B2, buf * bl0BufBytes_, bl0BufBytes_ / sizeof(filterType));
                    WaitFlag<HardEvent::MTE1_M>(readyEvt);
                    for (uint32_t slot = 0; slot < 4; ++slot) {
                        LocalTensor<filterType> b0s = b0w[slot * b0SlotElems];
                        LocalTensor<L0cT> c0s(TPosition::CO1, slot * slotBytes, slotElems);
                        MmadParams mmCommand;
                        mmCommand.m = computeM;
                        mmCommand.n = computeN;
                        mmCommand.k = tiling_->c0;
#if __FIXED_POINT_ONLY_CUBE_TO_L0C__
                        if constexpr (std::is_same<dedyType, half>::value) {
                            mmCommand.fixShiftVal = tiling_->fixedShiftVal;
                        }
#endif
                        // bias 混入：cblk==0 的每 slot 首个 Mmad 以 C2 的 BT 为 C 初值
                        // （P1e 先例：cmatrixSource=true + isBias + LoadBiasToBT/FIX_M_BIAS 握手），
                        // L0C = bias + A·B → fixpipe F322F16 直出即 golden 前置
                        // （RINT16(convF32+biasF32)），AIV 直织无需再加。
                        if (cblk == 0 && hasBias_) {
                            LocalTensor<L0cT> biasBT(TPosition::C2, 0, computeN);
                            mmCommand.cmatrixInitVal = false;
                            Mmad(c0s, a0, b0s, biasBT, mmCommand);
                        } else {
                            mmCommand.cmatrixInitVal = (cblk == 0);
                            mmCommand.cmatrixSource = false;
                            Mmad(c0s, a0, b0s, mmCommand);
                        }
                    }
                    if (computeM * computeN < SMALL_KERNEL_MN_PIPE_BARRIER_THRESHOLD) {
                        PipeBarrier<PIPE_M>();
                    }
                    SetFlag<HardEvent::M_MTE1>(freeEvt);
                }
                // 本 blk 全 cblk 累加完成：M_FIX 语义已覆盖"全部 Mmad 完成"，
                // 此处不得 drain E0/E1（会吃掉下一 blk step0 依赖的 bank token → 多块任务死锁）。
                SetFlag<HardEvent::M_FIX>(cs2EvtCReady_);
                WaitFlag<HardEvent::M_FIX>(cs2EvtCReady_);
                for (uint32_t slot = 0; slot < 4; ++slot) {
                    CopyOutSplit2Slot(slot, batchIdx, nStart, computeN, computeM, slotBytes,
                                      static_cast<uint32_t>(m0 + blkOff), validM);
                }
                SetFlag<HardEvent::FIX_M>(cs2EvtCFree_);
                if (blk + 1 < mBlkCnt) {
                    WaitFlag<HardEvent::FIX_M>(cs2EvtCFree_);
                }
            }
            // 任务尾：排空 E0/E1 bank token（末 cblk 的 Mmad Set 各留 1）+ FIX_M 残留
            WaitFlag<HardEvent::M_MTE1>(cs2EvtL0Free_[0]);
            WaitFlag<HardEvent::M_MTE1>(cs2EvtL0Free_[1]);
            WaitFlag<HardEvent::FIX_M>(cs2EvtCFree_);
            SetFlag<HardEvent::MTE1_MTE2>(cs2EvtA1Free_);
        }
    }

    __aicore__ inline void CalSplit2Blocks()
    {
        if constexpr (CLS2_TMPL) {
            const uint64_t blockIdx = GetAicBlockIdx();
            // 任务 = (batch, m'' 任务, nIdx)，相位 a/b 在任务内并行（4 slot）。
            // usedCoreNum_/calRound_/tailCnt_ 已由 ComputeScalarTiling 的 cls2 分支计算。
            uint64_t curRound = calRound_ + (blockIdx < tailCnt_ ? 1 : 0);
            const uint64_t nCnt = nCnt_;
            const uint64_t perBatch = cs2MCnt_ * nCnt;
            uint64_t basicIdx = blockIdx;
            SetFlag<HardEvent::MTE1_MTE2>(cs2EvtA1Free_);
            for (uint64_t round = 0; round < curRound; ++round) {
                uint32_t batchIdx = static_cast<uint32_t>(basicIdx / perBatch);
                uint64_t rem = basicIdx - static_cast<uint64_t>(batchIdx) * perBatch;
                uint32_t mTask = static_cast<uint32_t>(rem / nCnt);
                uint32_t nIdx = static_cast<uint32_t>(rem - static_cast<uint64_t>(mTask) * nCnt);
                WaitFlag<HardEvent::MTE1_MTE2>(cs2EvtA1Free_);
                PreloadSplit2A1(batchIdx, mTask * cs2Scm_);
                InitStaticL1(nIdx);
                SetFlag<HardEvent::MTE2_MTE1>(cs2EvtA1Ready_);
                SetFlag<HardEvent::FIX_M>(cs2EvtCFree_);
                CalSplit2Task(batchIdx, mTask, nIdx);
                basicIdx += usedCoreNum_;
            }
            WaitFlag<HardEvent::MTE1_MTE2>(cs2EvtA1Free_);
            // AIC 全部任务完成（FIX 管道序）→ 通知配对 AIV interleave
            CrossCoreSetFlag<CLS2_CROSS_SYNC_MODE, PIPE_FIX>(CLS2_CROSS_FLAG_ID);
            ReleaseCls2AicEvents();
        }
    }

    // ==================== cls2 AIV interleave ====================
    // W 交织寄存器内联在文件级自由函数 Cls2InterleaveVf（见文件头部）；类内 static 成员版
    // 在 vec 核上指令静默丢弃（实测每任务仅前几批执行）。
    // y[n, 2h+a, 2j+b] = ws[a*2+b, n, h*wo+j] + bias[n]；W 交织用 Interleave 指令（输入输出等长，
    // 两源寄存器 → 交织连续输出），H 交织按行落点（行级无 shuffle）。

    // 单批（hRows 行 × 相位 a）：两 slot 段 GM→UB → interleave → (+bias) → y 行批。
    // evtMte3ToMte2：批间 MTE3_MTE2 链（KS 原版 Rearrange2GmForL0cToWorkSpace 先例）——
    // 上批 MTE3（y 写）完成后才允许本批 MTE2 覆盖 inBuf；缺失时 a=1 批的 MTE2 装载
    // 与 a=0 批的 V interleave 读竞态，a=0 批织出相位 1 数据（偶行整行错相位）。
    __aicore__ inline void Cls2InterleaveBatch(uint32_t batchIdx, uint32_t nStart, uint32_t nCount, uint32_t hStart,
                                               uint32_t hRows, uint32_t a, event_t evtMte2ToVec, event_t evtVecToMte3,
                                               event_t evtMte3ToMte2, bool firstBatch)
    {
        if constexpr (CLS2_TMPL) {
            const uint32_t wo = cs2Wo_;
            const uint32_t wi = tiling_->wi;
            const uint32_t mt = cs2MStride_;
            const uint32_t vfLen = platform::GetVRegSize() / sizeof(yType);
            const uint32_t batchL = hRows * wo;
            const uint32_t streamL = nCount * batchL;
            const uint32_t paddedTotal = static_cast<uint32_t>(DivCeil(streamL, vfLen)) * vfLen;
            const uint16_t repeatTimes = static_cast<uint16_t>(paddedTotal / vfLen);
            LocalTensor<yType> inBuf = cs2InBuf_.Get<yType>();
            LocalTensor<yType> outBuf = cs2OutBuf_.Get<yType>();
            const uint64_t base0 = 128ULL + ((static_cast<uint64_t>(a * 2) * tiling_->batch + batchIdx) * cs2CinAlign_ +
                                             nStart) *
                                                mt;
            const uint64_t base1 = 128ULL +
                                   ((static_cast<uint64_t>(a * 2 + 1) * tiling_->batch + batchIdx) * cs2CinAlign_ +
                                    nStart) *
                                       mt;
            if (!firstBatch) {
                WaitFlag<HardEvent::MTE3_MTE2>(evtMte3ToMte2);
            }
            // DataCopyExtParams::blockLen is in bytes for GM<->UB DataCopyPad.  相位内相邻 n 的
            // ws 源间隔 mTotal、段长 batchL（均为 32B 对齐：wo%16==0）；UB 侧 dstStride=0 紧拼。
            DataCopyExtParams gmToUbParams{static_cast<uint16_t>(nCount), static_cast<uint32_t>(batchL * sizeof(yType)),
                                           static_cast<uint32_t>((mt - batchL) * sizeof(yType)), 0, 0};
            DataCopyPadExtParams<yType> noPadParams{false, 0, 0, 0};
            DataCopyPad<yType, PaddingMode::Normal>(inBuf, cs2WsGm_[base0 + static_cast<uint64_t>(hStart) * wo],
                                                    gmToUbParams, noPadParams);
            DataCopyPad<yType, PaddingMode::Normal>(
                inBuf[paddedTotal], cs2WsGm_[base1 + static_cast<uint64_t>(hStart) * wo], gmToUbParams, noPadParams);
            SetFlag<HardEvent::MTE2_V>(evtMte2ToVec);
            WaitFlag<HardEvent::MTE2_V>(evtMte2ToVec);
            // bias 已在 AIC 侧 Mmad 以 C2 BT 为 C 初值混入（fp32 域），AIV 只织不加。
            // n 维折进 vfLen：[n 段平铺] 两相位流一次交织即 [n][hRows 完整行] 紧拼流
            // （pad 垃圾只在流尾，MTE3 不触碰）；lane 利用率从 batchL/vfLen 提到 1。
            Cls2InterleaveVf<yType>((__ubuf__ yType*)inBuf.GetPhyAddr(),
                                    (__ubuf__ yType*)(inBuf[paddedTotal]).GetPhyAddr(),
                                    (__ubuf__ yType*)outBuf.GetPhyAddr(), (__ubuf__ yType*)(outBuf[vfLen]).GetPhyAddr(),
                                    vfLen, vfLen * 2, static_cast<uint16_t>(repeatTimes));
            SetFlag<HardEvent::V_MTE3>(evtVecToMte3);
            WaitFlag<HardEvent::V_MTE3>(evtVecToMte3);
            // 逐 h 跨 n strided 写：行 2(hStart+h)+a、宽 wi=2*wo；同 h 相邻 n 的源差 2*batchL、
            // 目的差 diHiWi（目的/burstLen 均 32B 对齐：wo%16==0 → 4wo B）。UB->GM 的 srcStride
            // 单位是 32B 块而非字节（arch35 契约，conv_bp_sub_func_deterministic_common 先例
            // gapBytes >> 5）；dstStride 仍为字节。gap = 4wo(hRows-1) B 恒为 64B 倍数可整除。
            DataCopyExtParams ubToGmParams{static_cast<uint16_t>(nCount),
                                           static_cast<uint32_t>(2U * wo * sizeof(yType)),
                                           static_cast<uint32_t>((2U * batchL - 2U * wo) * sizeof(yType) >> 5),
                                           static_cast<uint32_t>((diHiWi_ - 2U * wo) * sizeof(yType)), 0};
            for (uint32_t h = 0; h < hRows; ++h) {
                const uint64_t dstBase = (static_cast<uint64_t>(batchIdx) * tiling_->cin + nStart) * diHiWi_ +
                                         static_cast<uint64_t>(2 * (hStart + h) + a) * wi;
                DataCopyPad(yGm_[dstBase], outBuf[static_cast<uint64_t>(h) * wo * 2U], ubToGmParams);
            }
            SetFlag<HardEvent::MTE3_MTE2>(evtMte3ToMte2);
        }
    }

    // AIV 侧任务：与配对 AIC 相同的任务划分，逐 (n, a, 行批) interleave。
    __aicore__ inline void Cls2InterleaveAll()
    {
        if constexpr (CLS2_TMPL) {
            const uint64_t blockIdx = GetAicBlockIdx();
            const uint64_t nCnt = nCnt_;
            const uint64_t perBatch = cs2MCnt_ * nCnt;
            // usedCoreNum_/calRound_/tailCnt_ 已由 ComputeScalarTiling 的 cls2 分支按同一公式计算
            uint64_t curRound = calRound_ + (blockIdx < tailCnt_ ? 1 : 0);
            uint64_t basicIdx = blockIdx;
            if (curRound > 0) {
                // 等 AIC 配对核的 ws 全部落盘（AIC 末尾 FIX 管道置位）
                CrossCoreWaitFlag<CLS2_CROSS_SYNC_MODE, PIPE_MTE2>(CLS2_CROSS_FLAG_ID);
            }
            event_t evtMte2ToVec = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_V>());
            event_t evtVecToMte3 = static_cast<event_t>(pipe_.AllocEventID<HardEvent::V_MTE3>());
            event_t evtMte3ToMte2 = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE3_MTE2>());
            bool firstBatch = true;
            for (uint64_t round = 0; round < curRound; ++round) {
                uint32_t batchIdx = static_cast<uint32_t>(basicIdx / perBatch);
                uint64_t rem = basicIdx - static_cast<uint64_t>(batchIdx) * perBatch;
                uint32_t mTask = static_cast<uint32_t>(rem / nCnt);
                uint32_t nIdx = static_cast<uint32_t>(rem - static_cast<uint64_t>(mTask) * nCnt);
                const uint32_t nStart = nIdx * tiling_->singleCoreCin;
                uint32_t curN = tiling_->cin - nStart;
                curN = curN < tiling_->singleCoreCin ? curN : tiling_->singleCoreCin;
                const uint64_t m0 = static_cast<uint64_t>(mTask) * cs2Scm_;
                uint32_t valid = static_cast<uint32_t>(cs2MTotal_ - m0);
                valid = valid < cs2Scm_ ? valid : cs2Scm_;
                const uint32_t hStart = m0 / cs2Wo_;
                const uint32_t tRows = (valid + cs2Wo_ - 1) / cs2Wo_;
                for (uint32_t n = nStart; n < nStart + curN; n += cs2NBlk_) {
                    const uint32_t nCount = (nStart + curN - n) < cs2NBlk_ ? (nStart + curN - n) : cs2NBlk_;
                    for (uint32_t a = 0; a < 2; ++a) {
                        uint32_t done = 0;
                        while (done < tRows) {
                            const uint32_t batch = (tRows - done) < cs2VecRows_ ? (tRows - done) : cs2VecRows_;
                            Cls2InterleaveBatch(batchIdx, n, nCount, hStart + done, batch, a, evtMte2ToVec,
                                                evtVecToMte3, evtMte3ToMte2, firstBatch);
                            firstBatch = false;
                            done += batch;
                        }
                    }
                }
                basicIdx += usedCoreNum_;
            }
            if (!firstBatch) {
                // Consume the final write-complete token before releasing/reusing the event id.
                WaitFlag<HardEvent::MTE3_MTE2>(evtMte3ToMte2);
            }
            pipe_.ReleaseEventID<HardEvent::MTE3_MTE2>(evtMte3ToMte2);
            pipe_.ReleaseEventID<HardEvent::V_MTE3>(evtVecToMte3);
            pipe_.ReleaseEventID<HardEvent::MTE2_V>(evtMte2ToVec);
        }
    }

    __aicore__ inline void InitStaticL1(uint32_t nIdx)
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
            LocalTensor<filterType> b1(TPosition::B1, b1OffBytes_, b1ElemCount_);
            LoadWeightL1(b1, nStart, curN, tiling_->baseN);
        }
        // bias/scale 属于 channel-wise 小向量，仍按当前 nIdx 窗口重装。
        LoadBiasScaleL1(nStart, curN);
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

    // ==================== 调度层（group=1） ====================
    __aicore__ inline void CalSmallBlockSingleBuffer(uint64_t curRound, uint64_t basicIdx, uint32_t batchIdx,
                                                     uint32_t mIdx, uint32_t nIdx)
    {
        uint32_t loadedNIdx = nIdx;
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
            if (nIdx != loadedNIdx) {
                InitStaticL1(nIdx);
                loadedNIdx = nIdx;
            }
            PreloadSmallBlockA1(batchIdx, mIdx, 0);
            SetFlag<HardEvent::MTE2_MTE1>(GetA1EventId(0));
            CalSmallBlockCore(batchIdx, mIdx, nIdx, 0, hasNext, false, releaseResidentB0);
            if (hasNext) {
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
            }
            bool releaseResidentB0 = residentB0_ && hasNext && nextNIdx != nIdx;
            CalSmallBlockCore(batchIdx, mIdx, nIdx, curA1Buf, needReuseA1, hasNext, releaseResidentB0);
            if (hasNext) {
                // serial：最后一个 K 块的 Mmad 已读净 B1，MTE2 才能覆盖 B1 装载新 N 块权重。
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID_A1_SERIAL);
                basicIdx = nextBasicIdx;
                const uint32_t nextA1Buf = curA1Buf ^ 1U;
                WaitFlag<HardEvent::MTE1_MTE2>(GetA1EventId(nextA1Buf));
                if (nextNIdx != nIdx) {
                    InitStaticL1(nextNIdx);
                }
                PreloadSmallBlockA1(nextBatchIdx, nextMIdx, nextA1Buf);
                SetFlag<HardEvent::MTE2_MTE1>(GetA1EventId(nextA1Buf));
                batchIdx = nextBatchIdx;
                mIdx = nextMIdx;
                nIdx = nextNIdx;
            }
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
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID_A1_PING);
        if (a1Pbuffer_ > 1 && curRound > 1) {
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID_A1_PONG);
        }
        if (residentB0_) {
            // 首个 key 尚无 consumer，由 M pipe 仅发一次初始 B_FREE 所有权许可。
            SetFlag<HardEvent::M_MTE1>(EVENT_ID_RESIDENT_B0);
        }
        InitStaticL1(nIdx);
        if (a1Pbuffer_ == 1) {
            CalSmallBlockSingleBuffer(curRound, blockIdx, batchIdx, mIdx, nIdx);
        } else {
            CalSmallBlockDoubleBuffer(curRound, blockIdx, batchIdx, mIdx, nIdx);
        }
    }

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
            SetFlag<HardEvent::MTE2_FIX>(EVENT_ID_CHANNEL_WISE);
            WaitFlag<HardEvent::MTE2_FIX>(EVENT_ID_CHANNEL_WISE);
        }
        if (hasBias_) {
            LoadBiasToBT(tiling_->baseN);
            // 独立事件号：bias/BT 就绪握手与 L0C bank 归还事件隔离。
            SetFlag<HardEvent::FIX_M>(EVENT_ID_FIX_M_BIAS);
            WaitFlag<HardEvent::FIX_M>(EVENT_ID_FIX_M_BIAS);
        }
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

    __aicore__ inline void SetSmallBlockL0FreeTokens()
    {
        SetFlag<HardEvent::M_MTE1>(EVENT_ID_M_MTE1_0);
        // fallback 保持双 token 次序；resident 只为真实会使用的 A0 bank 建立所有权。
        if (!residentB0_ || kIter_ > 1) {
            SetFlag<HardEvent::M_MTE1>(EVENT_ID_M_MTE1_1);
        }
    }

    __aicore__ inline void DrainSmallBlockL0FreeTokens()
    {
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID_M_MTE1_0);
        if (!residentB0_ || kIter_ > 1) {
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID_M_MTE1_1);
        }
    }

    __aicore__ inline void PrepareResidentB0(const LocalTensor<filterType>& b1, uint32_t nIdx)
    {
        if (!residentB0_ || residentB0NIdx_ == nIdx) {
            return;
        }
        // 初次 key 的 FREE 由 M pipe 初始化；后续 key 只能消费旧 key 最后一次真实 Mmad 发出的 FREE。
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID_RESIDENT_B0);
        LocalTensor<filterType> b0Full(TPosition::B2, 0, fullB0ElemCount_);
        for (uint32_t kIdx = 0; kIdx < kIter_; ++kIdx) {
            uint32_t kOff = kIdx * tiling_->baseK;
            uint32_t curK = min(tiling_->baseK, kTotal_ - kOff);
            // LocalTensor 下标是元素偏移；full B0 的唯一合法布局为 [kOff, baseN]。
            LocalTensor<filterType> b0Segment = b0Full[kOff * tiling_->baseN];
            LoadBL0(b0Segment, b1, kOff, curK, tiling_->baseN);
        }
        SetFlag<HardEvent::MTE1_M>(EVENT_ID_RESIDENT_B0);
        // 新 key 的首个真实 Mmad 之前只消费一次 READY，后续 pack/sub 直接复用同一 full B0。
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID_RESIDENT_B0);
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
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID_A1_SERIAL);
        }
    }

    __aicore__ inline void LoadSmallBlockL0(const LocalTensor<dedyType>& a1, const LocalTensor<filterType>& b1,
                                            uint32_t localHoSize, uint32_t localPadUp, uint32_t localMStart,
                                            uint32_t validM, uint32_t computeN, uint32_t kIter, event_t a1FreeEventId,
                                            bool needReuseA1, bool syncMte1ToMte2)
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
        if (kIter + 1 == kIter_ && syncMte1ToMte2) {
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID_A1_SERIAL);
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
                SetFlag<HardEvent::M_MTE1>(EVENT_ID_RESIDENT_B0);
            }
        }
    }

    __aicore__ inline void CalSmallBlockMmad(const LocalTensor<dedyType>& a1, const LocalTensor<filterType>& b1,
                                             LocalTensor<L0cT>& c0, uint32_t localHoSize, uint32_t localPadUp,
                                             uint32_t localMStart, uint32_t validM, uint32_t computeM,
                                             uint32_t computeN, event_t a1FreeEventId, bool needReuseA1,
                                             bool syncMte1ToMte2, bool releaseResidentB0)
    {
        if (residentB0_) {
            CalResidentSmallBlockMmad(a1, c0, localHoSize, localPadUp, localMStart, validM, computeM, computeN,
                                      a1FreeEventId, needReuseA1, syncMte1ToMte2, releaseResidentB0);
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
                             needReuseA1, syncMte1ToMte2);
        }
        for (uint32_t kIter = 0; kIter < kIter_; ++kIter) {
            uint32_t kOff = kIter * tiling_->baseK;
            uint32_t curK = min(tiling_->baseK, kTotal_ - kOff);
            uint32_t buf = l0Pbuffer_ == 1 ? 0 : (kIter & 1);
            LocalTensor<dedyType> a0(TPosition::A2, buf * al0BufBytes_, al0BufBytes_ / sizeof(dedyType));
            LocalTensor<filterType> b0(TPosition::B2, buf * bl0BufBytes_, bl0BufBytes_ / sizeof(filterType));
            if (l0Pbuffer_ == 1) {
                LoadSmallBlockL0(a1, b1, localHoSize, localPadUp, localMStart, validM, computeN, kIter, a1FreeEventId,
                                 needReuseA1, syncMte1ToMte2);
            }
            WaitFlag<HardEvent::MTE1_M>(GetL0EventId(buf));
            if (l0Pbuffer_ > 1 && kIter + 1 < kIter_) {
                LoadSmallBlockL0(a1, b1, localHoSize, localPadUp, localMStart, validM, computeN, kIter + 1,
                                 a1FreeEventId, needReuseA1, syncMte1ToMte2);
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

    // ==================== 子块主流程：pack 循环 + L0C bank 流水 ====================
    __aicore__ inline void CalSmallBlockCore(uint32_t batchIdx, uint32_t mIdx, uint32_t nIdx, uint32_t a1Buf,
                                             bool needReuseA1, bool syncMte1ToMte2, bool releaseResidentB0)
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
        uint64_t b1WinOff = b1FullLoad_ ? static_cast<uint64_t>(nIdx) * b1ElemCount_ : 0;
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
        PrepareResidentB0(b1, nIdx);
        uint32_t mL0Cnt = static_cast<uint32_t>(
            DivCeil(static_cast<uint64_t>(curPackM), static_cast<uint64_t>(tiling_->baseM)));
        // 非 vector-quant 场景，bias/BT 准备与 MTE2→FIX 就绪握手整 pack 只做一次。
        bool channelWiseHoisted = false;
        if (!IsVectorQuantPath()) {
            PrepareSmallBlockChannelWise();
            channelWiseHoisted = true;
        }
        for (uint32_t subIdx = 0; subIdx < mL0Cnt; ++subIdx) {
            uint32_t subOffset = subIdx * tiling_->baseM;
            uint32_t subStart = packStart + subOffset;
            uint32_t curM = min(tiling_->baseM, curPackM - subOffset);
            uint32_t computeM = Convolution3DBackpropFunc::AlignUp16(curM);
            // A1 始终使用 pack 基址和 pack 高度/padding。sub 只通过 pack 坐标中的 mStartPt 前进；
            // 物理 H-row 偏移会破坏 [C1,H,W,C0] 的 C1 pitch，因此绝不能切 LocalTensor。
            uint32_t mStartPt = packLocalMStart + subOffset;

            // sub H 窗口包含关系及 logicalRowOffsetElems 已由 Host 对每个 8 核任务逐一校验；
            // Kernel 不重复计算不可观测的审计量，更不能把它用于 LocalTensor 物理偏移。

            // L0C bank 选择：TBuf 双 bank + 动态事件，bank 复用前等待 FIX 归还。
            uint8_t bank = static_cast<uint8_t>(subIdx & 1U);
            LocalTensor<L0cT> c0 = l0cDb_ ?
                                       ((bank != 0U) ? l0cPongBuf_.Get<L0cT>() : l0cPingBuf_.Get<L0cT>()) :
                                       LocalTensor<L0cT>(TPosition::CO1, 0, SMALL_KERNEL_L0C_BUF_SIZE / sizeof(L0cT));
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
            bool isLastSub = subIdx + 1 == mL0Cnt;
            CalSmallBlockMmad(a1PackBase, b1, c0, packLocalHoSize, packLocalPadUp, mStartPt, curM, computeM, computeN,
                              a1FreeEventId, isLastSub && needReuseA1, isLastSub && syncMte1ToMte2,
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
        }
        // 任务边界等待两个 bank 的 FIX 归还（每个使用过的 bank 恰有一个未消费 token），
        // 消费后复位 first-use，保证跨任务 token 收支平衡。
        if (l0cDb_) {
            for (uint32_t b = 0; b < 2; ++b) {
                if (!l0cBankFirstUse_[b]) {
                    WaitFlag<HardEvent::FIX_M>(GetBankFixMId(static_cast<uint8_t>(b)));
                    l0cBankFirstUse_[b] = true;
                }
            }
        }
    }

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

    __aicore__ inline void PrepareSmallBlockGroupWeight(uint32_t groupIdx)
    {
        if constexpr (groupMode == TPL_GROUP_MODE_ORIGIN) {
            LocalTensor<filterType> b1(TPosition::B1, b1OffBytes_, b1ElemCount_);
            LoadWeightL1Group(b1, groupIdx);
        }
        uint32_t nStart = groupIdx * tiling_->cinG;
        uint32_t curN = min(tiling_->cinG, tiling_->cin - nStart);
        LoadBiasScaleL1(nStart, curN);
    }

    __aicore__ inline void CalSmallBlockGroupCore(uint32_t batchIdx, uint32_t groupIdx, uint32_t mIdx, uint32_t a1Buf,
                                                  bool needReuseA1, bool syncMte1ToMte2)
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
        LocalTensor<filterType> b1(TPosition::B1, b1OffBytes_, b1ElemCount_);
        event_t a1FreeEventId = GetA1EventId(a1Buf);
        // 与 group=1 一致，首个子块在 pack ready 前先发出 L0 bank 初始令牌。
        SetFlag<HardEvent::M_MTE1>(EVENT_ID_M_MTE1_0);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID_M_MTE1_1);
        // group-enlarge 的 AIV→AIC 权重就绪与 A1 ready 都属于整个 pack，只等待一次。
        WaitFlag<HardEvent::MTE2_MTE1>(GetA1EventId(a1Buf));
        if constexpr (groupMode == TPL_GROUP_MODE_ENLARGE) {
            CrossCoreWaitFlag<Convolution3DBackpropFunc::SYNC_MODE, PIPE_MTE1>(
                Convolution3DBackpropFunc::FLAG_MTE1_ID_1);
        }
        // 非 vector-quant 场景，bias/BT 准备整 pack 只做一次。
        bool channelWiseHoisted = false;
        if (!IsVectorQuantPath()) {
            PrepareSmallBlockChannelWise();
            channelWiseHoisted = true;
        }

        uint32_t mL0Cnt = static_cast<uint32_t>(
            DivCeil(static_cast<uint64_t>(curPackM), static_cast<uint64_t>(tiling_->baseM)));
        for (uint32_t subIdx = 0; subIdx < mL0Cnt; ++subIdx) {
            uint32_t subOffset = subIdx * tiling_->baseM;
            uint32_t subStart = packStart + subOffset;
            uint32_t curM = min(tiling_->baseM, curPackM - subOffset);
            uint32_t computeM = Convolution3DBackpropFunc::AlignUp16(curM);
            uint32_t mStartPt = packLocalMStart + subOffset;

            // group 路径复用同一 Host 审计合同，Kernel 同样只使用 pack 基址与 mStartPt。

            // L0C bank 选择：TBuf 双 bank + 动态事件，bank 复用前等待 FIX 归还。
            uint8_t bank = static_cast<uint8_t>(subIdx & 1U);
            LocalTensor<L0cT> c0 = l0cDb_ ?
                                       ((bank != 0U) ? l0cPongBuf_.Get<L0cT>() : l0cPingBuf_.Get<L0cT>()) :
                                       LocalTensor<L0cT>(TPosition::CO1, 0, SMALL_KERNEL_L0C_BUF_SIZE / sizeof(L0cT));
            if (l0cDb_ && !l0cBankFirstUse_[bank]) {
                WaitFlag<HardEvent::FIX_M>(GetBankFixMId(bank));
            }
            l0cBankFirstUse_[bank] = false;

            if (subIdx > 0) {
                SetFlag<HardEvent::M_MTE1>(EVENT_ID_M_MTE1_0);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID_M_MTE1_1);
            }
            if (!channelWiseHoisted) {
                PrepareSmallBlockChannelWise();
            }
            bool isLastSub = subIdx + 1 == mL0Cnt;
            CalSmallBlockMmad(a1PackBase, b1, c0, packLocalHoSize, packLocalPadUp, mStartPt, curM, computeM, computeN,
                              a1FreeEventId, isLastSub && needReuseA1, isLastSub && syncMte1ToMte2, false);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID_M_MTE1_0);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID_M_MTE1_1);
            // 双 bank：Mmad 完成即归还，FIX 异步消费；单 bank：FIX 消费完成才能被下一子块覆盖。
            SetFlag<HardEvent::M_FIX>(GetBankMFixId(bank));
            WaitFlag<HardEvent::M_FIX>(GetBankMFixId(bank));
            CopyOutGroup(c0, batchIdx, groupIdx, subStart, curM, computeM, curN);
            SetFlag<HardEvent::FIX_M>(GetBankFixMId(bank));
            if (!l0cDb_) {
                WaitFlag<HardEvent::FIX_M>(GetBankFixMId(bank));
            }
        }
        // 任务边界等待两个 bank 的 FIX 归还并复位 first-use（token 收支平衡）。
        if (l0cDb_) {
            for (uint32_t b = 0; b < 2; ++b) {
                if (!l0cBankFirstUse_[b]) {
                    WaitFlag<HardEvent::FIX_M>(GetBankFixMId(static_cast<uint8_t>(b)));
                    l0cBankFirstUse_[b] = true;
                }
            }
        }
        if constexpr (groupMode == TPL_GROUP_MODE_ENLARGE) {
            CrossCoreSetFlag<Convolution3DBackpropFunc::SYNC_MODE, PIPE_MTE1>(
                Convolution3DBackpropFunc::FLAG_MTE1_ID_2);
        }
    }

    __aicore__ inline void CalSmallBlockGroupSingleBuffer(uint64_t curRound, uint64_t basicIdx, uint32_t batchIdx,
                                                          uint32_t groupIdx, uint32_t mIdx)
    {
        for (uint64_t roundIdx = 0; roundIdx < curRound; ++roundIdx) {
            bool needReuseA1 = roundIdx + 1 < curRound;
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID_A1_PING);
            PreloadSmallBlockGroupA1(batchIdx, groupIdx, mIdx, 0);
            PrepareSmallBlockGroupWeight(groupIdx);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID_A1_PING);
            CalSmallBlockGroupCore(batchIdx, groupIdx, mIdx, 0, needReuseA1, false);
            if (needReuseA1) {
                basicIdx += usedCoreNum_;
                CalSmallBlockGroupIdx(basicIdx, batchIdx, groupIdx, mIdx);
            }
        }
    }

    __aicore__ inline void CalSmallBlockGroupDoubleBuffer(uint64_t curRound, uint64_t basicIdx, uint32_t batchIdx,
                                                          uint32_t groupIdx, uint32_t mIdx)
    {
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID_A1_PING);
        PreloadSmallBlockGroupA1(batchIdx, groupIdx, mIdx, 0);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID_A1_PING);
        for (uint64_t roundIdx = 0; roundIdx < curRound; ++roundIdx) {
            uint32_t curA1Buf = static_cast<uint32_t>(roundIdx & 1U);
            bool hasNext = roundIdx + 1 < curRound;
            bool needReuseA1 = roundIdx + 2 < curRound;
            CalSmallBlockGroupCore(batchIdx, groupIdx, mIdx, curA1Buf, needReuseA1, hasNext);
            uint32_t nextBatchIdx = 0;
            uint32_t nextGroupIdx = 0;
            uint32_t nextMIdx = 0;
            if (hasNext) {
                // serial：最后一个 K 块的 Mmad 已读净 B1，MTE2 才能覆盖 B1 装载新 group 权重。
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID_A1_SERIAL);
                basicIdx += usedCoreNum_;
                CalSmallBlockGroupIdx(basicIdx, nextBatchIdx, nextGroupIdx, nextMIdx);
                const uint32_t nextA1Buf = curA1Buf ^ 1U;
                WaitFlag<HardEvent::MTE1_MTE2>(GetA1EventId(nextA1Buf));
                PreloadSmallBlockGroupA1(nextBatchIdx, nextGroupIdx, nextMIdx, nextA1Buf);
                SetFlag<HardEvent::MTE2_MTE1>(GetA1EventId(nextA1Buf));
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
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID_A1_PING);
        if constexpr (groupMode == TPL_GROUP_MODE_ENLARGE) {
            CrossCoreSetFlag<Convolution3DBackpropFunc::SYNC_MODE, PIPE_MTE1>(
                Convolution3DBackpropFunc::FLAG_MTE1_ID_2);
        }
        if constexpr (groupMode == TPL_GROUP_MODE_ENLARGE) {
            if (a1Pbuffer_ > 1 && curRound > 1) {
                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID_A1_PONG);
                CalSmallBlockGroupDoubleBuffer(curRound, blockIdx, batchIdx, groupIdx, mIdx);
            } else {
                CalSmallBlockGroupSingleBuffer(curRound, blockIdx, batchIdx, groupIdx, mIdx);
            }
        } else {
            // group origin模式下，每个任务重新加载 B1，显式保证 A1/B1 的 MTE2 顺序。
            CalSmallBlockGroupSingleBuffer(curRound, blockIdx, batchIdx, groupIdx, mIdx);
        }
    }

    __aicore__ inline void SetSmallKernelGroupGatherIndex()
    {
        LocalTensor<GroupGatherIndexT> index = idxVecBuf_.Get<GroupGatherIndexT>();
        GroupGatherIndexT value = 0;
        GroupGatherIndexT coutStride = static_cast<GroupGatherIndexT>(tiling_->baseN * hkWk_);
        for (uint8_t idx = 0; idx < 16; ++idx) {
            index.SetValue(idx, value);
            value = static_cast<GroupGatherIndexT>(value + coutStride);
        }
        // AIV 侧 4 处自握手（Set 后紧跟 Wait，无并发消费者）用局部 FetchEventID 单次取号即可，
        // 不占用成员事件槽位。
        event_t eventId = static_cast<event_t>(pipe_.FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(eventId);
        WaitFlag<HardEvent::S_V>(eventId);
        auto indexAddr = reinterpret_cast<__ubuf__ GroupGatherIndexT*>(index.GetPhyAddr());
        constexpr uint16_t valuesPerRegister = VECTOR_REG_WIDTH / sizeof(GroupGatherIndexT);
        constexpr uint16_t repeatTimes = valuesPerRegister / 16 - 1;
        Convolution3DBackpropFunc::ExpandGatherIdxByStride<GroupGatherIndexT>(indexAddr, repeatTimes, 16, 16, 16,
                                                                              static_cast<GroupGatherIndexT>(hkWk_));
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void SmallKernelGroupDn2Nz(const LocalTensor<filterType>& nd, const LocalTensor<filterType>& nz)
    {
        LocalTensor<GroupGatherIndexT> index = idxVecBuf_.Get<GroupGatherIndexT>();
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
        CrossCoreWaitFlag<Convolution3DBackpropFunc::SYNC_MODE, PIPE_V>(Convolution3DBackpropFunc::FLAG_MTE1_ID_2);
        if (roundIdx > 0) {
            PipeBarrier<PIPE_V>();
        }
        LocalTensor<filterType> nd = ndVecBuf_.Get<filterType>();
        LocalTensor<filterType> nz = nzVecBuf_.Get<filterType>();
        Duplicate<filterType>(nd, static_cast<filterType>(0), b1ElemCount_);
        event_t eventId = static_cast<event_t>(pipe_.FetchEventID(HardEvent::V_MTE2));
        SetFlag<HardEvent::V_MTE2>(eventId);
        WaitFlag<HardEvent::V_MTE2>(eventId);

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
        eventId = static_cast<event_t>(pipe_.FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(eventId);
        WaitFlag<HardEvent::MTE2_V>(eventId);
        SmallKernelGroupDn2Nz(nd, nz);
        eventId = static_cast<event_t>(pipe_.FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventId);
        WaitFlag<HardEvent::V_MTE3>(eventId);
        LocalTensor<filterType> b1(TPosition::B1, b1OffBytes_, b1ElemCount_);
        DataCopy(b1, nz, b1ElemCount_);
        CrossCoreSetFlag<Convolution3DBackpropFunc::SYNC_MODE, PIPE_MTE3>(Convolution3DBackpropFunc::FLAG_MTE1_ID_1);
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
        CrossCoreWaitFlag<Convolution3DBackpropFunc::SYNC_MODE, PIPE_V>(Convolution3DBackpropFunc::FLAG_MTE1_ID_2);
    }
};

} // namespace AscendC

#endif // CONV3D_BACKPROP_INPUT_SMALL_KERNEL_ADVANCE_H
