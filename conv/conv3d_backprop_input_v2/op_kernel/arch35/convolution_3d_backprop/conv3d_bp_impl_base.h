/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv3d_bp_impl_base.h
 * \brief
 */

#ifndef CONV3D_BP_IMPL_ADVANCE_H
#define CONV3D_BP_IMPL_ADVANCE_H

#include "conv3d_bp_config_base.h"
#include "conv3d_bp_func.h"
#include "conv3d_bp_util.h"
#include "basic_api/kernel_basic_intf.h"
#include "kernel_common.h"

using AscendC::LoadData2DParams;
using AscendC::LoadData3DParamsV2;
using AscendC::MmadParams;
using AscendC::TPipe;
using AscendC::TQue;
#if (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 5162)) || __DAV_35_FAMILY__
using AscendC::LoadData2DParamsV2;
#endif

namespace Convolution3DBackprop {
constexpr uint8_t GROUP_NDDMA_DIM_NUM = 4;
constexpr uint8_t SUB_KERNEL_NUM = 4;

template <typename Intf, class Config_>
struct ConvBpImpl {
public:
    using Config = Config_;

public:
    __aicore__ inline ConvBpImpl() {}

    DECLARE_IMPL(Config_, Convolution3DBackpropFunc, Init, Intf);
    DECLARE_IMPL(Config_, Convolution3DBackpropFunc, SetWeight, Intf);
    DECLARE_IMPL(Config_, Convolution3DBackpropFunc, SetBias, Intf);
    DECLARE_IMPL(Config_, Convolution3DBackpropFunc, SetScale, Intf);
    DECLARE_IMPL(Config_, Convolution3DBackpropFunc, SetOutBackprop, Intf);
    DECLARE_IMPL(Config_, Convolution3DBackpropFunc, SetKernelSplitParams, Intf);
    DECLARE_IMPL(Config_, Convolution3DBackpropFunc, SetSingleShapeParams, Intf);
    DECLARE_IMPL(Config_, Convolution3DBackpropFunc, SetSingleShape, Intf);
    DECLARE_IMPL(Config_, Convolution3DBackpropFunc, SetStartIdx, Intf);
    DECLARE_IMPL(Config_, Convolution3DBackpropFunc, SetBatchCoreIdx, Intf);
    DECLARE_IMPL(Config_, Convolution3DBackpropFunc, FreeB1Tensor, Intf);
    DECLARE_IMPL(Config_, Convolution3DBackpropFunc, FreeBiasTensor, Intf);
    DECLARE_SYNC_IMPL(Config_, Convolution3DBackpropFunc, Iterate, Intf);
    DECLARE_SYNC_IMPL(Config_, Convolution3DBackpropFunc, IterateAll, Intf);
    DECLARE_SYNC_IMPL(Config_, Convolution3DBackpropFunc, IterateAllForKernelSplit, Intf);
    DECLARE_SYNC_IMPL(Config_, Convolution3DBackpropFunc, GetTensorC, Intf);
    DECLARE_SYNC_IMPL(Config_, Convolution3DBackpropFunc, VecPreProcess, Intf);
    DECLARE_SYNC_IMPL(Config_, Convolution3DBackpropFunc, VecPostProcess, Intf);
    DECLARE_IMPL(Config_, Convolution3DBackpropFunc, End, Intf);
    struct ContextData : public Config::ContextData {
        __aicore__ inline ContextData(){};
        DEFINE_STUCT_FIELD(TPipe, pipe_);
        DEFINE_STUCT_FIELD(const Conv3DBackpropInputArch35TilingData*, tiling_);
        DEFINE_STUCT_FIELD(uint64_t, mIter_);
        DEFINE_STUCT_FIELD(uint32_t, nIter_);
        DEFINE_STUCT_FIELD(uint64_t, kIter_);
        DEFINE_STUCT_FIELD(uint32_t, tailM_);
        DEFINE_STUCT_FIELD(uint32_t, tailN_);
        DEFINE_STUCT_FIELD(uint32_t, tailK_);
        DEFINE_STUCT_TEMPLATE_FIELD(TQue, inQueL1A_, TPosition::A1, 2); // 有Preload, 队列深度2
        DEFINE_STUCT_TEMPLATE_FIELD(TQue, inQueL1B_, TPosition::B1, 2);
#if !defined(__NPU_ARCH__) || (__NPU_ARCH__ != 5162)
        // 3510: L0C 结果缓冲（5162 无 L0C，不定义）
        DEFINE_STUCT_TEMPLATE_FIELD(TQue, l0cPing_, TPosition::CO1, 1);
        DEFINE_STUCT_TEMPLATE_FIELD(TQue, l0cPong_, TPosition::CO1, 1);
#endif
        DEFINE_STUCT_FIELD(uint8_t, l0cPingPongFlag_);
        DEFINE_STUCT_TEMPLATE_FIELD(TQue, biasL1Que_, TPosition::A1, 1);
        DEFINE_STUCT_TEMPLATE_FIELD(TQue, scaleL1Que_, TPosition::A1, 1);
        DEFINE_STUCT_TEMPLATE_FIELD(TQue, biasBTQue_, TPosition::C2, 1);
#if !defined(__NPU_ARCH__) || (__NPU_ARCH__ != 5162)
        // 3510: A 矩阵 L0A 缓冲（5162 无 L0A，A 直读 L1，不定义）
        DEFINE_STUCT_TEMPLATE_FIELD(TBuf, l0aBuf_, TPosition::A2);
#endif
        DEFINE_STUCT_TEMPLATE_FIELD(TBuf, l0bBuf_, TPosition::B2);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5162)
        // 5162: 无 L0A/L0C，Cube 结果固定 int32 落 L1（NZ 排布）。
        // 结果缓冲改为「裸 LocalTensor + 偏移」模型（推翻上一轮 TQue 双缓冲队列模型）：
        //   一块 256K 硬编码的 CO1 缓冲 l0cBuf_（5162 无 L0C，CO1 实际指向 L1 缓冲）；
        //   wholeL1ResTensor_（最终结果 DstT 视角）/ wholeCl0Tensor_（中间累加 L0cT=int32 视角）
        //   均从 l0cBuf_ 起始地址 Get，后续全部用 [offset] 手动切分（重叠/分时复用同一块，见
        //   V516ConvToL1Local 5 种 ConvFix 调用形态的 tempOffset/tempPreOffset）。
        DEFINE_STUCT_TEMPLATE_FIELD(TBuf, l0cBuf_, TPosition::CO1);
        DEFINE_STUCT_FIELD(LocalTensor<typename Intf::DstT>, wholeL1ResTensor_);
        DEFINE_STUCT_FIELD(LocalTensor<typename Intf::L0cT>, wholeCl0Tensor_);
        // K 累加双缓冲半区翻转计数器：每次 K 循环后 ++，取低 1 位选半区。
        // 5162 上 M_FIX/FIX_M 事件也用此 flag（与半区统一），不再用 l0cPingPongFlag_。
        DEFINE_STUCT_FIELD(uint8_t, l1ResPingPongFlag_);
#endif
        DEFINE_STUCT_FIELD(uint32_t, curLoadKbl1_);
        DEFINE_STUCT_FIELD(uint32_t, curNIdx_);
        DEFINE_STUCT_FIELD(uint64_t, curMIdx_);
        DEFINE_STUCT_FIELD(uint32_t, curDinIdx_);
        DEFINE_STUCT_FIELD(uint32_t, curDkIdx_);
        DEFINE_STUCT_FIELD(uint32_t, channelSize_);
        DEFINE_STUCT_FIELD(uint32_t, curHoSize_);
        DEFINE_STUCT_FIELD(uint64_t, kIterStepKaTail);
        DEFINE_STUCT_FIELD(uint64_t, kIterStepKbTail);
        DEFINE_STUCT_FIELD(uint32_t, stepKaTail);
        DEFINE_STUCT_FIELD(uint32_t, stepKbTail);
        DEFINE_STUCT_FIELD(int32_t, curHoIdx_);
        DEFINE_STUCT_FIELD(int32_t, curHkIdx_);
        DEFINE_STUCT_FIELD(int32_t, curWkIdx_);
        DEFINE_STUCT_FIELD(int32_t, curWoLeftIdx_);
        DEFINE_STUCT_FIELD(int32_t, curWoRightIdx_);
        DEFINE_STUCT_FIELD(uint32_t, baseB1Offset_);
        DEFINE_STUCT_FIELD(uint32_t, blockBaseN_);
        DEFINE_STUCT_FIELD(uint32_t, baseUseM_);
        DEFINE_STUCT_FIELD(uint32_t, baseUseN_);
        DEFINE_STUCT_FIELD(uint32_t, baseUseK_);
        DEFINE_STUCT_FIELD(uint64_t, hkWk_);
        DEFINE_STUCT_FIELD(uint64_t, singleShapeHWk_);
        DEFINE_STUCT_FIELD(uint64_t, singleShapeM_);
        DEFINE_STUCT_FIELD(uint32_t, singleShapeCin_);
        DEFINE_STUCT_FIELD(uint32_t, singleShapeCout_);
        DEFINE_STUCT_FIELD(uint32_t, curEnlargeCin1_);
        DEFINE_STUCT_FIELD(uint32_t, singleShapeDin_);
        DEFINE_STUCT_FIELD(uint32_t, curDinStartIdx_);
        DEFINE_STUCT_FIELD(int32_t, curHoStartIdx_);
        DEFINE_STUCT_FIELD(int32_t, curCinStartIdx_);
        DEFINE_STUCT_FIELD(int32_t, curCoutStartIdx_);
        DEFINE_STUCT_FIELD(int32_t, hoExpand_);

        DEFINE_STUCT_FIELD(bool, enableSplitK_);
        DEFINE_STUCT_FIELD(bool, useUbAccumForSplitK_);
        DEFINE_STUCT_FIELD(bool, isLastKSegment_);
        DEFINE_STUCT_FIELD(uint32_t, realMSize_);

        DEFINE_STUCT_ARRAY_FIELD(uint32_t, splitHkList_, SUB_KERNEL_NUM);
        DEFINE_STUCT_ARRAY_FIELD(uint32_t, splitWkList_, SUB_KERNEL_NUM);
        DEFINE_STUCT_ARRAY_FIELD(uint32_t, splitHkWkList_, SUB_KERNEL_NUM);
        DEFINE_STUCT_ARRAY_FIELD(uint32_t, splitHkWkC0List_, SUB_KERNEL_NUM);
        DEFINE_STUCT_FIELD(uint32_t, splitWi_);
        DEFINE_STUCT_FIELD(uint32_t, splitHIndex_);
        DEFINE_STUCT_FIELD(uint32_t, splitWIndex_);
        DEFINE_STUCT_FIELD(uint32_t, splitHStartIndex_);
        DEFINE_STUCT_FIELD(uint32_t, splitWStartIndex_);
        DEFINE_STUCT_FIELD(uint32_t, rearrangeHIndex_);
        DEFINE_STUCT_FIELD(uint32_t, rearrangeWIndex_);
        DEFINE_STUCT_FIELD(uint32_t, splitIndex_);
        DEFINE_STUCT_ARRAY_FIELD(int32_t, subPadLeftList_, SUB_KERNEL_NUM);
        DEFINE_STUCT_ARRAY_FIELD(int32_t, subPadRightList_, SUB_KERNEL_NUM);
        DEFINE_STUCT_ARRAY_FIELD(int32_t, subPadUpList_, SUB_KERNEL_NUM);
        DEFINE_STUCT_FIELD(uint64_t, curMStartIdx_);
        DEFINE_STUCT_FIELD(uint32_t, curBatchCoreIdx_);
        DEFINE_STUCT_FIELD(uint32_t, groupIterIdx_);
        DEFINE_STUCT_FIELD(uint32_t, curEnlarge);
        DEFINE_STUCT_FIELD(bool, isA1FullLoadFlag_);
        DEFINE_STUCT_FIELD(bool, isB1FullLoadFlag_);
        DEFINE_STUCT_FIELD(bool, isLoadA1_);
        DEFINE_STUCT_FIELD(bool, isLoadB1_);
        DEFINE_STUCT_FIELD(bool, isFreeA1_);
        DEFINE_STUCT_FIELD(bool, isFreeB1_);
        DEFINE_STUCT_FIELD(bool, enableSplitDk_);
        DEFINE_STUCT_FIELD(bool, needComputeFlag_);
        DEFINE_STUCT_FIELD(bool, hasBias_);
        DEFINE_STUCT_FIELD(bool, computeBiasOnce_);
        DEFINE_STUCT_FIELD(uint8_t, isFirstIter_);
        DEFINE_STUCT_FIELD(uint8_t, l0PingPongFlag_);
        DEFINE_STUCT_FIELD(uint8_t, enableL0PingPong_);
        DEFINE_STUCT_FIELD(MmadParams, mmad_);
        DEFINE_STUCT_FIELD(LoadData2DParams, load2d_);
        using NDDMACopyParams = NdDmaParams<typename Intf::SrcBT, GROUP_NDDMA_DIM_NUM>;
        DEFINE_STUCT_FIELD(NDDMACopyParams, groupCopyParams_);

        using LoadData3DParamsV2SrcT = LoadData3DParamsV2<typename Intf::SrcAT>;
        DEFINE_STUCT_FIELD(LoadData3DParamsV2SrcT, load3d_);
        using srcLocalTensorA = LocalTensor<typename Intf::SrcAT>;
        using srcLocalTensorB = LocalTensor<typename Intf::SrcBT>;
        DEFINE_STUCT_FIELD(srcLocalTensorA, cacheA1Buf_);
        DEFINE_STUCT_FIELD(srcLocalTensorB, cacheB1Buf_);
        using GlobalTnesorA = GlobalTensor<typename Intf::SrcAT>;
        using GlobalTnesorB = GlobalTensor<typename Intf::SrcBT>;
        DEFINE_STUCT_FIELD(GlobalTnesorA, outBackPropGlobal_);
        DEFINE_STUCT_FIELD(GlobalTnesorA, fmapGlobal_);
        DEFINE_STUCT_FIELD(GlobalTnesorB, weightGlobal_);
        DEFINE_STUCT_FIELD(GlobalTensor<typename Intf::BiasT>, biasGlobal_);
        DEFINE_STUCT_FIELD(LocalTensor<typename Intf::BiasT>, biasL1Buf_);
        DEFINE_STUCT_FIELD(LocalTensor<typename Intf::L0cT>, biasBTBuf_);
        DEFINE_STUCT_FIELD(GlobalTensor<typename Intf::ScaleT>, scaleGlobal_);
        DEFINE_STUCT_FIELD(LocalTensor<typename Intf::ScaleT>, scaleL1Buf_);
        DEFINE_STUCT_FIELD(GlobalTensor<float>, l0cOutGm_); // tmp workspace to store result data with fp32
        DEFINE_STUCT_FIELD(GlobalTensor<typename Intf::DstT>, l0cOutWorkspace_); // tmp workspace for kernel split
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510) || __DAV_35_FAMILY__
        DEFINE_STUCT_TEMPLATE_FIELD(TBuf, b1UbPing_, TPosition::B1);
        DEFINE_STUCT_TEMPLATE_FIELD(TBuf, b1UbPong_, TPosition::B1);
        DEFINE_STUCT_TEMPLATE_FIELD(TBuf, vecBuf_, TPosition::VECIN);
        DEFINE_STUCT_TEMPLATE_FIELD(TBuf, ndVecBuf_, TPosition::VECIN);
        DEFINE_STUCT_TEMPLATE_FIELD(TBuf, nzVecBuf_, TPosition::VECOUT);
        DEFINE_STUCT_TEMPLATE_FIELD(TBuf, idxVecBuf_, TPosition::VECCALC);
        DEFINE_STUCT_TEMPLATE_FIELD(TBuf, maskVecBuf_, TPosition::VECCALC);
        using ubLocalTensor = LocalTensor<typename Intf::SrcBT>;
        DEFINE_STUCT_FIELD(ubLocalTensor, vecInBuf_);
        using ubDstLocalTensor = LocalTensor<typename Intf::DstT>;
        DEFINE_STUCT_FIELD(ubDstLocalTensor, vecOutBuf_);
        DEFINE_STUCT_FIELD(ubLocalTensor, ndVecTensor_);
        DEFINE_STUCT_FIELD(ubLocalTensor, nzVecTensor_);
        DEFINE_STUCT_FIELD(LocalTensor<float>, castVecTensor_);
        DEFINE_STUCT_FIELD(LocalTensor<typename Intf::IndexT>, idxVecTensor_);
        DEFINE_STUCT_FIELD(LocalTensor<uint32_t>, maskVecTensor_);
        DEFINE_STUCT_FIELD(LoadData2DParamsV2, load2dv2_);
        DEFINE_STUCT_FIELD(uint64_t, dkHkWk_);
        DEFINE_STUCT_FIELD(uint64_t, hiWi_);
        DEFINE_STUCT_FIELD(uint64_t, diHiWi_);
        DEFINE_STUCT_FIELD(uint64_t, hoWo_);
        DEFINE_STUCT_FIELD(uint64_t, doHoWo_);
        DEFINE_STUCT_FIELD(uint32_t, dstB2Stride_);
        DEFINE_STUCT_FIELD(uint64_t, startAddrOffset_);
        DEFINE_STUCT_FIELD(uint32_t, headWi_);
        DEFINE_STUCT_FIELD(uint32_t, midHi_);
        DEFINE_STUCT_FIELD(uint32_t, tailWi_);
        DEFINE_STUCT_FIELD(uint64_t, c04LoadToB1IterIdx_);
        DEFINE_STUCT_FIELD(uint32_t, vecBlockN_);
        DEFINE_STUCT_FIELD(int32_t, curBackPropPadUp_);
        DEFINE_STUCT_FIELD(uint32_t, coutChannelSize_);
        DEFINE_STUCT_FIELD(uint64_t, curStepKa_);
        DEFINE_STUCT_FIELD(uint64_t, curStepKb_);
        DEFINE_STUCT_FIELD(uint32_t, kSCoutFullLoad_);
        DEFINE_STUCT_FIELD(uint32_t, kSUseWorkSpace_);
        DEFINE_STUCT_FIELD(uint32_t, l0aPingPongAddr_);
        DEFINE_STUCT_FIELD(uint32_t, l0bPingPongAddr_);
        DEFINE_STUCT_FIELD(uint32_t, realWoSize_);
#endif
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5162)
        // 5162 无 L0A/L0C，A 直读 L1；所需 ctx 字段单独定义，不侵入 3510 守卫（不影响其他芯片）
        DEFINE_STUCT_FIELD(uint32_t, l0bPingPongAddr_);
        // 5162 无 kernel-split / splitDk / UB 累加，以下三个字段仅为共享模板（3510 路径）
        // 编译期存在性需要（splitk_cast.h / ComputeForNoTilingHWk 的运行期 if），运行期不触碰。
        // 定义方式与类型对齐 3510 守卫内同名字段。
        DEFINE_STUCT_FIELD(uint32_t, kSCoutFullLoad_);
        DEFINE_STUCT_TEMPLATE_FIELD(TBuf, vecBuf_, TPosition::VECIN);
        DEFINE_STUCT_FIELD(LocalTensor<float>, castVecTensor_);
        DEFINE_STUCT_FIELD(LoadData2DParamsV2, load2dv2_);
        DEFINE_STUCT_FIELD(uint64_t, curStepKa_);
        DEFINE_STUCT_FIELD(uint64_t, curStepKb_);
        DEFINE_STUCT_FIELD(uint64_t, hiWi_);
        DEFINE_STUCT_FIELD(uint64_t, diHiWi_);
        DEFINE_STUCT_FIELD(uint64_t, hoWo_);
        DEFINE_STUCT_FIELD(uint64_t, doHoWo_);
        DEFINE_STUCT_FIELD(uint32_t, dstB2Stride_);
        DEFINE_STUCT_FIELD(uint64_t, startAddrOffset_);
        DEFINE_STUCT_FIELD(uint32_t, realWoSize_);
        // 5162 CONV_TO_L1 参数：
        // curKIdx_: 当前 k 循环索引。ComputeForKIter 每轮进入 V516ConvToL1Local 前赋值；
        //           V516ConvToL1Local 据此判断首（bias/depend）/末（stride/prequant）轮特殊项。
        DEFINE_STUCT_FIELD(uint32_t, curKIdx_);
        // convFixParams_: 循环外（V516ConvParams@ComputeStart）配置主体、循环内（V516ConvToL1Local）更新首末轮特殊项。
        // TODO(5162): ConvFixParams 类型来自用户本地 5162 工具链（头文件未上传，本仓库无定义 → 当前 5162 目标不可编译）。
        //             类型就位后需在 conv3d_bp_impl_base.h 顶部 include 工具链头（如 conv_instr_params.h）；
        //             若其在 AscendC 命名空间，参照上方 using AscendC::MmadParams; 补 using AscendC::ConvFixParams;
        DEFINE_STUCT_FIELD(ConvFixParams, convFixParams_);
#endif
    };
};

} // namespace Convolution3DBackprop

#endif
