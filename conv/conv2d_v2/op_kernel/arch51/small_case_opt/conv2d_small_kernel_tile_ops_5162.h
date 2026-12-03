/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * Smallkernel 5162 指令层工具：B1->B2 装载、ConvFix 指令参数（Kernel/FMatrix/StepPos/
 * StridePara）、ConvFix 计算簇（K 累加 + 尾块产 OutputT）、bias L1->BT、Fixpipe(V516) 拷出。
 *
 * 指令协议逐条镜像 arch51 legacy 已验证用法：
 *   - LoadBL0Tool5162        <- 35 tile_ops LoadBL0Tool（Load2DBitModeParam，两 arch 同 API）
 *   - InitConvFixParamsTool5162 <- conv2d_v2_instr_impl_arch51.h LoadAL1（SetConvFMatrix/SetConvPadding）
 *                                + conv_iterate_impl_arch51.h SetParamsFor5162/ProcessL0ModuleFor5162
 *   - ComputeTool5162        <- conv_instr_impl_arch51.h MMadTools::Mad（ConvFix 簇）
 *   - CopyOutTool5162        <- conv_instr_impl_arch51.h CopyOutToolsHWMode（FixpipeParamsV516）
 */
#ifndef CONV2D_SMALL_KERNEL_TILE_OPS_5162_H
#define CONV2D_SMALL_KERNEL_TILE_OPS_5162_H

#include "conv2d_small_kernel_traits_5162.h"

namespace small_conv_5162 {

using small_conv::GM0;
using small_conv::GN0;

// DataCopy 块粒度：blockLen/srcGap 以 32B 计
constexpr uint32_t CP_BLK_BYTES_5162 = 32;

// 定点恢复 shift（镜像 legacy conv_iterate_impl_arch51.h 的 SHIFT_VAL_DEFAULT）。
// int32 累加转 OutputT 的恢复链路必须配置，缺失导致精度失败。
constexpr uint8_t SHIFT_VAL_5162 = 42;

// ----------------------------------------------------------------- B1 -> B2
// 镜像 35 tile_ops LoadBL0Tool：LoadData<B2,B1> 的 k1/n1 块坐标与步长。
// L0B 预算由 tiling 的 kL0 保证（5162 InitKL0 以 l0bSize 反推上界）。
template <typename BlockCtx>
struct LoadBL0Tool5162 {
    using WeightT = typename BlockCtx::WeightT;

    __aicore__ inline void operator()(const BlockCtx& blockCtx, LocalTensor<WeightT>& bl0, LocalTensor<WeightT>& bl1,
                                      uint32_t kOff, uint32_t curK, uint32_t nOff, uint32_t curN) const
    {
        uint32_t kStep = static_cast<uint32_t>(CeilDiv(curK, BlockCtx::GK0));
        uint32_t nLoad = static_cast<uint32_t>(AlignB(curN, GN0));
        uint32_t mStep = nLoad / GN0;
        Load2DBitModeParam param;
        param.SetMStartPosition(nOff / GN0);
        param.SetKStartPosition(kOff / BlockCtx::GK0);
        param.SetMStep(static_cast<uint16_t>(mStep));
        param.SetKStep(static_cast<uint16_t>(kStep));
        param.SetSrcStride(static_cast<int32_t>(blockCtx.n1PerCore));
        param.SetDstStride(static_cast<uint16_t>(mStep));
        param.SetIfTranspose(false);
        LoadData<TPosition::B2, TPosition::B1, WeightT>(bl0, bl1, param);
    }
};

// ------------------------------------------------------- ConvFix 指令参数
// 镜像 SetParamsFor5162 / LoadAL1 / ProcessL0ModuleFor5162 的参数装配。
template <typename BlockCtx, typename TilingData>
struct InitConvFixParamsTool5162 {
    // SetConvKernel：每个 N-tile 调用（KernelNum = 该 tile 的输出通道数，尾 tile 可非对齐）
    __aicore__ inline void SetKernel(const TilingData& tiling, uint32_t kernelNum) const
    {
        ConvKernelBitModeParams kernelParams;
        kernelParams.SetWStride(tiling.strideW);
        kernelParams.SetHStride(tiling.strideH);
        kernelParams.SetWKernel(tiling.kernelW);
        kernelParams.SetHKernel(tiling.kernelH);
        kernelParams.SetWDilation(tiling.dilationW);
        kernelParams.SetHDilation(tiling.dilationH);
        kernelParams.SetKernelNum(kernelNum);
        SetConvKernel(kernelParams);
    }

    // SetConvFMatrix + SetConvPadding：每个 (group, batch) 的块窗口一次。
    // HFmap/WFmap 为块窗口有效行列，四向 pad 为块窗口边界 pad（镜像 legacy LoadAL1）。
    __aicore__ inline void SetFMatrixWindow(const TilingData& tiling, const small_conv::FmapRange& w) const
    {
        ConvFMatrixBitModeParams fMatrixParam;
        fMatrixParam.SetHFmap(w.curHi);
        fMatrixParam.SetWFmap(w.curWi);
        fMatrixParam.SetLeftPaddingSize(w.padLeft);
        fMatrixParam.SetRightPaddingSize(w.padRight);
        fMatrixParam.SetTopPaddingSize(w.padTop);
        fMatrixParam.SetBottomPaddingSize(w.padBottom);
        SetConvFMatrix(fMatrixParam);
        // a8w8：填充值取输入零点 offsetx（参与 ConvFix 的零点减法）；其它 dtype 填 0。
        typename BlockCtx::FmapT padValue = static_cast<typename BlockCtx::FmapT>(0);
        if constexpr (AscendC::IsSameType<typename BlockCtx::FmapT, int8_t>::value) {
            padValue = static_cast<typename BlockCtx::FmapT>(tiling.offsetx);
        }
        ConvPaddingBitModeParams<typename BlockCtx::FmapT> paddingParams;
        paddingParams.SetPaddingValue(padValue);
        SetConvPadding<typename BlockCtx::FmapT>(paddingParams);
    }

    // SetConvFMatrixStepPos：每个 chunk 一次。hStartPos/wStartPos 为 chunk 输出窗在
    // 块窗口平面（pad 含入坐标系）内的输入空间偏移 = (块内输出偏移)xstride，镜像
    // legacy hStartPos = hoL0Iter*hoL0*strideH。
    __aicore__ inline void SetChunkStepPos(uint32_t curHo, uint32_t curWo, uint32_t hOff, uint32_t wOff,
                                           const TilingData& tiling) const
    {
        ConvFMatrixStepPosBitModeParams p;
        p.SetHStep(static_cast<uint16_t>((curHo - 1) * tiling.strideH + 1));
        p.SetWStep(static_cast<uint16_t>((curWo - 1) * tiling.strideW + 1));
        p.SetHStartPos(static_cast<uint16_t>(hOff * tiling.strideH));
        p.SetWStartPos(static_cast<uint16_t>(wOff * tiling.strideW));
        SetConvFMatrixStepPos(p);
    }

    // SetFixPipeConfig：定点恢复链路（镜像 legacy IterateBiasScale 的 isFixedPoit条件 :
    // WeightT == half && L0cT==int32 才置RestorationCtrl=1）。FP16xFP16 累加带 x2^16 定点
    // 标度，DEQ/REQ INT算法中ctrl=1使指数 137 -> 153(即补除2^16）；s8s8累加为真整数，
    // int8量化场景 ctrl必须为0，否则结果整体 ÷2^16（dequant输出golden x 2^-16、
    // requant s8饱和全0
    template <typename L0cT>
    __aicore__ inline void SetFixPipeConfigForRestore() const
    {
        FixPipeConfigBitModeParams param;
        param.SetShiftValue(SHIFT_VAL_5162);
        if constexpr (AscendC::IsSameType<typename BlockCtx::WeightT, half>::value &&
                      AscendC::IsSameType<L0cT, int32_t>::value) {
            uint8_t restorationCtrl = 1;
            param.SetRestorationCtrl(restorationCtrl);
        }
        SetFixPipeConfig(param);
    }

    // SetFixPipeConfig with vector quant/relu FB (ppbuf) addresses（fm_partload 阶段
    // 三：scale/relu 每 N tile 从 L1 拷到 FB 后重发配置）。hasQuant/hasRelu 为 false
    // 时对应地址不设置（与 legacy IterateBiasScale 的默认路径一致）。
    // RestorationCtrl 与 SetFixPipeConfigForRestore 同判：仅 WeightT==half && L0cT==int32
    // （fp16xfp16 累加带 2^16 定点标度）置 1；int8 累加为真整数，ctrl 必须为 0。
    template <typename L0cT>
    __aicore__ inline void SetFixPipeConfigFB(bool hasQuant, uint64_t quantAddr, bool hasRelu, uint64_t reluAddr) const
    {
        FixPipeConfigBitModeParams param;
        param.SetShiftValue(SHIFT_VAL_5162);
        uint8_t restorationCtrl = 0;
        if constexpr (AscendC::IsSameType<typename BlockCtx::WeightT, half>::value &&
                      AscendC::IsSameType<L0cT, int32_t>::value) {
            restorationCtrl = 1;
        }
        param.SetRestorationCtrl(restorationCtrl);
        if (hasQuant) {
            param.SetPreQuantAddr(quantAddr);
        }
        if (hasRelu) {
            param.SetPreReluAddr(reluAddr);
        }
        SetFixPipeConfig(param);
    }
};

// ------------------------------------------------------------------ ConvFix
// 镜像 MMadTools::Mad 的调用形态：
//   首块(hasBias)：ConvFix<L0cT,...>(dst, a, b, biasBT, p)   —— bias 广播初始化
//   首块(!bias)：  ConvFix<L0cT,...>(dst, a, b, prevHalf, p) —— initVal=true 零初始化（src 被忽略）
//   累加块：       ConvFix<L0cT,...>(dst, a, b, prevHalf, p) —— dependEnable 读前值
//   尾块(多K)：    ConvFix<OutputT,...>(res, a, b, prevHalf, p)
//   尾块(单K)：    hasBias ? ConvFix<OutputT,...>(res, a, b, biasBT, p)
//                          : ConvFix<OutputT, FmapT, WeightT>(res, a, b, p)   —— 零初始化单发
template <typename BlockCtx, typename TilingData>
struct ComputeTool5162 {
    using FmapT = typename BlockCtx::FmapT;
    using WeightT = typename BlockCtx::WeightT;
    using L0cT = typename BlockCtx::L0cT;
    using OutputT = typename BlockCtx::OutputT;

    // 装配 ConvFixBitModeParams（镜像 ReduceK 入口 + ProcessL0ModuleFor5162 的迭代覆盖）
    __aicore__ inline ConvFixBitModeParams MakeParams(bool hasBias, bool firstK, bool singleK) const
    {
        ConvFixBitModeParams p;
        if (singleK) {
            // 单发（K 全装 L0B）：镜像 legacy kl0FullLoad 形态
            if (hasBias) {
                p.SetBiasMatrixInitVal(false);
                p.SetBiasMatrixBroadcast(true);
            } else {
                p.SetBiasMatrixInitVal(true);
                p.SetBiasMatrixBroadcast(false);
            }
            p.SetDependEnable(false);
            return p;
        }
        if (firstK) {
            if (hasBias) {
                p.SetBiasMatrixInitVal(false);
                p.SetBiasMatrixBroadcast(true); // bias 广播初始化
            } else {
                p.SetBiasMatrixInitVal(true); // 零初始化（src 忽略）
                p.SetBiasMatrixBroadcast(false);
            }
            p.SetDependEnable(false);
        } else {
            // 镜像 ProcessL0ModuleFor5162 首迭代后的覆盖：广播关、依赖前值
            p.SetBiasMatrixInitVal(false);
            p.SetBiasMatrixBroadcast(false);
            p.SetDependEnable(true);
        }
        return p;
    }

    // 尾块附加：pre-quant/pre-relu（阶段一恒为无量化/无激活：DEQF16_Scalar + scale 1.0 走
    // identity 链路，镜像 legacy SetPreQuantAndReluMode + SetFixpipePreQuantFlag 的默认路径）
    __aicore__ inline void SetTailPostProc(ConvFixBitModeParams& p) const
    {
        p.SetPreQuantMode(pre_quant_t::DEQF16_Scalar);
        p.SetPreReluMode(static_cast<ReluMode_t>(0));
    }

    // 尾块 pre-quant/pre-relu，按 tiling 的 quantMode0/reluMode0 映射（镜像 legacy
    // SetPreQuantAndReluMode）。用于 fm_partload 的 scale/quant/relu 场景：
    //   fp16 输出: VECTOR_QUANT -> DEQF16_Vector, 否则 DEQF16_Scalar
    //   int8 输出: VECTOR_QUANT -> REQS8_Vector,  否则 REQS8_Scalar
    template <typename OutT>
    __aicore__ inline pre_quant_t GetPreQuant(const TilingData& tiling) const
    {
        bool vec = tiling.quantMode0 == static_cast<uint8_t>(QuantModeType::VECTOR_QUANT);
        if constexpr (AscendC::IsSameType<OutT, int8_t>::value) {
            return vec ? pre_quant_t::REQS8_Vector : pre_quant_t::REQS8_Scalar;
        } else if constexpr (AscendC::IsSameType<OutT, half>::value) {
            return vec ? pre_quant_t::DEQF16_Vector : pre_quant_t::DEQF16_Scalar;
        } else {
            return pre_quant_t::No_Quant;
        }
    }

    template <typename OutT>
    __aicore__ inline void SetTailPostProcEx(const TilingData& tiling, ConvFixBitModeParams& p) const
    {
        p.SetPreQuantMode(GetPreQuant<OutT>(tiling));
        p.SetPreReluMode(static_cast<ReluMode_t>(tiling.reluMode0));
    }

    // 累加块（非尾块）
    __aicore__ inline void ConvFixAccum(LocalTensor<L0cT>& dst, LocalTensor<FmapT>& a, LocalTensor<WeightT>& b,
                                        LocalTensor<L0cT>& src, ConvFixBitModeParams& p) const
    {
        ConvFix<L0cT, FmapT, WeightT, L0cT>(dst, a, b, src, p);
    }

    // 零初始化累加块（无 bias 的首个 K 步）：3 模板参版本，dst 清零后再累加，
    // 不读另一半 L0C（避免读残留/上一 tile 部分和）。
    __aicore__ inline void ConvFixZeroInit(LocalTensor<L0cT>& dst, LocalTensor<FmapT>& a, LocalTensor<WeightT>& b,
                                           ConvFixBitModeParams& p) const
    {
        ConvFix<L0cT, FmapT, WeightT>(dst, a, b, p);
    }

    // 尾块（多 K，读前值产 OutputT）
    __aicore__ inline void ConvFixFinal(LocalTensor<OutputT>& dst, LocalTensor<FmapT>& a, LocalTensor<WeightT>& b,
                                        LocalTensor<L0cT>& src, ConvFixBitModeParams& p) const
    {
        ConvFix<OutputT, FmapT, WeightT, L0cT>(dst, a, b, src, p);
    }

    // 单发尾块：hasBias 用 biasBT 初始化；否则零初始化（3 模板参版本）
    __aicore__ inline void ConvFixSingle(LocalTensor<OutputT>& dst, LocalTensor<FmapT>& a, LocalTensor<WeightT>& b,
                                         LocalTensor<L0cT>& biasBt, bool hasBias, ConvFixBitModeParams& p) const
    {
        if (hasBias) {
            ConvFix<OutputT, FmapT, WeightT, L0cT>(dst, a, b, biasBt, p);
        } else {
            ConvFix<OutputT, FmapT, WeightT>(dst, a, b, p);
        }
    }
};

// --------------------------------------------------------------- bias -> BT
// L1(B1) -> C2(BT) 类型转换拷贝（BiasT -> L0cT）。无内部事件：
// 调用方负责排序——tile 起点先 Wait<EVT5162_L0_SYNC>（排空 M 管，前序 ConvFix
// 读完 BT）再调用本工具；拷贝与 K 步内的 BL0 装载同在 MTE1 管排队，就绪性由
// K 步内的 Set/Wait<MTE1_M>(EVT5162_L0_SYNC) 屏障一并覆盖（保守串行，阶段一取舍）。
template <typename BlockCtx, typename TilingData>
struct LoadBiasBTTool5162 {
    using BiasT = typename BlockCtx::BiasT;
    using L0cT = typename BlockCtx::L0cT;

    __aicore__ inline void operator()(LocalTensor<L0cT>& biasBt, LocalTensor<BiasT>& biasL1, uint32_t nOff,
                                      uint32_t curN) const
    {
        uint32_t blkCnt = static_cast<uint32_t>(AlignB(curN * sizeof(BiasT), CP_BLK_BYTES_5162)) / CP_BLK_BYTES_5162;
        DataCopyParams cp(1, static_cast<uint16_t>(blkCnt), 0, 0);
        DataCopy<L0cT, BiasT>(biasBt, biasL1[nOff], cp);
    }
};

// ------------------------------------------------------------------ CopyOut
// 镜像 CopyOutToolsHWMode（FixpipeParamsV516，NCHW=COLUMN_MAJOR）：
//   全宽 chunk：mSize=fpMSize, ndNum=1, srcNdStride/dstNdStride=0
//   行拆分（actualWo < wout）：mSize=单行 M 数, ndNum=行数, srcNdStride=单行 M 数,
//                             dstNdStride=输出行距（wout）
//   srcStride=L0C 的 M 对齐步长；dstStride=hout*wout（通道步长）；nSize=curN。
// GM 地址镜像 35 DoCopyOut 的 NCHW 分支（batchOutOff + (groupCoutOff+nIdxStart+nOff)*hwOut + outOff）。
template <typename BlockCtx, typename TilingData>
struct CopyOutTool5162 {
    template <typename OutputT, typename L0cT>
    __aicore__ inline void DoCopyOut(const BlockCtx& blockCtx, const TilingData& tiling, GM_ADDR yAddr,
                                     LocalTensor<OutputT>& l1res, uint32_t resHalfIdx, uint32_t l0cHalfElems,
                                     uint32_t outOffset, uint32_t fpMSize, uint32_t curMAlign, uint32_t actualCo,
                                     uint32_t fpDnNum, uint32_t fpDstDnStride, uint32_t nOff,
                                     uint32_t groupCoutOff) const
    {
        uint64_t hwOut = static_cast<uint64_t>(tiling.hout) * tiling.wout;
        uint64_t effectiveCout = (tiling.strideWriteDstStride != 0) ? tiling.total_shape_cout : tiling.cout;
        uint64_t batchOutOff = static_cast<uint64_t>(blockCtx.curBatchIdx) * hwOut * effectiveCout;
        uint64_t nOutOff = (groupCoutOff + blockCtx.nIdxStart + nOff) * hwOut;
        uint64_t outOff = static_cast<uint64_t>(outOffset);

        GlobalTensor<OutputT> outputGm;
        outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ OutputT*>(yAddr) + batchOutOff + nOutOff);

        FixpipeParamsV516 intriParams;
        if (fpDnNum == 1) {
            intriParams.mSize = fpMSize;
            intriParams.srcNdStride = 0;
            intriParams.ndNum = 1;
            intriParams.dstNdStride = 0;
        } else {
            intriParams.mSize = fpMSize;
            intriParams.srcNdStride = fpMSize;
            intriParams.ndNum = fpDnNum;
            intriParams.dstNdStride = fpDstDnStride;
        }
        intriParams.nSize = actualCo;
        // srcStride必须对齐的curM(fpMSize * fpDnNum)，镜像legacy ConvToL1的currentML0_。
        //
        //
        //
        intriParams.srcStride = fpMSize * fpDnNum;
        intriParams.dstStride = static_cast<uint32_t>(hwOut);

        // 结果半区（OutputT 视图）：镜像 legacy tempOffset * l1ResOffsetFactor
        uint32_t l1ResFactor = sizeof(L0cT) / sizeof(OutputT);
        uint32_t resOff = resHalfIdx * l0cHalfElems * l1ResFactor;
        Fixpipe<OutputT, OutputT, CFG_COLUMN_MAJOR>(outputGm[outOff], l1res[resOff], intriParams);
    }
};

} // namespace small_conv_5162

#endif // CONV2D_SMALL_KERNEL_TILE_OPS_5162_H
