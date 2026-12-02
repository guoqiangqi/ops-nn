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

// L0C 布局 stride 因子：累加态（int32）相对结果态（OutputT）的字节比。
// fp16 输出时 = 2，与 legacy 的 strideFactor（C0_SIZE/BLOCK_L0_N = 2）一致；
// int8 输出（阶段三）时需重新核对（legacy 该路径未覆盖）。
constexpr uint32_t L1C_STRIDE_FACTOR = sizeof(int32_t) / sizeof(half);

// 定点恢复 shift（镜像 legacy conv_iterate_impl_arch51.h 的 SHIFT_VAL_DEFAULT）。
// int32 累加转 OutputT 的恢复链路必须配置，缺失导致精度失败。
constexpr uint8_t SHIFT_VAL_5162 = 42;
// PPB scale 块对齐因子（legacy conv_instr_impl_arch51.h L23：QUANT_PRE_FACTOR = 4）
constexpr uint32_t QUANT_PRE_FACTOR_5162 = 4;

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

// ----------------------------------------------------------------- A1 行带装载
// GM -> L1(A1) 的行带粒度拷贝（v17）：整窗布局 [16通道组][位置][16通道] 不变，
// 只按窗口行区间 [rStart, rStart+bandRows) 分次填充。与 HwScheme::LoadFmapWindow
// 全量调用逐字节同构——dstNzC0Stride 固定为整窗 windowElems（而非 band 高度），
// dst 基址偏移 (rStart*orgWin)*GK0Fmap（每位置 16 通道槽）——FMatrix/StepPos/
// aOff 计算路径零改动，仅装载时刻表变化。NCHW Dn2Nz 为主（5162 硬门控），
// NHWC Nd2Nz 分支防御性镜像。
// 不修改 arch35 LoadFmapWindow（隔离原则），5162 侧自建。
template <typename BlockCtx, typename TilingData>
struct LoadFmapWindowBandTool5162 {
    using FmapT = typename BlockCtx::FmapT;

    __aicore__ inline void operator()(const TilingData& tiling, const GlobalTensor<FmapT>& fmapGm,
                                      LocalTensor<FmapT>& al1, uint32_t rStart, uint32_t bandRows, uint32_t orgWin,
                                      uint32_t windowElems, uint32_t hiStart, uint32_t wiStart,
                                      uint32_t curCin) const
    {
        if constexpr (BlockCtx::isNHWCin) {
            Nd2NzParams copyParams;
            if (orgWin == static_cast<uint32_t>(tiling.win)) {
                copyParams.ndNum = 1;
                copyParams.nValue = bandRows * orgWin;
                copyParams.srcNdMatrixStride = 0;
                copyParams.dstNzMatrixStride = 0;
            } else {
                copyParams.ndNum = bandRows;
                copyParams.nValue = orgWin;
                copyParams.srcNdMatrixStride = static_cast<uint32_t>(tiling.win * tiling.cin);
                copyParams.dstNzMatrixStride = orgWin * BlockCtx::GK0Fmap;
            }
            copyParams.dValue = curCin;
            copyParams.srcDValue = static_cast<uint32_t>(tiling.cin);
            copyParams.dstNzC0Stride = windowElems;
            copyParams.dstNzNStride = 1;
            uint64_t gmOff = static_cast<uint64_t>(hiStart + rStart) * tiling.win * tiling.cin +
                             static_cast<uint64_t>(wiStart) * tiling.cin;
            DataCopy(al1[rStart * orgWin * BlockCtx::GK0Fmap], fmapGm[gmOff], copyParams);
        } else {
            Dn2NzParams copyParams;
            if (orgWin == static_cast<uint32_t>(tiling.win)) {
                copyParams.dnNum = 1;
                copyParams.nValue = bandRows * orgWin;
                copyParams.srcDnMatrixStride = 0;
                copyParams.dstNzMatrixStride = 0;
            } else {
                copyParams.dnNum = bandRows;
                copyParams.nValue = orgWin;
                copyParams.srcDnMatrixStride = static_cast<uint32_t>(tiling.win);
                copyParams.dstNzMatrixStride = orgWin * BlockCtx::GK0Fmap;
            }
            copyParams.dValue = curCin;
            copyParams.srcDValue = static_cast<uint32_t>(tiling.hin * tiling.win);
            copyParams.dstNzC0Stride = windowElems;
            copyParams.dstNzNStride = 1;
            uint64_t gmOff = static_cast<uint64_t>(hiStart + rStart) * tiling.win + wiStart;
            DataCopy(al1[rStart * orgWin * BlockCtx::GK0Fmap], fmapGm[gmOff], copyParams);
        }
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
    __aicore__ inline void SetFMatrixWindow(const small_conv::FmapRange& w) const
    {
        ConvFMatrixBitModeParams fMatrixParam;
        fMatrixParam.SetHFmap(w.curHi);
        fMatrixParam.SetWFmap(w.orgWin);
        fMatrixParam.SetLeftPaddingSize(w.padLeft);
        fMatrixParam.SetRightPaddingSize(w.padRight);
        fMatrixParam.SetTopPaddingSize(w.padTop);
        fMatrixParam.SetBottomPaddingSize(w.padBottom);
        SetConvFMatrix(fMatrixParam);
        ConvPaddingBitModeParams<typename BlockCtx::FmapT> paddingParams;
        paddingParams.SetPaddingValue(0); // 阶段一无量化 offsetx 填充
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

    // SetConvStridePara：L0C 布局。累加态步长含 strideFactor（int32 累加 vs OutputT 结果），
    // 尾块（产结果）步长去掉因子——镜像 legacy ProcessL0ModuleFor5162 的尾块覆盖。
    __aicore__ inline void SetL0CStridePara(uint32_t curHo, uint32_t curWo, bool isTail) const
    {
        uint32_t factor = isTail ? 1 : L1C_STRIDE_FACTOR;
        ConvStrideBitModeParams strideParams;
        strideParams.SetLoop3DstStride(curWo * factor);
        strideParams.SetLoop4DstStride(curHo * curWo * factor);
        SetConvStridePara(strideParams);
    }

    // SetFixPipeConfig：定点恢复链路（镜像 legacy IterateBiasScale）。int32 累加转
    // OutputT 必须开 RestorationCtrl 并配 shift（42），否则尾块转换无数值标度、
    // 精度失败（黄区首例：[1,54,56,56]@[256,64,1,1]，1x1/ci=54/单 K 单发路径）。
    // v31 量化适配（镜像 legacy L540-563）：向量量化时按 tile 设 PreQuantAddr /
    // PreReluAddr（PPB 的物理地址 / 128，DST_MEM_BLOCK_PRE_QUANT_UINT），每 tile 地址
    // 随 PPB 双缓冲切换。非量化用例两地址为 0，与原行为一致。
    // scaleFB/reluFB 为空张量时表示该路未启用。
    template <typename L0cT>
    __aicore__ inline void SetFixPipeConfigForRestore(LocalTensor<uint64_t>& scaleFB, LocalTensor<float>& reluFB) const
    {
        FixPipeConfigBitModeParams param;
        param.SetShiftValue(SHIFT_VAL_5162);
        if constexpr (!AscendC::IsSameType<L0cT, float>::value) {
            uint8_t restorationCtrl = 1;
            param.SetRestorationCtrl(restorationCtrl);
        }
        if (scaleFB.GetPhyAddr() != 0) {
            param.SetPreQuantAddr(CeilDiv(scaleFB.GetPhyAddr(), DST_MEM_BLOCK_PRE_QUANT_UINT));
        }
        if (reluFB.GetPhyAddr() != 0) {
            param.SetPreReluAddr(CeilDiv(reluFB.GetPhyAddr(), DST_MEM_BLOCK_PRE_RELU_UINT));
        }
        SetFixPipeConfig(param);
    }
    // 保留无量化版本（bias-only 路径）
    template <typename L0cT>
    __aicore__ inline void SetFixPipeConfigForRestore() const
    {
        FixPipeConfigBitModeParams param;
        param.SetShiftValue(SHIFT_VAL_5162);
        if constexpr (!AscendC::IsSameType<L0cT, float>::value) {
            uint8_t restorationCtrl = 1;
            param.SetRestorationCtrl(restorationCtrl);
        }
        SetFixPipeConfig(param);
    }

    // PPB 拷贝（镜像 legacy LoadChannelWiseFBTools，conv_instr_impl_arch51.h L43-66）：
    // L1 → C2PIPE2GM，DataCopy 带 postProcBufBlock。scale 的 blockLen 按 QUANT_PRE_FACTOR=4
    // 对齐（PRE_QUANT），relu 不对齐（PRE_RELU）。
    template <typename T>
    __aicore__ inline void LoadChannelWiseFB(LocalTensor<T>& fb, LocalTensor<T>& l1, uint32_t count,
                                            PostProcBufBlockMode mode) const
    {
        DataCopyParams param;
        param.blockCount = 1;
        param.blockLen = CeilDiv(count * sizeof(T), CP_BLK_BYTES_5162);
        param.srcStride = 0;
        param.dstStride = 0;
        if (mode == PostProcBufBlockMode::PRE_QUANT) {
            param.blockLen = AlignB(param.blockLen, QUANT_PRE_FACTOR_5162);
        }
        param.postProcBufBlock = static_cast<uint8_t>(mode);
        DataCopy<T>(fb, l1, param);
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

    // 尾块附加：pre-quant/pre-relu（镜像 legacy SetPreQuantAndReluMode，L427-439）。
    // v31 量化/激活：
    //   quantMode0 == VECTOR_QUANT → DEQF16_Vector（legacy GetQuantPreInt32 L260-267：
    //     fp16 输出 + L0cT=int32 的 VDEQF16 映射）；否则 DEQF16_Scalar
    //   reluMode0 在 5162 上直接 static_cast<ReluMode_t> 传给 ConvFix（legacy L432），
    //     NORMALRELU 无需 PPB，VECTOR_RELU 需 relu weight PPB
    __aicore__ inline void SetTailPostProc(ConvFixBitModeParams& p, bool vectorQuant, uint8_t reluMode) const
    {
        p.SetPreQuantMode(vectorQuant ? pre_quant_t::DEQF16_Vector : pre_quant_t::DEQF16_Scalar);
        p.SetPreReluMode(static_cast<ReluMode_t>(reluMode));
    }
    // 保留非量化版本
    __aicore__ inline void SetTailPostProc(ConvFixBitModeParams& p) const
    {
        p.SetPreQuantMode(pre_quant_t::DEQF16_Scalar);
        p.SetPreReluMode(static_cast<ReluMode_t>(0));
    }

    // 累加块（非尾块）
    __aicore__ inline void ConvFixAccum(LocalTensor<L0cT>& dst, LocalTensor<FmapT>& a, LocalTensor<WeightT>& b,
                                        LocalTensor<L0cT>& src, ConvFixBitModeParams& p) const
    {
        ConvFix<L0cT, FmapT, WeightT, L0cT>(dst, a, b, src, p);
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
// 调用方负责排序——tile 起点先 PipeBarrier<PIPE_M>（排空 M 管，前序 ConvFix
// 读完 BT）再调用本工具；拷贝与 K 步内的 BL0 装载同在 MTE1 管排队，就绪性由
// K 步内的 PipeBarrier<PIPE_MTE1> 排空一并覆盖（黄区 v5 同管屏障协议）。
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
        intriParams.srcStride = curMAlign;
        intriParams.dstStride = static_cast<uint32_t>(hwOut);

        // 结果半区（OutputT 视图）：镜像 legacy tempOffset * l1ResOffsetFactor
        uint32_t l1ResFactor = sizeof(L0cT) / sizeof(OutputT);
        uint32_t resOff = resHalfIdx * l0cHalfElems * l1ResFactor;
        Fixpipe<OutputT, OutputT, CFG_COLUMN_MAJOR>(outputGm[outOff], l1res[resOff], intriParams);
    }
};

} // namespace small_conv_5162

#endif // CONV2D_SMALL_KERNEL_TILE_OPS_5162_H
