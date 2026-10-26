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
 * \file fused_mat_mul.cpp
 * \brief
 */

#include "../inc/macro.h"

#if (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)) || \
    __FIXED_POINT_ONLY_CUBE_TO_L0C__
#include "../mat_mul_v3/mat_mul_v3_common.h"          // 共有,BLOCK_SIZE等定义
#include "./arch35/fused_mat_mul_tilingkey.h"         // 共有,tilingKey模板参数
#include "../mat_mul_v3/arch35/mat_mul_tiling_data.h" // 共有,tilingData定义

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
#include "./arch35/fused_mat_mul_tiling_data.h"              // 3510独有,FusedMatMulTilingData的定义
#include "cmct/kernel/kernel_matmul_mix.h"                   // 3510独有,KernelMatmulMix类
#include "cmct/kernel/kernel_matmul.h"                       // 3510独有,KernelMatmul类
#include "cmct/kernel/kernel_matmul_iterbatch.h"             // 没有用到,确认后可删除
#include "cmct/kernel/kernel_matmul_mix_without_que.h"       // 没有用到,确认后可删除
#include "../mat_mul_v3/arch35/mat_mul_streamk_basic_cmct.h" // 3510独有,低阶API实现,MM,streamK模板
#include "../mat_mul_v3/arch35/mat_mul_mix_basic_cmct.h"     // 3510独有,低阶API实现,MM,MixWithoutQue模板
#include "./arch35/fused_mat_mul_gelu_basic_cmct.h"          // 3510独有,低阶API实现,MM+GELU,MixWithoutQue模板
#include "./arch35/fused_mat_mul_sigmoid_asw_basic.h"        // Blaze MM+Sigmoid Fixpipe template
#include "../mat_mul_v3/arch35/mat_mul_fixpipe_opti_basic_cmct.h"      // 3510独有,低阶API实现,FixpipeOpti模板
#include "../mat_mul_v3/arch35/mat_mul_input_k_eq_zero_clear_output.h" // 3510独有,K=0清零输出
#include "./arch35/fused_mat_mul_input_k_eq_zero_copy_x3.h"            // 3510 K=0 add returns x3
#include "./arch35/fused_mat_mul_with_scale_add_asw_basic.h"           // BMM scale/add epilogue
// MM add/mul Blaze组件(组装代码内联在下方FusedMatMulBlaze命名空间, 参考PR12394的relu复用模式)
#include "blaze/epilogue/block/block_epilogue_elemwise.h" // MM add/mul AIV epilogue(tensor仓)
#include "blaze/gemm/block/block_mmad.h"
#include "blaze/gemm/block/block_mmad_matmul_fixpipe_opti.h"
#include "blaze/gemm/block/block_mmad_matmul_al1_full_load.h"
#include "blaze/gemm/block/block_mmad_matmul_bl1_full_load.h"
#include "blaze/gemm/block/block_mmad_matmul_streamk.h"
#include "blaze/gemm/block/block_scheduler_matmul_basic.h"
#include "blaze/gemm/block/block_scheduler_matmul_streamk.h"
#include "blaze/gemm/kernel/kernel_universal.h"
#include "blaze/gemm/policy/dispatch_policy.h"
#endif

#if __FIXED_POINT_ONLY_CUBE_TO_L0C__
#include "../batch_mat_mul_v3/arch35/batch_mat_mul_v3_asw_kernel_advanced.h" // FIXED_POINT_ONLY_CUBE_TO_L0C 独有,高阶API实现,BMM,aswt模板
#endif

#include "../batch_mat_mul_v3/arch35/batch_mat_mul_v3_iterbatch_basicapi_cmct.h" // 共有,低阶API实现,BMM,iterbatch模板
#include "../mat_mul_v3/arch35/mat_mul_pingpong_basic_cmct.h" // 共有,低阶API实现,MM/BMM,aswt模板
#include "../batch_mat_mul_v3/arch35/batch_mat_mul_v3_mergebatch_basicapi_cmct.h"

using namespace Cmct;
using namespace Gemm;
using namespace AscendC;

#ifndef DTYPE_BIAS
#define DTYPE_BIAS DTYPE_X1
#endif

#ifndef FORMAT_FRACTAL_NZ
#define FORMAT_FRACTAL_NZ
#endif

#if defined(FORMAT_X1) && FORMAT_X1 == FORMAT_FRACTAL_NZ
constexpr CubeFormat format_x1 = CubeFormat::NZ;
#else
constexpr CubeFormat format_x1 = CubeFormat::ND;
#endif

#if defined(FORMAT_X2) && FORMAT_X2 == FORMAT_FRACTAL_NZ
constexpr CubeFormat format_x2 = CubeFormat::NZ;
#else
constexpr CubeFormat format_x2 = CubeFormat::ND;
#endif

#if defined(FORMAT_Y) && FORMAT_Y == FORMAT_FRACTAL_NZ
constexpr CubeFormat format_y = CubeFormat::NZ;
#else
constexpr CubeFormat format_y = CubeFormat::ND;
#endif

#if defined(FORMAT_X3) && FORMAT_X3 == FORMAT_FRACTAL_NZ
constexpr CubeFormat format_x3 = CubeFormat::NZ;
#else
constexpr CubeFormat format_x3 = CubeFormat::ND;
#endif

using L1TileShape = AscendC::Shape<_256, _256, _256>;
using L0TileShape = AscendC::Shape<_256, _256, _64>;

enum class FusionOpType : uint8_t { ADD, MUL, GELU, GELU_ERF };

#if __FIXED_POINT_ONLY_CUBE_TO_L0C__
#define BMMV3_IMPL_CLASS_COMMON_TRANS(transA, transB, templateClass, ...)                \
    do {                                                                                 \
        GET_TILING_DATA(tilingData, tilingGM);                                           \
        using cType = MatmulType<AscendC::TPosition::GM, format_y, DTYPE_Y>;             \
        using biasType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, DTYPE_BIAS>; \
        TPipe pipe;                                                                      \
        using aType = MatmulType<AscendC::TPosition::GM, format_x1, DTYPE_X1, transA>;   \
        using bType = MatmulType<AscendC::TPosition::GM, format_x2, DTYPE_X2, transB>;   \
        templateClass<aType, bType, cType, biasType, __VA_ARGS__> op;                    \
        op.Init(x1GM, x2GM, yGM, biasGM, nullptr, user, &tilingData, &pipe);             \
        if constexpr (OPTYPE == F_OPTYPE_QUANT || OPTYPE == F_OPTYPE_RELU_QUANT) {       \
            op.CacheQuantScalar(LoadQuantScalarFromGm(x3GM));                            \
        }                                                                                \
        op.Process();                                                                    \
    } while (0)

__aicore__ inline constexpr MatmulConfig GetCfgRelu()
{
    auto cfg = MM_CFG_NO_PRELOAD;
    cfg.enableRelu = true;
    return cfg;
}

constexpr MatmulConfig MM_CFG_NO_PRELOAD_RELU = GetCfgRelu();
#endif

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
template <typename MatmulKernel, typename BlockMmadArgs, typename BlockEpilogueArgs>
__aicore__ void inline KernelFunc(const FusedMatMulTilingData& tilingData, const BlockMmadArgs& mmadArgs,
                                  const BlockEpilogueArgs& epilogueArgs, GM_ADDR workspaceGM)
{
    using Arguments = typename MatmulKernel::Arguments;
    using Params = typename MatmulKernel::Params;
    const auto& matmulTiling = tilingData.matMulTilingData.matMulTilingData;
    MatmulShape shape{matmulTiling.m, matmulTiling.n, matmulTiling.k, 1};
    Arguments args = {
        shape,       // problem shape
        mmadArgs,    // mmad args
        epilogueArgs // epilogue args
    };
    Params params = MatmulKernel::InitParams(args, workspaceGM);
    AscendC::TPipe tPipe;
    MatmulKernel op;
    op(params);
}

template <typename LayoutX1, typename LayoutX2>
__aicore__ void inline FusedEmptyMatMul(GM_ADDR x1GM, GM_ADDR x2GM, GM_ADDR biasGM, GM_ADDR x3GM, GM_ADDR yGM,
                                        GM_ADDR workspaceGM, const FusedMatMulTilingData& tilingData)
{
    using BlockMmad = Block::BlockMmadBuilder<DTYPE_X1, LayoutX1, DTYPE_X2, LayoutX2, DTYPE_Y, layout::RowMajor,
                                              DTYPE_BIAS, layout::RowMajor, L1TileShape, L0TileShape, IterateKScheduler,
                                              MatmulMultiBlockWithLayout<>>;
    using MmadArgs = typename BlockMmad::Arguments;
    MmadArgs mmadArgs{x1GM, x2GM, yGM, biasGM};

    using Epilogue = Block::BlockEpilogueEmpty;
    using EpilogueArgs = typename Epilogue::Arguments;
    EpilogueArgs epilogueArgs{};
    using MatmulKernel = Kernel::KernelMatmul<MatmulShape, BlockMmad, Epilogue, IterateKScheduler>;
    KernelFunc<MatmulKernel, MmadArgs, EpilogueArgs>(tilingData, mmadArgs, epilogueArgs, workspaceGM);
}

template <typename LayoutX1, typename LayoutX2, FusionOpType optype>
__aicore__ void inline FusedOneEleMatMul(GM_ADDR x1GM, GM_ADDR x2GM, GM_ADDR biasGM, GM_ADDR x3GM, GM_ADDR yGM,
                                         GM_ADDR workspaceGM, const FusedMatMulTilingData& tilingData)
{
    using BlockMmad = Block::BlockMmadBuilder<DTYPE_X1, LayoutX1, DTYPE_X2, LayoutX2, DTYPE_Y, layout::RowMajorAlign,
                                              DTYPE_BIAS, layout::RowMajor, L1TileShape, L0TileShape, IterateKScheduler,
                                              MatmulMultiBlockWithLayout<>>;
    using MmadArgs = typename BlockMmad::Arguments;
    MmadArgs mmadArgs{x1GM, x2GM, yGM, biasGM};
    if constexpr (optype == FusionOpType::ADD) {
        using Epilogue = Block::BlockEpilogue<L0TileShape, DTYPE_Y, DTYPE_Y, Block::FusionAdd<DTYPE_Y, DTYPE_Y>>;
        using EpilogueArgs = typename Epilogue::Arguments;
        EpilogueArgs epilogueArgs{yGM, {x3GM}};
        using MatmulKernel = Kernel::KernelMatmulMix<MatmulShape, BlockMmad, Epilogue, IterateKScheduler>;
        KernelFunc<MatmulKernel, MmadArgs, EpilogueArgs>(tilingData, mmadArgs, epilogueArgs, workspaceGM);
    } else if constexpr (optype == FusionOpType::MUL) {
        using Epilogue = Block::BlockEpilogue<L0TileShape, DTYPE_Y, DTYPE_Y, Block::FusionMul<DTYPE_Y, DTYPE_Y>>;
        using EpilogueArgs = typename Epilogue::Arguments;
        EpilogueArgs epilogueArgs{yGM, {x3GM}};
        using MatmulKernel = Kernel::KernelMatmulMix<MatmulShape, BlockMmad, Epilogue, IterateKScheduler>;
        KernelFunc<MatmulKernel, MmadArgs, EpilogueArgs>(tilingData, mmadArgs, epilogueArgs, workspaceGM);
    }
}

template <int8_t FULL_LOAD, int8_t L0C2OUT_MODEL, uint64_t FUSED_OP_TYPE, int8_t INNER_PRECISE, typename LayoutX1,
          typename LayoutX2>
__aicore__ void inline FusedBatchBasicAddMulMatMul(GM_ADDR x1GM, GM_ADDR x2GM, GM_ADDR biasGM, GM_ADDR x3GM,
                                                   GM_ADDR yGM, GM_ADDR tilingGM)
{
    if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
        if constexpr (FULL_LOAD == MAT_MUL_NO_FULL_LOAD) {
            GET_TILING_DATA_WITH_STRUCT(FusedMatMulTilingData, tilingData, tilingGM);
            const auto& batchTilingData = tilingData.matMulTilingData;
            MatmulV3Advanced::MatMulMixWithoutQueActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, LayoutX1, LayoutX2,
                                                           layout::RowMajor, FULL_LOAD, FUSED_OP_TYPE, INNER_PRECISE>(
                x1GM, x2GM, biasGM, yGM, x3GM, batchTilingData.matMulTilingData, batchTilingData.batchDimAll,
                batchTilingData.batchX3);
        } else if constexpr (FULL_LOAD == MAT_MUL_A_FULL_LOAD || FULL_LOAD == MAT_MUL_B_FULL_LOAD) {
            GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3BasicTilingData, tilingData, tilingGM);
            MatmulV3Advanced::MatMulMixWithoutQueActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, LayoutX1, LayoutX2,
                                                           layout::RowMajor, FULL_LOAD, FUSED_OP_TYPE, INNER_PRECISE>(
                x1GM, x2GM, biasGM, yGM, x3GM, tilingData.matMulTilingData, tilingData.batchDimAll, tilingData.batchX3);
        } else {
            static_assert(AscendC::Std::always_false_v<decltype(FULL_LOAD)>, "not support yet");
        }
    } else {
        static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
    }
}

template <int8_t BATCH_ITER_MODEL>
__aicore__ inline void FusedMatMulKEqZeroAdd(GM_ADDR x3GM, GM_ADDR yGM, GM_ADDR tilingGM)
{
    if constexpr (BATCH_ITER_MODEL == MAT_MUL_FOR_FUSED_BATCH) {
        GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3BasicTilingData, tilingData, tilingGM);
        MatmulV3Advanced::MatMulInputKEqZeroCopyX3ToOutput<DTYPE_Y>(x3GM, yGM, tilingData);
    } else {
        GET_TILING_DATA_WITH_STRUCT(MatMulV3KEqZeroBasicTilingData, tilingData, tilingGM);
        MatmulV3Advanced::MatMulInputKEqZeroCopyX3ToOutput<DTYPE_Y>(x3GM, yGM, tilingData);
    }
}

template <int8_t BATCH_ITER_MODEL>
__aicore__ inline void FusedMatMulKEqZeroMul(GM_ADDR biasGM, GM_ADDR yGM, GM_ADDR tilingGM)
{
    TPipe pipe;
    if constexpr (BATCH_ITER_MODEL == MAT_MUL_FOR_FUSED_BATCH) {
        GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3BasicTilingData, tilingData, tilingGM);
        MatMulV3KEqZeroBasicTilingData baseTilingData;
        baseTilingData.totalDataAmount = static_cast<uint64_t>(tilingData.matMulTilingData.m) *
                                         tilingData.matMulTilingData.n * tilingData.batchDimAll;
        baseTilingData.aivNum = tilingData.matMulTilingData.usedCoreNum;
        MatmulV3Advanced::MatMulInputKEqZeroClearOutput(biasGM, yGM, baseTilingData);
    } else {
        GET_TILING_DATA_WITH_STRUCT(MatMulV3KEqZeroBasicTilingData, tilingData, tilingGM);
        MatmulV3Advanced::MatMulInputKEqZeroClearOutput(biasGM, yGM, tilingData);
    }
}

// ------------------------- MM add/mul Blaze组装(TENSOR_LEVEL) -------------------------
// 复用已有Blaze kernel特化 + tensor仓BlockEpilogueFmmAddMul, 覆盖MM add/mul全部模板模式:
//   - OTF/1V2(NONE全载): fixpipe_opti; A全载: al1_full_load; B全载: bl1_full_load
//   - StreamK: kernel_matmul_streamk.h + workspace规约 + fusion
//   - K=0: 纯AIV拷贝/清零, 直接复用上方主线FusedMatMulKEqZeroAdd/Mul, 不走Blaze
// AIC: BlockMmad(已有) -> UB累加器; AIV: BlockEpilogueFmmAddMul -> acc ±× x3 -> GM
// 与PR12394 relu模式的差异: relu由fixpipe硬件激活trait完成(tensor仓), 无x3数据流,
// 可直接调用mat_mul侧封装; add/mul的x3需独立epilogue数据流, 故在此内联组装.
namespace FusedMatMulBlaze {
// inner_precise = 0(高精度)累加器保持FP32; 1(高性能)在元素域融合,
// 对齐legacy MatMulMixWithoutQueActKernel的MmOutTypeSelector语义.
template <typename CType, int8_t InnerPrecise>
struct FmmAccTypeSelector {
    static constexpr bool useFloat = (InnerPrecise == 0);
    using type = AscendC::Std::conditional_t<useFloat, float, CType>;
};

template <bool ATran, bool BTran>
struct FmmLayoutSelection {
    using LayoutA = AscendC::Std::conditional_t<ATran, asc::te::dn_ext_layout_ptn, asc::te::nd_ext_layout_ptn>;
    using LayoutB = AscendC::Std::conditional_t<BTran, asc::te::dn_ext_layout_ptn, asc::te::nd_ext_layout_ptn>;
};

// basic路径: 按FULL_LOAD选择policy(fixpipe_opti/bl1/al1), 复用已有kernel + 我们epilogue
// FULL_LOAD/L0C2OUT取主线MAT_MUL_*宏(值与tiling侧MatMulV3FullLoad/MatMulV3L0C2Out枚举一致),
// add/mul类型由FusedOpType透传至DispatchPolicy, epilogue侧直接读取, 无需单独的IsMul标记.
template <typename AType, typename BType, typename CType, typename BiasType, bool ATran, bool BTran,
          uint64_t FusedOpType, int8_t InnerPrecise, uint64_t L0C2OutMode, uint64_t FullLoadMode>
__aicore__ inline void FusedMatMulAddMulKernel(GM_ADDR x1GM, GM_ADDR x2GM, GM_ADDR biasGM, GM_ADDR x3GM, GM_ADDR yGM,
                                               GM_ADDR workspaceGM, const MatMulV3BasicTilingData& tiling)
{
    using AccType = typename FmmAccTypeSelector<CType, InnerPrecise>::type;
    using Layouts = FmmLayoutSelection<ATran, BTran>;
    using Layout = asc::te::nd_ext_layout_ptn;
    using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;

    // B全载: bl1_full_load policy; A全载: al1_full_load policy; 其余: fixpipe_opti
    using DispatchPolicy = AscendC::Std::conditional_t<
        FullLoadMode == MAT_MUL_B_FULL_LOAD, Blaze::Gemm::MatmulMultiBlockBFullLoad<L0C2OutMode, FusedOpType>,
        AscendC::Std::conditional_t<FullLoadMode == MAT_MUL_A_FULL_LOAD,
                                    Blaze::Gemm::MatmulMultiBlockAFullLoad<MAT_MUL_A_FULL_LOAD, FusedOpType>,
                                    Blaze::Gemm::MatmulMultiBlockFixpipeOpti<L0C2OutMode, FusedOpType>>>;

    using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerMatmulBasic<ProblemShape, FullLoadMode, false, true>;
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<DispatchPolicy, AType, typename Layouts::LayoutA, BType,
                                                    typename Layouts::LayoutB, AccType, Layout, BiasType, Layout>;
    using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueFmmAddMul<DispatchPolicy, CType, AccType>;
    using MatmulKernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    using KernelParams = typename MatmulKernel::Params;

    // FP32累加器需要两个AIV分M, 使累加镜像+x3/输出staging能放进UB
    const uint8_t splitM = AscendC::IsSameType<AccType, float>::value ? 1U : 0U;
    // ND_FIXPIPE_1_2下fixpipe每行按16元素cube block对齐
    const uint32_t ubPitchGran = L0C2OutMode == MAT_MUL_1V2_ND_ALIG_FIXPIPE ? 16U : 0U;

    // BlockMmad::Params布局随policy不同:
    //   al1_full_load(15): {a,b,c,bias, oriK, mL1,kL1, baseM,baseN,baseK, l1Stages,l0cStages, rowStride, splitM,ubDB}
    //   bl1_full_load(18): {a,b,c,bias,groupList,workspace, oriK, mL1,nL1,kL1, baseM,baseN,baseK,
    //                       l1Stages,l0cStages, splitM,ubDB, rowStride}
    //   fixpipe_opti(19):  bl1布局 + ubPitchGran
    typename BlockMmad::Params mmadParams = {};
    if constexpr (FullLoadMode == MAT_MUL_A_FULL_LOAD) {
        mmadParams = {x1GM,
                      x2GM,
                      nullptr,
                      biasGM,
                      tiling.k,
                      tiling.mL1,
                      tiling.kL1,
                      tiling.baseM,
                      tiling.baseN,
                      tiling.baseK,
                      tiling.l1BufferNum,
                      tiling.l0cDB,
                      tiling.rowStride,
                      splitM,
                      1U};
    } else if constexpr (FullLoadMode == MAT_MUL_B_FULL_LOAD) {
        mmadParams = {
            x1GM,         x2GM,       nullptr,    biasGM,          nullptr,      workspaceGM,  tiling.k,
            tiling.mL1,   tiling.nL1, tiling.kL1, tiling.baseM,    tiling.baseN, tiling.baseK, tiling.l1BufferNum,
            tiling.l0cDB, splitM,     1U,         tiling.rowStride};
    } else {
        mmadParams = {
            x1GM,         x2GM,       nullptr,    biasGM,           nullptr,      workspaceGM,  tiling.k,
            tiling.mL1,   tiling.nL1, tiling.kL1, tiling.baseM,     tiling.baseN, tiling.baseK, tiling.l1BufferNum,
            tiling.l0cDB, splitM,     1U,         tiling.rowStride, ubPitchGran};
    }

    KernelParams params = {
        {tiling.m, tiling.n, tiling.k, 1},
        mmadParams,
        {},
        {tiling.mL1, tiling.nL1, tiling.kL1, tiling.baseM, tiling.baseN, tiling.baseK, tiling.mTailCnt, tiling.nTailCnt,
         tiling.mBaseTailSplitCnt, tiling.nBaseTailSplitCnt, tiling.mTailMain, tiling.nTailMain,
         static_cast<uint8_t>(tiling.mmadParam > 0 ? 1 : 0), static_cast<uint32_t>(tiling.l2CacheDisable),
         tiling.sliceM, tiling.srcNdStride, tiling.innerBatch, tiling.aswWindowLen}};
    // epilogue params: x3三件套随基类Params下发(ADD/MUL融合), problemShape由kernel侧填充
    // (单参Init契约, 对齐scale_add整改模式)
    params.epilogueParams.cGmAddr = yGM;
    params.epilogueParams.workspaceGmAddr = workspaceGM;
    params.epilogueParams.x3GmAddr = x3GM;
    params.epilogueParams.x3BatchBroadcast = false;
    params.epilogueParams.x3M = tiling.m;
    params.epilogueParams.problemShape = params.problemShape;

    MatmulKernel kernel;
    kernel(params);
}

// streamK路径: 复用kernel_matmul_streamk.h(未改动) + 我们epilogue
// streamK kernel以主线七参契约调用继承的BlockEpilogueMatmulStreamK::Init(含x3记账),
// Run()按FUSED_OP_TYPE走基类ADD/MUL分支(workspace规约+x3融合, 已下沉基类)
template <typename AType, typename BType, typename CType, typename BiasType, bool ATran, bool BTran,
          uint64_t FusedOpType, int8_t InnerPrecise, uint64_t L0C2OutMode>
__aicore__ inline void FusedMatMulAddMulStreamKKernel(GM_ADDR x1GM, GM_ADDR x2GM, GM_ADDR biasGM, GM_ADDR x3GM,
                                                      GM_ADDR yGM, GM_ADDR workspaceGM,
                                                      const MatMulV3BasicTilingData& tiling)
{
    using AccType = typename FmmAccTypeSelector<CType, InnerPrecise>::type;
    using Layouts = FmmLayoutSelection<ATran, BTran>;
    using Layout = asc::te::nd_ext_layout_ptn;
    using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using DispatchPolicy = Blaze::Gemm::MatmulMultiBlockWithStreamK<
        static_cast<Blaze::Gemm::MatMulL0C2Out>(L0C2OutMode), FusedOpType>;
    using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerMatmulStreamK<ProblemShape>;
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<DispatchPolicy, AType, typename Layouts::LayoutA, BType,
                                                    typename Layouts::LayoutB, float, Layout, BiasType, Layout>;
    using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueFmmAddMul<DispatchPolicy, CType, AccType>;
    using MatmulKernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    using KernelParams = typename MatmulKernel::Params;

    KernelParams params = {{tiling.m, tiling.n, tiling.k, 1},
                           {x1GM, x2GM, nullptr, biasGM, nullptr, workspaceGM, tiling.mL1, tiling.nL1, tiling.kL1,
                            tiling.baseM, tiling.baseN, tiling.baseK, tiling.l1BufferNum, tiling.l0cDB},
                           {},
                           {tiling.usedCoreNum, tiling.baseM, tiling.baseN, tiling.baseK, tiling.skSingleCoreK,
                            tiling.kL1, static_cast<uint8_t>(tiling.mmadParam > 0 ? 1 : 0),
                            static_cast<uint32_t>(tiling.l2CacheDisable), tiling.aswWindowLen}};
    // epilogue params: x3三件套随基类Params下发, windowLen/problemShape等由streamK kernel侧填充
    params.epilogueParams.cGmAddr = yGM;
    params.epilogueParams.workspaceGmAddr = workspaceGM;
    params.epilogueParams.x3GmAddr = x3GM;
    params.epilogueParams.x3BatchBroadcast = false;
    params.epilogueParams.x3M = tiling.m;

    MatmulKernel kernel;
    kernel(params);
}
} // namespace FusedMatMulBlaze
// ------------------------- MM add/mul Blaze组装结束 -------------------------
#endif
template <int8_t API_LEVEL, int8_t TRANS_MODEL, int8_t BATCH_ITER_MODEL, int8_t MODEL, int8_t FULL_LOAD,
          int8_t L0C2OUT_MODEL, int8_t OPTYPE, int8_t INNER_PRECISE>
__global__ __aicore__ void fused_mat_mul(GM_ADDR x1GM, GM_ADDR x2GM, GM_ADDR biasGM, GM_ADDR x3GM, GM_ADDR yGM,
                                         GM_ADDR workspaceGM, GM_ADDR tilingGM)
{
    AscendC::InitSocState();
    __gm__ uint8_t* user = AscendC::GetUserWorkspace(workspaceGM);

    constexpr bool aTran = (TRANS_MODEL == 1 || TRANS_MODEL == 3);
    constexpr bool bTran = (TRANS_MODEL == 2 || TRANS_MODEL == 3);
    using aLayout = std::conditional_t<aTran, layout::ColumnMajor, layout::RowMajor>;
    using bLayout = std::conditional_t<bTran, layout::ColumnMajor, layout::RowMajor>;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    REGISTER_TILING_DEFAULT(FusedMatMulTilingData);
    if constexpr (API_LEVEL == MAT_MUL_TENSOR_LEVEL) {
        static_assert(OPTYPE == F_OPTYPE_SCALE_ADD || OPTYPE == F_OPTYPE_ADD || OPTYPE == F_OPTYPE_MUL,
                      "Tensor API only supports scale_add/add/mul");
        if constexpr (OPTYPE == F_OPTYPE_SCALE_ADD) {
            GET_TILING_DATA_WITH_STRUCT(FusedMatMulTilingData, tilingData, tilingGM);
            FusedMatMulAdvanced::FusedMatMulWithScaleAddAswBasicKernel<DTYPE_X1>(x1GM, x2GM, x3GM, yGM, workspaceGM,
                                                                                 tilingData);
        } else if constexpr (MODEL == MAT_MUL_K_EQUAL_ZERO) {
            // MM K=0 add/mul: 复用主线copy_x3/clear_output(纯AIV拷贝/清零, 与Tensor/Basic API形态无关)
            if constexpr (OPTYPE == F_OPTYPE_ADD) {
                FusedMatMulKEqZeroAdd<BATCH_ITER_MODEL>(x3GM, yGM, tilingGM);
            } else {
                FusedMatMulKEqZeroMul<BATCH_ITER_MODEL>(biasGM, yGM, tilingGM);
            }
        } else if constexpr (MODEL == MAT_MUL_STREAM_K) {
            // MM streamk add/mul Blaze path: 复用 kernel_matmul_streamk.h + BlockEpilogueFmmAddMul.
            GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
            FusedMatMulBlaze::FusedMatMulAddMulStreamKKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aTran, bTran,
                                                             OPTYPE, INNER_PRECISE, L0C2OUT_MODEL>(
                x1GM, x2GM, biasGM, x3GM, yGM, workspaceGM, tilingData);
        } else {
            // MM add/mul Blaze basic路径: 编译期按FULL_LOAD/L0C2OUT直选模板(参考PR12394分发风格),
            // fullLoad/l0C2Out来自tiling key对应字段(与tiling路由的SetFullLoad/SetL0C2Out一致).
            GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
            if constexpr (FULL_LOAD == MAT_MUL_A_FULL_LOAD) {
                // A全载: CMCT仅有OTF模式(无1V2)
                FusedMatMulBlaze::FusedMatMulAddMulKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aTran, bTran, OPTYPE,
                                                          INNER_PRECISE, MAT_MUL_ON_THE_FLY, MAT_MUL_A_FULL_LOAD>(
                    x1GM, x2GM, biasGM, x3GM, yGM, workspaceGM, tilingData);
            } else if constexpr (FULL_LOAD == MAT_MUL_B_FULL_LOAD) {
                if constexpr (L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
                    FusedMatMulBlaze::FusedMatMulAddMulKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aTran, bTran,
                                                              OPTYPE, INNER_PRECISE, MAT_MUL_1V2_ND_ALIG_FIXPIPE,
                                                              MAT_MUL_B_FULL_LOAD>(x1GM, x2GM, biasGM, x3GM, yGM,
                                                                                   workspaceGM, tilingData);
                } else {
                    FusedMatMulBlaze::FusedMatMulAddMulKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aTran, bTran,
                                                              OPTYPE, INNER_PRECISE, MAT_MUL_ON_THE_FLY,
                                                              MAT_MUL_B_FULL_LOAD>(x1GM, x2GM, biasGM, x3GM, yGM,
                                                                                   workspaceGM, tilingData);
                }
            } else {
                if constexpr (L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
                    FusedMatMulBlaze::FusedMatMulAddMulKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aTran, bTran,
                                                              OPTYPE, INNER_PRECISE, MAT_MUL_1V2_ND_ALIG_FIXPIPE,
                                                              MAT_MUL_NO_FULL_LOAD>(x1GM, x2GM, biasGM, x3GM, yGM,
                                                                                    workspaceGM, tilingData);
                } else {
                    FusedMatMulBlaze::FusedMatMulAddMulKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aTran, bTran,
                                                              OPTYPE, INNER_PRECISE, MAT_MUL_ON_THE_FLY,
                                                              MAT_MUL_NO_FULL_LOAD>(x1GM, x2GM, biasGM, x3GM, yGM,
                                                                                    workspaceGM, tilingData);
                }
            }
        }
    } else if constexpr (OPTYPE == F_OPTYPE_SIGMOID) {
        static_assert(API_LEVEL == MAT_MUL_BASIC_LEVEL && MODEL == MAT_MUL_BASIC && FULL_LOAD == MAT_MUL_NO_FULL_LOAD &&
                          L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE,
                      "Sigmoid only supports the Blaze Basic Fixpipe template");
        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
        FusedMatMulAdvanced::FusedMatMulSigmoidAswBasicKernel<DTYPE_X1, DTYPE_BIAS, aTran, bTran>(
            x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData);
    } else if constexpr (API_LEVEL == MAT_MUL_BASIC_LEVEL) { // 基础API
        if constexpr (OPTYPE == F_OPTYPE_NONE) {             // opType=empty
            if constexpr (BATCH_ITER_MODEL == MAT_MUL_MERGE_BATCH) {
                if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                    GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3MergeBatchBasicTilingData, tilingData, tilingGM);
                    BatchMatMulActMergeBatchKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                                   layout::RowMajor, F_OPTYPE_NONE>(x1GM, x2GM, biasGM, yGM,
                                                                                    workspaceGM, tilingData);
                } else {
                    static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                }
            } else if constexpr (BATCH_ITER_MODEL == MAT_MUL_ITER_BATCH_SINGLE_BIAS) {
                if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                    GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3IterBatchBasicTilingData, tilingData, tilingGM);
                    BatchMatMulActIterBatchKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                                  layout::RowMajor>(x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData);
                } else if constexpr (L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
                    GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3IterBatchBasicTilingData, tilingData, tilingGM);
                    BatchMatMulActIterBatchKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                                  layout::RowMajor, MatMulL0C2Out::ND_FIXPIPE_1_2>(
                        x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData);
                } else {
                    static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                }
            } else if constexpr (BATCH_ITER_MODEL == MAT_MUL_FOR_FUSED_BATCH && MODEL == MAT_MUL_BASIC) {
                if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                    if constexpr (FULL_LOAD == MAT_MUL_NO_FULL_LOAD) {
                        GET_TILING_DATA_WITH_STRUCT(FusedMatMulTilingData, tilingData, tilingGM);
                        const auto& batchTilingData = tilingData.matMulTilingData;
                        MatmulV3Advanced::MatMulActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                                          layout::RowMajor, MAT_MUL_NO_FULL_LOAD, OP_TYPE_EMPTY>(
                            x1GM, x2GM, biasGM, yGM, workspaceGM, batchTilingData.matMulTilingData,
                            batchTilingData.batchDimAll);
                    } else if constexpr (FULL_LOAD == MAT_MUL_A_FULL_LOAD) {
                        GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                                          layout::RowMajor, A_FULL_LOAD_MODE, OP_TYPE_EMPTY>(
                            x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData.matMulTilingData, tilingData.batchDimAll);
                    } else if constexpr (FULL_LOAD == MAT_MUL_B_FULL_LOAD) {
                        GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                                          layout::RowMajor, B_FULL_LOAD_MODE, OP_TYPE_EMPTY>(
                            x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData.matMulTilingData, tilingData.batchDimAll);
                    } else {
                        static_assert(AscendC::Std::always_false_v<decltype(FULL_LOAD)>, "not support yet");
                    }
                } else {
                    static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                }
            } else if constexpr (MODEL == MAT_MUL_BASIC) {
                if constexpr (FULL_LOAD == MAT_MUL_NO_FULL_LOAD) {
                    if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                                          layout::RowMajor, MAT_MUL_NO_FULL_LOAD, OP_TYPE_EMPTY>(
                            x1GM, x2GM, biasGM, yGM, nullptr, tilingData);
                    } else if constexpr (L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulFixpipeOptiActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout,
                                                                     bLayout, layout::RowMajor, MAT_MUL_NO_FULL_LOAD,
                                                                     OP_TYPE_EMPTY>(x1GM, x2GM, biasGM, yGM,
                                                                                    workspaceGM, tilingData);
                    } else {
                        static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                    }
                } else if constexpr (FULL_LOAD == MAT_MUL_A_FULL_LOAD) {
                    if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                                          layout::RowMajor, A_FULL_LOAD_MODE, OP_TYPE_EMPTY>(
                            x1GM, x2GM, biasGM, yGM, nullptr, tilingData);
                    } else {
                        static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                    }
                } else if constexpr (FULL_LOAD == MAT_MUL_B_FULL_LOAD) {
                    if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                                          layout::RowMajor, B_FULL_LOAD_MODE, OP_TYPE_EMPTY>(
                            x1GM, x2GM, biasGM, yGM, nullptr, tilingData);
                    } else if constexpr (L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulFixpipeOptiActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout,
                                                                     bLayout, layout::RowMajor, B_FULL_LOAD_MODE,
                                                                     OP_TYPE_EMPTY>(x1GM, x2GM, biasGM, yGM,
                                                                                    workspaceGM, tilingData);
                    } else {
                        static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                    }
                } else {
                    static_assert(AscendC::Std::always_false_v<decltype(FULL_LOAD)>, "not support yet");
                }
            } else if constexpr (MODEL == MAT_MUL_STREAM_K) {
                if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                    if constexpr (BATCH_ITER_MODEL == MAT_MUL_FOR_FUSED_BATCH) {
                        GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3BasicTilingData, tilingData, tilingGM);
                        MatMulStreamKActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                               layout::RowMajor, MatMulL0C2Out::ON_THE_FLY, OP_TYPE_EMPTY>(
                            x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData.matMulTilingData, tilingData.batchDimAll);
                    } else {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatMulStreamKActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                               layout::RowMajor, MatMulL0C2Out::ON_THE_FLY, OP_TYPE_EMPTY>(
                            x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData);
                    }
                } else if constexpr (L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
                    if constexpr (BATCH_ITER_MODEL == MAT_MUL_FOR_FUSED_BATCH) {
                        GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3BasicTilingData, tilingData, tilingGM);
                        MatMulStreamKActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                               layout::RowMajor, MatMulL0C2Out::ND_FIXPIPE_1_2, OP_TYPE_EMPTY>(
                            x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData.matMulTilingData, tilingData.batchDimAll);
                    } else {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatMulStreamKActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                               layout::RowMajor, MatMulL0C2Out::ND_FIXPIPE_1_2, OP_TYPE_EMPTY>(
                            x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData);
                    }
                } else {
                    static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                }
            } else {
                static_assert(AscendC::Std::always_false_v<decltype(MODEL)>, "not support yet");
            }
        } else if constexpr (OPTYPE == F_OPTYPE_16CAST32) { // 新增opType=16cast32场景 kernel同opType=empty
            if constexpr (MODEL == MAT_MUL_BASIC) {
                if constexpr (FULL_LOAD == MAT_MUL_NO_FULL_LOAD) {
                    if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                                          layout::RowMajor, MAT_MUL_NO_FULL_LOAD, OP_TYPE_EMPTY>(
                            x1GM, x2GM, biasGM, yGM, nullptr, tilingData);
                    } else if constexpr (L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulFixpipeOptiActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout,
                                                                     bLayout, layout::RowMajor, MAT_MUL_NO_FULL_LOAD,
                                                                     OP_TYPE_EMPTY>(x1GM, x2GM, biasGM, yGM,
                                                                                    workspaceGM, tilingData);
                    } else {
                        static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                    }
                } else if constexpr (FULL_LOAD == MAT_MUL_A_FULL_LOAD) {
                    // 仅支持 on the fly
                    if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                                          layout::RowMajor, A_FULL_LOAD_MODE, OP_TYPE_EMPTY>(
                            x1GM, x2GM, biasGM, yGM, nullptr, tilingData);
                    } else {
                        static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                    }
                } else if constexpr (FULL_LOAD == MAT_MUL_B_FULL_LOAD) {
                    if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                                          layout::RowMajor, B_FULL_LOAD_MODE, OP_TYPE_EMPTY>(
                            x1GM, x2GM, biasGM, yGM, nullptr, tilingData);
                    } else if constexpr (L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulFixpipeOptiActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout,
                                                                     bLayout, layout::RowMajor, B_FULL_LOAD_MODE,
                                                                     OP_TYPE_EMPTY>(x1GM, x2GM, biasGM, yGM,
                                                                                    workspaceGM, tilingData);
                    } else {
                        static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                    }
                } else {
                    static_assert(AscendC::Std::always_false_v<decltype(FULL_LOAD)>, "not support yet");
                }
            } else if constexpr (MODEL == MAT_MUL_STREAM_K) {
                if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                    GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                    MatMulStreamKActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                                           MatMulL0C2Out::ON_THE_FLY, OP_TYPE_EMPTY>(x1GM, x2GM, biasGM, yGM,
                                                                                     workspaceGM, tilingData);
                } else if constexpr (L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
                    GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                    MatMulStreamKActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                                           MatMulL0C2Out::ND_FIXPIPE_1_2, OP_TYPE_EMPTY>(x1GM, x2GM, biasGM, yGM,
                                                                                         workspaceGM, tilingData);
                } else {
                    static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                }
            } else {
                static_assert(AscendC::Std::always_false_v<decltype(MODEL)>, "not support yet");
            }
        } else if constexpr (OPTYPE == F_OPTYPE_RELU) { // Relu
            if constexpr (BATCH_ITER_MODEL == MAT_MUL_MERGE_BATCH) {
                if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                    GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3MergeBatchBasicTilingData, tilingData, tilingGM);
                    BatchMatMulActMergeBatchKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                                   layout::RowMajor, F_OPTYPE_RELU>(x1GM, x2GM, biasGM, yGM,
                                                                                    workspaceGM, tilingData);
                } else {
                    static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                }
            } else if constexpr (BATCH_ITER_MODEL == MAT_MUL_ITER_BATCH_SINGLE_BIAS) {
                if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                    GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3IterBatchBasicTilingData, tilingData, tilingGM);
                    BatchMatMulActIterBatchKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                                  layout::RowMajor, MatMulL0C2Out::ON_THE_FLY, F_OPTYPE_RELU>(
                        x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData);
                } else if constexpr (L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
                    GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3IterBatchBasicTilingData, tilingData, tilingGM);
                    BatchMatMulActIterBatchKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                                  layout::RowMajor, MatMulL0C2Out::ND_FIXPIPE_1_2, F_OPTYPE_RELU>(
                        x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData);
                } else {
                    static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                }
            } else if constexpr (BATCH_ITER_MODEL == MAT_MUL_FOR_FUSED_BATCH && MODEL == MAT_MUL_BASIC) {
                if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                    if constexpr (FULL_LOAD == MAT_MUL_NO_FULL_LOAD) {
                        GET_TILING_DATA_WITH_STRUCT(FusedMatMulTilingData, tilingData, tilingGM);
                        const auto& batchTilingData = tilingData.matMulTilingData;
                        MatmulV3Advanced::MatMulActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                                          layout::RowMajor, MAT_MUL_NO_FULL_LOAD, OP_TYPE_RELU>(
                            x1GM, x2GM, biasGM, yGM, workspaceGM, batchTilingData.matMulTilingData,
                            batchTilingData.batchDimAll);
                    } else if constexpr (FULL_LOAD == MAT_MUL_A_FULL_LOAD) {
                        GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                                          layout::RowMajor, A_FULL_LOAD_MODE, OP_TYPE_RELU>(
                            x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData.matMulTilingData, tilingData.batchDimAll);
                    } else if constexpr (FULL_LOAD == MAT_MUL_B_FULL_LOAD) {
                        GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                                          layout::RowMajor, B_FULL_LOAD_MODE, OP_TYPE_RELU>(
                            x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData.matMulTilingData, tilingData.batchDimAll);
                    } else {
                        static_assert(AscendC::Std::always_false_v<decltype(FULL_LOAD)>, "not support yet");
                    }
                } else {
                    static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                }
            } else if constexpr (MODEL == MAT_MUL_BASIC) {
                if constexpr (FULL_LOAD == MAT_MUL_NO_FULL_LOAD) {
                    if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                                          layout::RowMajor, MAT_MUL_NO_FULL_LOAD, OP_TYPE_RELU>(
                            x1GM, x2GM, biasGM, yGM, nullptr, tilingData);
                    } else if constexpr (L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulFixpipeOptiActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout,
                                                                     bLayout, layout::RowMajor, MAT_MUL_NO_FULL_LOAD,
                                                                     OP_TYPE_RELU>(x1GM, x2GM, biasGM, yGM, workspaceGM,
                                                                                   tilingData);
                    } else {
                        static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                    }
                } else if constexpr (FULL_LOAD == MAT_MUL_A_FULL_LOAD) {
                    // 仅支持 on the fly
                    if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                                          layout::RowMajor, A_FULL_LOAD_MODE, OP_TYPE_RELU>(
                            x1GM, x2GM, biasGM, yGM, nullptr, tilingData);
                    } else {
                        static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                    }
                } else if constexpr (FULL_LOAD == MAT_MUL_B_FULL_LOAD) {
                    if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                                          layout::RowMajor, B_FULL_LOAD_MODE, OP_TYPE_RELU>(
                            x1GM, x2GM, biasGM, yGM, nullptr, tilingData);
                    } else if constexpr (L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulFixpipeOptiActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout,
                                                                     bLayout, layout::RowMajor, B_FULL_LOAD_MODE,
                                                                     OP_TYPE_RELU>(x1GM, x2GM, biasGM, yGM, workspaceGM,
                                                                                   tilingData);
                    } else {
                        static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                    }
                } else {
                    static_assert(AscendC::Std::always_false_v<decltype(FULL_LOAD)>, "not support yet");
                }
            } else if constexpr (MODEL == MAT_MUL_STREAM_K) {
                if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                    if constexpr (BATCH_ITER_MODEL == MAT_MUL_FOR_FUSED_BATCH) {
                        GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3BasicTilingData, tilingData, tilingGM);
                        MatMulStreamKActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                               layout::RowMajor, MatMulL0C2Out::ON_THE_FLY, OP_TYPE_RELU>(
                            x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData.matMulTilingData, tilingData.batchDimAll);
                    } else {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatMulStreamKActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                               layout::RowMajor, MatMulL0C2Out::ON_THE_FLY, OP_TYPE_RELU>(
                            x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData);
                    }
                } else if constexpr (L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
                    if constexpr (BATCH_ITER_MODEL == MAT_MUL_FOR_FUSED_BATCH) {
                        GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3BasicTilingData, tilingData, tilingGM);
                        MatMulStreamKActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                               layout::RowMajor, MatMulL0C2Out::ND_FIXPIPE_1_2, OP_TYPE_RELU>(
                            x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData.matMulTilingData, tilingData.batchDimAll);
                    } else {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatMulStreamKActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                               layout::RowMajor, MatMulL0C2Out::ND_FIXPIPE_1_2, OP_TYPE_RELU>(
                            x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData);
                    }
                } else {
                    static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                }
            } else {
                static_assert(AscendC::Std::always_false_v<decltype(MODEL)>, "not support yet");
            }
        } else if constexpr (OPTYPE == F_OPTYPE_GELU_ERF || OPTYPE == F_OPTYPE_GELU_TANH) { // Gelu
            if constexpr (MODEL == MAT_MUL_BASIC && FULL_LOAD == MAT_MUL_NO_FULL_LOAD &&
                          L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                // Basic fallback for GELU.
                GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                if constexpr (OPTYPE == F_OPTYPE_GELU_ERF) {
                    MatmulV3Advanced::MatMulGeluMixWithoutQueActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout,
                                                                       bLayout, layout::RowMajorAlign,
                                                                       OP_TYPE_GELU_ERF>(x1GM, x2GM, biasGM, yGM, user,
                                                                                         tilingData);
                } else {
                    MatmulV3Advanced::MatMulGeluMixWithoutQueActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout,
                                                                       bLayout, layout::RowMajorAlign,
                                                                       OP_TYPE_GELU_TANH>(x1GM, x2GM, biasGM, yGM, user,
                                                                                          tilingData);
                }
            } else if constexpr (MODEL == MAT_MUL_STREAM_K && FULL_LOAD == MAT_MUL_NO_FULL_LOAD) {
                GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                    MatMulStreamKActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                                           MatMulL0C2Out::ON_THE_FLY, OPTYPE>(x1GM, x2GM, biasGM, yGM, workspaceGM,
                                                                              tilingData);
                } else if constexpr (L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
                    MatMulStreamKActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                                           MatMulL0C2Out::ND_FIXPIPE_1_2, OPTYPE>(x1GM, x2GM, biasGM, yGM, workspaceGM,
                                                                                  tilingData);
                } else {
                    static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                }
            } else {
                static_assert(AscendC::Std::always_false_v<decltype(MODEL)>, "not support yet");
            }
        } else if constexpr (OPTYPE == F_OPTYPE_ADD) { // Add
            if constexpr (MODEL == MAT_MUL_K_EQUAL_ZERO && FULL_LOAD == MAT_MUL_NO_FULL_LOAD &&
                          L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                FusedMatMulKEqZeroAdd<BATCH_ITER_MODEL>(x3GM, yGM, tilingGM);
            } else if constexpr (BATCH_ITER_MODEL == MAT_MUL_ITER_BATCH_SINGLE_BIAS) {
                if constexpr (L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
                    GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3IterBatchBasicTilingData, tilingData, tilingGM);
                    BatchMatMulActIterBatchKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                                  layout::RowMajor, MatMulL0C2Out::ND_FIXPIPE_1_2, F_OPTYPE_ADD,
                                                  INNER_PRECISE>(x1GM, x2GM, biasGM, yGM, x3GM, tilingData);
                } else {
                    static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                }
            } else if constexpr (BATCH_ITER_MODEL == MAT_MUL_MERGE_BATCH) {
                if constexpr (L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
                    GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3MergeBatchBasicTilingData, tilingData, tilingGM);
                    BatchMatMulActMergeBatchKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                                   layout::RowMajor, F_OPTYPE_ADD, MERGE_BATCH_FIXPIPE_1V2,
                                                   INNER_PRECISE>(x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData,
                                                                  x3GM);
                } else {
                    static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                }
            } else if constexpr (MODEL == MAT_MUL_BASIC) {
                if constexpr (BATCH_ITER_MODEL == MAT_MUL_FOR_FUSED_BATCH) {
                    FusedBatchBasicAddMulMatMul<FULL_LOAD, L0C2OUT_MODEL, OP_TYPE_ADD, INNER_PRECISE, aLayout, bLayout>(
                        x1GM, x2GM, biasGM, x3GM, yGM, tilingGM);
                } else if constexpr (FULL_LOAD == MAT_MUL_NO_FULL_LOAD) {
                    if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY || L0C2OUT_MODEL == MAT_MUL_1V1_ND_ALIG_FIXPIPE) {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulMixWithoutQueActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout,
                                                                       bLayout, layout::RowMajor, MAT_MUL_NO_FULL_LOAD,
                                                                       OP_TYPE_ADD, INNER_PRECISE>(
                            x1GM, x2GM, biasGM, yGM, x3GM, tilingData);
                    } else if constexpr (L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulFixpipeOptiActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout,
                                                                     bLayout, layout::RowMajor, MAT_MUL_NO_FULL_LOAD,
                                                                     OP_TYPE_ADD>(x1GM, x2GM, biasGM, yGM, workspaceGM,
                                                                                  tilingData, 0, x3GM);
                    } else {
                        static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                    }
                } else if constexpr (FULL_LOAD == MAT_MUL_A_FULL_LOAD) {
                    if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulMixWithoutQueActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout,
                                                                       bLayout, layout::RowMajor, A_FULL_LOAD_MODE,
                                                                       OP_TYPE_ADD, INNER_PRECISE>(
                            x1GM, x2GM, biasGM, yGM, x3GM, tilingData);
                    } else {
                        static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                    }
                } else if constexpr (FULL_LOAD == MAT_MUL_B_FULL_LOAD) {
                    if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulMixWithoutQueActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout,
                                                                       bLayout, layout::RowMajor, B_FULL_LOAD_MODE,
                                                                       OP_TYPE_ADD, INNER_PRECISE>(
                            x1GM, x2GM, biasGM, yGM, x3GM, tilingData);
                    } else if constexpr (L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulFixpipeOptiActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout,
                                                                     bLayout, layout::RowMajor, B_FULL_LOAD_MODE,
                                                                     OP_TYPE_ADD>(x1GM, x2GM, biasGM, yGM, workspaceGM,
                                                                                  tilingData, 0, x3GM);
                    } else {
                        static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                    }
                } else {
                    static_assert(AscendC::Std::always_false_v<decltype(FULL_LOAD)>, "not support yet");
                }
            } else if constexpr (MODEL == MAT_MUL_STREAM_K) {
                if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                    if constexpr (BATCH_ITER_MODEL == MAT_MUL_FOR_FUSED_BATCH) {
                        GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3BasicTilingData, tilingData, tilingGM);
                        MatMulStreamKActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                               layout::RowMajor, MatMulL0C2Out::ON_THE_FLY, OP_TYPE_ADD, INNER_PRECISE>(
                            x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData.matMulTilingData, tilingData.batchDimAll,
                            x3GM, tilingData.batchX3);
                    } else {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatMulStreamKActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                               layout::RowMajor, MatMulL0C2Out::ON_THE_FLY, OP_TYPE_ADD, INNER_PRECISE>(
                            x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData, 1, x3GM);
                    }
                } else if constexpr (L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
                    if constexpr (BATCH_ITER_MODEL == MAT_MUL_FOR_FUSED_BATCH) {
                        GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3BasicTilingData, tilingData, tilingGM);
                        MatMulStreamKActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                               layout::RowMajor, MatMulL0C2Out::ND_FIXPIPE_1_2, OP_TYPE_ADD,
                                               INNER_PRECISE>(x1GM, x2GM, biasGM, yGM, workspaceGM,
                                                              tilingData.matMulTilingData, tilingData.batchDimAll, x3GM,
                                                              tilingData.batchX3);
                    } else {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatMulStreamKActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                               layout::RowMajor, MatMulL0C2Out::ND_FIXPIPE_1_2, OP_TYPE_ADD,
                                               INNER_PRECISE>(x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData, 1,
                                                              x3GM);
                    }
                } else {
                    static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                }
            } else { // 不支持非Basic、STREAM_K
                static_assert(AscendC::Std::always_false_v<decltype(MODEL)>, "not support yet");
            }
        } else if constexpr (OPTYPE == F_OPTYPE_MUL) { // Mul
            if constexpr (MODEL == MAT_MUL_K_EQUAL_ZERO && FULL_LOAD == MAT_MUL_NO_FULL_LOAD &&
                          L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                FusedMatMulKEqZeroMul<BATCH_ITER_MODEL>(biasGM, yGM, tilingGM);
            } else if constexpr (BATCH_ITER_MODEL == MAT_MUL_ITER_BATCH_SINGLE_BIAS) {
                if constexpr (L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
                    GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3IterBatchBasicTilingData, tilingData, tilingGM);
                    BatchMatMulActIterBatchKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                                  layout::RowMajor, MatMulL0C2Out::ND_FIXPIPE_1_2, F_OPTYPE_MUL,
                                                  INNER_PRECISE>(x1GM, x2GM, biasGM, yGM, x3GM, tilingData);
                } else {
                    static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                }
            } else if constexpr (BATCH_ITER_MODEL == MAT_MUL_MERGE_BATCH) {
                if constexpr (L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
                    GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3MergeBatchBasicTilingData, tilingData, tilingGM);
                    BatchMatMulActMergeBatchKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                                   layout::RowMajor, F_OPTYPE_MUL, MERGE_BATCH_FIXPIPE_1V2,
                                                   INNER_PRECISE>(x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData,
                                                                  x3GM);
                } else {
                    static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                }
            } else if constexpr (MODEL == MAT_MUL_BASIC) {
                if constexpr (BATCH_ITER_MODEL == MAT_MUL_FOR_FUSED_BATCH) {
                    FusedBatchBasicAddMulMatMul<FULL_LOAD, L0C2OUT_MODEL, OP_TYPE_MUL, INNER_PRECISE, aLayout, bLayout>(
                        x1GM, x2GM, biasGM, x3GM, yGM, tilingGM);
                } else if constexpr (FULL_LOAD == MAT_MUL_NO_FULL_LOAD) {
                    if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY || L0C2OUT_MODEL == MAT_MUL_1V1_ND_ALIG_FIXPIPE) {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulMixWithoutQueActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout,
                                                                       bLayout, layout::RowMajor, MAT_MUL_NO_FULL_LOAD,
                                                                       OP_TYPE_MUL, INNER_PRECISE>(
                            x1GM, x2GM, biasGM, yGM, x3GM, tilingData);
                    } else if constexpr (L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulFixpipeOptiActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout,
                                                                     bLayout, layout::RowMajor, MAT_MUL_NO_FULL_LOAD,
                                                                     OP_TYPE_MUL>(x1GM, x2GM, biasGM, yGM, workspaceGM,
                                                                                  tilingData, 0, x3GM);
                    } else {
                        static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                    }
                } else if constexpr (FULL_LOAD == MAT_MUL_A_FULL_LOAD) {
                    if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulMixWithoutQueActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout,
                                                                       bLayout, layout::RowMajor, A_FULL_LOAD_MODE,
                                                                       OP_TYPE_MUL, INNER_PRECISE>(
                            x1GM, x2GM, biasGM, yGM, x3GM, tilingData);
                    } else {
                        static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                    }
                } else if constexpr (FULL_LOAD == MAT_MUL_B_FULL_LOAD) {
                    if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulMixWithoutQueActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout,
                                                                       bLayout, layout::RowMajor, B_FULL_LOAD_MODE,
                                                                       OP_TYPE_MUL, INNER_PRECISE>(
                            x1GM, x2GM, biasGM, yGM, x3GM, tilingData);
                    } else if constexpr (L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatmulV3Advanced::MatMulFixpipeOptiActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout,
                                                                     bLayout, layout::RowMajor, B_FULL_LOAD_MODE,
                                                                     OP_TYPE_MUL>(x1GM, x2GM, biasGM, yGM, workspaceGM,
                                                                                  tilingData, 0, x3GM);
                    } else {
                        static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                    }
                } else {
                    static_assert(AscendC::Std::always_false_v<decltype(FULL_LOAD)>, "not support yet");
                }
            } else if constexpr (MODEL == MAT_MUL_STREAM_K) {
                if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
                    if constexpr (BATCH_ITER_MODEL == MAT_MUL_FOR_FUSED_BATCH) {
                        GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3BasicTilingData, tilingData, tilingGM);
                        MatMulStreamKActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                               layout::RowMajor, MatMulL0C2Out::ON_THE_FLY, OP_TYPE_MUL, INNER_PRECISE>(
                            x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData.matMulTilingData, tilingData.batchDimAll,
                            x3GM, tilingData.batchX3);
                    } else {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatMulStreamKActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                               layout::RowMajor, MatMulL0C2Out::ON_THE_FLY, OP_TYPE_MUL, INNER_PRECISE>(
                            x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData, 1, x3GM);
                    }
                } else if constexpr (L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
                    if constexpr (BATCH_ITER_MODEL == MAT_MUL_FOR_FUSED_BATCH) {
                        GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3BasicTilingData, tilingData, tilingGM);
                        MatMulStreamKActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                               layout::RowMajor, MatMulL0C2Out::ND_FIXPIPE_1_2, OP_TYPE_MUL,
                                               INNER_PRECISE>(x1GM, x2GM, biasGM, yGM, workspaceGM,
                                                              tilingData.matMulTilingData, tilingData.batchDimAll, x3GM,
                                                              tilingData.batchX3);
                    } else {
                        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
                        MatMulStreamKActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                               layout::RowMajor, MatMulL0C2Out::ND_FIXPIPE_1_2, OP_TYPE_MUL,
                                               INNER_PRECISE>(x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData, 1,
                                                              x3GM);
                    }
                } else {
                    static_assert(AscendC::Std::always_false_v<decltype(L0C2OUT_MODEL)>, "not support yet");
                }
            } else { // 不支持非Basic、STREAM_K
                static_assert(AscendC::Std::always_false_v<decltype(MODEL)>, "not support yet");
            }
        }
    } else { // 高阶API
        if constexpr (MODEL == MAT_MUL_K_EQUAL_ZERO &&
                      (OPTYPE == F_OPTYPE_RELU || OPTYPE == F_OPTYPE_NONE || OPTYPE == F_OPTYPE_GELU_ERF ||
                       OPTYPE == F_OPTYPE_GELU_TANH) &&
                      FULL_LOAD == MAT_MUL_NO_FULL_LOAD && L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
            TPipe pipe;
            GET_TILING_DATA_WITH_STRUCT(MatMulV3KEqZeroBasicTilingData, tilingData, tilingGM);
            MatmulV3Advanced::MatMulInputKEqZeroClearOutput(biasGM, yGM, tilingData);
        }
    }
#endif

#if __FIXED_POINT_ONLY_CUBE_TO_L0C__
    REGISTER_TILING_DEFAULT(BatchMatMulV3TilingData);
    if constexpr (L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY && MODEL == MAT_MUL_BASIC) {
        if constexpr ( // high, aswt, from bmmv3
            API_LEVEL == MAT_MUL_HIGH_LEVEL && FULL_LOAD == MAT_MUL_NO_FULL_LOAD &&
            BATCH_ITER_MODEL == MAT_MUL_FOR_FUSED_BATCH) {
            if constexpr (OPTYPE == F_OPTYPE_QUANT) {
                BMMV3_IMPL_CLASS_COMMON_TRANS(aTran, bTran, BatchMatMulV3Advanced::BatchMatMulAswKernel,
                                              BatchMatMulV3Advanced::BatchMatMulAswBlock, MM_CFG_NO_PRELOAD, true);
            } else if constexpr (OPTYPE == F_OPTYPE_RELU_QUANT) {
                BMMV3_IMPL_CLASS_COMMON_TRANS(aTran, bTran, BatchMatMulV3Advanced::BatchMatMulAswKernel,
                                              BatchMatMulV3Advanced::BatchMatMulAswBlock, MM_CFG_NO_PRELOAD_RELU, true);
            } else {
                BMMV3_IMPL_CLASS_COMMON_TRANS(aTran, bTran, BatchMatMulV3Advanced::BatchMatMulAswKernel,
                                              BatchMatMulV3Advanced::BatchMatMulAswBlock, MM_CFG_NO_PRELOAD_RELU);
            }
        } else if constexpr ( // basic, aswt, from bmmv3
            API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_NO_FULL_LOAD &&
            BATCH_ITER_MODEL == MAT_MUL_FOR_FUSED_BATCH) {
            GET_TILING_DATA_WITH_STRUCT(FusedMatMulTilingData, tilingData, tilingGM);
            const auto& batchTilingData = tilingData.matMulTilingData;
            MatmulV3Advanced::MatMulActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                              layout::RowMajor, MAT_MUL_NO_FULL_LOAD, OPTYPE>(
                x1GM, x2GM, biasGM, yGM, workspaceGM, batchTilingData.matMulTilingData, batchTilingData.batchDimAll,
                x3GM);
        } else if constexpr ( // basic, aswt al1 fullload, from bmmv3
            API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_A_FULL_LOAD &&
            BATCH_ITER_MODEL == MAT_MUL_FOR_FUSED_BATCH) {
            GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3BasicTilingData, tilingData, tilingGM);
            MatmulV3Advanced::MatMulActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                              layout::RowMajor, A_FULL_LOAD_MODE, OPTYPE>(
                x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData.matMulTilingData, tilingData.batchDimAll, x3GM);
        } else if constexpr ( // basic, aswt bl1 fullload, from bmmv3
            API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_B_FULL_LOAD &&
            BATCH_ITER_MODEL == MAT_MUL_FOR_FUSED_BATCH) {
            GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3BasicTilingData, tilingData, tilingGM);
            MatmulV3Advanced::MatMulActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                              layout::RowMajor, B_FULL_LOAD_MODE, OPTYPE>(
                x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData.matMulTilingData, tilingData.batchDimAll, x3GM);
        } else if constexpr ( // basic, iterbatch, from bmmv3
            API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_NO_FULL_LOAD &&
            BATCH_ITER_MODEL == MAT_MUL_ITER_BATCH_SINGLE_BIAS) {
            GET_TILING_DATA_WITH_STRUCT(BatchMatMulV3IterBatchBasicTilingData, tilingData, tilingGM);
            BatchMatMulActIterBatchKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                                          MatMulL0C2Out::ON_THE_FLY, OPTYPE>(x1GM, x2GM, biasGM, yGM, workspaceGM,
                                                                             tilingData, x3GM);
        } else if constexpr ( // basic, aswt, from mmv3
            API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_NO_FULL_LOAD &&
            BATCH_ITER_MODEL == MAT_MUL_FOR_BATCH) {
            GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
            MatmulV3Advanced::MatMulActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                              layout::RowMajor, MAT_MUL_NO_FULL_LOAD, OPTYPE>(
                x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData, 0, x3GM);
        } else if constexpr ( // basic, aswt al1 fullload, from mmv3
            API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_A_FULL_LOAD &&
            BATCH_ITER_MODEL == MAT_MUL_FOR_BATCH) {
            GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
            MatmulV3Advanced::MatMulActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                              layout::RowMajor, A_FULL_LOAD_MODE, OPTYPE>(
                x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData, 0, x3GM);
        } else if constexpr ( // basic, aswt bl1 fullload, from mmv3
            API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_B_FULL_LOAD &&
            BATCH_ITER_MODEL == MAT_MUL_FOR_BATCH) {
            GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
            MatmulV3Advanced::MatMulActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                              layout::RowMajor, B_FULL_LOAD_MODE, OPTYPE>(
                x1GM, x2GM, biasGM, yGM, workspaceGM, tilingData, 0, x3GM);
        }
    }
#endif
}

#endif
