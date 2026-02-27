// /**
//  * Copyright (c) 2025 Huawei Technologies Co., Ltd.
//  * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
//  * CANN Open Software License Agreement Version 2.0 (the "License").
//  * Please refer to the License for details. You may not use this file except in compliance with the License.
//  * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
//  * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
//  * See LICENSE in the root of the software repository for the full text of the License.
//  */

// #ifndef QUANT_BATCH_MATMUL_V3_CATLASS_H
// #define QUANT_BATCH_MATMUL_V3_CATLASS_H

// #include "dynamic/impl/kernel/kernel_utils.h"
// // #include "kernel_utils.h"
// #include "dynamic/include/tiling_params.h"
// // #include "tiling_params.h"
// #include "acl/acl.h"
// #include "catlass/catlass.hpp"
// #include "catlass/arch/arch.hpp"
// #include "catlass/layout/layout.hpp"
// #include "catlass/gemm/block/block_mmad.hpp"
// #include "catlass/gemm/block/block_swizzle.hpp"
// #include "catlass/gemm/kernel/dynamic_common_matmul.hpp"
// #include "catlass/gemm/device/device_gemm.hpp"
// #include "catlass/gemm/dispatch_policy.hpp"
// #include "catlass/gemm/gemm_type.hpp"
// #include "catlass/gemm/kernel/grouped_matmul_slice_m_per_token_dequant_multistage_workspace.hpp"
// #include "catlass/epilogue/block/block_epilogue.hpp"
// #include "catlass/epilogue/dispatch_policy.hpp"
// #include "catlass/epilogue/tile/tile_broadcast_mul.hpp"
// #include "catlass/epilogue/tile/tile_broadcast_one_blk.hpp"
// #include "catlass/epilogue/tile/tile_swizzle.hpp"
// #include "catlass/status.hpp"

// #include "quant_batch_matmul_v3_block.h"
// #include "quant_batch_matmul_v3_update.h"
// #include "quant_batch_matmul_v3_basic_epilogue.h"

// namespace AscendC {

// template <
//     /// Tag indicating architecture
//     class ArchTag,
//     /// GemmType for A matrix operand
//     class AType,
//     /// GemmType type for B matrix operand
//     class BType,
//     /// GemmType type for C matrix operand
//     class CType,
//     /// GemmType type for Bias operand
//     class BiasType = void
// >
// struct TileCopyDynamicOptimized : public Catlass::Gemm::Tile::TileCopy<ArchTag, AType, BType, CType, BiasType> {
//     using CopyGmToL1A = typename Catlass::Gemm::Tile::CopyGmToL1DynamicOptimized<ArchTag, AType>;
//     using CopyGmToL1B = typename Catlass::Gemm::Tile::CopyGmToL1DynamicOptimized<ArchTag, BType>;
// };

// template <TemplateBasicTypeForClass>
// class DynamicQuantBatchMatmulPertokenBasic {
// public:
//     __aicore__ inline DynamicQuantBatchMatmulPertokenBasic() {}
//     __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR bias, GM_ADDR pertokenScale, GM_ADDR y,
//                                 GM_ADDR workSpace, const QuantBatchMatmulV3TilingData *__restrict tilingData)
//     {
//         if ASCEND_IS_AIV {
//             return ;
//         }
//         if ASCEND_IS_AIC {
//             using ArchTag = Catlass::Arch::AtlasA2;
//             Catlass::Arch::Resource<ArchTag> resource;
//             // Get tilingData
//             bool isPerTensor_ = tilingData->params.isPerTensor;
//             uint32_t usedCoreNum_ = tilingData->matmulTiling.usedCoreNum;
//             uint32_t m_ = tilingData->matmulTiling.M;
//             uint32_t n_ = tilingData->matmulTiling.N;
//             uint32_t k_ = tilingData->matmulTiling.Ka;
//             uint32_t baseM_ = tilingData->matmulTiling.baseM;
//             uint32_t baseN_ = tilingData->matmulTiling.baseN;
//             uint32_t baseK_ = tilingData->matmulTiling.baseK;
//             uint32_t hasBias_ = tilingData->matmulTiling.isBias;
//             uint32_t biasDtype_ = tilingData->params.biasDtype;
//             // if (biasDtype_ == DT_INT32 || biasDtype_ == DT_FLOAT) {
//             //     biasDtypeSize_ = sizeof(int32_t);
//             // } else {
//             //     biasDtypeSize_ = sizeof(half);
//             // }
//             uint32_t batch_ = tilingData->params.batchC;
//             uint32_t batchA_ = tilingData->params.batchA;
//             uint32_t batchB_ = tilingData->params.batchB;
//             uint32_t biasThreeDim_ = tilingData->params.biasThreeDim;

//             uint32_t ubCalcM_ = tilingData->params.ubCalcM;
//             uint32_t ubCalcN_ = tilingData->params.ubCalcN;
//             uint32_t ubTmpBuffer_ = tilingData->params.needUbBuffer;

//             uint32_t swizzleOffset = 3;
//             uint32_t swizzleDirection = 0;
            
//             using D_X1 = DTYPE_X1;
//             using D_X2 = DTYPE_X2;
//             using D_SCALE = DTYPE_SCALE;
//             using D_Y = DTYPE_Y;

//             Catlass::GemmCoord problemShape(m_, n_, k_);
//             Catlass::GemmCoord l1TileShape(baseM_, baseN_, baseK_);
//             constexpr bool enableUnitFlag = true;
//             constexpr bool enableShuffleK = true;

//             // constexpr uint32_t TILING_PARAMS_BYTES = 48;
//             // uint8_t tilingParams[TILING_PARAMS_BYTES];
//             // ReadTilingParams(tilingParams, tilingData, TILING_PARAMS_BYTES);
//             // TilingParams* tiling = (TilingParams*)(tilingParams);

//             using ElementA = x1Type;
//             using ElementB = x2Type;
//             using ElementScale = scaleType;
//             using ElementPerTokenScale = float;
//             using ElementC = yType;

//             using LayoutA = Catlass::layout::RowMajor;
//             using LayoutB = Catlass::layout::RowMajor;
//             using LayoutC = Catlass::layout::RowMajor;
//             LayoutA layoutA = LayoutA::template MakeLayout<ElementA>(m_, k_);
//             LayoutB layoutB = LayoutB::template MakeLayout<ElementB>(k_, n_);
//             LayoutC layoutC{m_, n_};

//             constexpr uint32_t ubStages = 2;
//             using EpilogueDispatchPolicy = Catlass::Epilogue::EpilogueAtlasA2PerTokenDequant<ubStages>;
//             using AType = Catlass::Gemm::GemmType<ElementA, LayoutA>;
//             using BType = Catlass::Gemm::GemmType<ElementB, LayoutB>;
//             using CType = Catlass::Gemm::GemmType<ElementC, LayoutC>;

//             using ScaleType = Catlass::Gemm::GemmType<float, Catlass::layout::VectorLayout>;
//             using PerTokenScaleType = Catlass::Gemm::GemmType<float, Catlass::layout::VectorLayout>;
//             using DType = Catlass::Gemm::GemmType<float, Catlass::layout::RowMajor>;

//             using RowBroadcastMulType = Catlass::Gemm::GemmType<float, Catlass::layout::RowMajor>;
//             using BroadcastOneBlkType = Catlass::Gemm::GemmType<float, Catlass::layout::RowMajor>;
//             using OneBlkColumnBroadcastMulType = Catlass::Gemm::GemmType<float, Catlass::layout::RowMajor>;
//             using EpilogueTileShape = Catlass::MatrixShape<32, 256>;

//             // tile level
//             using TileRowBroadcastMul = Catlass::Epilogue::Tile::TileRowBroadcastMul<ArchTag, RowBroadcastMulType, EpilogueTileShape>;
//             using TileBroadcastOneBlk =
//                 Catlass::Epilogue::Tile::TileBroadcastOneBlk<ArchTag, BroadcastOneBlkType, EpilogueTileShape::ROW>;
//             using TileOneBlkColumnBroadcastMul =
//                 Catlass::Epilogue::Tile::TileOneBlkColumnBroadcastMul<ArchTag, OneBlkColumnBroadcastMulType, EpilogueTileShape>;
//             using TileCopy = Catlass::Epilogue::Tile::TileCopy<ArchTag, CType, ScaleType, PerTokenScaleType, DType>;
//             using TileScheduler = Catlass::Epilogue::Tile::EpilogueHorizontalTileSwizzle;

//             // using TileCopy = TileCopyDynamicQuantBatchMatmulPertokenBasic<ArchTag, AType, BType, CType>;
            
//             // block level
//             using DispatchPolicy = Catlass::Gemm::MmadAtlasA2DynamicCommon<enableUnitFlag, enableShuffleK>;
//             // using DispatchPolicy = Catlass::Gemm::MmadAtlasA2DynamicQuantBatchMatmulPertokenBasic<enableUnitFlag, enableShuffleK>;
//             using BlockMmad = Catlass::Gemm::Block::BlockMmad<DispatchPolicy, void, void, AType, BType, CType, void, TileCopy>;
            
//             using BlockEpilogue = Catlass::Epilogue::Block::BlockEpilogue<
//                 EpilogueDispatchPolicy, CType, ScaleType, PerTokenScaleType, DType, TileRowBroadcastMul, TileBroadcastOneBlk,
//                 TileOneBlkColumnBroadcastMul, TileCopy, TileScheduler>;
//             using BlockScheduler = typename Catlass::Gemm::Block::DynamicGemmIdentityBlockSwizzle;
            
//             // kernel level
//             using MatmulKernel = Catlass::Gemm::Kernel::DynamicCommonMatmul<BlockMmad, BlockEpilogue, BlockScheduler>;
//             // using MatmulKernel = Catlass::Gemm::Kernel::DynamicQuantBatchMatmulPertokenBasic<BlockMmad, BlockEpilogue, BlockScheduler>;
//             typename MatmulKernel::Params params{
//                 problemShape, l1TileShape, x1, layoutA, x2, layoutB, y, layoutC, swizzleOffset, swizzleDirection};
//             // call a kernel
//             MatmulKernel matmul;
//             matmul(params, resource);
//         }
//     }
//     __aicore__ inline void Process() 
//     {
//         if ASCEND_IS_AIV {
//             return ;
//         }
//     }
// };

// }  // namespace AscendC

// #endif  // QUANT_BATCH_MATMUL_V3_CATLASS_H