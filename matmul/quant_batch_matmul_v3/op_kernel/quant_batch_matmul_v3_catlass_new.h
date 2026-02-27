// /**
//  * Copyright (c) 2025 Huawei Technologies Co., Ltd.
//  * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
//  * CANN Open Software License Agreement Version 2.0 (the "License").
//  * Please refer to the License for details. You may not use this file except in compliance with the License.
//  * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
//  * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
//  * See LICENSE in the root of the software repository for the full text of the License.
//  */

// #ifndef QUANT_BATCH_MATMUL_V3_CATLASS_NEW_H
// #define QUANT_BATCH_MATMUL_V3_CATLASS_NEW_H

// // #include "kernel_utils.h"
// // #include "tiling_params.h"
// #include "acl/acl.h"
// #include "catlass/catlass.hpp"
// #include "catlass/coord.hpp"
// #include "catlass/gemm_coord.hpp"
// #include "catlass/matrix_coord.hpp"
// #include "catlass/arch/arch.hpp"
// #include "catlass/arch/resource.hpp"
// #include "catlass/arch/cross_core_sync.hpp"
// #include "catlass/epilogue/block/block_epilogue.hpp"
// #include "catlass/epilogue/dispatch_policy.hpp"
// #include "catlass/epilogue/tile/tile_broadcast_mul.hpp"
// #include "catlass/epilogue/tile/tile_broadcast_one_blk.hpp"
// #include "catlass/epilogue/tile/tile_swizzle.hpp"
// #include "catlass/layout/layout.hpp"
// #include "catlass/gemm/block/block_mmad.hpp"
// #include "catlass/gemm/block/block_swizzle.hpp"
// #include "catlass/gemm/kernel/padding_matmul.hpp"
// #include "catlass/gemm/kernel/w8a8_matmul_per_token_per_channel_dequant.hpp"
// #include "catlass/gemm/gemm_type.hpp"


// namespace AscendC {

// using PaddingTag = Catlass::Gemm::Kernel::PaddingTag;

// // template <class ArchTag, class ElementA, class LayoutA, class ElementB, class LayoutB, class ElementC, class LayoutC,
// //     PaddingTag paddingTagA, PaddingTag paddingTagB,  PaddingTag paddingTagC>
// //  CATLASS_GLOBAL void PaddingPerTokenMatmulKernel(uint64_t fftsAddr, __gm__ uint8_t *__restrict__ gmA,
// //     __gm__ uint8_t *__restrict__ gmB, __gm__ uint8_t *__restrict__ gmC, __gm__ uint8_t *__restrict__ gmWQuant, __gm__ uint8_t *__restrict__ gmWA,
// //     __gm__ uint8_t *__restrict__ gmWB, __gm__ uint8_t *__restrict__ gmWC, __gm__ uint8_t *__restrict__ gmScale, __gm__ uint8_t *__restrict__ gmPerTokenScale, __gm__ uint8_t *__restrict__ tilingData, __gm__ uint8_t *__restrict__ ptrDump = nullptr)
// // {
// //     AscendC::SetSyncBaseAddr(fftsAddr);
// //     Catlass::Arch::Resource<ArchTag> resource;

// //     /*
// //     * Load tiling parameters from global memory (tilingData) to local array tilingParams
// //     * 
// //     * tilingData memory layout corresponds to tilingParams as follows:
// //     * --------------------------------------------------------------------------------
// //     * | Offset | Size | Variable         | Type      | Description                   |
// //     * |--------|------|------------------|-----------|-------------------------------|
// //     * | 0-7    | 8    | strideA          | uint64_t  | matrix A stride               |
// //     * | 8-15   | 8    | strideB          | uint64_t  | matrix B stride               |
// //     * | 16-23  | 8    | strideC          | uint64_t  | matrix C stride               |
// //     * | 24-27  | 4    | m                | uint32_t  | matrix M dimension            |
// //     * | 28-31  | 4    | n                | uint32_t  | matrix N dimension            |
// //     * | 32-35  | 4    | k                | uint32_t  | matrix K dimension            |
// //     * | 36-37  | 2    | m1               | uint16_t  | l1 mTile(16-bit to save space)|
// //     * | 38-39  | 2    | n1               | uint16_t  | l1 nTile(16-bit to save space)|
// //     * | 40-41  | 2    | k1               | uint16_t  | l1 kTile(16-bit to save space)|
// //     * | 42-42  | 1    | swizzleOffset    | uint8_t   | swizzle offset                |
// //     * | 43-43  | 1    | swizzleDirection | uint8_t   | swizzle direction             |
// //     * | 44-47  | 4    | (reserved)       | -         | unused                        |
// //     * --------------------------------------------------------------------------------
// //     */

// //     // This kernel only needs to read TILING_PARAMS_BYTES bytes of data.
// //     // constexpr uint32_t TILING_PARAMS_BYTES = 48;
// //     // uint8_t tilingParams[TILING_PARAMS_BYTES];
// //     // ReadTilingParams(tilingParams, tilingData, TILING_PARAMS_BYTES);
// //     // The byte size of the TilingParams structure may exceed TILING_PARAMS_BYTES. 
// //     // Please avoid using pointers to access data beyond TILING_PARAMS_BYTES !!!
// //     // TilingParams* tiling = (TilingParams*)(tilingParams);

// //     // int64_t strideA = static_cast<int64_t>(tiling->strideA);
// //     // int64_t strideB = static_cast<int64_t>(tiling->strideB);
// //     // int64_t strideC = static_cast<int64_t>(tiling->strideC);

// //     // uint32_t m = tiling->m;
// //     // uint32_t n = tiling->n;
// //     // uint32_t k = tiling->k;
// //     uint32_t m = tilingData->matmulTiling.M;
// //     uint32_t n = tilingData->matmulTiling.N;
// //     uint32_t k = tilingData->matmulTiling.Ka;

// //     // uint32_t m1 = static_cast<uint32_t>(tiling->m1);
// //     // uint32_t n1 = static_cast<uint32_t>(tiling->n1);
// //     // uint32_t k1 = static_cast<uint32_t>(tiling->k1);
// //     uint32_t m1 = tilingData->matmulTiling.baseM;
// //     uint32_t n1 = tilingData->matmulTiling.baseN;
// //     uint32_t k1 = tilingData->matmulTiling.baseK;

// //     // uint32_t swizzleOffset = static_cast<uint32_t>(tiling->swizzleOffset);
// //     // uint32_t swizzleDirection = static_cast<uint32_t>(tiling->swizzleDirection);
// //     uint32_t swizzleOffset = 3;
// //     uint32_t swizzleDirection = 0;

// //     Catlass::GemmCoord problemShape(m, n, k);
// //     LayoutA layoutA{m, k, strideA};
// //     LayoutB layoutB{k, n, strideB};
// //     LayoutC layoutC{m, n, strideC};

// //     // using PaddingBuilderA = Catlass::Gemm::Kernel::PaddingBuilder<paddingTagA, ArchTag, ElementA, LayoutA>;
// //     // using PaddingBuilderB = Catlass::Gemm::Kernel::PaddingBuilder<paddingTagB, ArchTag, ElementB, LayoutB>;
// //     // using RemovePaddingBuilderC = Catlass::Gemm::Kernel::PaddingBuilder<paddingTagC, ArchTag, ElementC, LayoutC>;
// //     // using PaddingA = typename PaddingBuilderA::Padding;
// //     // using PaddingB = typename PaddingBuilderB::Padding;
// //     // using RemovePaddingC = typename RemovePaddingBuilderC::Padding;

// //     using AType = Catlass::Gemm::GemmType<ElementA, LayoutA>;
// //     using BType = Catlass::Gemm::GemmType<ElementB, LayoutB>;
// //     using MatMulType = Catlass::Gemm::GemmType<int32_t, Catlass::layout::RowMajor>;
// //     using CType = Catlass::Gemm::GemmType<ElementC, LayoutC>;

// //     using LayoutScale = Catlass::layout::VectorLayout;
// //     using LayoutPerTokenScale = Catlass::layout::VectorLayout;

// //     // --------- Epilogue
// //     constexpr uint32_t ubStages = 2;
// //     using EpilogueDispatchPolicy = Catlass::Epilogue::EpilogueAtlasA2PerTokenDequant<ubStages>;
// //     using ScaleType = Catlass::Gemm::GemmType<float, LayoutScale>;
// //     using PerTokenScaleType = Catlass::Gemm::GemmType<float, LayoutPerTokenScale>;
// //     using RowBroadcastMulType = Catlass::Gemm::GemmType<float, Catlass::layout::RowMajor>;
// //     using BroadcastOneBlkType = Catlass::Gemm::GemmType<float, Catlass::layout::RowMajor>;
// //     using OneBlkColumnBroadcastMulType = Catlass::Gemm::GemmType<float, Catlass::layout::RowMajor>;
// //     using EpilogueTileShape = Catlass::MatrixShape<32, 256>;
// //     using TileRowBroadcastMul = Catlass::Epilogue::Tile::TileRowBroadcastMul<ArchTag, RowBroadcastMulType, EpilogueTileShape>;
// //     using TileBroadcastOneBlk =
// //         Catlass::Epilogue::Tile::TileBroadcastOneBlk<ArchTag, BroadcastOneBlkType, EpilogueTileShape::ROW>;
// //     using TileOneBlkColumnBroadcastMul =
// //         Catlass::Epilogue::Tile::TileOneBlkColumnBroadcastMul<ArchTag, OneBlkColumnBroadcastMulType, EpilogueTileShape>;
// //     using TileCopy = Catlass::Epilogue::Tile::TileCopy<ArchTag, MatMulType, ScaleType, PerTokenScaleType, CType>;
// //     using TileScheduler = Catlass::Epilogue::Tile::EpilogueHorizontalTileSwizzle;

// //     using BlockEpilogue = Catlass::Epilogue::Block::BlockEpilogue<
// //         EpilogueDispatchPolicy, MatMulType, ScaleType, PerTokenScaleType, CType, TileRowBroadcastMul, TileBroadcastOneBlk,
// //         TileOneBlkColumnBroadcastMul, TileCopy, TileScheduler>;
    
// //     // --------- Epilogue
    
// //     // --------- BlockScheduler
// //     using BlockScheduler = typename Catlass::Gemm::Block::DynamicGemmIdentityBlockSwizzle;
// //     // --------- BlockScheduler
    
// //     // --------- BlockMmad
// //     using L1TileShape = Catlass::GemmShape<128, 256, 256>;
// //     using L0TileShape = Catlass::GemmShape<128, 256, 64>;
// //     constexpr uint32_t workspaceStages = 2;
// //     constexpr uint32_t preloadStages = 1;
// //     constexpr uint32_t l1Stages = 2;
// //     constexpr uint32_t l0AStages = 2;
// //     constexpr uint32_t l0BStages = 2;
// //     constexpr uint32_t l0CStages = 1;
// //     constexpr bool enableUnitFlag = false;
// //     constexpr bool enableShuffleK = true;
// //     using DispatchPolicy = Catlass::Gemm::MmadAtlasA2PreloadAsyncWithCallback<
// //         preloadStages, l1Stages, l0AStages, l0BStages, l0CStages, enableUnitFlag, enableShuffleK>;
    
// //     using BlockMmad = Catlass::Gemm::Block::BlockMmad<DispatchPolicy, L1TileShape, L0TileShape, AType, BType, MatMulType>;
// //     // --------- BlockMmad

// //     // --------- Kernel
// //     using ElementScale = float;
// //     using ElementPerTokenScale = float;

// //     LayoutScale layoutScale{n};
// //     LayoutPerTokenScale layoutPerTokenScale{m};
    
// //     using MatmulKernel = Catlass::Gemm::Kernel::W8A8MatmulPerTokenPerChannelDequant<
// //         BlockMmad, BlockEpilogue, BlockScheduler, workspaceStages, ElementScale, LayoutScale>;
// //     typename MatmulKernel::Params params{
// //         problemShape, 
// //         gmA, layoutA, 
// //         gmB, layoutB,  
// //         gmScale, layoutScale, 
// //         gmPerTokenScale, layoutPerTokenScale, 
// //         gmC, layoutC, 
// //         gmWQuant,
// //         ptrDump};
// //     // call a kernel
// //     MatmulKernel matmul;
// //     // --------- Kernel
// //     matmul(params, resource);
// // }

// // template <class ArchTag, class ElementA, class LayoutA, class ElementB, class LayoutB, class ElementC, class LayoutC,
// //     PaddingTag paddingTagA, PaddingTag paddingTagB,  PaddingTag paddingTagC>
// // void LaunchPaddingPerTokenMatmulKernel(aclrtStream &stream, uint64_t fftsAddr, uint8_t *dA, uint8_t *dB, uint8_t *dC,
// //     uint8_t *dW, uint8_t *dScale, uint8_t *dPerTokenScale, uint8_t *dTilingParams, TilingParams &tilingParams)
// // {
// //     // using PaddingBuilderA = Catlass::Gemm::Kernel::PaddingBuilder<paddingTagA, ArchTag, ElementA, LayoutA>;
// //     // using PaddingBuilderB = Catlass::Gemm::Kernel::PaddingBuilder<paddingTagB, ArchTag, ElementB, LayoutB>;
// //     // using RemovePaddingC = Catlass::Gemm::Kernel::PaddingBuilder<paddingTagC, ArchTag, ElementC, LayoutC>;
// //     // uint32_t m = tilingParams.m;
// //     // uint32_t n = tilingParams.n;
// //     // uint32_t k = tilingParams.k;
// //     // uint32_t m1 = static_cast<uint32_t>(tilingParams.m1);
// //     // uint32_t n1 = static_cast<uint32_t>(tilingParams.n1);
// //     // uint32_t k1 = static_cast<uint32_t>(tilingParams.k1);
// //     uint8_t *dwQuant = nullptr;
// //     uint8_t *dWA = nullptr;
// //     uint8_t *dWB = nullptr;
// //     uint8_t *dWC = nullptr;
    
// //     size_t sizeWA = 0, sizeWB = 0;
// //     size_t sizeWQuant = 0;

// //     dwQuant = dW;
// //     // LiTileShape::M * coreNum * workspaceStages * LiTileShape::N
// //     sizeWQuant = 128 * 24 * 256 * 2 * sizeof(int32_t);
// //     dWA = dW + sizeWQuant;
// //     // if constexpr (paddingTagA == PaddingTag::PADDING_BLOCK_ND) {
// //     //     sizeWA = PaddingBuilderA::Padding::GetWorkspaceSize(m, k, m1, k1);
// //     // } else if constexpr (paddingTagA == PaddingTag::PADDING_ND) {
// //     //     // Optimal bandwidth for 512 Byte aligned reads
// //     //     sizeWA = PaddingBuilderA::Padding::GetWorkspaceSize(m, k, 512 / sizeof(ElementA));
// //     // } else if constexpr (paddingTagA == PaddingTag::PADDING_NZ) {
// //     //     sizeWA = PaddingBuilderA::Padding::GetWorkspaceSize(m, k);
// //     // }

// //     dWB = dWA + sizeWA;
// //     // if constexpr (paddingTagB == PaddingTag::PADDING_BLOCK_ND) {
// //     //     sizeWB = PaddingBuilderB::Padding::GetWorkspaceSize(k, n, k1, n1);
// //     // } else if constexpr (paddingTagB == PaddingTag::PADDING_ND) {
// //     //     // Optimal bandwidth for 512 Byte aligned reads
// //     //     sizeWB = PaddingBuilderB::Padding::GetWorkspaceSize(k, n, 512 / sizeof(ElementB));
// //     // } else if constexpr (paddingTagB == PaddingTag::PADDING_NZ) {
// //     //     sizeWB = PaddingBuilderB::Padding::GetWorkspaceSize(k, n);
// //     // }

// //     if constexpr (paddingTagC == PaddingTag::PADDING_ND) {
// //         dWC = dWA + sizeWA + sizeWB;
// //     }
// // #if defined(ENABLE_ASCENDC_DUMP)
// //     uint8_t *ptrDump{nullptr};
// //     aclCheck(aclrtMalloc(reinterpret_cast<void **>(&ptrDump), ALL_DUMPSIZE, ACL_MEM_MALLOC_HUGE_FIRST));
// //     // AscendC::InitDump(false, ALL_DUMPSIZE);
// //     PaddingPerTokenMatmulKernel<ArchTag, ElementA, LayoutA, ElementB, LayoutB, ElementC, 
// //     LayoutC, paddingTagA, paddingTagB, paddingTagC>
// //         <<<tilingParams.blockDim, nullptr, stream>>>(fftsAddr, dA, dB, dC, dwQuant, dWA, dWB, dWC, dScale, dPerTokenScale, dTilingParams, ptrDump);
// //     aclCheck(aclrtSynchronizeStream(stream));
// //     Adx::AdumpPrintWorkSpace(ptrDump, ALL_DUMPSIZE, stream, "device_gemm");
// //     aclCheck(aclrtFree(ptrDump));
// // #else
// //     PaddingPerTokenMatmulKernel<ArchTag, ElementA, LayoutA, ElementB, LayoutB, ElementC, LayoutC, paddingTagA, paddingTagB, paddingTagC>
// //         <<<tilingParams.blockDim, nullptr, stream>>>(fftsAddr, dA, dB, dC, dwQuant, dWA, dWB, dWC, dScale, dPerTokenScale, dTilingParams);
// // #endif
// // }


// template <TemplateBasicTypeForClass>
// class DynamicQuantBatchMatmulPertoken {
// public:
//     __aicore__ inline DynamicQuantBatchMatmulPertoken() {}
//     __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR bias, GM_ADDR pertokenScale, GM_ADDR y,
//                                 GM_ADDR workSpace, const QuantBatchMatmulV3TilingData *__restrict tilingData, 
//                                 TPipe *tPipe)
//     {
//         usedCoreNum_ = tilingData->matmulTiling.usedCoreNum;
//         InitTilingData(tilingData);
//         InitGlobalBuffers(x1, x2, scale, bias, pertokenScale, y, workSpace);
//         offsetWorkspaceC_ = BUFFER_NUM * blockIdx_ * baseM_ * baseN_;    
//     }

//     __aicore__ inline void Process() 
//     {
//         if ASCEND_IS_AIV {
//             return ;
//         }
//         if ASCEND_IS_AIC {
//             // TODO    
//             // PaddingPerTokenMatmulKernel<ArchTag, ElementA, LayoutA, ElementB, LayoutB, ElementC, LayoutC, paddingTagA, paddingTagB, paddingTagC>
//             //     <<<tilingParams.blockDim, nullptr, stream>>>(fftsAddr, dA, dB, dC, dwQuant, dWA, dWB, dWC, dScale, dPerTokenScale, dTilingParams);
            
//             using ArchTag = Catlass::Arch::AtlasA2;
//             Catlass::Arch::Resource<ArchTag> resource;

//             uint32_t m = m_;
//             uint32_t n = n_;
//             uint32_t k = ka_;
//             uint32_t swizzleOffset = 3;
//             uint32_t swizzleDirection = 0;

//             Catlass::GemmCoord problemShape(m, n, k);

//             int64_t strideA = 0;
//             int64_t strideB = 0;
//             int64_t strideC = 0;
            
//             if (aTrans) {
//                 // using LayoutA = Catlass::layout::ColumnMajor;
//                 strideA = static_cast<int64_t>(m);
//             } else {
//                 // using LayoutA = Catlass::layout::RowMajor;
//                 strideA = static_cast<int64_t>(k);
//             }

//             if (bTrans) {
//                 // using LayoutB = Catlass::layout::ColumnMajor;
//                 strideB = static_cast<int64_t>(k);
//             } else {
//                 // using LayoutB = Catlass::layout::RowMajor;
//                 strideB = static_cast<int64_t>(n);
//             }
//             using LayoutA = Catlass::layout::RowMajor;
//             using LayoutB = Catlass::layout::RowMajor;
//             using LayoutC = Catlass::layout::RowMajor;
//             strideC = static_cast<int64_t>(n);

//             LayoutA layoutA{m, k, strideA};
//             LayoutB layoutB{k, n, strideB};
//             LayoutC layoutC{m, n, strideC};

//             using ElementA = int8_t;
//             using ElementB = int8_t;
//             using ElementC = half;

//             using AType = Catlass::Gemm::GemmType<ElementA, LayoutA>;
//             using BType = Catlass::Gemm::GemmType<ElementB, LayoutB>;
//             using MatMulType = Catlass::Gemm::GemmType<int32_t, Catlass::layout::RowMajor>;
//             using CType = Catlass::Gemm::GemmType<ElementC, LayoutC>;

//             using LayoutScale = Catlass::layout::VectorLayout;
//             using LayoutPerTokenScale = Catlass::layout::VectorLayout;

//             // --------- Epilogue
//             constexpr uint32_t ubStages = 2;
//             using EpilogueDispatchPolicy = Catlass::Epilogue::EpilogueAtlasA2PerTokenDequant<ubStages>;
//             using ScaleType = Catlass::Gemm::GemmType<float, LayoutScale>;
//             using PerTokenScaleType = Catlass::Gemm::GemmType<float, LayoutPerTokenScale>;
//             using RowBroadcastMulType = Catlass::Gemm::GemmType<float, Catlass::layout::RowMajor>;
//             using BroadcastOneBlkType = Catlass::Gemm::GemmType<float, Catlass::layout::RowMajor>;
//             using OneBlkColumnBroadcastMulType = Catlass::Gemm::GemmType<float, Catlass::layout::RowMajor>;
//             using EpilogueTileShape = Catlass::MatrixShape<32, 256>;
//             using TileRowBroadcastMul = Catlass::Epilogue::Tile::TileRowBroadcastMul<ArchTag, RowBroadcastMulType, EpilogueTileShape>;
//             using TileBroadcastOneBlk =
//                 Catlass::Epilogue::Tile::TileBroadcastOneBlk<ArchTag, BroadcastOneBlkType, EpilogueTileShape::ROW>;
//             using TileOneBlkColumnBroadcastMul =
//                 Catlass::Epilogue::Tile::TileOneBlkColumnBroadcastMul<ArchTag, OneBlkColumnBroadcastMulType, EpilogueTileShape>;
//             using TileCopy = Catlass::Epilogue::Tile::TileCopy<ArchTag, MatMulType, ScaleType, PerTokenScaleType, CType>;
//             using TileScheduler = Catlass::Epilogue::Tile::EpilogueHorizontalTileSwizzle;

//             using BlockEpilogue = Catlass::Epilogue::Block::BlockEpilogue<
//                 EpilogueDispatchPolicy, MatMulType, ScaleType, PerTokenScaleType, CType, TileRowBroadcastMul, TileBroadcastOneBlk,
//                 TileOneBlkColumnBroadcastMul, TileCopy, TileScheduler>;
            
//             // --------- Epilogue
            
//             // --------- BlockScheduler
//             using BlockScheduler = typename Catlass::Gemm::Block::DynamicGemmIdentityBlockSwizzle;
//             // --------- BlockScheduler
            
//             // --------- BlockMmad
//             using L1TileShape = Catlass::GemmShape<128, 256, 256>;
//             using L0TileShape = Catlass::GemmShape<128, 256, 64>;
//             constexpr uint32_t workspaceStages = 2;
//             constexpr uint32_t preloadStages = 1;
//             constexpr uint32_t l1Stages = 2;
//             constexpr uint32_t l0AStages = 2;
//             constexpr uint32_t l0BStages = 2;
//             constexpr uint32_t l0CStages = 1;
//             constexpr bool enableUnitFlag = false;
//             constexpr bool enableShuffleK = true;
//             using DispatchPolicy = Catlass::Gemm::MmadAtlasA2PreloadAsyncWithCallback<
//                 preloadStages, l1Stages, l0AStages, l0BStages, l0CStages, enableUnitFlag, enableShuffleK>;
            
//             using BlockMmad = Catlass::Gemm::Block::BlockMmad<DispatchPolicy, L1TileShape, L0TileShape, AType, BType, MatMulType>;
//             // --------- BlockMmad

//             // --------- Kernel
//             using ElementScale = float;
//             using ElementPerTokenScale = float;

//             LayoutScale layoutScale{n};
//             LayoutPerTokenScale layoutPerTokenScale{m};
            
//             using MatmulKernel = Catlass::Gemm::Kernel::W8A8MatmulPerTokenPerChannelDequant<
//                 BlockMmad, BlockEpilogue, BlockScheduler, workspaceStages, ElementScale, LayoutScale>;
//             typename MatmulKernel::Params params{
//                 problemShape, 
//                 xGm_, layoutA, 
//                 weightGm_, layoutB,  
//                 scaleGm_, layoutScale, 
//                 pertokenScaleGm_, layoutPerTokenScale, 
//                 yGm_, layoutC, 
//                 mmOutGm_};
//             // call a kernel
//             MatmulKernel matmul;
//             // --------- Kernel
//             matmul(params, resource);
//         }
//     }
// private:
//     __aicore__ inline void InitTilingData(const QuantBatchMatmulV3TilingData *tilingData)
//     {
//         isPerTensor_ = tilingData->params.isPerTensor;
//         m_ = tilingData->matmulTiling.M;
//         n_ = tilingData->matmulTiling.N;
//         ka_ = tilingData->matmulTiling.Ka;

//         baseM_ = tilingData->matmulTiling.baseM;
//         baseN_ = tilingData->matmulTiling.baseN;
//         batchA_ = tilingData->params.batchA;
//         batchB_ = tilingData->params.batchB;
//         batch_ = tilingData->params.batchC;
//         biasThreeDim_ = tilingData->params.biasThreeDim;

//         hasBias_ = tilingData->matmulTiling.isBias;
//         biasDtype_ = tilingData->params.biasDtype;
//         if (biasDtype_ == DT_INT32 || biasDtype_ == DT_FLOAT) {
//             biasDtypeSize_ = sizeof(int32_t);
//         } else {
//             biasDtypeSize_ = sizeof(half);
//         }

//         ubCalcM_ = tilingData->params.ubCalcM;
//         ubCalcN_ = tilingData->params.ubCalcN;
//         ubTmpBuffer_ = tilingData->params.needUbBuffer;
//     }

//     __aicore__ inline void InitGlobalBuffers(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR bias, GM_ADDR pertokenScale,
//                                              GM_ADDR y, GM_ADDR workSpace)
//     {
//         if (isPerTensor_) {
//             scaleScalar_ = *((__gm__ scaleType *)scale);
//         }
//         xGm_.SetGlobalBuffer((__gm__ x1Type *)x1);
//         weightGm_.SetGlobalBuffer((__gm__ x2Type *)x2);
//         if (m_ <= baseM_) {
//             weightGm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
//         }
//         if (hasBias_ != 0U) {
//             if (biasDtype_ == DT_BF16) {
//                 biasGmBf16_.SetGlobalBuffer((__gm__ bfloat16_t *)bias);
//             } else if (biasDtype_ == DT_FLOAT16) {
//                 biasGmFp16_.SetGlobalBuffer((__gm__ half *)bias);
//             } else if (biasDtype_ == DT_FLOAT) {
//                 biasGmFp32_.SetGlobalBuffer((__gm__ float *)bias);
//             } else {
//                 biasGmInt32_.SetGlobalBuffer((__gm__ int32_t *)bias);
//             }
//         }
//         yGm_.SetGlobalBuffer((__gm__ yType *)y);
//         scaleGm_.SetGlobalBuffer((__gm__ scaleType *)scale);
//         pertokenScaleGm_.SetGlobalBuffer((__gm__ float *)pertokenScale);
//         mmOutGm_.SetGlobalBuffer((__gm__ int32_t *)workSpace, BUFFER_NUM * usedCoreNum_ * baseM_ * baseN_);
//     }

// private:
//     GlobalTensor<x1Type> xGm_;
//     GlobalTensor<x2Type> weightGm_;
//     GlobalTensor<int32_t> biasGmInt32_;
//     GlobalTensor<bfloat16_t> biasGmBf16_;
//     GlobalTensor<half> biasGmFp16_;
//     GlobalTensor<float> biasGmFp32_;
//     GlobalTensor<yType> yGm_;
//     GlobalTensor<scaleType> scaleGm_;
//     GlobalTensor<float> pertokenScaleGm_;
//     GlobalTensor<int32_t> mmOutGm_;

//     uint32_t usedCoreNum_;
//     uint32_t m_;
//     uint32_t n_;
//     uint32_t ka_;
//     uint64_t offsetWorkspaceC_ = 0;
//     uint32_t blockIdx_;
//     uint32_t baseM_;
//     uint32_t baseN_;
//     bool isPerTensor_;
//     uint32_t batchA_ = 1;
//     uint32_t batchB_ = 1;
//     uint32_t batch_ = 1;
//     uint32_t biasThreeDim_;
//     uint32_t hasBias_;
//     uint32_t biasDtype_ = 0;
//     uint32_t biasDtypeSize_ = 0;

//     uint32_t ubCalcM_;
//     uint32_t ubCalcN_;
//     uint32_t ubTmpBuffer_;

//     scaleType scaleScalar_;

// };

// }  // namespace AscendC

// #endif  // QUANT_BATCH_MATMUL_V3_CATLASS_NEW_H