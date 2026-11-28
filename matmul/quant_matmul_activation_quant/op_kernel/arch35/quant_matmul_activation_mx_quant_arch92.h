/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "blaze/epilogue/block/block_epilogue_gelu_mx_quant.h"
#if __NPU_ARCH__ == 9201
#include "quant_matmul_activation_sigmoid_mul_arch9201.h"
#else
#include "blaze/epilogue/block/block_epilogue_sigmoid_mul_mx_quant.h"
#endif
#include "blaze/epilogue/block/block_epilogue_swiglu_mx_quant.h"
#include "blaze/epilogue/block/block_epilogue_swish_mx_quant.h"
#include "blaze/gemm/utils/sync.h"
#include "cmct/block/block_mmad_mx.h"
#include "cmct/block/block_scheduler_qbmm.h"
#include "cmct/utils/coord_utils.h"
#include "quant_matmul_activation_quant_tiling_data.h"
#include "quant_matmul_activation_quant_tiling_key.h"

namespace QMMAQ {
namespace CmctGemm = Cmct::Gemm;
namespace Epilogue = Blaze::Epilogue::Block;
namespace Sync = Blaze::Gemm::Sync;

template <class AType, class BType, class OutType, bool TransA, bool TransB, bool WeightNz, int Activation>
class QuantMatmulActivationMxQuantArch92 {
    static constexpr bool IS_SWIGLU = Activation == TPL_EPILOGUE_SWIGLU;
    static constexpr bool IS_SIGMOID_MUL = Activation == TPL_EPILOGUE_SIGMOID_MUL;
    static constexpr bool IS_FP4 = AscendC::IsSameType<AType, fp4x2_e2m1_t>::value;
    static constexpr int64_t ACTIVATION_BRANCHES = IS_SWIGLU ? 2 : 1;
    static constexpr int64_t MX_GROUP_SIZE = 32;
    static constexpr int64_t MX_SCALE_PAIR_ELEMENTS = 2 * MX_GROUP_SIZE;
#if __NPU_ARCH__ == 9201
    static constexpr int64_t SIGMOID_N_ALIGN = DAV9201_SIGMOID_N_ALIGN;
#else
    static constexpr int64_t SIGMOID_N_ALIGN = MX_GROUP_SIZE;
#endif
    static constexpr int64_t UB_N_ALIGN = IS_SIGMOID_MUL ? SIGMOID_N_ALIGN : MX_GROUP_SIZE;
    static constexpr uint32_t FP32_INPUT_ELEMENTS = ARCH92_MAX_TILE_ROWS * ARCH92_MAX_CUBE_TILE_COLUMNS;

    using NdA = typename AscendC::Conditional<TransA, CmctGemm::layout::ColumnMajor, CmctGemm::layout::RowMajor>::type;
    using NdB = typename AscendC::Conditional<TransB, CmctGemm::layout::ColumnMajor, CmctGemm::layout::RowMajor>::type;
    using NzB = typename AscendC::Conditional<TransB, CmctGemm::layout::Zn, CmctGemm::layout::Nz>::type;
    using LayoutB = typename AscendC::Conditional<WeightNz, NzB, NdB>::type;
    using LayoutC = CmctGemm::layout::RowMajorAlign;
    static constexpr auto FORMAT_B = CmctGemm::TagToFormat<LayoutB>::format;
    static constexpr auto CMCT_ND_FORMAT = CmctGemm::TagToFormat<CmctGemm::layout::RowMajor>::format;
    using TileShape = AscendC::Shape<CmctGemm::_0, CmctGemm::_0, CmctGemm::_0>;
    using Scheduler = CmctGemm::Block::BlockSchedulerQuantBatchMatmulV3<CmctGemm::MatmulShape, TileShape, TileShape, 0,
                                                                        TransA, TransB, AType>;
    using BlockMmad = CmctGemm::Block::BlockMmadMx<CmctGemm::MatmulWithScale<>, TileShape, TileShape, AType, NdA, BType,
                                                   LayoutB, float, LayoutC, float, LayoutC, void>;
    using Coordinate = CmctGemm::Coordinate<TransA, TransB, CMCT_ND_FORMAT, FORMAT_B, CMCT_ND_FORMAT>;
    using Gelu = Epilogue::BlockEpilogueGeluMxQuant<OutType, float>;
    using Silu = Epilogue::BlockEpilogueSwishMxQuant<OutType, float>;
    // Reuse Blaze's valid-group writeback for 32-column output tiles. The smoothing
    // inputs keep their identity defaults (no scale tensor and inputScale == 1).
    using SwiGlu = Epilogue::BlockEpilogueSwigluMxQuant<OutType, float, AscendC::fp8_e8m0_t, false, true>;
#if __NPU_ARCH__ == 9201
    using SigmoidMul = SigmoidMulMxQuantArch9201<OutType>;
#else
    using SigmoidMul = Epilogue::BlockEpilogueSigmoidMulMxQuant<OutType, float>;
#endif
    using SiluOrSwiGlu = typename AscendC::Conditional<IS_SWIGLU, SwiGlu, Silu>::type;
    using NonGelu = typename AscendC::Conditional<IS_SIGMOID_MUL, SigmoidMul, SiluOrSwiGlu>::type;
    using BlockEpilogue = typename AscendC::Conditional<Activation == TPL_EPILOGUE_GELU, Gelu, NonGelu>::type;
    using MxMode = CmctGemm::QuantBatchMatmul::QuantMode;

    struct Inputs {
        AscendC::GlobalTensor<AType> a;
        AscendC::GlobalTensor<BType> b;
        AscendC::GlobalTensor<AscendC::fp8_e8m0_t> scaleA;
        AscendC::GlobalTensor<AscendC::fp8_e8m0_t> scaleB;
        AscendC::GlobalTensor<float> bias;
    };

public:
    __aicore__ inline void Run(GM_ADDR a, GM_ADDR b, GM_ADDR bias, GM_ADDR scaleA, GM_ADDR scaleB, GM_ADDR x3,
                               GM_ADDR y, GM_ADDR yScale, const QMMAQArch92TilingData& tiling)
    {
        const auto& data = tiling.matmul;
        const int64_t outputN = data.n / ACTIVATION_BRANCHES;
        const int64_t blockN = data.baseN / ACTIVATION_BRANCHES;
        const CmctGemm::MatmulShape shape{data.m, outputN, data.k, data.batchCount};
        const typename Scheduler::Params schedule{data.baseM, blockN, 1, 1, 1, 1, 0, 0, tiling.windowLen};
        Scheduler scheduler(shape, schedule);

        if ASCEND_IS_AIC {
            AscendC::TPipe pipe;
            BlockMmad cube;
            cube.Init({data.m, data.n, data.k}, {data.baseM, blockN, data.baseK, 0},
                      {data.kL1, data.scaleKL1, data.nBufferNum}, data.isBias, false);
            Inputs input;
            input.a.SetGlobalBuffer(reinterpret_cast<__gm__ AType*>(a));
            input.b.SetGlobalBuffer(reinterpret_cast<__gm__ BType*>(b));
            input.scaleA.SetGlobalBuffer(reinterpret_cast<__gm__ AscendC::fp8_e8m0_t*>(scaleA));
            input.scaleB.SetGlobalBuffer(reinterpret_cast<__gm__ AscendC::fp8_e8m0_t*>(scaleB));
            if (data.isBias) {
                input.bias.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bias));
            }

            RunCube(data, shape, blockN, scheduler, cube, input);
        }
        if ASCEND_IS_AIV {
            RunVector(data, shape, blockN, scheduler, x3, y, yScale);
        }
    }

private:
    __aicore__ static inline int64_t BroadcastBatchIndex(int64_t index, const uint32_t (&output)[4],
                                                         const uint32_t (&input)[4])
    {
        int64_t offset = 0;
        int64_t stride = 1;
        for (int32_t i = 3; i >= 0; --i) {
            offset += input[i] == 1U ? 0 : (index % output[i]) * stride;
            index /= output[i];
            stride *= input[i];
        }
        return offset;
    }

    __aicore__ inline void RunCube(const QMMAQTilingData& data, const CmctGemm::MatmulShape& shape, int64_t blockN,
                                   Scheduler& scheduler, BlockMmad& cube, const Inputs& input)
    {
        const uint32_t batchA[4]{data.batchA1, data.batchA2, data.batchA3, data.batchA4};
        const uint32_t batchB[4]{data.batchB1, data.batchB2, data.batchB3, data.batchB4};
        const uint32_t batchC[4]{data.batchC1, data.batchC2, data.batchC3, data.batchC4};
        const int64_t scaleK = 2 * CmctGemm::CeilDiv(static_cast<int64_t>(data.k), MX_SCALE_PAIR_ELEMENTS);
        constexpr int32_t weightC0 = IS_FP4 ? CmctGemm::C0_SIZE_B4 : CmctGemm::C0_SIZE_B8;
        Coordinate offset(data.m, data.n, data.k, data.baseM, blockN, data.baseK);
        bool inputInUse = false;

        for (int64_t batch = 0; batch < shape.b; ++batch) {
            const int64_t aBatch = BroadcastBatchIndex(batch, batchC, batchA);
            const int64_t bBatch = BroadcastBatchIndex(batch, batchC, batchB);
            const int64_t aOffset = offset.GetAOffset(0, 0, aBatch);
            const int64_t bOffset = offset.GetBOffset(0, 0, bBatch, weightC0);
            const int64_t biasOffset = data.biasThreeDim ? batch * data.n : 0;
            typename Scheduler::BlockCoord coord;
            while (scheduler.GetTileIdx(coord)) {
                const auto tile = scheduler.template GetBlockShape<MxMode::MX_PERGROUP_MODE, MxMode::MX_PERGROUP_MODE,
                                                                   FORMAT_B>(coord);
                const int64_t columns = CmctGemm::Get<1>(tile);
                const auto rowStride = static_cast<uint32_t>(IS_SWIGLU ? 2 * columns :
                                                                         CmctGemm::CeilAlign(columns, UB_N_ALIGN));
                if (inputInUse) {
                    Sync::WaitForVector();
                }

                for (int64_t branch = 0; branch < ACTIVATION_BRANCHES; ++branch) {
                    const auto global = offset.template GetQuantOffset<MxMode::MX_PERGROUP_MODE, AType>(
                        CmctGemm::Get<0>(coord), CmctGemm::Get<1>(coord), 0, branch * shape.n);
                    AscendC::GlobalTensor<float> biasTile;
                    if (data.isBias) {
                        biasTile = input.bias[biasOffset + CmctGemm::Get<4>(global)];
                    }
                    // The two SwiGLU branches share a row stride. Both are
                    // complete before publishing the slot to Vector.
                    const uint32_t branchOffset = static_cast<uint32_t>(branch * columns);
                    // Leave the fixed FP32 region accessible for the final
                    // unmasked vector load even when the valid tile ends earlier.
                    const AscendC::LocalTensor<float> output(AscendC::TPosition::VECCALC, branchOffset * sizeof(float),
                                                             FP32_INPUT_ELEMENTS - branchOffset);
                    cube(input.a[aOffset + CmctGemm::Get<0>(global)], input.b[bOffset + CmctGemm::Get<1>(global)],
                         input.scaleA[aBatch * data.m * scaleK + CmctGemm::Get<2>(global)],
                         input.scaleB[bBatch * data.n * scaleK + CmctGemm::Get<3>(global)], biasTile, output, tile,
                         rowStride);
                }

                Sync::NotifyVector();
                inputInUse = true;
            }
            scheduler.UpdateNextBatchBlockRoundParams();
        }
        if (inputInUse) {
            Sync::WaitForVector();
        }
    }

    __aicore__ static inline void RunVector(const QMMAQTilingData& data, const CmctGemm::MatmulShape& shape,
                                            int64_t blockN, Scheduler& scheduler, GM_ADDR x3, GM_ADDR y, GM_ADDR yScale)
    {
        typename BlockEpilogue::Params params{};
        params.yGmAddr = y;
        params.yScaleGmAddr = yScale;
        if constexpr (IS_SIGMOID_MUL) {
            params.mulGmAddr = x3;
            params.scaleAlg = static_cast<uint32_t>(data.scaleAlg);
        } else {
            params.baseM = data.baseM;
            params.baseN = blockN;
            if constexpr (Activation == TPL_EPILOGUE_GELU) {
                params.geluAlg = static_cast<Epilogue::GeluAlg>(data.activationType);
                params.quantAlg = static_cast<Epilogue::QuantAlg>(data.scaleAlg);
                params.fp4RoundMode = static_cast<Epilogue::ROUND_MODE_FP4>(data.roundMode);
                params.dtypeMax = data.dstTypeMax;
            } else {
                params.scaleAlg = static_cast<uint32_t>(data.scaleAlg);
            }
        }
        BlockEpilogue vector;
        vector.Init(params);
        if constexpr (IS_SWIGLU) {
            vector.UpdateNextProblem(typename BlockEpilogue::ProblemShape{shape.m, shape.n, shape.k});
        } else {
            vector.UpdateNextProblem(typename BlockEpilogue::ProblemShape{shape.m, shape.n, shape.k, shape.b});
        }

        const int64_t scaleRow = 2 * CmctGemm::CeilDiv(shape.n, MX_SCALE_PAIR_ELEMENTS);
        for (int64_t batch = 0; batch < shape.b; ++batch) {
            const int64_t outputBatchBytes = batch * shape.m * shape.n / (IS_FP4 ? 2 : 1);
            vector.UpdateGlobalAddr({outputBatchBytes, batch * shape.m * scaleRow});

            typename Scheduler::BlockCoord coord;
            while (scheduler.GetTileIdx(coord)) {
                const auto tile = scheduler.template GetBlockShape<MxMode::MX_PERGROUP_MODE, MxMode::MX_PERGROUP_MODE,
                                                                   FORMAT_B>(coord);
                const int64_t row = CmctGemm::Get<0>(coord) * data.baseM;
                const int64_t col = CmctGemm::Get<1>(coord) * blockN;
                Sync::WaitForCube();
                vector({CmctGemm::Get<0>(tile), CmctGemm::Get<1>(tile), 0, 0},
                       {row * shape.n + col, row * scaleRow + col / MX_GROUP_SIZE});
                // GELU and SiLU release the FP32 input from inside their epilogues.
                if constexpr (IS_SWIGLU) {
                    Sync::NotifyCube();
                }
            }
            scheduler.UpdateNextBatchBlockRoundParams();
        }
    }
};

} // namespace QMMAQ
