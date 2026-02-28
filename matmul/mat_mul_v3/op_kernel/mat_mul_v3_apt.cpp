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
 * \file mat_mul_v3_apt.cpp
 * \brief
 */

#include "arch35/mat_mul_tiling_key.h"
#include "mat_mul_v3_common.h"
#include "arch35/mat_mul_asw_kernel.h"
#if !(defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102))
#include "arch35/mat_mul_tiling_data.h"
#include "arch35/mat_mul_stream_k_kernel.h"
#include "arch35/mat_mul_full_load.h"
#include "arch35/mat_mul_fixpipe_opti.h"
#include "arch35/mat_mul_input_k_eq_zero_clear_output.h"

#include "arch35/mat_mul_pingpong_basic_cmct.h"
#include "arch35/mat_mul_streamk_basic_cmct.h"
#include "arch35/mat_mul_fixpipe_opti_basic_cmct.h"

using namespace Cmct;
using namespace Cmct::Gemm;
#endif
using namespace AscendC;
using namespace matmul;
#ifndef DTYPE_BIAS
#define DTYPE_BIAS half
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

#define MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, transA, transB, workspace, templateClass, ...)     \
    do {                                                                                               \
        uint64_t tilingdata_offset =                                                                   \
            (sizeof(MatMulV3TilingData) > TILINGDATA_OFFSET) ?                                         \
                0 :                                                                                    \
                MMV3DivFloor(GetCurrentBlockIdx(), MMV3DivCeil(GetBlockNum(), TILINGDATA_SPLIT_NUM)) * \
                    TILINGDATA_OFFSET;                                                                 \
        GET_TILING_DATA_WITH_STRUCT(MatMulV3TilingData, tilingData, tilingGM + tilingdata_offset);     \
        using cType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, DTYPE_Y>;                     \
        using biasType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, DTYPE_BIAS>;               \
        TPipe pipe;                                                                                    \
        using aType = MatmulType<AscendC::TPosition::GM, format_x1, DTYPE_X1, transA>;                 \
        using bType = MatmulType<AscendC::TPosition::GM, format_x2, DTYPE_X2, transB>;                 \
        templateClass<aType, bType, cType, biasType, __VA_ARGS__> op;                                  \
        op.Init(aGM, bGM, cGM, biasGM, offsetWGM, workspace, &tilingData, &pipe);                      \
        op.Process();                                                                                  \
    } while (0)
template <
    int8_t API_LEVEL, int8_t A_TRANS, int8_t B_TRANS, int8_t BATCH_MODEL, int8_t MODEL, int8_t FULL_LOAD,
    int8_t L0C2OUT_MODEL>
__global__ __aicore__ void mat_mul_v3(
    GM_ADDR aGM, GM_ADDR bGM, GM_ADDR biasGM, GM_ADDR offsetWGM, GM_ADDR cGM, GM_ADDR workspaceGM, GM_ADDR tilingGM)
{
    constexpr bool aTran = (A_TRANS == 1);
    constexpr bool bTran = (B_TRANS == 1);

    REGISTER_TILING_DEFAULT(MatMulV3TilingDataCopy);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);

    if constexpr (
        API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_NO_FULL_LOAD && MODEL == MAT_MUL_BASIC &&
        L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
        // 定义L1和L0的TileShape
        using L1TileShape = AscendC::Shape<_0, _0, _0>;
        using L0TileShape = AscendC::Shape<_0, _0, _0>;

        // 定义矩阵的类型和布局
        using DTypeA = DTYPE_X1;
        using DTypeB = DTYPE_X2;
        using DTypeBias = DTYPE_BIAS;
        using DTypeC = DTYPE_Y;

        // using LayoutA = A_LAYOUT;
        // using LayoutB = B_LAYOUT;
        // using LayoutC = C_LAYOUT;

        // 默认NDFormat连续 false  false
        auto layoutA = AscendC::MakeLayout(AscendC::MakeShape(m, k));
        auto layoutB = AscendC::MakeLayout(AscendC::MakeShape(k, n));
        auto layoutC = AscendC::MakeLayout(AscendC::MakeShape(m, n));
        // 如果是非连续输入,transpose场景   slice场景如何处理？
        // viewshape=(b, m, k)   stride=(b*k, k, 1)
        // 如果是true，则构造DNFormat  tuple
        if constexpr (aTran) {
            layoutA = AscendC::MakeLayout(AscendC::MakeShape(m, k), AscendC::MakeStride(1, m));
        }
        if constexpr (bTran) {
            layoutB = AscendC::MakeLayout(AscendC::MakeShape((AscendC::MakeShape(k0, k1), AscendC::MakeShape(n0,n1)), AscendC::MakeStride(1, k));
        }
        // (K1, M1, M0, K0) == (COL1, ROW1, ROW0, COL0)
        // shape((ROW0, ROW1), (COL0, COL1))
        // stride((col0, ROW0*COL0), (1, ))
        auto gmA = AscendC::MakeTensor(AscendC::MakeGmemPtr<DTypeA>(aGM), layoutA);
        auto gmB = MakeTensor(MakeGmemPtr<DTypeB>(bGM), layoutB);
        auto gmC = MakeTensor(MakeGmemPtr<DTypeC>(cGM), layoutC);
        uint64_t tileNum = bs.GetLoopNum();
        uint64_t blockNum = bs.GetBlockNum();
        for (int64_t tileIdx = curBlockIdx; tileIdx < tileNum; tileIdx += blockNum) {
            TileShape tileShape = bs.GetBlockShape(tileIdx); // (m, n, k, b)
            TileCoord tileCoord = bs.GetBlockCoord(tileIdx); // (m, n, k, b)
            // 由于尾块负载均衡，有多个不同的基本块，坐标需要元素的idx，不能是tile块的idx
            // slice操作，获取小块，更新shape和地址，stride不变
            auto gmBlockA = gmA(MakeCoord(Get<0>(tileCoord), 0), MakeShape(Get<0>(tileShape), Get<2>(tileShape)));
            auto gmBlockB = gmB(MakeCoord(0, Get<1>(tileCoord)), MakeShape(Get<2>(tileShape), Get<1>(tileShape)));
            auto gmBlockC =
                gmC(MakeCoord(Get<0>(tileCoord), Get<1>(tileCoord)), MakeShape(Get<0>(tileShape), Get<1>(tileShape)));
            BlockMmad(gmBlockC, gmBlockA, gmBlockB, tileShape);
        }
    }
}
BlockMmad(gmBlockC, gmBlockA, gmBlockB, tileShape)
{
    uint64_t curML1 = Get<MNK_M>(tileShape);
    uint64_t curNL1 = Get<MNK_N>(tileShape);
    uint64_t curML0 = Get<MNK_M0>(tileShape);
    uint64_t curNL0 = Get<MNK_N0>(tileShape);
    kL1_ = Min(k_, kL1_);

    for (uint64_t iter0 = 0; iter0 < curKL1Iter; ++iter0) {
        curKL1 = (iter0 + 1 == curKL1Iter) ? (k_ - kL1OffsetLength) : kL1_;
        // L1用哪种layout，需要用户自己选择
        // (ND2NZ) or (DN2ZN) or (DN2NZ) or (ND2ZN)
        auto layoutAL1 = MakeNzLayout<DTypeA>(curML1, curKL1) or MakeZnLayout(curML1, curKL1);
        auto layoutBL1 = MakeNzLayout<DTypeB>(curKL1, curNL1) or MakeZnLayout(curKL1, curNL1);
        auto tensorAL1 = MakeTensor(MakeL1memPtr<DTypeA>(0), layoutAL1);
        auto tensorBL1 = MakeTensor(MakeL1memPtr<DTypeB>(256 * 128 or 384 * 1024), layoutBL1);

        // 先slice，再随路copy,接口不传坐标，从src中获取shape
        auto gmTileA = gmBlockA(MakeCoord(0, iter0 * kL1_), MakeShape(curML1, curKL1));
        Copy(CopyAtom<CopyTraits<CopyGM2L1, DataCopyTraitDefault>>{}, tensorAL1, gmTileA);
        // 也可以不做slice，接口中传入坐标，src为大shape，dst为小shape，通过坐标和shape判断是否是尾块
        Copy(CopyAtom<CopyTraits<CopyGM2L1, DataCopyTraitDefault>>{}, tensorAL1, gmTileA, MakeCoord(0, iter0 * kL1_));

        // 先slice，再随路copy
        auto gmTileB = gmBlockB(MakeCoord(iter0 * kL1_, 0), MakeShape(curKL1, curNL1));
        // auto gmTileB = Slice(gmBlockB, MakeCoord(iter0 * kL1_, 0), MakeShape(curKL1, curNL1));
        Copy(CopyAtom<CopyTraits<CopyGM2L1>>{}, tensorBL1, gmTileB);
        // 新增tag
        // 新增 copy();

        uint64_t kL0Iter = (curKL1 + baseK_ - 1) / baseK_;
        for (uint64_t iter1 = 0; iter1 < kL0Iter; ++iter1) {
            uint64_t curK0 = (iter1 + 1 == kL0Iter) ? (curKL1 - iter1 * baseK_) : baseK_;
            // 直接送给接口，接口内部会向上取整，做对齐，伪量化A16W4   A8W4
            auto layoutAL0 = MakeNzLayout<float>(curML0, curK0);
            auto layoutBL0 = MakeZnLayout<DTypeB>(curK0, curNL0);
            auto layoutL0C = MakeL0CLayout<float>(curML0, curNL0); // 16*16的分型
            auto tensorAL0 = MakeTensor(MakeL0AmemPtr<DTypeA>(Ping or Pong), layoutAL0);
            auto tensorBL0 = MakeTensor(MakeL0BmemPtr<DTypeB>(Ping or Pong), layoutBL0);
            auto tensorL0C = MakeTensor(MakeL0CmemPtr<DTypeC>(Ping or Pong), layoutL0C);

            Copy(
                CopyAtom<CopyTraits<CopyL12L0, LoadDataTraitDefault>>{}, tensorAL0, tensorAL1,
                MakeCoord(0, iter1 * curK0));
            Copy(CopyAtom<CopyTraits<CopyL12L0>>{}, tensorBL0, tensorBL1, MakeCoord(iter1 * curK0, 0));
            // 实际的m/k/n    参数是否可灵活从编译时改成运行时
            Mmad(tensorL0C, tensorAL0, tensorBL0, params);
        }
    }
    // 数据搬出到GM或者ub
    Copy(CopyAtom<CopyTraits<CopyL0C2GM, FixpipeTraitDefault>>{}, gmBlockC, tensorL0C, MakeCoord(0, 0));
}
