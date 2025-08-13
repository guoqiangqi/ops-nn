/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2023-2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file mat_mul_v3.cpp
 * \brief
 */

#include "mat_mul_v3_common.h"
#if defined(__DAV_C310__)
#include "arch35/mat_mul_asw_kernel.h"
#include "arch35/mat_mul_tiling_data.h"
#include "arch35/mat_mul_stream_k_kernel.h"
#include "arch35/mat_mul_full_load.h"
#include "arch35/mat_mul_fixpipe_opti.h"

#include "include/matmul/block/block_scheduler_policy.h"
#include "include/matmul/block/block_scheduler_utils.h"
#include "arch35/block_scheduler_aswt.h"
#include "include/epilogue/block_epilogue_empty.h"
#include "include/matmul/block/block_mmad_builder.h"
#include "include/matmul/kernel/kernel_matmul_without_que.h"
#include "arch35/mat_mul_pingpong_basic_act.h"

using namespace Act;
using namespace Act::Gemm;
#else
#include "mat_mul_base_kernel.h"
#include "mat_mul_deterministic_splitk_kernel.h"
#include "mat_mul_sc_splitk_kernel.h"
#include "mat_mul_sc_splitk_kernel_gm_to_l1.h"
#include "mat_mul_unaligned_base_kernel.h"
#include "mat_mul_unaligned_deterministic_splitk_kernel.h"
#include "mat_mul_unaligned_sc_splitk_kernel.h"
#include "mat_mul_unaligned_sc_splitk_kernel_gm_to_l1.h"
#include "mat_mul_optimized_fixpipe_algorithm.h"
#include "mat_mul_l1_full_load.h"
#endif


#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 220
#include "mat_mul_multi_core_splitk_kernel.h"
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

#define MMV3_IMPL(templateFunc, cFormat, ...)                                                                                 \
    do {                                                                                                             \
        using cType = MatmulType<AscendC::TPosition::GM, cFormat, DTYPE_Y>;                                         \
        using biasType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, DTYPE_BIAS>;                             \
        if (tilingData.matmulRunInfo.transA == 0 && tilingData.matmulRunInfo.transB == 0) {                          \
            using aType = MatmulType<AscendC::TPosition::GM, format_x1, DTYPE_X1, false>;                            \
            using bType = MatmulType<AscendC::TPosition::GM, format_x2, DTYPE_X2, false>;                            \
            templateFunc<aType, bType, cType, biasType, __VA_ARGS__>(aGM, bGM, cGM, biasGM, tilingData, user);                    \
        } else if (tilingData.matmulRunInfo.transA == 1 && tilingData.matmulRunInfo.transB == 0) {                   \
            using aType = MatmulType<AscendC::TPosition::GM, format_x1, DTYPE_X1, true>;                             \
            using bType = MatmulType<AscendC::TPosition::GM, format_x2, DTYPE_X2, false>;                            \
            templateFunc<aType, bType, cType, biasType, __VA_ARGS__>(aGM, bGM, cGM, biasGM, tilingData, user);                    \
        } else if (tilingData.matmulRunInfo.transA == 0 && tilingData.matmulRunInfo.transB == 1) {                   \
            using aType = MatmulType<AscendC::TPosition::GM, format_x1, DTYPE_X1, false>;                            \
            using bType = MatmulType<AscendC::TPosition::GM, format_x2, DTYPE_X2, true>;                             \
            templateFunc<aType, bType, cType, biasType, __VA_ARGS__>(aGM, bGM, cGM, biasGM, tilingData, user);                    \
        } else {                                                                                                     \
            using aType = MatmulType<AscendC::TPosition::GM, format_x1, DTYPE_X1, true>;                             \
            using bType = MatmulType<AscendC::TPosition::GM, format_x2, DTYPE_X2, true>;                             \
            templateFunc<aType, bType, cType, biasType, __VA_ARGS__>(aGM, bGM, cGM, biasGM, tilingData, user);                    \
        }                                                                                                            \
    } while(0)

#define MMV3_IMPL_CLASS(templateClass, aFormat, ...)                                                                 \
    do {                                                                                                             \
        using cType = MatmulType<AscendC::TPosition::GM, format_y, DTYPE_Y>;                                         \
        using biasType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, DTYPE_BIAS>;                             \
        TPipe pipe;                                                                                                  \
        if (tilingData.matmulRunInfo.transA == 0 && tilingData.matmulRunInfo.transB == 0) {                          \
            using aType = MatmulType<AscendC::TPosition::GM, aFormat, DTYPE_X1, false>;                              \
            using bType = MatmulType<AscendC::TPosition::GM, format_x2, DTYPE_X2, false>;                            \
            templateClass<aType, bType, cType, biasType, __VA_ARGS__> op;                                            \
            op.Init(aGM, bGM, cGM, biasGM, offsetWGM, user, &tilingData, &pipe);                                     \
            op.Process();                                                                                            \
        } else if (tilingData.matmulRunInfo.transA == 1 && tilingData.matmulRunInfo.transB == 0) {                   \
            using aType = MatmulType<AscendC::TPosition::GM, aFormat, DTYPE_X1, true>;                               \
            using bType = MatmulType<AscendC::TPosition::GM, format_x2, DTYPE_X2, false>;                            \
            templateClass<aType, bType, cType, biasType, __VA_ARGS__> op;                                            \
            op.Init(aGM, bGM, cGM, biasGM, offsetWGM, user, &tilingData, &pipe);                                     \
            op.Process();                                                                                            \
        } else if (tilingData.matmulRunInfo.transA == 0 && tilingData.matmulRunInfo.transB == 1) {                   \
            using aType = MatmulType<AscendC::TPosition::GM, aFormat, DTYPE_X1, false>;                              \
            using bType = MatmulType<AscendC::TPosition::GM, format_x2, DTYPE_X2, true>;                             \
            templateClass<aType, bType, cType, biasType, __VA_ARGS__> op;                                            \
            op.Init(aGM, bGM, cGM, biasGM, offsetWGM, user, &tilingData, &pipe);                                     \
            op.Process();                                                                                            \
        } else {                                                                                                     \
            using aType = MatmulType<AscendC::TPosition::GM, aFormat, DTYPE_X1, true>;                               \
            using bType = MatmulType<AscendC::TPosition::GM, format_x2, DTYPE_X2, true>;                             \
            templateClass<aType, bType, cType, biasType, __VA_ARGS__> op;                                            \
            op.Init(aGM, bGM, cGM, biasGM, offsetWGM, user, &tilingData, &pipe);                                     \
            op.Process();                                                                                            \
        }                                                                                                            \
    } while (0)

// cFormat is for tempCGlobal Nz out, not cTensor out
#define MMV3_IMPL_C_CLASS(templateClass, aFormat, cFormat, ...)                                                      \
    do {                                                                                                             \
        using cType = MatmulType<AscendC::TPosition::GM, cFormat, DTYPE_Y>;                                          \
        using biasType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, DTYPE_BIAS>;                             \
        TPipe pipe;                                                                                                  \
        if (tilingData.matmulRunInfo.transA == 0 && tilingData.matmulRunInfo.transB == 0) {                          \
            using aType = MatmulType<AscendC::TPosition::GM, aFormat, DTYPE_X1, false>;                              \
            using bType = MatmulType<AscendC::TPosition::GM, format_x2, DTYPE_X2, false>;                            \
            templateClass<aType, bType, cType, biasType, __VA_ARGS__> op;                                            \
            op.Init(aGM, bGM, cGM, biasGM, offsetWGM, user, &tilingData, &pipe);                                     \
            op.Process();                                                                                            \
        } else if (tilingData.matmulRunInfo.transA == 1 && tilingData.matmulRunInfo.transB == 0) {                   \
            using aType = MatmulType<AscendC::TPosition::GM, aFormat, DTYPE_X1, true>;                               \
            using bType = MatmulType<AscendC::TPosition::GM, format_x2, DTYPE_X2, false>;                            \
            templateClass<aType, bType, cType, biasType, __VA_ARGS__> op;                                            \
            op.Init(aGM, bGM, cGM, biasGM, offsetWGM, user, &tilingData, &pipe);                                     \
            op.Process();                                                                                            \
        } else if (tilingData.matmulRunInfo.transA == 0 && tilingData.matmulRunInfo.transB == 1) {                   \
            using aType = MatmulType<AscendC::TPosition::GM, aFormat, DTYPE_X1, false>;                              \
            using bType = MatmulType<AscendC::TPosition::GM, format_x2, DTYPE_X2, true>;                             \
            templateClass<aType, bType, cType, biasType, __VA_ARGS__> op;                                            \
            op.Init(aGM, bGM, cGM, biasGM, offsetWGM, user, &tilingData, &pipe);                                     \
            op.Process();                                                                                            \
        } else {                                                                                                     \
            using aType = MatmulType<AscendC::TPosition::GM, aFormat, DTYPE_X1, true>;                               \
            using bType = MatmulType<AscendC::TPosition::GM, format_x2, DTYPE_X2, true>;                             \
            templateClass<aType, bType, cType, biasType, __VA_ARGS__> op;                                            \
            op.Init(aGM, bGM, cGM, biasGM, offsetWGM, user, &tilingData, &pipe);                                     \
            op.Process();                                                                                            \
        }                                                                                                            \
    } while (0)

#define MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, transA, transB, templateClass, ...)                              \
    do {                                                                                                             \
        uint64_t tilingdata_offset = (sizeof(MatMulV3TilingData) > TILINGDATA_OFFSET) ? 0 :                          \
            MMV3DivFloor(GetCurrentBlockIdx(), MMV3DivCeil(GetBlockNum(), TILINGDATA_SPLIT_NUM)) * TILINGDATA_OFFSET;\
        GET_TILING_DATA_WITH_STRUCT(MatMulV3TilingData, tilingData, tilingGM + tilingdata_offset);                   \
        using cType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, DTYPE_Y>;                                   \
        using biasType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, DTYPE_BIAS>;                             \
        TPipe pipe;                                                                                                  \
        using aType = MatmulType<AscendC::TPosition::GM, format_x1, DTYPE_X1, transA>;                               \
        using bType = MatmulType<AscendC::TPosition::GM, format_x2, DTYPE_X2, transB>;                               \
        templateClass<aType, bType, cType, biasType, __VA_ARGS__> op;                                                \
        op.Init(aGM, bGM, cGM, biasGM, offsetWGM, user, &tilingData, &pipe);                                         \
        op.Process();                                                                                                \
    } while (0)

extern "C" __global__ __aicore__ void mat_mul_v3(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR biasGM,
    GM_ADDR offsetWGM, GM_ADDR cGM, GM_ADDR workspaceGM, GM_ADDR tilingGM)
{
    __gm__ uint8_t *user = GetUserWorkspace(workspaceGM);
#if defined(__DAV_C310__)
    // Adaptive Sliding Window Kernel
    REGISTER_TILING_DEFAULT(MatMulV3TilingDataCopy);
    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR >= 10001900009000090000UL", MatMulV3BasicTilingData);
    REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR < 10001900009000090000UL", MatMulV3TilingDataCopy);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (TILING_KEY_IS(10001900009000090000UL)) {
        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
        MatMulActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, layout::RowMajor, layout::RowMajor, layout::RowMajor>(
            aGM, bGM, biasGM, cGM, workspaceGM, tilingData);
    } else if (TILING_KEY_IS(10001900009000090001UL)) {
        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
        MatMulActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, layout::ColumnMajor, layout::RowMajor, layout::RowMajor>(
            aGM, bGM, biasGM, cGM, workspaceGM, tilingData);
    } else if (TILING_KEY_IS(10001900009000090002UL)) {
        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
        MatMulActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, layout::RowMajor, layout::ColumnMajor, layout::RowMajor>(
            aGM, bGM, biasGM, cGM, workspaceGM, tilingData);
    } else if (TILING_KEY_IS(10001900009000090003UL)) {
        GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
        MatMulActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, layout::ColumnMajor, layout::ColumnMajor, layout::RowMajor>(
            aGM, bGM, biasGM, cGM, workspaceGM, tilingData);
    }
    else if (TILING_KEY_IS(10000900009000090000UL)) {
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, false, false, MatmulV3Advanced::MatmulAswKernel, MatmulV3Advanced::MatmulAswBlock,
                              MM_CFG_NO_PRELOAD);
    } else if (TILING_KEY_IS(10000900009000090001UL)) {
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, true, false, MatmulV3Advanced::MatmulAswKernel, MatmulV3Advanced::MatmulAswBlock,
                              MM_CFG_NO_PRELOAD);
    } else if (TILING_KEY_IS(10000900009000090002UL)) {
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, false, true, MatmulV3Advanced::MatmulAswKernel, MatmulV3Advanced::MatmulAswBlock,
                              MM_CFG_NO_PRELOAD);
    } else if (TILING_KEY_IS(10000900009000090003UL)) {
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, true, true, MatmulV3Advanced::MatmulAswKernel, MatmulV3Advanced::MatmulAswBlock,
                              MM_CFG_NO_PRELOAD);
    } else if (TILING_KEY_IS(10000900009000490000UL)) {
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, false, false, MatmulV3Advanced::MatmulAswKernel, MatmulV3Advanced::MatmulDaswBlock,
                              MM_CFG_NO_PRELOAD);
    } else if (TILING_KEY_IS(10000900009000490001UL)) {
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, true, false, MatmulV3Advanced::MatmulAswKernel, MatmulV3Advanced::MatmulDaswBlock,
                              MM_CFG_NO_PRELOAD);
    } else if (TILING_KEY_IS(10000900009000490002UL)) {
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, false, true, MatmulV3Advanced::MatmulAswKernel, MatmulV3Advanced::MatmulDaswBlock,
                              MM_CFG_NO_PRELOAD);
    } else if (TILING_KEY_IS(10000900009000490003UL)) {
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, true, true, MatmulV3Advanced::MatmulAswKernel, MatmulV3Advanced::MatmulDaswBlock,
                              MM_CFG_NO_PRELOAD);
    } else if (TILING_KEY_IS(10000900009000290000UL)) {
        KERNEL_TASK_TYPE(10000900009000290000UL, KERNEL_TYPE_MIX_AIC_1_2);
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, false, false, MatmulV3Advanced::MatmulStreamKKernel, MatmulV3Advanced::MatmulStreamKBlock,
                              MM_CFG_NO_PRELOAD, false);
    } else if (TILING_KEY_IS(10000900009000290001UL)) {
        KERNEL_TASK_TYPE(10000900009000290001UL, KERNEL_TYPE_MIX_AIC_1_2);
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, true, false, MatmulV3Advanced::MatmulStreamKKernel, MatmulV3Advanced::MatmulStreamKBlock,
                              MM_CFG_NO_PRELOAD, false);
    } else if (TILING_KEY_IS(10000900009000290002UL)) {
        KERNEL_TASK_TYPE(10000900009000290002UL, KERNEL_TYPE_MIX_AIC_1_2);
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, false, true, MatmulV3Advanced::MatmulStreamKKernel, MatmulV3Advanced::MatmulStreamKBlock,
                              MM_CFG_NO_PRELOAD, false);
    } else if (TILING_KEY_IS(10000900009000290003UL)) {
        KERNEL_TASK_TYPE(10000900009000290003UL, KERNEL_TYPE_MIX_AIC_1_2);
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, true, true, MatmulV3Advanced::MatmulStreamKKernel, MatmulV3Advanced::MatmulStreamKBlock,
                              MM_CFG_NO_PRELOAD, false);
    } else if (TILING_KEY_IS(10000902009000290000UL)) {
        KERNEL_TASK_TYPE(10000902009000290000UL, KERNEL_TYPE_MIX_AIC_1_2);
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, false, false, MatmulV3Advanced::MatmulStreamKKernel,
                                    MatmulV3Advanced::MatmulStreamKBlock, MM_CFG_NO_PRELOAD, true);
    } else if (TILING_KEY_IS(10000902009000290001UL)) {
        KERNEL_TASK_TYPE(10000902009000290001UL, KERNEL_TYPE_MIX_AIC_1_2);
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, true, false, MatmulV3Advanced::MatmulStreamKKernel,
                                    MatmulV3Advanced::MatmulStreamKBlock, MM_CFG_NO_PRELOAD, true);
    } else if (TILING_KEY_IS(10000902009000290002UL)) {
        KERNEL_TASK_TYPE(10000902009000290002UL, KERNEL_TYPE_MIX_AIC_1_2);
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, false, true, MatmulV3Advanced::MatmulStreamKKernel,
                                    MatmulV3Advanced::MatmulStreamKBlock, MM_CFG_NO_PRELOAD, true);
    } else if (TILING_KEY_IS(10000902009000290003UL)) {
        KERNEL_TASK_TYPE(10000902009000290003UL, KERNEL_TYPE_MIX_AIC_1_2);
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, true, true, MatmulV3Advanced::MatmulStreamKKernel,
                                    MatmulV3Advanced::MatmulStreamKBlock, MM_CFG_NO_PRELOAD, true);
    } else if (TILING_KEY_IS(10000900009001090000UL)) {
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, false, false, MatmulV3Advanced::MatmulAswKernelAL1FullLoad,
            MatmulV3Advanced::MatmulAswBlock, MM_CFG_NO_PRELOAD);
    } else if (TILING_KEY_IS(10000900009001090001UL)) {
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, true, false, MatmulV3Advanced::MatmulAswKernelAL1FullLoad,
            MatmulV3Advanced::MatmulAswBlock, MM_CFG_NO_PRELOAD);
    } else if (TILING_KEY_IS(10000900009001090002UL)) {
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, false, true, MatmulV3Advanced::MatmulAswKernelAL1FullLoad,
            MatmulV3Advanced::MatmulAswBlock, MM_CFG_NO_PRELOAD);
    } else if (TILING_KEY_IS(10000900009001090003UL)) {
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, true, true, MatmulV3Advanced::MatmulAswKernelAL1FullLoad,
            MatmulV3Advanced::MatmulAswBlock, MM_CFG_NO_PRELOAD);
    } else if (TILING_KEY_IS(10000900009001490000UL)) {
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, false, false, MatmulV3Advanced::MatmulAswKernelAL1FullLoad,
            MatmulV3Advanced::MatmulDaswBlock, MM_CFG_NO_PRELOAD);
    } else if (TILING_KEY_IS(10000900009001490001UL)) {
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, true, false, MatmulV3Advanced::MatmulAswKernelAL1FullLoad,
            MatmulV3Advanced::MatmulDaswBlock, MM_CFG_NO_PRELOAD);
    } else if (TILING_KEY_IS(10000900009001490002UL)) {
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, false, true, MatmulV3Advanced::MatmulAswKernelAL1FullLoad,
            MatmulV3Advanced::MatmulDaswBlock, MM_CFG_NO_PRELOAD);
    } else if (TILING_KEY_IS(10000900009001490003UL)) {
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, true, true, MatmulV3Advanced::MatmulAswKernelAL1FullLoad,
            MatmulV3Advanced::MatmulDaswBlock, MM_CFG_NO_PRELOAD);
    } else if (TILING_KEY_IS(10000900009002090000UL)) {
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, false, false, MatmulV3Advanced::MatmulAswKernelBL1FullLoad,
            MatmulV3Advanced::MatmulAswBlock, MM_CFG_NO_PRELOAD);
    } else if (TILING_KEY_IS(10000900009002090001UL)) {
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, true, false, MatmulV3Advanced::MatmulAswKernelBL1FullLoad,
            MatmulV3Advanced::MatmulAswBlock, MM_CFG_NO_PRELOAD);
    } else if (TILING_KEY_IS(10000900009002090002UL)) {
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, false, true, MatmulV3Advanced::MatmulAswKernelBL1FullLoad,
            MatmulV3Advanced::MatmulAswBlock, MM_CFG_NO_PRELOAD);
    } else if (TILING_KEY_IS(10000900009002090003UL)) {
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, true, true, MatmulV3Advanced::MatmulAswKernelBL1FullLoad,
            MatmulV3Advanced::MatmulAswBlock, MM_CFG_NO_PRELOAD);
    } else if (TILING_KEY_IS(10000900009002490000UL)) {
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, false, false, MatmulV3Advanced::MatmulAswKernelBL1FullLoad,
            MatmulV3Advanced::MatmulDaswBlock, MM_CFG_NO_PRELOAD);
    } else if (TILING_KEY_IS(10000900009002490001UL)) {
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, true, false, MatmulV3Advanced::MatmulAswKernelBL1FullLoad,
            MatmulV3Advanced::MatmulDaswBlock, MM_CFG_NO_PRELOAD);
    } else if (TILING_KEY_IS(10000900009002490002UL)) {
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, false, true, MatmulV3Advanced::MatmulAswKernelBL1FullLoad,
            MatmulV3Advanced::MatmulDaswBlock, MM_CFG_NO_PRELOAD);
    } else if (TILING_KEY_IS(10000900009002490003UL)) {
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, true, true, MatmulV3Advanced::MatmulAswKernelBL1FullLoad,
            MatmulV3Advanced::MatmulDaswBlock, MM_CFG_NO_PRELOAD);
    } else if (TILING_KEY_IS(10000901009000090000UL)) {
        KERNEL_TASK_TYPE(10000901009000090000UL, KERNEL_TYPE_MIX_AIC_1_2);
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, false, false, MatmulV3Advanced::MatmulFixpipeOptiKernel,
            MatmulV3Advanced::MatmulAswBlock, MM_CFG_NO_PRELOAD);
    } else if (TILING_KEY_IS(10000901009000090001UL)) {
        KERNEL_TASK_TYPE(10000901009000090001UL, KERNEL_TYPE_MIX_AIC_1_2);
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, true, false, MatmulV3Advanced::MatmulFixpipeOptiKernel,
            MatmulV3Advanced::MatmulAswBlock, MM_CFG_NO_PRELOAD);
    } else if (TILING_KEY_IS(10000901009000090002UL)) {
        KERNEL_TASK_TYPE(10000901009000090002UL, KERNEL_TYPE_MIX_AIC_1_2);
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, false, true, MatmulV3Advanced::MatmulFixpipeOptiKernel,
            MatmulV3Advanced::MatmulAswBlock, MM_CFG_NO_PRELOAD);
    } else if (TILING_KEY_IS(10000901009000090003UL)) {
        KERNEL_TASK_TYPE(10000901009000090003UL, KERNEL_TYPE_MIX_AIC_1_2);
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, true, true, MatmulV3Advanced::MatmulFixpipeOptiKernel,
            MatmulV3Advanced::MatmulAswBlock, MM_CFG_NO_PRELOAD);
    } else if (TILING_KEY_IS(10000901009000490000UL)) {
        KERNEL_TASK_TYPE(10000901009000490000UL, KERNEL_TYPE_MIX_AIC_1_2);
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, false, false, MatmulV3Advanced::MatmulFixpipeOptiKernel,
            MatmulV3Advanced::MatmulDaswBlock, MM_CFG_NO_PRELOAD);
    } else if (TILING_KEY_IS(10000901009000490001UL)) {
        KERNEL_TASK_TYPE(10000901009000490001UL, KERNEL_TYPE_MIX_AIC_1_2);
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, true, false, MatmulV3Advanced::MatmulFixpipeOptiKernel,
            MatmulV3Advanced::MatmulDaswBlock, MM_CFG_NO_PRELOAD);
    } else if (TILING_KEY_IS(10000901009000490002UL)) {
        KERNEL_TASK_TYPE(10000901009000490002UL, KERNEL_TYPE_MIX_AIC_1_2);
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, false, true, MatmulV3Advanced::MatmulFixpipeOptiKernel,
            MatmulV3Advanced::MatmulDaswBlock, MM_CFG_NO_PRELOAD);
    } else if (TILING_KEY_IS(10000901009000490003UL)) {
        KERNEL_TASK_TYPE(10000901009000490003UL, KERNEL_TYPE_MIX_AIC_1_2);
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, true, true, MatmulV3Advanced::MatmulFixpipeOptiKernel,
            MatmulV3Advanced::MatmulDaswBlock, MM_CFG_NO_PRELOAD);
    } else if (TILING_KEY_IS(10000902009000090000UL)) {
        KERNEL_TASK_TYPE(10000902009000090000UL, KERNEL_TYPE_MIX_AIC_1_2);
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, false, false, MatmulV3Advanced::MatmulFixpipeOptiDualDstKernel,
            MatmulV3Advanced::MatmulAswBlock, MM_CFG_NO_PRELOAD);
    } else if (TILING_KEY_IS(10000902009000090001UL)) {
        KERNEL_TASK_TYPE(10000902009000090001UL, KERNEL_TYPE_MIX_AIC_1_2);
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, true, false, MatmulV3Advanced::MatmulFixpipeOptiDualDstKernel,
            MatmulV3Advanced::MatmulAswBlock, MM_CFG_NO_PRELOAD);
    } else if (TILING_KEY_IS(10000902009000090002UL)) {
        KERNEL_TASK_TYPE(10000902009000090002UL, KERNEL_TYPE_MIX_AIC_1_2);
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, false, true, MatmulV3Advanced::MatmulFixpipeOptiDualDstKernel,
            MatmulV3Advanced::MatmulAswBlock, MM_CFG_NO_PRELOAD);
    } else if (TILING_KEY_IS(10000902009000090003UL)) {
        KERNEL_TASK_TYPE(10000902009000090003UL, KERNEL_TYPE_MIX_AIC_1_2);
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, true, true, MatmulV3Advanced::MatmulFixpipeOptiDualDstKernel,
            MatmulV3Advanced::MatmulAswBlock, MM_CFG_NO_PRELOAD);
    } else if (TILING_KEY_IS(10000902009000490000UL)) {
        KERNEL_TASK_TYPE(10000902009000490000UL, KERNEL_TYPE_MIX_AIC_1_2);
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, false, false, MatmulV3Advanced::MatmulFixpipeOptiDualDstKernel,
            MatmulV3Advanced::MatmulDaswBlock, MM_CFG_NO_PRELOAD);
    } else if (TILING_KEY_IS(10000902009000490001UL)) {
        KERNEL_TASK_TYPE(10000902009000490001UL, KERNEL_TYPE_MIX_AIC_1_2);
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, true, false, MatmulV3Advanced::MatmulFixpipeOptiDualDstKernel,
            MatmulV3Advanced::MatmulDaswBlock, MM_CFG_NO_PRELOAD);
    } else if (TILING_KEY_IS(10000902009000490002UL)) {
        KERNEL_TASK_TYPE(10000902009000490002UL, KERNEL_TYPE_MIX_AIC_1_2);
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, false, true, MatmulV3Advanced::MatmulFixpipeOptiDualDstKernel,
            MatmulV3Advanced::MatmulDaswBlock, MM_CFG_NO_PRELOAD);
    } else if (TILING_KEY_IS(10000902009000490003UL)) {
        KERNEL_TASK_TYPE(10000902009000490003UL, KERNEL_TYPE_MIX_AIC_1_2);
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, true, true, MatmulV3Advanced::MatmulFixpipeOptiDualDstKernel,
            MatmulV3Advanced::MatmulDaswBlock, MM_CFG_NO_PRELOAD);
    } else if (TILING_KEY_IS(10000900009003090000UL)) {
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, false, false, MatmulV3Advanced::MatmulAswKernelABL1FullLoad,
            MatmulV3Advanced::MatmulAswBlock, MM_CFG_NO_PRELOAD);
    } else if (TILING_KEY_IS(10000900009003090001UL)) {
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, true, false, MatmulV3Advanced::MatmulAswKernelABL1FullLoad,
            MatmulV3Advanced::MatmulAswBlock, MM_CFG_NO_PRELOAD);
    } else if (TILING_KEY_IS(10000900009003090002UL)) {
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, false, true, MatmulV3Advanced::MatmulAswKernelABL1FullLoad,
            MatmulV3Advanced::MatmulAswBlock, MM_CFG_NO_PRELOAD);
    } else if (TILING_KEY_IS(10000900009003090003UL)) {
        MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, true, true, MatmulV3Advanced::MatmulAswKernelABL1FullLoad,
            MatmulV3Advanced::MatmulAswBlock, MM_CFG_NO_PRELOAD);
    }
#else
    GET_TILING_DATA(tilingData, tilingGM);
#if defined(__CCE_AICORE__) && __CCE_AICORE__ < 220
    // 第一个模板使用mix类型的，使得整个算子的coreType在dyn场景都为mix，静态则根据选择的tilingkey决定coreType
    if (TILING_KEY_IS(10000000000000000000UL)) {
        MMV3_IMPL_CLASS(MatmulBaseUnAlignedKernel, format_x1, MatmulBaseBlock, MM_CFG_VEC_ND2NZ);
    } else if (TILING_KEY_IS(10000000000000000001UL)) {
        MMV3_IMPL_CLASS(MatmulBaseKernel, format_x1, MatmulBaseBlock, MM_CFG_VEC_ND2NZ);
    }
#else
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if defined(FORMAT_X2) && FORMAT_X2 == FORMAT_FRACTAL_NZ
    if (TILING_KEY_IS(10000000000000000000UL)) {
        MMV3_IMPL_CLASS(MatmulBaseUnAlignedKernel, format_x1, MatmulBaseBlock, MM_CFG_NO_PRELOAD);
    } else if (TILING_KEY_IS(10000000000000000001UL)) {
        KERNEL_TASK_TYPE(10000000000000000001UL, KERNEL_TYPE_AIC_ONLY);
        MMV3_IMPL_CLASS(MatmulBaseKernel, format_x1, MatmulBaseBlock, MM_CFG_NO_PRELOAD); 
    }
#else
    if (TILING_KEY_IS(10000000000000000000UL)) {
        MMV3_IMPL_CLASS(MatmulBaseUnAlignedKernel, format_x1, MatmulBaseBlock, MM_CFG_NO_PRELOAD);
    } else if (TILING_KEY_IS(10000000000000000021UL)) {
        MMV3_IMPL_CLASS(MatMulSingleCoreSplitKKernel, format_x1, MatmulSingleCoreSplitKBaseBlock, MM_CFG_PRELOAD_MK);
    } else if (TILING_KEY_IS(10000000000000000051UL)) {
        MMV3_IMPL_CLASS(MatMulSingleCoreSplitKKernel, format_x1, MatmulSingleCoreSplitKBaseBlock, MM_CFG_PRELOAD_MK, true);
    } else if (TILING_KEY_IS(10000000000000000061UL)) {
        MMV3_IMPL_CLASS(MatMulSingleCoreSplitKKernelGmToL1, format_x1, MatmulSingleCoreSplitKBaseBlock, MM_CFG_PRELOAD_MK);
    } else if (TILING_KEY_IS(10000000000000000020UL)) {
        MMV3_IMPL_CLASS(MatMulUnAlignedSingleCoreSplitKKernel, format_x1, MatmulSingleCoreSplitKBaseBlock,
                        MM_CFG_PRELOAD_MK);
    } else if (TILING_KEY_IS(10000000000000000060UL)) {
        MMV3_IMPL_CLASS(MatMulUnAlignedSingleCoreSplitKKernelGmToL1, format_x1, MatmulSingleCoreSplitKBaseBlock,
                        MM_CFG_PRELOAD_MK);
    } else if (TILING_KEY_IS(10000000000000000031UL)) {
        MMV3_IMPL(MatMulKernelDeterministicSplitK, format_x1, FIXPIPE_OPT_SELECT::BASE);
    } else if (TILING_KEY_IS(10000000000000000030UL)) {
        MMV3_IMPL(MatMulUnAlignedKernelDeterministicSplitK, format_x1, FIXPIPE_OPT_SELECT::BASE);
    } else if (TILING_KEY_IS(10000000000000000041UL)) {
        KERNEL_TASK_TYPE(10000000000000000041UL, KERNEL_TYPE_MIX_AIC_1_0);
        MMV3_IMPL(MatMulMultiCoreSplitK, format_x1, FIXPIPE_OPT_SELECT::BASE);
    } else if (TILING_KEY_IS(10000000000000000001UL)) {
        KERNEL_TASK_TYPE(10000000000000000001UL, KERNEL_TYPE_AIC_ONLY);
        MMV3_IMPL_CLASS(MatmulBaseKernel, format_x1, MatmulBaseBlock, MM_CFG_NO_PRELOAD);
    } else if (TILING_KEY_IS(10000000000000000101UL)) {
        KERNEL_TASK_TYPE(10000000000000000101UL, KERNEL_TYPE_AIC_ONLY);
        MMV3_IMPL_CLASS(MatmulBaseKernelAL1FullLoad, format_x1, MatmulBaseBlock, MM_CFG_MDL);
    } else if (TILING_KEY_IS(10000000000000000201UL)) {
        KERNEL_TASK_TYPE(10000000000000000201UL, KERNEL_TYPE_AIC_ONLY);
        MMV3_IMPL_CLASS(MatmulBaseKernelBL1FullLoad, format_x1, MatmulBaseBlock, MM_CFG_NO_PRELOAD,
                        MatmulCallBackFunc<nullptr, nullptr, CopyBL1>);
    } else if (TILING_KEY_IS(10000000000000010201UL)) {
        MMV3_IMPL_CLASS(MatmulBaseUnalignedNKernel, format_x1, MatmulBaseBlock, MM_CFG_NO_PRELOAD,
                        MatmulCallBackFunc<nullptr, nullptr, CopyBL1>);
    } else if (TILING_KEY_IS(10000000000000000200UL)) {
        MMV3_IMPL_CLASS(MatmulBaseUnAlignedKernelBL1FullLoad, format_x1, MatmulBaseBlock, MM_CFG_NO_PRELOAD,
                        MatmulCallBackFunc<nullptr, nullptr, CopyBL1>);
    } else if (TILING_KEY_IS(10000000000000010200UL)) {
        MMV3_IMPL_CLASS(MatmulBaseAToNZWithBL1FixpipeKernel, CubeFormat::NZ, MatmulBaseBlock, MM_CFG_NO_PRELOAD,
                        MatmulCallBackFunc<nullptr, nullptr, CopyBL1>);
    } else if (TILING_KEY_IS(10000000000000020201UL)) {
        MMV3_IMPL_C_CLASS(MatmulBaseUnalignedNKernel, format_x1, CubeFormat::NZ, MatmulBaseBlock, MM_CFG_NO_PRELOAD,
                        MatmulCallBackFunc<nullptr, nullptr, CopyBL1>, FIXPIPE_OPT_SELECT::VEC_NZ2ND_UNALIGNOUT);
    } else if (TILING_KEY_IS(10000000000000020031UL)) {
        MMV3_IMPL(MatMulKernelDeterministicSplitK, CubeFormat::NZ, FIXPIPE_OPT_SELECT::VEC_NZ2ND_UNALIGNOUT);
    } else if (TILING_KEY_IS(10000000000000020030UL)) {
        MMV3_IMPL(MatMulUnAlignedKernelDeterministicSplitK, CubeFormat::NZ, FIXPIPE_OPT_SELECT::VEC_NZ2ND_UNALIGNOUT);
    }
#endif
#endif
#endif
}
