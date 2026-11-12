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
 * \file mat_mul_v3.cpp
 * \brief
 */

#include "../../inc/macro.h"

#include "mat_mul_tiling_key.h"
#include "../mat_mul_v3_common.h"
#include "mat_mul_tiling_data.h"
// [TEMP-FMA-ONLY] 快速编译验证: 临时注释非FMA模板, 验证后还原
#if 0
#include "mat_mul_asw_kernel.h"
#include "mat_mul_full_load.h"

#if !__FIXED_POINT_ONLY_CUBE_TO_L0C__
#include "mat_mul_stream_k_kernel.h"
#include "mat_mul_fixpipe_opti.h"
#include "mat_mul_input_k_eq_zero_clear_output.h"
#include "mat_mul_pingpong_basic.h"
#include "mat_mul_basic_split_k.h"
#include "mat_mul_bl1_full_load.h"
#include "mat_mul_fixpipe.h"
#include "mat_mul_streamk.h"
#include "mat_mul_streamk_split_k.h"
#include "mat_mul_al1_full_load.h"
#endif

#include "mat_mul_pingpong_basic_cmct.h"
#include "mat_mul_to_mul_cmct.h"
#include "mat_mul_to_multi_mul_cmct.h"
#endif
#include "mat_mul_fma_mul_cmct.h"

using namespace Cmct;
using namespace Cmct::Gemm;
using namespace AscendC;
using namespace matmul;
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

template <int8_t API_LEVEL, int8_t A_TRANS, int8_t B_TRANS, int8_t BATCH_MODEL, int8_t MODEL, int8_t FULL_LOAD,
          int8_t L0C2OUT_MODEL>
__global__ __aicore__ void mat_mul_v3(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR biasGM, GM_ADDR offsetWGM, GM_ADDR cGM,
                                      GM_ADDR workspaceGM, GM_ADDR tilingGM)
{
    AscendC::InitSocState();
    constexpr bool aTran = (A_TRANS == 1);
    constexpr bool bTran = (B_TRANS == 1);

    using aLayout = std::conditional_t<aTran, layout::ColumnMajor, layout::RowMajor>;
    using bLayout = std::conditional_t<(format_x2 == CubeFormat::NZ), std::conditional_t<bTran, layout::Zn, layout::Nz>,
                                       std::conditional_t<bTran, layout::ColumnMajor, layout::RowMajor>>;
// [TEMP-FMA-ONLY] layoutA/B/C仅被注释掉的tensorLevel分支使用, 一并关闭, 验证后还原
#if 0
    using layoutA = AscendC::Std::conditional_t<aTran, asc::te::dn_ext_layout_ptn, asc::te::nd_ext_layout_ptn>;
    using layoutB = AscendC::Std::conditional_t<
        bTran,
        AscendC::Std::conditional_t<(format_x2 == CubeFormat::NZ), asc::te::zn_layout_ptn, asc::te::dn_ext_layout_ptn>,
        AscendC::Std::conditional_t<(format_x2 == CubeFormat::NZ), asc::te::nz_layout_ptn, asc::te::nd_ext_layout_ptn>>;
    // C GM layout
    using layoutC = asc::te::nd_ext_layout_ptn;
#endif

    REGISTER_TILING_DEFAULT(MatMulV3TilingDataCopy);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);

    // [TEMP-FMA-ONLY] 其余模板分支临时注释, 验证后还原
    if constexpr (API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_NO_FULL_LOAD && MODEL == MAT_MUL_FMA_MUL &&
                  L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
        GET_TILING_DATA_WITH_STRUCT(MatMulFmaTilingData, tilingData, tilingGM);
        MatmulV3Advanced::MatMulFmaMulActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                                layout::RowMajor>(aGM, bGM, biasGM, cGM, workspaceGM, tilingData);
    }
}
