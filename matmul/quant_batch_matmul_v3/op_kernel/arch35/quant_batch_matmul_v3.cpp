/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file quant_batch_matmul_v3.cpp
 * \brief
 */

// Temporary, bounded TTK diagnostics. Set to 0 before measuring performance.
#ifndef QBMM_X2PG_DEBUG
#define QBMM_X2PG_DEBUG 1
#endif

#include "../../inc/macro.h"

#include "quant_batch_matmul_v3_tiling_data.h"
#include "qbmm_cube_on_the_fly.h"
#include "qbmm_cube_on_the_fly_al1_full_load.h"
#include "quant_batch_matmul_v3_apt_tiling_key.h"

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102) && defined(ORIG_DTYPE_X1) && defined(ORIG_DTYPE_X2) && \
    defined(ORIG_DTYPE_SCALE) && defined(ORIG_DTYPE_Y) && defined(DT_INT8) && defined(DT_INT4) &&          \
    defined(DT_UINT64) && defined(DT_FLOAT16) && defined(FORMAT_X1) && defined(FORMAT_X2) &&                \
    defined(FORMAT_ND) && defined(FORMAT_FRACTAL_NZ) && (ORIG_DTYPE_X1 == DT_INT8) &&                       \
    (ORIG_DTYPE_X2 == DT_INT4) && (ORIG_DTYPE_SCALE == DT_UINT64) && (ORIG_DTYPE_Y == DT_FLOAT16) &&        \
    (FORMAT_X1 == FORMAT_ND) && (FORMAT_X2 == FORMAT_FRACTAL_NZ)
#include "x2_pergroup/qbmm_x2_pergroup_aiv.h"
#define SUPPORT_X2_PERGROUP_A8W4_KERNEL 1
#else
#define SUPPORT_X2_PERGROUP_A8W4_KERNEL 0
#endif

#if __FIXED_POINT_ONLY_CUBE_TO_L0C__
#include "qbmm_cube_on_the_fly_bl1_full_load.h"
#include "qbmm_cube_on_the_fly_abl1_full_load.h"
#include "qbmm_cube_on_the_fly_iterbatch.h"
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102)
#include "quant_batch_matmul_v3_x2_pergroup.h"
#endif
#endif
#if (ORIG_DTYPE_SCALE == DT_FLOAT || ORIG_DTYPE_SCALE == DT_BF16)
#include "qbmm_mix_online_dynamic.h"
#include "qbmm_mix_online_dynamic_al1_full_load.h"
#include "qbmm_mix_pertile_cmct.h"
#endif
#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif

#ifndef FORMAT_FRACTAL_NZ
#define FORMAT_FRACTAL_NZ
#endif

#if (ORIG_DTYPE_SCALE == DT_FLOAT8_E8M0)
#include "qbmm_mx_basic_api_cmct.h"
#else
#include "qbmm_cube_basic_api_cmct.h"
#endif

#if IS_BLAZE
#include "tensor_api/tensor.h"
#include "qbmm_cube_tensor_api_blaze.h"
#include "qbmm_mix_tensor_api_blaze.h"
#include "qbmm_mix_without_batch_tensor_api_blaze.h"
#include "qbmm_pertensor_streamk_tensor_api_blaze.h"
#if (ORIG_DTYPE_SCALE == DT_FLOAT8_E8M0)
#include "qbmm_mx_tensor_api_blaze.h"
#include "qbmm_mx_without_batch_tensor_api_blaze.h"
#include "qbmm_mx_l0c_pingpong.h"
#include "qbmm_mx_streamk_tensor_api_blaze.h"
#endif
#endif

#ifdef IS_A4W4I
#include "qbmm_int4_to_int8_preprocess.h"
#endif

#ifdef __CCE_KT_TEST__
#define UT_STATIC static
#else
#define UT_STATIC
#endif

// if run with ttk without bias, can't get DTYPE_BIAS macro
#undef DTYPE_BIAS
#if defined(ORIG_DTYPE_X1) && defined(DT_INT8) && ORIG_DTYPE_X1 == DT_INT8
// s8->s32
#define DTYPE_BIAS int32_t
#else
// fp8/hif8->fp32
#define DTYPE_BIAS float
#endif

// supportMmad平台ORIG_DTYPE_X1可以int8/int4, DTYPE_BIAS都是int32_t
#if __FIXED_POINT_ONLY_CUBE_TO_L0C__
#undef DTYPE_BIAS
#define DTYPE_BIAS int32_t
#endif

#if (defined(ORIG_DTYPE_X1) && defined(ORIG_DTYPE_SCALE))
#define SUPPORT_PERTILE              \
    (ORIG_DTYPE_SCALE == DT_FLOAT && \
     (ORIG_DTYPE_X1 == DT_HIFLOAT8 || ORIG_DTYPE_X1 == DT_FLOAT8_E4M3FN || ORIG_DTYPE_X1 == DT_FLOAT8_E5M2))
#else
#define SUPPORT_PERTILE false
#endif

#undef ORIG_DTYPE_PERTOKEN_SCALE
#undef DTYPE_PERTOKEN_SCALE
#define ORIG_DTYPE_PERTOKEN_SCALE DT_FLOAT
#define DTYPE_PERTOKEN_SCALE float

using namespace AscendC;
using namespace matmul;

#if (defined(ORIG_DTYPE_X1) && defined(ORIG_DTYPE_X2) && defined(ORIG_DTYPE_SCALE) && defined(FORMAT_X2))
#define IS_MX                                                                                                     \
    ((ORIG_DTYPE_X1 == DT_FLOAT8_E4M3FN || ORIG_DTYPE_X1 == DT_FLOAT8_E5M2 || ORIG_DTYPE_X1 == DT_FLOAT4_E2M1) && \
     (ORIG_DTYPE_X2 == DT_FLOAT8_E4M3FN || ORIG_DTYPE_X2 == DT_FLOAT8_E5M2 || ORIG_DTYPE_X2 == DT_FLOAT4_E2M1) && \
     ORIG_DTYPE_SCALE == DT_FLOAT8_E8M0)
#else
#define IS_MX false
#endif

#if defined(ORIG_DTYPE_SCALE)
#define CUBE_TEMPLATE_ND                                                                              \
    (ORIG_DTYPE_SCALE == DT_UINT64 || ORIG_DTYPE_SCALE == DT_INT64 || ORIG_DTYPE_SCALE == DT_FLOAT || \
     ORIG_DTYPE_SCALE == DT_BF16) &&                                                                  \
        FORMAT_X2 == FORMAT_ND
#else
#define CUBE_TEMPLATE_ND false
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

// DTYPE_LOC_LOCAL的使用场景是: scale 是 float/bfloat16，mix场景
// supportMmadS8S4平台还没有mix场景，这里可以不做修改。将来有mix场景的话，注意此处适配
#if defined(ORIG_DTYPE_X1) && defined(DT_INT8) && ORIG_DTYPE_X1 == DT_INT8
#define DTYPE_LOC_LOCAL int32_t
#else
#define DTYPE_LOC_LOCAL float
#endif

#if defined(ORIG_DTYPE_X2) && defined(DT_INT32) && ORIG_DTYPE_X2 == DT_INT32
#undef DTYPE_X2
#define DTYPE_X2 AscendC::int4b_t
#endif

#define QUANT_BMMV3_IMPL_CLASS(formatX1, formatX2, formatY, transposeX1, transposeX2, templateClass, ...)             \
    do {                                                                                                              \
        templateClass<DTYPE_X1, DTYPE_X2, DTYPE_SCALE, DTYPE_BIAS, DTYPE_PERTOKEN_SCALE, DTYPE_Y, formatX1, formatX2, \
                      formatY, transposeX1, transposeX2, DTYPE_LOC_LOCAL, __VA_ARGS__>                                \
            op;                                                                                                       \
        op.Init(x1, x2, scale, offset, bias, pertokenScale, y, user1, &tilingData, &tPipe);                           \
        op.Process();                                                                                                 \
    } while (0)

#if defined(ORIG_DTYPE_SCALE) && ORIG_DTYPE_SCALE == DT_FLOAT8_E8M0 && IS_BLAZE
#define QUANT_BMMV3_MX_BLAZE_IMPL_CLASS(aLayout, bLayout, cLayout, fullLoadMode)                               \
    do {                                                                                                       \
        if ASCEND_IS_AIC {                                                                                     \
            GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3BasicAPITilingData, tilingData, tiling); \
            QbmmMxTensorApiKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, aLayout, bLayout, cLayout, fullLoadMode>(       \
                x1, x2, scale, bias, pertokenScale, y, &tilingData);                                           \
        }                                                                                                      \
    } while (0)

#define QUANT_BMMV3_MX_WITHOUT_BATCH_BLAZE_IMPL_CLASS(aLayout, bLayout, cLayout, fullLoadMode)                       \
    do {                                                                                                             \
        if ASCEND_IS_AIC {                                                                                           \
            GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3TensorAPIWithoutBatchTilingData, tilingData,   \
                                        tiling);                                                                     \
            QbmmMxWithoutBatchTensorApiKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, aLayout, bLayout, cLayout, fullLoadMode>( \
                x1, x2, scale, bias, pertokenScale, y, &tilingData);                                                 \
        }                                                                                                            \
    } while (0)

#define QUANT_BMMV3_MX_L0C_PINGPONG_WITHOUT_BATCH_IMPL_CLASS(aLayout, bLayout, cLayout, fullLoadMode)              \
    do {                                                                                                           \
        if ASCEND_IS_AIC {                                                                                         \
            GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3TensorAPIWithoutBatchTilingData, tilingData, \
                                        tiling);                                                                   \
            QbmmMxL0CPingpongWithoutBatchTensorApiKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, aLayout, bLayout, cLayout,   \
                                                         fullLoadMode>(x1, x2, scale, bias, pertokenScale, y,      \
                                                                       &tilingData);                               \
        }                                                                                                          \
    } while (0)

#define QUANT_BMMV3_MX_L0C_PINGPONG_IMPL_CLASS(aLayout, bLayout, cLayout, fullLoadMode)                             \
    do {                                                                                                            \
        if ASCEND_IS_AIC {                                                                                          \
            GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3BasicAPITilingData, tilingData, tiling);      \
            QbmmMxL0CPingpongTensorApiKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, aLayout, bLayout, cLayout, fullLoadMode>( \
                x1, x2, scale, bias, pertokenScale, y, &tilingData);                                                \
        }                                                                                                           \
    } while (0)

#define QUANT_BMMV3_MX_STREAMK_BLAZE_IMPL_CLASS(aLayout, bLayout, cLayout, fullLoadMode)                          \
    do {                                                                                                          \
        GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3StreamKBasicAPITilingData, tilingData, tiling); \
        QbmmMxStreamKBasicApiKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, aLayout, bLayout, cLayout, fullLoadMode>(        \
            x1, x2, scale, bias, pertokenScale, y, user1, &tilingData);                                           \
    } while (0)
#endif

#if defined(ORIG_DTYPE_SCALE) && ORIG_DTYPE_SCALE == DT_FLOAT8_E8M0
#define QUANT_BMMV3_MX_CMCT_IMPL_CLASS(aLayout, bLayout, cLayout, fullLoadMode)                                \
    do {                                                                                                       \
        if ASCEND_IS_AIC {                                                                                     \
            GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3BasicAPITilingData, tilingData, tiling); \
            QbmmMxBasicApiKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, aLayout, bLayout, cLayout, fullLoadMode>(        \
                x1, x2, scale, bias, pertokenScale, y, &tilingData);                                           \
        }                                                                                                      \
    } while (0)
#endif

#if IS_BLAZE
#define QUANT_BMMV3_CUBE_TENSOR_API_IMPL_CLASS(aLayout, bLayout, cLayout, fullLoadMode)                              \
    do {                                                                                                             \
        if ASCEND_IS_AIC {                                                                                           \
            GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3BasicAPITilingData, tilingData, tiling);       \
            QbmmCubeTensorApiKernel<DTYPE_X1, DTYPE_X2, DTYPE_SCALE, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, cLayout, \
                                    fullLoadMode>(x1, x2, scale, bias, pertokenScale, y, &tilingData);               \
        }                                                                                                            \
    } while (0)
#define QUANT_BMMV3_MIX_TENSOR_API_IMPL_CLASS(aLayout, bLayout, cLayout, fullLoadMode)                          \
    do {                                                                                                        \
        GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3BasicAPITilingData, tilingData, tiling);      \
        QbmmMixTensorApiKernel<DTYPE_X1, DTYPE_X2, DTYPE_SCALE, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, cLayout, \
                               fullLoadMode>(x1, x2, scale, bias, pertokenScale, y, &tilingData);               \
    } while (0)
#define QUANT_BMMV3_MIX_WITHOUT_BATCH_TENSOR_API_IMPL_CLASS(aLayout, bLayout, cLayout, fullLoadMode)                   \
    do {                                                                                                               \
        GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3TensorAPIWithoutBatchTilingData, tilingData,         \
                                    tiling);                                                                           \
        QbmmMixWithoutBatchTensorApiKernel<DTYPE_X1, DTYPE_X2, DTYPE_SCALE, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,     \
                                           cLayout, fullLoadMode>(x1, x2, scale, bias, pertokenScale, y, &tilingData); \
    } while (0)

// Non-MX per-tensor StreamK template dtype combinations are selected by
// SUPPORT_NON_MX_STREAMK_TILING_KEY in quant_batch_matmul_v3_apt_tiling_key.h.
#define QUANT_BMMV3_PERTENSOR_STREAMK_BLAZE_IMPL_CLASS(aLayout, bLayout, cLayout, fullLoadMode)                     \
    do {                                                                                                            \
        GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3StreamKBasicAPITilingData, tilingData, tiling);   \
        QbmmPertensorStreamKTensorApiKernel<DTYPE_X1, DTYPE_X2, DTYPE_SCALE, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, \
                                            cLayout, fullLoadMode>(x1, x2, scale, bias, pertokenScale, y, user1,    \
                                                                   &tilingData);                                    \
    } while (0)
#endif

// ASCEND_IS_NOT_AIV 等价于 (分离架构ASCEND_IS_AIC OR 耦合架构)
#if CUBE_TEMPLATE_ND
#define QUANT_BMMV3_CUBE_CMCT_IMPL_CLASS(aLayout, bLayout, cLayout, fullLoadMode)                                   \
    do {                                                                                                            \
        if ASCEND_IS_NOT_AIV {                                                                                      \
            GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3BasicAPITilingData, tilingData, tiling);      \
            QbmmCubeBasicApiKernel<DTYPE_X1, DTYPE_X2, DTYPE_SCALE, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, cLayout, \
                                   fullLoadMode>(x1, x2, scale, bias, pertokenScale, y, &tilingData);               \
        }                                                                                                           \
    } while (0)
#endif

#if IS_BLAZE
template <int TPL_TRANS>
struct QbmmV3TeALayout;
template <>
struct QbmmV3TeALayout<0> {
    using Type = AscendC::Te::NDExtLayoutPtn;
};
template <>
struct QbmmV3TeALayout<1> {
    using Type = AscendC::Te::DNExtLayoutPtn;
};

template <int TPL_TRANS>
struct QbmmV3TeBLayoutNd;
template <>
struct QbmmV3TeBLayoutNd<0> {
    using Type = AscendC::Te::NDExtLayoutPtn;
};
template <>
struct QbmmV3TeBLayoutNd<1> {
    using Type = AscendC::Te::DNExtLayoutPtn;
};

template <int TPL_TRANS>
struct QbmmV3TeBLayoutNz;
template <>
struct QbmmV3TeBLayoutNz<0> {
    using Type = AscendC::Te::NZLayoutPtn;
};
template <>
struct QbmmV3TeBLayoutNz<1> {
    using Type = AscendC::Te::ZNLayoutPtn;
};
#endif

template <int TPL_TRANS>
struct QbmmV3CmctALayout;
template <>
struct QbmmV3CmctALayout<0> {
    using Type = Cmct::Gemm::layout::RowMajor;
};
template <>
struct QbmmV3CmctALayout<1> {
    using Type = Cmct::Gemm::layout::ColumnMajor;
};

template <int TPL_TRANS>
struct QbmmV3CmctBLayoutNd;
template <>
struct QbmmV3CmctBLayoutNd<0> {
    using Type = Cmct::Gemm::layout::RowMajor;
};
template <>
struct QbmmV3CmctBLayoutNd<1> {
    using Type = Cmct::Gemm::layout::ColumnMajor;
};

template <int TPL_TRANS>
struct QbmmV3CmctBLayoutNz;
template <>
struct QbmmV3CmctBLayoutNz<0> {
    using Type = Cmct::Gemm::layout::Nz;
};
template <>
struct QbmmV3CmctBLayoutNz<1> {
    using Type = Cmct::Gemm::layout::Zn;
};

template <int TPL_ATRANS, int TPL_BTRANS, int TPL_BATCHMODE, int TPL_KERNELTYPE, int TPL_APILEVEL>
UT_STATIC __global__ __aicore__ void quant_batch_matmul_v3(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR offset,
                                                           GM_ADDR bias, GM_ADDR pertokenScale, GM_ADDR y,
                                                           GM_ADDR workSpace, GM_ADDR tiling)
{
#if defined(__NPU_ARCH__) && QBMM_X2PG_DEBUG
    if constexpr (TPL_KERNELTYPE == TPL_VEC_EPILOGUE_X2_PERGROUP) {
        if (AscendC::GetBlockIdx() == 0) {
            AscendC::PRINTF("[X2PG][entry] arch=%u KT=%d API=%d batchMode=%d transB=%d\n",
                            static_cast<uint32_t>(__NPU_ARCH__), TPL_KERNELTYPE, TPL_APILEVEL,
                            TPL_BATCHMODE, TPL_BTRANS);
            AscendC::PRINTF("[X2PG][args] x1=%lu x2=%lu scale=%lu y=%lu workspace=%lu\n",
                            reinterpret_cast<uint64_t>(x1), reinterpret_cast<uint64_t>(x2),
                            reinterpret_cast<uint64_t>(scale), reinterpret_cast<uint64_t>(y),
                            reinterpret_cast<uint64_t>(workSpace));
#if __FIXED_POINT_ONLY_CUBE_TO_L0C__
            AscendC::PRINTF("[X2PG][entry] cube-to-l0c gate enabled\n");
#else
            AscendC::PRINTF("[X2PG][entry] cube-to-l0c gate DISABLED: pergroup dispatch excluded\n");
#endif
        }
    }
#endif
    if (workSpace == nullptr) {
#if defined(__NPU_ARCH__) && QBMM_X2PG_DEBUG
        if constexpr (TPL_KERNELTYPE == TPL_VEC_EPILOGUE_X2_PERGROUP) {
            if (AscendC::GetBlockIdx() == 0) {
                AscendC::PRINTF("[X2PG][entry] EARLY RETURN: null workspace\n");
            }
        }
#endif
        return;
    }
    TPipe tPipe;
    GM_ADDR user1 = GetUserWorkspace(workSpace);
#if defined(__NPU_ARCH__) && QBMM_X2PG_DEBUG
    if constexpr (TPL_KERNELTYPE == TPL_VEC_EPILOGUE_X2_PERGROUP) {
        if (AscendC::GetBlockIdx() == 0) {
            AscendC::PRINTF("[X2PG][entry] userWorkspace=%lu\n", reinterpret_cast<uint64_t>(user1));
        }
    }
#endif
    if (user1 == nullptr) {
        return;
    }

    REGISTER_NONE_TILING;
    constexpr bool transA = static_cast<bool>(TPL_ATRANS);
    constexpr bool transB = static_cast<bool>(TPL_BTRANS);
#if IS_BLAZE
    using TeALayout = typename QbmmV3TeALayout<TPL_ATRANS>::Type;
    using TeBLayoutNd = typename QbmmV3TeBLayoutNd<TPL_BTRANS>::Type;
    using TeBLayoutNz = typename QbmmV3TeBLayoutNz<TPL_BTRANS>::Type;
#endif
    using CmctALayout = typename QbmmV3CmctALayout<TPL_ATRANS>::Type;
    using CmctBLayoutNd = typename QbmmV3CmctBLayoutNd<TPL_BTRANS>::Type;
    using CmctBLayoutNz = typename QbmmV3CmctBLayoutNz<TPL_BTRANS>::Type;

#if SUPPORT_X2_PERGROUP_A8W4_KERNEL
    if constexpr (TPL_ATRANS == 0 && TPL_BATCHMODE == TPL_WITH_BATCH &&
                  TPL_KERNELTYPE == TPL_VEC_EPILOGUE_X2_PERGROUP && TPL_APILEVEL == TPL_API_LEVEL_BASIC) {
        GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3BasicAPITilingData, tilingData, tiling);
        QuantBatchMatmulV3::QbmmX2PerGroupA8W4Args args{x1, x2, scale, bias, y, user1};
        if constexpr (TPL_BTRANS == 0) {
            using AicKernel = QuantBatchMatmulV3::QbmmX2PerGroupA8W4AicNoTrans;
            using Kernel = QuantBatchMatmulV3::QbmmX2PerGroupA8W4<AicKernel,
                                                                  QuantBatchMatmulV3::QbmmX2PerGroupAiv>;
            Kernel op;
            op.Init(args, &tilingData, &tPipe);
            op.Process();
        } else {
            using AicKernel = QuantBatchMatmulV3::QbmmX2PerGroupA8W4AicTrans;
            using Kernel = QuantBatchMatmulV3::QbmmX2PerGroupA8W4<AicKernel,
                                                                  QuantBatchMatmulV3::QbmmX2PerGroupAiv>;
            Kernel op;
            op.Init(args, &tilingData, &tPipe);
            op.Process();
        }
#if QBMM_X2PG_DEBUG
        // TPipe is still alive here; its destructor runs after the return below.
        AscendC::PRINTF("[A8W4][return pending] block=%u\n",
                        static_cast<uint32_t>(AscendC::GetBlockIdx()));
#endif
        return;
    }
#endif

#ifdef IS_A4W4I
#if defined(ORIG_DTYPE_SCALE) && (ORIG_DTYPE_SCALE == DT_UINT64 || ORIG_DTYPE_SCALE == DT_INT64)
    GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3BasicAPITilingData, tilingData, tiling);
    uint64_t m = tilingData.matmulTiling.m;
    uint64_t n = tilingData.matmulTiling.n;
    uint64_t k = tilingData.matmulTiling.k;
    uint64_t batchC = tilingData.params.batchC;
#else
    GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3TilingDataParams, tilingData, tiling);
    uint64_t m = tilingData.matmulTiling.M;
    uint64_t n = tilingData.matmulTiling.N;
    uint64_t k = tilingData.matmulTiling.Ka;
    uint64_t batchC = tilingData.params.batchC;
#endif
    if ASCEND_IS_AIV {
        QbmmInt4ToInt8Preprocess preprocessOp;
        preprocessOp.Init(x1, x2, user1, tPipe, m, n, k, batchC);
        preprocessOp.Process();
        tPipe.Reset();
    }
    x1 = user1;
    x2 = user1 + DequantBmm::Align(batchC * m * k * sizeof(int8_t), ALIGN_SIZE_128);
    SyncAll<false>();
#endif

#if (ORIG_DTYPE_SCALE == DT_FLOAT || ORIG_DTYPE_SCALE == DT_BF16)
#if SUPPORT_MIX_WITHOUT_BATCH_TILING_KEY
    if constexpr (TPL_APILEVEL == TPL_API_LEVEL_BLAZE && TPL_ATRANS == 0) {
        if constexpr (TPL_KERNELTYPE == TPL_VEC_EPILOGUE_WITH_MMAPI) {
            if constexpr (TPL_BATCHMODE == TPL_WITHOUT_BATCH) {
                QUANT_BMMV3_MIX_WITHOUT_BATCH_TENSOR_API_IMPL_CLASS(TeALayout, TeBLayoutNz, AscendC::Te::NDExtLayoutPtn,
                                                                    0);
            } else if constexpr (TPL_BATCHMODE == TPL_WITH_BATCH) {
                QUANT_BMMV3_MIX_TENSOR_API_IMPL_CLASS(TeALayout, TeBLayoutNz, AscendC::Te::NDExtLayoutPtn, 0);
            }
        } else if constexpr (TPL_KERNELTYPE == TPL_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI) {
            if constexpr (TPL_BATCHMODE == TPL_WITHOUT_BATCH) {
                QUANT_BMMV3_MIX_WITHOUT_BATCH_TENSOR_API_IMPL_CLASS(TeALayout, TeBLayoutNz, AscendC::Te::NDExtLayoutPtn,
                                                                    Blaze::Gemm::A_FULL_LOAD_MODE);
            } else if constexpr (TPL_BATCHMODE == TPL_WITH_BATCH) {
                QUANT_BMMV3_MIX_TENSOR_API_IMPL_CLASS(TeALayout, TeBLayoutNz, AscendC::Te::NDExtLayoutPtn,
                                                      Blaze::Gemm::A_FULL_LOAD_MODE);
            }
        }
    }
#endif
    if constexpr (TPL_BATCHMODE == TPL_WITH_BATCH && TPL_APILEVEL == TPL_API_LEVEL_HIGH) { // Batch Mode = WITH_BATCH;
        if constexpr (TPL_KERNELTYPE == TPL_VEC_EPILOGUE_WITH_MMAPI) {                     // Kernel Type = 2;
            GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3TilingDataParams, tilingData, tiling);
            QUANT_BMMV3_IMPL_CLASS(format_x1, format_x2, format_y, transA, transB,
                                   QuantBatchMatmulV3::QuantBmmPertokenRegbaseKernel,
                                   QuantBatchMatmulV3::QuantBmmAswBlock, MM_CFG_NO_PRELOAD_OPEN_UNIT_FLAG);
        }
        if constexpr (TPL_KERNELTYPE == TPL_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI) { // Kernel Type = 3;
            GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3TilingDataParams, tilingData, tiling);
            QUANT_BMMV3_IMPL_CLASS(format_x1, format_x2, format_y, transA, transB,
                                   QuantBatchMatmulV3::QuantBmmPertokenAL1FullLoad,
                                   QuantBatchMatmulV3::QuantBmmAswBlock, MM_CFG_NO_PRELOAD_OPEN_UNIT_FLAG);
        }
    }
#endif

    if constexpr (DequantBmm::IsMxType<DTYPE_SCALE>()) {
#if IS_MX
#if defined(FORMAT_X2) && FORMAT_X2 == FORMAT_FRACTAL_NZ
#if IS_BLAZE
        if constexpr (TPL_BATCHMODE == TPL_WITHOUT_BATCH && TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_WITH_MMAPI &&
                      TPL_APILEVEL == TPL_API_LEVEL_BLAZE) {
            QUANT_BMMV3_MX_WITHOUT_BATCH_BLAZE_IMPL_CLASS(TeALayout, TeBLayoutNz, AscendC::Te::NDExtLayoutPtn, 0);
        } else if constexpr (TPL_BATCHMODE == TPL_WITHOUT_BATCH &&
                             TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI &&
                             TPL_APILEVEL == TPL_API_LEVEL_BLAZE) {
            QUANT_BMMV3_MX_WITHOUT_BATCH_BLAZE_IMPL_CLASS(TeALayout, TeBLayoutNz, AscendC::Te::NDExtLayoutPtn,
                                                          Blaze::Gemm::A_FULL_LOAD_MODE);
        } else if constexpr (TPL_BATCHMODE == TPL_WITHOUT_BATCH &&
                             TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_WITH_MMAPI_MX_L0C_PINGPONG &&
                             TPL_APILEVEL == TPL_API_LEVEL_BLAZE) {
            QUANT_BMMV3_MX_L0C_PINGPONG_WITHOUT_BATCH_IMPL_CLASS(TeALayout, TeBLayoutNz, AscendC::Te::NDExtLayoutPtn,
                                                                 0);
        } else if constexpr (TPL_BATCHMODE == TPL_WITHOUT_BATCH &&
                             TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI_MX_L0C_PINGPONG &&
                             TPL_APILEVEL == TPL_API_LEVEL_BLAZE) {
            QUANT_BMMV3_MX_L0C_PINGPONG_WITHOUT_BATCH_IMPL_CLASS(TeALayout, TeBLayoutNz, AscendC::Te::NDExtLayoutPtn,
                                                                 Blaze::Gemm::A_FULL_LOAD_MODE);
        } else if constexpr (TPL_BATCHMODE == TPL_WITHOUT_BATCH &&
                             TPL_KERNELTYPE == TPL_VEC_EPILOGUE_STREAMK_WITH_MMAPI &&
                             TPL_APILEVEL == TPL_API_LEVEL_BLAZE) {
            QUANT_BMMV3_MX_STREAMK_BLAZE_IMPL_CLASS(TeALayout, TeBLayoutNz, AscendC::Te::NDExtLayoutPtn, 0);
        } else if constexpr (TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_WITH_MMAPI && TPL_APILEVEL == TPL_API_LEVEL_BLAZE) {
            QUANT_BMMV3_MX_BLAZE_IMPL_CLASS(TeALayout, TeBLayoutNz, AscendC::Te::NDExtLayoutPtn, 0);
        } else if constexpr (TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_WITH_MMAPI_MX_L0C_PINGPONG &&
                             TPL_APILEVEL == TPL_API_LEVEL_BLAZE) {
            QUANT_BMMV3_MX_L0C_PINGPONG_IMPL_CLASS(TeALayout, TeBLayoutNz, AscendC::Te::NDExtLayoutPtn, 0);
        } else if constexpr (TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI_MX_L0C_PINGPONG &&
                             TPL_APILEVEL == TPL_API_LEVEL_BLAZE) {
            QUANT_BMMV3_MX_L0C_PINGPONG_IMPL_CLASS(TeALayout, TeBLayoutNz, AscendC::Te::NDExtLayoutPtn,
                                                   Blaze::Gemm::A_FULL_LOAD_MODE);
        } else if constexpr (TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI &&
                             TPL_APILEVEL == TPL_API_LEVEL_BLAZE) {
            QUANT_BMMV3_MX_BLAZE_IMPL_CLASS(TeALayout, TeBLayoutNz, AscendC::Te::NDExtLayoutPtn,
                                            Blaze::Gemm::A_FULL_LOAD_MODE);
        }
#endif
        if constexpr (TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_WITH_MMAPI && TPL_APILEVEL == TPL_API_LEVEL_BASIC) {
            QUANT_BMMV3_MX_CMCT_IMPL_CLASS(CmctALayout, CmctBLayoutNz, Cmct::Gemm::layout::RowMajorAlign, 0);
        } else if constexpr (TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI &&
                             TPL_APILEVEL == TPL_API_LEVEL_BASIC) {
            QUANT_BMMV3_MX_CMCT_IMPL_CLASS(CmctALayout, CmctBLayoutNz, Cmct::Gemm::layout::RowMajorAlign,
                                           Cmct::Gemm::A_FULL_LOAD_MODE);
        }
#else
#if IS_BLAZE
        if constexpr (TPL_BATCHMODE == TPL_WITHOUT_BATCH && TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_WITH_MMAPI &&
                      TPL_APILEVEL == TPL_API_LEVEL_BLAZE) {
            QUANT_BMMV3_MX_WITHOUT_BATCH_BLAZE_IMPL_CLASS(TeALayout, TeBLayoutNd, AscendC::Te::NDExtLayoutPtn, 0);
        } else if constexpr (TPL_BATCHMODE == TPL_WITHOUT_BATCH &&
                             TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI &&
                             TPL_APILEVEL == TPL_API_LEVEL_BLAZE) {
            QUANT_BMMV3_MX_WITHOUT_BATCH_BLAZE_IMPL_CLASS(TeALayout, TeBLayoutNd, AscendC::Te::NDExtLayoutPtn,
                                                          Blaze::Gemm::A_FULL_LOAD_MODE);
        } else if constexpr (TPL_BATCHMODE == TPL_WITHOUT_BATCH &&
                             TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_WITH_MMAPI_MX_L0C_PINGPONG &&
                             TPL_APILEVEL == TPL_API_LEVEL_BLAZE) {
            QUANT_BMMV3_MX_L0C_PINGPONG_WITHOUT_BATCH_IMPL_CLASS(TeALayout, TeBLayoutNd, AscendC::Te::NDExtLayoutPtn,
                                                                 0);
        } else if constexpr (TPL_BATCHMODE == TPL_WITHOUT_BATCH &&
                             TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI_MX_L0C_PINGPONG &&
                             TPL_APILEVEL == TPL_API_LEVEL_BLAZE) {
            QUANT_BMMV3_MX_L0C_PINGPONG_WITHOUT_BATCH_IMPL_CLASS(TeALayout, TeBLayoutNd, AscendC::Te::NDExtLayoutPtn,
                                                                 Blaze::Gemm::A_FULL_LOAD_MODE);
        } else if constexpr (TPL_BATCHMODE == TPL_WITHOUT_BATCH &&
                             TPL_KERNELTYPE == TPL_VEC_EPILOGUE_STREAMK_WITH_MMAPI &&
                             TPL_APILEVEL == TPL_API_LEVEL_BLAZE) {
            QUANT_BMMV3_MX_STREAMK_BLAZE_IMPL_CLASS(TeALayout, TeBLayoutNd, AscendC::Te::NDExtLayoutPtn, 0);
        } else if constexpr (TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_WITH_MMAPI && TPL_APILEVEL == TPL_API_LEVEL_BLAZE) {
            QUANT_BMMV3_MX_BLAZE_IMPL_CLASS(TeALayout, TeBLayoutNd, AscendC::Te::NDExtLayoutPtn, 0);
        } else if constexpr (TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_WITH_MMAPI_MX_L0C_PINGPONG &&
                             TPL_APILEVEL == TPL_API_LEVEL_BLAZE) {
            QUANT_BMMV3_MX_L0C_PINGPONG_IMPL_CLASS(TeALayout, TeBLayoutNd, AscendC::Te::NDExtLayoutPtn, 0);
        } else if constexpr (TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI_MX_L0C_PINGPONG &&
                             TPL_APILEVEL == TPL_API_LEVEL_BLAZE) {
            QUANT_BMMV3_MX_L0C_PINGPONG_IMPL_CLASS(TeALayout, TeBLayoutNd, AscendC::Te::NDExtLayoutPtn,
                                                   Blaze::Gemm::A_FULL_LOAD_MODE);
        } else if constexpr (TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI &&
                             TPL_APILEVEL == TPL_API_LEVEL_BLAZE) {
            QUANT_BMMV3_MX_BLAZE_IMPL_CLASS(TeALayout, TeBLayoutNd, AscendC::Te::NDExtLayoutPtn,
                                            Blaze::Gemm::A_FULL_LOAD_MODE);
        }
#endif
        if constexpr (TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_WITH_MMAPI && TPL_APILEVEL == TPL_API_LEVEL_BASIC) {
            QUANT_BMMV3_MX_CMCT_IMPL_CLASS(CmctALayout, CmctBLayoutNd, Cmct::Gemm::layout::RowMajorAlign, 0);
        } else if constexpr (TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI &&
                             TPL_APILEVEL == TPL_API_LEVEL_BASIC) {
            QUANT_BMMV3_MX_CMCT_IMPL_CLASS(CmctALayout, CmctBLayoutNd, Cmct::Gemm::layout::RowMajorAlign,
                                           Cmct::Gemm::A_FULL_LOAD_MODE);
        }
#endif
#endif
    } else {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510) && IS_BLAZE && SUPPORT_NON_MX_STREAMK_TILING_KEY
        // Non-MX per-tensor StreamK uses the no-batch tiling key; keep it outside the legacy with-batch dispatch.
        if constexpr (TPL_BATCHMODE == TPL_WITHOUT_BATCH && TPL_KERNELTYPE == TPL_VEC_EPILOGUE_STREAMK_WITH_MMAPI &&
                      TPL_APILEVEL == TPL_API_LEVEL_BLAZE) {
#if CUBE_TEMPLATE_ND
            QUANT_BMMV3_PERTENSOR_STREAMK_BLAZE_IMPL_CLASS(TeALayout, TeBLayoutNd, AscendC::Te::NDExtLayoutPtn, 0);
#elif defined(FORMAT_X2) && FORMAT_X2 == FORMAT_FRACTAL_NZ
            QUANT_BMMV3_PERTENSOR_STREAMK_BLAZE_IMPL_CLASS(TeALayout, TeBLayoutNz, AscendC::Te::NDExtLayoutPtn, 0);
#endif
        }
#endif
        if constexpr (TPL_BATCHMODE == TPL_WITH_BATCH) { // Batch Mode = WITH_BATCH
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#if CUBE_TEMPLATE_ND
#if IS_BLAZE
            if constexpr (TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_WITH_MMAPI &&
                          TPL_APILEVEL == TPL_API_LEVEL_BLAZE) { // Kernel Type = 0;
                QUANT_BMMV3_CUBE_TENSOR_API_IMPL_CLASS(TeALayout, TeBLayoutNd, AscendC::Te::NDExtLayoutPtn, 0);
            }
            if constexpr (TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI &&
                          TPL_APILEVEL == TPL_API_LEVEL_BLAZE) { // Kernel Type = 1;
                QUANT_BMMV3_CUBE_TENSOR_API_IMPL_CLASS(TeALayout, TeBLayoutNd, AscendC::Te::NDExtLayoutPtn,
                                                       Blaze::Gemm::A_FULL_LOAD_MODE);
            }
#endif
            if constexpr (TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_WITH_MMAPI &&
                          TPL_APILEVEL == TPL_API_LEVEL_BASIC) { // Kernel Type = 0;
                QUANT_BMMV3_CUBE_CMCT_IMPL_CLASS(CmctALayout, CmctBLayoutNd, Cmct::Gemm::layout::RowMajorAlign, 0);
            }
            if constexpr (TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI &&
                          TPL_APILEVEL == TPL_API_LEVEL_BASIC) { // Kernel Type = 1;
                QUANT_BMMV3_CUBE_CMCT_IMPL_CLASS(CmctALayout, CmctBLayoutNd, Cmct::Gemm::layout::RowMajorAlign,
                                                 Cmct::Gemm::A_FULL_LOAD_MODE);
            }
#elif defined(FORMAT_X2) && FORMAT_X2 == FORMAT_FRACTAL_NZ
#if IS_BLAZE
            if constexpr (TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_WITH_MMAPI && TPL_APILEVEL == TPL_API_LEVEL_BLAZE) {
                QUANT_BMMV3_CUBE_TENSOR_API_IMPL_CLASS(TeALayout, TeBLayoutNz, AscendC::Te::NDExtLayoutPtn, 0);
            }
            if constexpr (TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI &&
                          TPL_APILEVEL == TPL_API_LEVEL_BLAZE) {
                QUANT_BMMV3_CUBE_TENSOR_API_IMPL_CLASS(TeALayout, TeBLayoutNz, AscendC::Te::NDExtLayoutPtn,
                                                       Blaze::Gemm::A_FULL_LOAD_MODE);
            }
#endif
            if constexpr (TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_WITH_MMAPI && TPL_APILEVEL == TPL_API_LEVEL_HIGH) {
                GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3TilingDataParams, tilingData, tiling);
                MatMulASWKernel<DTYPE_X1, DTYPE_X2, DTYPE_SCALE, DTYPE_BIAS, DTYPE_Y, format_x1, format_x2, format_y,
                                transA, transB>
                    op;
                op.Init(x1, x2, bias, scale, pertokenScale, y, user1, &tilingData, &tPipe);
                op.Process();
            }
            if constexpr (TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI &&
                          TPL_APILEVEL == TPL_API_LEVEL_HIGH) {
                GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3TilingDataParams, tilingData, tiling);
                QuantBatchMatmulV3::MatmulAswKernelAL1FullLoad<DTYPE_X1, DTYPE_X2, DTYPE_SCALE, DTYPE_BIAS, DTYPE_Y,
                                                               format_x1, format_x2, format_y, transA, transB>
                    op;
                op.Init(x1, x2, bias, scale, pertokenScale, y, user1, &tilingData, &tPipe);
                op.Process();
            }
#endif
#endif
        }
    }
#define QBMM_QUANT_GB_IMPL_CLASS(xLayout, wLayout, yLayout)                                                           \
    do {                                                                                                              \
        GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3BasicAPITilingData, tilingData, tiling);            \
        QbmmCmctPertileKernel<DTYPE_X1, DTYPE_X2, DTYPE_BIAS, DTYPE_SCALE, float, DTYPE_Y, xLayout, wLayout, yLayout, \
                              DTYPE_LOC_LOCAL>(x1, x2, bias, scale, pertokenScale, y, user1, &tilingData, &tPipe);    \
    } while (0)

#if SUPPORT_PERTILE
    if constexpr (TPL_BATCHMODE == TPL_WITH_BATCH && TPL_KERNELTYPE == TPL_VEC_EPILOGUE_WITH_CUSTOM_MM &&
                  TPL_APILEVEL == TPL_API_LEVEL_BASIC) { // Batch Mode = WITH_BATCH; Kernel Type = 4;
#if defined(FORMAT_X2) && (FORMAT_X2 == FORMAT_FRACTAL_NZ)
        // WeightNz: B in Fractal NZ format. B layout is Nz(non-transB)/Zn(transB).
        // Note: only transA=False is supported (guarded by host tiling IsCapable !transA check);
        // A/B layouts are selected by TPL_ATRANS/TPL_BTRANS aliases for TilingKey compile-time enum completeness.
        QBMM_QUANT_GB_IMPL_CLASS(CmctALayout, CmctBLayoutNz, Cmct::Gemm::layout::RowMajorAlign);
#else
        QBMM_QUANT_GB_IMPL_CLASS(CmctALayout, CmctBLayoutNd, Cmct::Gemm::layout::RowMajorAlign);
#endif
    }
#endif

/*
 * 纯cube场景
 * IS_BLAZE && WEIGHT_ND  -> 3510(blaze asw/al1)       FIXED_POINT_ONLY_CUBE_TO_L0C(none)
 * IS_BLAZE && WEIGHT_NZ  -> 3510(blaze asw/al1)       FIXED_POINT_ONLY_CUBE_TO_L0C(none)
 * !IS_BLAZE && WEIGHT_ND -> 3510(cmct asw/al1)        FIXED_POINT_ONLY_CUBE_TO_L0C(cmct asw/al1/bl1; highapi iterbatch)
 * !IS_BLAZE && WEIGHT_NZ -> 3510(highapi asw/al1)     FIXED_POINT_ONLY_CUBE_TO_L0C(highapi asw/al1/bl1/abl1/iterbatch)
 */
#if __FIXED_POINT_ONLY_CUBE_TO_L0C__
    // high api iterbatch
    if constexpr (TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_WITH_BMMAPI && TPL_APILEVEL == TPL_API_LEVEL_HIGH) {
        GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3TilingDataParams, tilingData, tiling);
        QuantBatchMatmulV3::QbmmIterBatchKernel<DTYPE_X1, DTYPE_X2, DTYPE_SCALE, DTYPE_BIAS, DTYPE_Y, format_x1,
                                                format_x2, format_y, transA, transB, MM_CFG_MULTI_BATCH>
            op;
        op.Init(x1, x2, bias, scale, pertokenScale, y, user1, &tilingData, &tPipe);
        op.Process();
    }
    if constexpr (TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_WITH_BMMAPI_NO_BATCH_OUT &&
                  TPL_APILEVEL == TPL_API_LEVEL_HIGH) {
        GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3TilingDataParams, tilingData, tiling);
        QuantBatchMatmulV3::QbmmIterBatchKernel<DTYPE_X1, DTYPE_X2, DTYPE_SCALE, DTYPE_BIAS, DTYPE_Y, format_x1,
                                                format_x2, format_y, transA, transB, MM_CFG_MULTI_BATCH_NO_BATCH_OUT>
            op;
        op.Init(x1, x2, bias, scale, pertokenScale, y, user1, &tilingData, &tPipe);
        op.Process();
    }

    if constexpr (TPL_BATCHMODE == TPL_WITH_BATCH) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102) && defined(ORIG_DTYPE_X1) && defined(ORIG_DTYPE_X2) && \
    defined(ORIG_DTYPE_SCALE) && defined(ORIG_DTYPE_Y) && defined(DT_INT8) && defined(DT_UINT64) &&        \
    defined(DT_FLOAT16) && defined(FORMAT_X1) && defined(FORMAT_X2) && defined(FORMAT_ND) &&                \
    defined(FORMAT_FRACTAL_NZ) && (ORIG_DTYPE_X1 == DT_INT8) && (ORIG_DTYPE_SCALE == DT_UINT64) &&          \
    (ORIG_DTYPE_Y == DT_FLOAT16) && (FORMAT_X1 == FORMAT_ND) && (FORMAT_X2 == FORMAT_FRACTAL_NZ) &&         \
    (ORIG_DTYPE_X2 == DT_INT8)
        // A8W8-only: A8W4 uses the dedicated dispatch above. Its early return does not prevent
        // template instantiation here, so INT4 must be excluded at preprocessing time.
        // X2 Per-Group (1952 only, coding plan 6/S1.7): the AIC fills L0C group by group and
        // the fixpipe dequantizes each group into P_g; the AIV accumulates the FP32 sum across groups
        // in UB. The shared BasicAPI tilingData is reused (no dedicated per-group struct, plan P1/D1).
        if constexpr (TPL_KERNELTYPE == TPL_VEC_EPILOGUE_X2_PERGROUP &&
                      TPL_APILEVEL == TPL_API_LEVEL_BASIC) { // Kernel Type = 12;
#if QBMM_X2PG_DEBUG
            if (AscendC::GetBlockIdx() == 0) {
                AscendC::PRINTF("[X2PG][dispatch] selected X2 pergroup\n");
            }
#endif
            GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3BasicAPITilingData, tilingData, tiling);
#if QBMM_X2PG_DEBUG
            if (AscendC::GetBlockIdx() == 0) {
                uint32_t debugIsAic = 0;
                uint32_t debugIsAiv = 0;
                if ASCEND_IS_AIC { debugIsAic = 1; }
                if ASCEND_IS_AIV { debugIsAiv = 1; }
                AscendC::PRINTF("[X2PG][core] ASCEND_IS_AIC=%u ASCEND_IS_AIV=%u\n",
                                debugIsAic, debugIsAiv);
#ifdef __DAV_CUBE__
                AscendC::PRINTF("[X2PG][core] __DAV_CUBE__ defined\n");
#endif
#ifdef __DAV_VEC__
                AscendC::PRINTF("[X2PG][core] __DAV_VEC__ defined\n");
#endif
#ifdef SPLIT_CORE_CUBE
                AscendC::PRINTF("[X2PG][core] SPLIT_CORE_CUBE defined\n");
#endif
#ifdef SPLIT_CORE_VEC
                AscendC::PRINTF("[X2PG][core] SPLIT_CORE_VEC defined\n");
#endif
                AscendC::PRINTF("[X2PG][tiling] M=%u N=%u K=%u baseM=%u baseN=%u baseK=%u G=%u\n",
                                static_cast<uint32_t>(tilingData.matmulTiling.m),
                                static_cast<uint32_t>(tilingData.matmulTiling.n),
                                static_cast<uint32_t>(tilingData.matmulTiling.k),
                                static_cast<uint32_t>(tilingData.matmulTiling.baseM),
                                static_cast<uint32_t>(tilingData.matmulTiling.baseN),
                                static_cast<uint32_t>(tilingData.matmulTiling.baseK),
                                static_cast<uint32_t>(tilingData.params.groupSizeK));
                AscendC::PRINTF("[X2PG][init] begin\n");
            }
#endif
            QuantBatchMatmulV3::QuantBatchMatmulV3X2PerGroup<DTYPE_X1, DTYPE_X2, int32_t, DTYPE_SCALE, half, float,
                                                             DTYPE_Y, transB>
                op;
            op.Init(x1, x2, scale, bias, y, user1, &tilingData, &tPipe);
#if QBMM_X2PG_DEBUG
            if (AscendC::GetBlockIdx() == 0) {
                AscendC::PRINTF("[X2PG][init] complete\n");
            }
#endif
            op.Process();
#if QBMM_X2PG_DEBUG
            if (AscendC::GetBlockIdx() == 0) {
                AscendC::PRINTF("[X2PG][process] complete\n");
            }
#endif
        }
#endif
#if CUBE_TEMPLATE_ND && defined(ORIG_DTYPE_X1) && defined(ORIG_DTYPE_X2) && defined(DT_INT8) && \
    ORIG_DTYPE_X1 == DT_INT8 && ORIG_DTYPE_X2 == DT_INT8
        if constexpr (TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_WITH_MMAPI &&
                      TPL_APILEVEL == TPL_API_LEVEL_BASIC) { // Kernel Type = 0;
            QUANT_BMMV3_CUBE_CMCT_IMPL_CLASS(CmctALayout, CmctBLayoutNd, Cmct::Gemm::layout::RowMajorAlign, 0);
        }
        if constexpr (TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI &&
                      TPL_APILEVEL == TPL_API_LEVEL_BASIC) { // Kernel Type = 1;
            QUANT_BMMV3_CUBE_CMCT_IMPL_CLASS(CmctALayout, CmctBLayoutNd, Cmct::Gemm::layout::RowMajorAlign,
                                             Cmct::Gemm::A_FULL_LOAD_MODE);
        }
        if constexpr (TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOBL1_WITH_MMAPI &&
                      TPL_APILEVEL == TPL_API_LEVEL_BASIC) {
            QUANT_BMMV3_CUBE_CMCT_IMPL_CLASS(CmctALayout, CmctBLayoutNd, Cmct::Gemm::layout::RowMajorAlign,
                                             Cmct::Gemm::B_FULL_LOAD_MODE);
        }
#else
        if constexpr (TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_WITH_MMAPI &&
                      TPL_APILEVEL == TPL_API_LEVEL_HIGH) { // Kernel Type = 0;
            GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3TilingDataParams, tilingData, tiling);
            MatMulASWKernel<DTYPE_X1, DTYPE_X2, DTYPE_SCALE, DTYPE_BIAS, DTYPE_Y, format_x1, format_x2, format_y,
                            transA, transB>
                op;
            op.Init(x1, x2, bias, scale, pertokenScale, y, user1, &tilingData, &tPipe);
            op.Process();
        }
        if constexpr (TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI &&
                      TPL_APILEVEL == TPL_API_LEVEL_HIGH) { // Kernel Type = 1;
            GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3TilingDataParams, tilingData, tiling);
            QuantBatchMatmulV3::MatmulAswKernelAL1FullLoad<DTYPE_X1, DTYPE_X2, DTYPE_SCALE, DTYPE_BIAS, DTYPE_Y,
                                                           format_x1, format_x2, format_y, transA, transB>
                op;
            op.Init(x1, x2, bias, scale, pertokenScale, y, user1, &tilingData, &tPipe);
            op.Process();
        }
        if constexpr (TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOABL1_WITH_MMAPI &&
                      TPL_APILEVEL == TPL_API_LEVEL_HIGH) {
            GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3TilingDataParams, tilingData, tiling);
            QuantBatchMatmulV3::MatmulAswKernelABL1FullLoad<DTYPE_X1, DTYPE_X2, DTYPE_SCALE, DTYPE_BIAS, DTYPE_Y,
                                                            format_x1, format_x2, format_y, transA, transB>
                op;
            op.Init(x1, x2, bias, scale, pertokenScale, y, user1, &tilingData, &tPipe);
            op.Process();
        }
        if constexpr (TPL_KERNELTYPE == TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOBL1_WITH_MMAPI &&
                      TPL_APILEVEL == TPL_API_LEVEL_HIGH) {
            GET_TILING_DATA_WITH_STRUCT(DequantBmm::QuantBatchMatmulV3TilingDataParams, tilingData, tiling);
            QuantBatchMatmulV3::MatmulAswKernelBL1FullLoad<DTYPE_X1, DTYPE_X2, DTYPE_SCALE, DTYPE_BIAS, DTYPE_Y,
                                                           format_x1, format_x2, format_y, transA, transB>
                op;
            op.Init(x1, x2, bias, scale, pertokenScale, y, user1, &tilingData, &tPipe);
            op.Process();
        }
#endif
    }
#endif
}
