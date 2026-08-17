/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FLAT_QUANT_TILING_KEY_H
#define FLAT_QUANT_TILING_KEY_H

#include "ascendc/host_api/tiling/template_argument.h"
#include "flat_quant_tiling_key_public.h"

ASCENDC_TPL_ARGS_DECL(FlatQuant,
                      ASCENDC_TPL_UINT_DECL(VERSION, ASCENDC_TPL_1_BW, ASCENDC_TPL_UI_LIST, FLAT_QUANT_ARCH22,
                                            FLAT_QUANT_ARCH35),
                      ASCENDC_TPL_UINT_DECL(KERNEL_TYPE, ASCENDC_TPL_2_BW, ASCENDC_TPL_UI_LIST, FLAT_QUANT_KERNEL_BASIC,
                                            FLAT_QUANT_KERNEL_HIGH_API, FLAT_QUANT_KERNEL_CMCT),
                      ASCENDC_TPL_UINT_DECL(OUT_DTYPE, ASCENDC_TPL_2_BW, ASCENDC_TPL_UI_LIST, FLAT_QUANT_OUT_INT4,
                                            FLAT_QUANT_OUT_MXFP4),
                      ASCENDC_TPL_UINT_DECL(SHAPE_MODE, ASCENDC_TPL_4_BW, ASCENDC_TPL_UI_LIST, FLAT_QUANT_SHAPE_DEFAULT,
                                            FLAT_QUANT_SHAPE_DOUBLE, FLAT_QUANT_SHAPE_SPLIT, FLAT_QUANT_SHAPE_ONE));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
                                     ASCENDC_TPL_UINT_SEL(VERSION, ASCENDC_TPL_UI_LIST, FLAT_QUANT_ARCH22),
                                     ASCENDC_TPL_UINT_SEL(KERNEL_TYPE, ASCENDC_TPL_UI_LIST, FLAT_QUANT_KERNEL_BASIC),
                                     ASCENDC_TPL_UINT_SEL(OUT_DTYPE, ASCENDC_TPL_UI_LIST, FLAT_QUANT_OUT_INT4),
                                     ASCENDC_TPL_UINT_SEL(SHAPE_MODE, ASCENDC_TPL_UI_LIST, FLAT_QUANT_SHAPE_DEFAULT),
                                     ASCENDC_TPL_TILING_STRUCT_SEL(FlatQuantTilingData)),
                ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
                                     ASCENDC_TPL_UINT_SEL(VERSION, ASCENDC_TPL_UI_LIST, FLAT_QUANT_ARCH22),
                                     ASCENDC_TPL_UINT_SEL(KERNEL_TYPE, ASCENDC_TPL_UI_LIST, FLAT_QUANT_KERNEL_BASIC),
                                     ASCENDC_TPL_UINT_SEL(OUT_DTYPE, ASCENDC_TPL_UI_LIST, FLAT_QUANT_OUT_INT4),
                                     ASCENDC_TPL_UINT_SEL(SHAPE_MODE, ASCENDC_TPL_UI_LIST, FLAT_QUANT_SHAPE_DOUBLE),
                                     ASCENDC_TPL_TILING_STRUCT_SEL(FlatQuantTilingData)),
                ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
                                     ASCENDC_TPL_UINT_SEL(VERSION, ASCENDC_TPL_UI_LIST, FLAT_QUANT_ARCH22),
                                     ASCENDC_TPL_UINT_SEL(KERNEL_TYPE, ASCENDC_TPL_UI_LIST, FLAT_QUANT_KERNEL_BASIC),
                                     ASCENDC_TPL_UINT_SEL(OUT_DTYPE, ASCENDC_TPL_UI_LIST, FLAT_QUANT_OUT_INT4),
                                     ASCENDC_TPL_UINT_SEL(SHAPE_MODE, ASCENDC_TPL_UI_LIST, FLAT_QUANT_SHAPE_SPLIT),
                                     ASCENDC_TPL_TILING_STRUCT_SEL(FlatQuantTilingData)),
                ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
                                     ASCENDC_TPL_UINT_SEL(VERSION, ASCENDC_TPL_UI_LIST, FLAT_QUANT_ARCH22),
                                     ASCENDC_TPL_UINT_SEL(KERNEL_TYPE, ASCENDC_TPL_UI_LIST, FLAT_QUANT_KERNEL_HIGH_API),
                                     ASCENDC_TPL_UINT_SEL(OUT_DTYPE, ASCENDC_TPL_UI_LIST, FLAT_QUANT_OUT_INT4),
                                     ASCENDC_TPL_UINT_SEL(SHAPE_MODE, ASCENDC_TPL_UI_LIST, FLAT_QUANT_SHAPE_DEFAULT),
                                     ASCENDC_TPL_TILING_STRUCT_SEL(FlatQuantTilingData)),
                ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
                                     ASCENDC_TPL_UINT_SEL(VERSION, ASCENDC_TPL_UI_LIST, FLAT_QUANT_ARCH22),
                                     ASCENDC_TPL_UINT_SEL(KERNEL_TYPE, ASCENDC_TPL_UI_LIST, FLAT_QUANT_KERNEL_BASIC),
                                     ASCENDC_TPL_UINT_SEL(OUT_DTYPE, ASCENDC_TPL_UI_LIST, FLAT_QUANT_OUT_INT4),
                                     ASCENDC_TPL_UINT_SEL(SHAPE_MODE, ASCENDC_TPL_UI_LIST, FLAT_QUANT_SHAPE_ONE),
                                     ASCENDC_TPL_TILING_STRUCT_SEL(FlatQuantTilingData)),
                ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
                                     ASCENDC_TPL_UINT_SEL(VERSION, ASCENDC_TPL_UI_LIST, FLAT_QUANT_ARCH35),
                                     ASCENDC_TPL_UINT_SEL(KERNEL_TYPE, ASCENDC_TPL_UI_LIST, FLAT_QUANT_KERNEL_HIGH_API),
                                     ASCENDC_TPL_UINT_SEL(OUT_DTYPE, ASCENDC_TPL_UI_LIST, FLAT_QUANT_OUT_INT4),
                                     ASCENDC_TPL_UINT_SEL(SHAPE_MODE, ASCENDC_TPL_UI_LIST, FLAT_QUANT_SHAPE_DEFAULT),
                                     ASCENDC_TPL_TILING_STRUCT_SEL(FlatQuantTilingData)),
                ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
                                     ASCENDC_TPL_UINT_SEL(VERSION, ASCENDC_TPL_UI_LIST, FLAT_QUANT_ARCH35),
                                     ASCENDC_TPL_UINT_SEL(KERNEL_TYPE, ASCENDC_TPL_UI_LIST, FLAT_QUANT_KERNEL_HIGH_API),
                                     ASCENDC_TPL_UINT_SEL(OUT_DTYPE, ASCENDC_TPL_UI_LIST, FLAT_QUANT_OUT_MXFP4),
                                     ASCENDC_TPL_UINT_SEL(SHAPE_MODE, ASCENDC_TPL_UI_LIST, FLAT_QUANT_SHAPE_DEFAULT),
                                     ASCENDC_TPL_TILING_STRUCT_SEL(FlatQuantTilingData)),
                ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
                                     ASCENDC_TPL_UINT_SEL(VERSION, ASCENDC_TPL_UI_LIST, FLAT_QUANT_ARCH35),
                                     ASCENDC_TPL_UINT_SEL(KERNEL_TYPE, ASCENDC_TPL_UI_LIST, FLAT_QUANT_KERNEL_CMCT),
                                     ASCENDC_TPL_UINT_SEL(OUT_DTYPE, ASCENDC_TPL_UI_LIST, FLAT_QUANT_OUT_MXFP4),
                                     ASCENDC_TPL_UINT_SEL(SHAPE_MODE, ASCENDC_TPL_UI_LIST, FLAT_QUANT_SHAPE_DEFAULT),
                                     ASCENDC_TPL_TILING_STRUCT_SEL(FlatQuantTilingData)));

#endif // FLAT_QUANT_TILING_KEY_H
