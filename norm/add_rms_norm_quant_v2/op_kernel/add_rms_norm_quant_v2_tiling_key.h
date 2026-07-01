/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file add_rms_norm_quant_v2_tiling_key.h
 * \brief add_rms_norm_quant_v2 tiling key declare
 */

#ifndef __ADD_RMS_NORM_QUANT_V2_TILING_KEY_H__
#define __ADD_RMS_NORM_QUANT_V2_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

#define ADD_RMS_NORM_QUANT_V2_TPL_KERNEL_NORMAL 0
#define ADD_RMS_NORM_QUANT_V2_TPL_KERNEL_SPLIT_REDUCE 1
#define ADD_RMS_NORM_QUANT_V2_TPL_KERNEL_PERF 2

#define ADD_RMS_NORM_QUANT_V2_TPL_HAS_RESOUT_NO 0
#define ADD_RMS_NORM_QUANT_V2_TPL_HAS_RESOUT_YES 1

ASCENDC_TPL_ARGS_DECL(AddRmsNormQuantV2,
    ASCENDC_TPL_UINT_DECL(kernelType, ASCENDC_TPL_4_BW, ASCENDC_TPL_UI_LIST,
        ADD_RMS_NORM_QUANT_V2_TPL_KERNEL_NORMAL,
        ADD_RMS_NORM_QUANT_V2_TPL_KERNEL_SPLIT_REDUCE,
        ADD_RMS_NORM_QUANT_V2_TPL_KERNEL_PERF),
    ASCENDC_TPL_UINT_DECL(hasResOut, ASCENDC_TPL_1_BW, ASCENDC_TPL_UI_LIST,
        ADD_RMS_NORM_QUANT_V2_TPL_HAS_RESOUT_NO,
        ADD_RMS_NORM_QUANT_V2_TPL_HAS_RESOUT_YES)
);

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_UINT_SEL(kernelType, ASCENDC_TPL_UI_LIST,
            ADD_RMS_NORM_QUANT_V2_TPL_KERNEL_NORMAL,
            ADD_RMS_NORM_QUANT_V2_TPL_KERNEL_SPLIT_REDUCE,
            ADD_RMS_NORM_QUANT_V2_TPL_KERNEL_PERF),
        ASCENDC_TPL_UINT_SEL(hasResOut, ASCENDC_TPL_UI_LIST,
            ADD_RMS_NORM_QUANT_V2_TPL_HAS_RESOUT_NO,
            ADD_RMS_NORM_QUANT_V2_TPL_HAS_RESOUT_YES)));

#endif
