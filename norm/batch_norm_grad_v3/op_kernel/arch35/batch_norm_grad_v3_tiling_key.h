/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef BATCH_NORM_GRAD_V3_TILING_KEY_H
#define BATCH_NORM_GRAD_V3_TILING_KEY_H

#include "ascendc/host_api/tiling/template_argument.h"

// Scheduling modes are shared by Host selection and Kernel template dispatch.
// Value zero is reserved: the legacy default TilingData remains available to A2/A3.
#define BNG_V3_SCH_RAR_FULL_LOAD 1
#define BNG_V3_SCH_RAR_SPLIT_R1 2
#define BNG_V3_SCH_RAR_SPLIT_R0 3
#define BNG_V3_SCH_RA_FULL_LOAD 4
#define BNG_V3_SCH_RA_RECOMPUTE 5
#define BNG_V3_SCH_RA_SPLIT_R 6
#define BNG_V3_SCH_RA_SPLIT_R_FUSED_SINGLE 7
#define BNG_V3_SCH_RA_SPLIT_R_FUSED_PAIR 8
#define BNG_V3_SCH_RA_SPLIT_R_PACKED 9
#define BNG_V3_SCH_INFER_CHANNEL_LAST 10
#define BNG_V3_SCH_INFER 11
#define BNG_V3_SCH_RAR_SPLIT_CORE_R1 12

// UINT template values are encoded by their declaration index.
// Keep the reserved zero so the selected mode and encoded index stay aligned.
ASCENDC_TPL_ARGS_DECL(BatchNormGradV3,
                      ASCENDC_TPL_UINT_DECL(SCHEDULE, ASCENDC_TPL_4_BW, ASCENDC_TPL_UI_LIST, 0,
                                            BNG_V3_SCH_RAR_FULL_LOAD, BNG_V3_SCH_RAR_SPLIT_R1, BNG_V3_SCH_RAR_SPLIT_R0,
                                            BNG_V3_SCH_RA_FULL_LOAD, BNG_V3_SCH_RA_RECOMPUTE, BNG_V3_SCH_RA_SPLIT_R,
                                            BNG_V3_SCH_RA_SPLIT_R_FUSED_SINGLE, BNG_V3_SCH_RA_SPLIT_R_FUSED_PAIR,
                                            BNG_V3_SCH_RA_SPLIT_R_PACKED, BNG_V3_SCH_INFER_CHANNEL_LAST,
                                            BNG_V3_SCH_INFER, BNG_V3_SCH_RAR_SPLIT_CORE_R1));

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0),
                         ASCENDC_TPL_UINT_SEL(SCHEDULE, ASCENDC_TPL_UI_LIST, BNG_V3_SCH_RAR_FULL_LOAD),
                         ASCENDC_TPL_TILING_STRUCT_SEL(BatchNormGradV3RARFullLoadTilingData)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0),
                         ASCENDC_TPL_UINT_SEL(SCHEDULE, ASCENDC_TPL_UI_LIST, BNG_V3_SCH_RAR_SPLIT_R1),
                         ASCENDC_TPL_TILING_STRUCT_SEL(BatchNormGradV3RARRecomputeTilingData)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0),
                         ASCENDC_TPL_UINT_SEL(SCHEDULE, ASCENDC_TPL_UI_LIST, BNG_V3_SCH_RAR_SPLIT_R0),
                         ASCENDC_TPL_TILING_STRUCT_SEL(BatchNormGradV3RARRecomputeTilingData)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0),
                         ASCENDC_TPL_UINT_SEL(SCHEDULE, ASCENDC_TPL_UI_LIST, BNG_V3_SCH_RA_FULL_LOAD),
                         ASCENDC_TPL_TILING_STRUCT_SEL(BatchNormGradV3RAFullLoadTilingData)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0),
                         ASCENDC_TPL_UINT_SEL(SCHEDULE, ASCENDC_TPL_UI_LIST, BNG_V3_SCH_RA_RECOMPUTE),
                         ASCENDC_TPL_TILING_STRUCT_SEL(BatchNormGradV3RARecomputeTilingData)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0),
                         ASCENDC_TPL_UINT_SEL(SCHEDULE, ASCENDC_TPL_UI_LIST, BNG_V3_SCH_RA_SPLIT_R),
                         ASCENDC_TPL_TILING_STRUCT_SEL(BatchNormGradV3RASplitRTilingData)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0),
                         ASCENDC_TPL_UINT_SEL(SCHEDULE, ASCENDC_TPL_UI_LIST, BNG_V3_SCH_RA_SPLIT_R_FUSED_SINGLE),
                         ASCENDC_TPL_TILING_STRUCT_SEL(BatchNormGradV3RASplitRTilingData)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0),
                         ASCENDC_TPL_UINT_SEL(SCHEDULE, ASCENDC_TPL_UI_LIST, BNG_V3_SCH_RA_SPLIT_R_FUSED_PAIR),
                         ASCENDC_TPL_TILING_STRUCT_SEL(BatchNormGradV3RASplitRTilingData)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0),
                         ASCENDC_TPL_UINT_SEL(SCHEDULE, ASCENDC_TPL_UI_LIST, BNG_V3_SCH_RA_SPLIT_R_PACKED),
                         ASCENDC_TPL_TILING_STRUCT_SEL(BatchNormGradV3RASplitRTilingData)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0),
                         ASCENDC_TPL_UINT_SEL(SCHEDULE, ASCENDC_TPL_UI_LIST, BNG_V3_SCH_INFER_CHANNEL_LAST),
                         ASCENDC_TPL_TILING_STRUCT_SEL(BatchNormGradV3InferChannelLastTilingData)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0),
                         ASCENDC_TPL_UINT_SEL(SCHEDULE, ASCENDC_TPL_UI_LIST, BNG_V3_SCH_INFER),
                         ASCENDC_TPL_TILING_STRUCT_SEL(BatchNormGradV3InferTilingData)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0),
                         ASCENDC_TPL_UINT_SEL(SCHEDULE, ASCENDC_TPL_UI_LIST, BNG_V3_SCH_RAR_SPLIT_CORE_R1),
                         ASCENDC_TPL_TILING_STRUCT_SEL(BatchNormGradV3RARSplitCoreR1TilingData)));

#endif // BATCH_NORM_GRAD_V3_TILING_KEY_H
