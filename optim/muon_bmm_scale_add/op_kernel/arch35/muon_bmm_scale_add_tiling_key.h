/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * Compile-time variants for MuonBmmScaleAdd.  BF16 ND is the only V1 data
 * path, so beta presence is the sole template dimension.
 */
#ifndef MUON_BMM_SCALE_ADD_TILING_KEY_H
#define MUON_BMM_SCALE_ADD_TILING_KEY_H

#include "ascendc/host_api/tiling/template_argument.h"
#include "muon_bmm_scale_add_tiling_data.h"

#define MUON_BMM_SCALE_ADD_NO_BETA 0
#define MUON_BMM_SCALE_ADD_HAS_BETA 1

ASCENDC_TPL_ARGS_DECL(MuonBmmScaleAdd,
                      ASCENDC_TPL_BOOL_DECL(HAS_BETA, MUON_BMM_SCALE_ADD_NO_BETA, MUON_BMM_SCALE_ADD_HAS_BETA));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
                                     ASCENDC_TPL_BOOL_SEL(HAS_BETA, MUON_BMM_SCALE_ADD_NO_BETA),
                                     ASCENDC_TPL_TILING_STRUCT_SEL(MuonBmmScaleAddTilingData)),
                ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
                                     ASCENDC_TPL_BOOL_SEL(HAS_BETA, MUON_BMM_SCALE_ADD_HAS_BETA),
                                     ASCENDC_TPL_TILING_STRUCT_SEL(MuonBmmScaleAddTilingData)));

#endif // MUON_BMM_SCALE_ADD_TILING_KEY_H
