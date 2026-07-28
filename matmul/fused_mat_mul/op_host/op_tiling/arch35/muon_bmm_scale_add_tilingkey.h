/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file muon_bmm_scale_add_tilingkey.h
 * \brief Compile-time selection for optional alpha and beta scalar inputs.
 */

#pragma once

#include "ascendc/host_api/tiling/template_argument.h"
#include "matmul/mat_mul_v3/op_kernel/arch35/mat_mul_tiling_data.h"

ASCENDC_TPL_ARGS_DECL(MuonBmmScaleAdd, ASCENDC_TPL_BOOL_DECL(HAS_ALPHA, 0, 1),
                      ASCENDC_TPL_BOOL_DECL(HAS_BETA, 0, 1));

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
                         ASCENDC_TPL_BOOL_SEL(HAS_ALPHA, 0, 1), ASCENDC_TPL_BOOL_SEL(HAS_BETA, 0, 1),
                         ASCENDC_TPL_TILING_STRUCT_SEL(BatchMatMulV3BasicTilingData)), );
