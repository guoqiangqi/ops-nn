/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file in_training_update_grad_gamma_beta_tiling_key.h
 * \brief TPL template-parameter dispatch declaration for INTrainingUpdateGradGammaBeta.
 *
 * Single DATATYPE selector bound to the dtype of input #0 (res_gamma); the only supported
 * combination is float32, so the encoded TilingKey is unique (fp32 only -> one kernel instance).
 * The kernel entry must declare `template <typename D_T_RES_GAMMA>` so the build tool can
 * instantiate it from the selector list below (bnll / celu arch35 precedent).
 */

#ifndef __IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_TILING_KEY_H__
#define __IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

ASCENDC_TPL_ARGS_DECL(INTrainingUpdateGradGammaBeta,
                      ASCENDC_TPL_DATATYPE_DECL(D_T_RES_GAMMA, C_DT_FLOAT, ASCENDC_TPL_INPUT(0)));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_DATATYPE_SEL(D_T_RES_GAMMA, C_DT_FLOAT)), );

#endif // __IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_TILING_KEY_H__
