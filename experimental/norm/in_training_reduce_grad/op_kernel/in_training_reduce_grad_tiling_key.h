/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

/*!
 * \file in_training_reduce_grad_tiling_key.h
 * \brief InTrainingReduceGrad tiling-key 模板参数声明（按 dy dtype 分发）
 *
 * 算子签名按 reg_op.h：
 *   - dy / x / pd_x ∈ {DT_FLOAT, DT_FLOAT16}
 *   - aux (variance/mean/res_gamma/res_beta/gamma) 始终 DT_FLOAT
 * 因此模板参数仅需以 dy 为基准的 D_T_DY 一维分发。
 */

#ifndef _IN_TRAINING_REDUCE_GRAD_TILING_KEY_H_
#define _IN_TRAINING_REDUCE_GRAD_TILING_KEY_H_

#include "ascendc/host_api/tiling/template_argument.h"

ASCENDC_TPL_ARGS_DECL(InTrainingReduceGrad,
    ASCENDC_TPL_DATATYPE_DECL(D_T_DY, C_DT_FLOAT, C_DT_FLOAT16, ASCENDC_TPL_INPUT(0))
);

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_DY, C_DT_FLOAT)
    ),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_DY, C_DT_FLOAT16)
    )
);

#endif  // _IN_TRAINING_REDUCE_GRAD_TILING_KEY_H_
