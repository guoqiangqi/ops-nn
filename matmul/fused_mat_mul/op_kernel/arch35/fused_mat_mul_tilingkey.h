/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_mat_mul_tilingkey.h
 * \brief
 */

#ifndef FUSED_MAT_MUL_TILINGKEY_H
#define FUSED_MAT_MUL_TILINGKEY_H

#include "ascendc/host_api/tiling/template_argument.h"

#define F_NO_TRANS 0
#define F_A_TRANS 1
#define F_B_TRANS 2
#define F_AB_TRANS 3

#define F_OPTYPE_NONE 0
#define F_OPTYPE_ADD 1
#define F_OPTYPE_MUL 2
#define F_OPTYPE_GELU_ERF 3
#define F_OPTYPE_GELU_TANH 4

// 模板参数
ASCENDC_TPL_ARGS_DECL(
    FusedMatMul, // 算子OpType
    ASCENDC_TPL_UINT_DECL(
        TRANS_MODEL, ASCENDC_TPL_4_BW, ASCENDC_TPL_UI_LIST, F_NO_TRANS, F_A_TRANS, F_B_TRANS, F_AB_TRANS),
    ASCENDC_TPL_UINT_DECL(
        OPTYPE, ASCENDC_TPL_4_BW, ASCENDC_TPL_UI_LIST, F_OPTYPE_NONE, F_OPTYPE_ADD, F_OPTYPE_MUL, F_OPTYPE_GELU_ERF,
        F_OPTYPE_GELU_TANH));

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
        ASCENDC_TPL_UINT_SEL(TRANS_MODEL, ASCENDC_TPL_UI_LIST, F_NO_TRANS, F_A_TRANS, F_B_TRANS, F_AB_TRANS),
        ASCENDC_TPL_UINT_SEL(
            OPTYPE, ASCENDC_TPL_UI_LIST, F_OPTYPE_ADD, F_OPTYPE_MUL, F_OPTYPE_GELU_ERF, F_OPTYPE_GELU_TANH)),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY),
        ASCENDC_TPL_UINT_SEL(TRANS_MODEL, ASCENDC_TPL_UI_LIST, F_NO_TRANS, F_A_TRANS, F_B_TRANS, F_AB_TRANS),
        ASCENDC_TPL_UINT_SEL(OPTYPE, ASCENDC_TPL_UI_LIST, F_OPTYPE_NONE)));
#endif // FUSED_MAT_MUL_TILINGKEY_H