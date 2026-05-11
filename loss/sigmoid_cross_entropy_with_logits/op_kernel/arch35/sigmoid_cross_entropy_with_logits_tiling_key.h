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
 * \file sigmoid_cross_entropy_with_logits_struct.h
 * \brief SigmoidCrossEntropyWithLogits 算子模板参数定义（简化版，不区分 dtype）
 */

#ifndef SIGMOID_CROSS_ENTROPY_WITH_LOGITS_STRUCT_H_
#define SIGMOID_CROSS_ENTROPY_WITH_LOGITS_STRUCT_H_

#include "ascendc/host_api/tiling/template_argument.h"

#define TPL_SCH_ID_0 0

ASCENDC_TPL_ARGS_DECL(SigmoidCrossEntropyWithLogits,
    ASCENDC_TPL_UINT_DECL(schId, 1, ASCENDC_TPL_UI_LIST, TPL_SCH_ID_0)
);

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schId, ASCENDC_TPL_UI_LIST, TPL_SCH_ID_0)));

#endif // SIGMOID_CROSS_ENTROPY_WITH_LOGITS_STRUCT_H_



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
 * \file swiglu_mx_quant_with_dual_axis_tiling_key.h
 * \brief TPL tiling key template argument declarations for SwigluMxQuantWithDualAxis
 */

#ifndef _SIGMOID_CROSS_ENTROPY_WITH_LOGITS_TILING_KEY_H_
#define _SIGMOID_CROSS_ENTROPY_WITH_LOGITS_TILING_KEY_H_

#include "ascendc/host_api/tiling/template_argument.h"

#define TPL_SCH_ID_0 0

namespace SigmoidCrossEntropyWithLogitsOp {
ASCENDC_TPL_ARGS_DECL(
    SigmoidCrossEntropyWithLogits,
    ASCENDC_TPL_UINT_DECL(schId, 1, TPL_SCH_ID_0));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schId, ASCENDC_TPL_UI_LIST, TPL_SCH_ID_0)));

} // namespace SigmoidCrossEntropyWithLogitsOp

#endif // _SSIGMOID_CROSS_ENTROPY_WITH_LOGITS_TILING_KEY_H_
