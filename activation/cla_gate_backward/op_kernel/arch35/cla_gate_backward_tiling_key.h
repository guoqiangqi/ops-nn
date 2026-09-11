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
 * \file cla_gate_backward_tiling_key.h
 * \brief Compile-time kernel mode selection for ClaGateBackward on arch35.
 */

#ifndef CLA_GATE_BACKWARD_TILING_KEY_ARCH35_H_
#define CLA_GATE_BACKWARD_TILING_KEY_ARCH35_H_

#include "ascendc/host_api/tiling/template_argument.h"

// KERNEL_MODE 0：常规 TND 通路。
// 概设明确不支持空 Tensor，故不再保留空 Tensor 分支（原 KERNEL_MODE 1）。
ASCENDC_TPL_ARGS_DECL(ClaGateBackward, ASCENDC_TPL_UINT_DECL(KERNEL_MODE, 1, ASCENDC_TPL_UI_LIST, 0));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(KERNEL_MODE, ASCENDC_TPL_UI_LIST, 0)), );

#endif // CLA_GATE_BACKWARD_TILING_KEY_ARCH35_H_
