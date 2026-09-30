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
 * \file rotate_quant_struct.h
 * \brief Template argument declarations for RotateQuant arch/capability dispatch
 */

#ifndef _ROTATE_QUANT_STRUCT_H_
#define _ROTATE_QUANT_STRUCT_H_

#include "ascendc/host_api/tiling/template_argument.h"

#define TPL_ARCH_3510 0
#define TPL_ARCH_9201 1

#define TPL_CAP_MXFP 0
#define TPL_CAP_HIF4 1

ASCENDC_TPL_ARGS_DECL(RotateQuant,
                      ASCENDC_TPL_UINT_DECL(archTag, ASCENDC_TPL_1_BW, ASCENDC_TPL_UI_LIST, TPL_ARCH_3510,
                                            TPL_ARCH_9201),
                      ASCENDC_TPL_UINT_DECL(capTag, ASCENDC_TPL_1_BW, ASCENDC_TPL_UI_LIST, TPL_CAP_MXFP, TPL_CAP_HIF4));

ASCENDC_TPL_SEL(
#if (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510))
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(archTag, ASCENDC_TPL_UI_LIST, TPL_ARCH_3510),
                         ASCENDC_TPL_UINT_SEL(capTag, ASCENDC_TPL_UI_LIST, TPL_CAP_MXFP))
#elif (defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 9201) || (__NPU_ARCH__ == 9202)))
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(archTag, ASCENDC_TPL_UI_LIST, TPL_ARCH_9201),
                         ASCENDC_TPL_UINT_SEL(capTag, ASCENDC_TPL_UI_LIST, TPL_CAP_MXFP)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(archTag, ASCENDC_TPL_UI_LIST, TPL_ARCH_9201),
                         ASCENDC_TPL_UINT_SEL(capTag, ASCENDC_TPL_UI_LIST, TPL_CAP_HIF4))
#endif
);

#endif // _ROTATE_QUANT_STRUCT_H_
