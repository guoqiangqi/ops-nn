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
 * \file gather_nd_tiling_key.h
 * \brief GatherNd TilingKey template arguments (design/TilingContract.md §1.2).
 *
 * The adopted kernel is a single code path: byte-view, single-core,
 * fully-runtime-parameterised, so no value dimension changes code/data-path/
 * scheduling. D_T_X (DATATYPE, 8 bit) takes the literal C_DT values (0=float32,
 * 1=float16, 6=int16, 3=int32, 2=int8, 4=uint8); the byte-view kernel does not
 * consume it (dtype routing is done by the OpDef DataType outer enumeration +
 * elemSize). BUFFER_MODE (UINT, 8 bit) has the single legal value 1
 * (double-buffer ping-pong).
 *
 * One SEL row is declared per legal D_T_X value. The build tool records the
 * per-dtype tiling key for each row and atc static-compile looks the host
 * tiling key up in that per-dtype map (get_op_tiling.py tiling_struct_expr_map);
 * a row missing for a dtype makes the dtype's kernel undecodable
 * (Compilation_Error E40021 KeyError '<key>'). The host tiling returns the
 * dtype's C_DT value as the tiling key (FastEncodeTilingKeyDirect encodes the
 * DATATYPE raw value in the low 8 bits; BUFFER_MODE=1 is index 0 of its DECL
 * list so it contributes 0).
 */
#ifndef __GATHER_ND_TILING_KEY_H__
#define __GATHER_ND_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

ASCENDC_TPL_ARGS_DECL(GatherNd, ASCENDC_TPL_DATATYPE_DECL(D_T_X, 0, 1, 6, 3, 2, 4, ASCENDC_TPL_INPUT(0)),
                      ASCENDC_TPL_UINT_DECL(BUFFER_MODE, 8, ASCENDC_TPL_UI_LIST, 1));

// One SEL combination per legal D_T_X value; BUFFER_MODE=1 (double-buffer,
// the only implemented mode) is shared by every row. Row order follows the
// DECL list (0,1,6,3,2,4); the tool encodes each row's key from the DECL so
// row order does not affect key values.
ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_DATATYPE_SEL(D_T_X, 0), ASCENDC_TPL_UINT_SEL(BUFFER_MODE, ASCENDC_TPL_UI_LIST, 1)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_DATATYPE_SEL(D_T_X, 1), ASCENDC_TPL_UINT_SEL(BUFFER_MODE, ASCENDC_TPL_UI_LIST, 1)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_DATATYPE_SEL(D_T_X, 6), ASCENDC_TPL_UINT_SEL(BUFFER_MODE, ASCENDC_TPL_UI_LIST, 1)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_DATATYPE_SEL(D_T_X, 3), ASCENDC_TPL_UINT_SEL(BUFFER_MODE, ASCENDC_TPL_UI_LIST, 1)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_DATATYPE_SEL(D_T_X, 2), ASCENDC_TPL_UINT_SEL(BUFFER_MODE, ASCENDC_TPL_UI_LIST, 1)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_DATATYPE_SEL(D_T_X, 4),
                         ASCENDC_TPL_UINT_SEL(BUFFER_MODE, ASCENDC_TPL_UI_LIST, 1)));

#endif // __GATHER_ND_TILING_KEY_H__
