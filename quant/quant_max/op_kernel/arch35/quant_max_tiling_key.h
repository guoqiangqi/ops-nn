/**
 * @file quant_max_tiling_key.h
 * @brief QuantMax TilingKey definition (template parameter selection)
 *
 * Template parameters:
 *   - D_T_X:    Input data type (C_DT_FLOAT, C_DT_FLOAT16, C_DT_BF16)
 *   - DST_TYPE: Output FP8 type (0=HIFLOAT8, 1=E5M2, 2=E4M3)
 */

#ifndef __QUANT_MAX_TILING_KEY_H__
#define __QUANT_MAX_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

// DST_TYPE values: 0=HIFLOAT8, 1=FP8_E5M2, 2=FP8_E4M3
ASCENDC_TPL_ARGS_DECL(QuantMax,
    ASCENDC_TPL_DATATYPE_DECL(D_T_X, C_DT_FLOAT, C_DT_FLOAT16, C_DT_BF16,
                              ASCENDC_TPL_INPUT(0)),
    ASCENDC_TPL_UINT_DECL(DST_TYPE, 2, ASCENDC_TPL_UI_LIST, 0, 1, 2)
);

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_FLOAT),
        ASCENDC_TPL_UINT_SEL(DST_TYPE, ASCENDC_TPL_UI_LIST, 0, 1, 2)
    ),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_FLOAT16),
        ASCENDC_TPL_UINT_SEL(DST_TYPE, ASCENDC_TPL_UI_LIST, 0, 1, 2)
    ),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_BF16),
        ASCENDC_TPL_UINT_SEL(DST_TYPE, ASCENDC_TPL_UI_LIST, 0, 1, 2)
    ),
);

#endif // __QUANT_MAX_TILING_KEY_H__
