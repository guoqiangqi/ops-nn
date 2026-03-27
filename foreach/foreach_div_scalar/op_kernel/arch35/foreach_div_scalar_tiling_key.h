/**
 * \file foreach_div_scalar_tiling_key.h
 * \brief ForeachDivScalar TilingKey definition (template argument based)
 *
 * Template parameters:
 *   - D_T_X: Data type of input x (C_DT_FLOAT, C_DT_FLOAT16, C_DT_BF16)
 */

#ifndef __FOREACH_DIV_SCALAR_TILING_KEY_H__
#define __FOREACH_DIV_SCALAR_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

ASCENDC_TPL_ARGS_DECL(ForeachDivScalar,
    ASCENDC_TPL_DATATYPE_DECL(D_T_X, C_DT_FLOAT, C_DT_FLOAT16, C_DT_BF16, ASCENDC_TPL_INPUT(0))
);

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_FLOAT)
    ),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_FLOAT16)
    ),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_BF16)
    ),
);

#endif
