/*!
 * \file selu_grad_tiling_key.h
 * \brief Tiling template-argument declaration. schMode selects the compute dtype:
 *        0 -> half (float16), 1 -> float (float32), 2 -> bfloat16.
 */

#ifndef __SELUGRAD_TILING_KEY_H__
#define __SELUGRAD_TILING_KEY_H__

#include "selu_grad_tiling_data.h"
#include "ascendc/host_api/tiling/template_argument.h"

// bit width 3 covers the values {0, 1, 2, 3, 4, 5}.
ASCENDC_TPL_ARGS_DECL(
    SeluGrad,
    ASCENDC_TPL_UINT_DECL(
        schMode, 3, ASCENDC_TPL_UI_LIST, SELUGRAD_TPL_SCH_MODE_0, SELUGRAD_TPL_SCH_MODE_1, SELUGRAD_TPL_SCH_MODE_2,
        SELUGRAD_TPL_SCH_MODE_3, SELUGRAD_TPL_SCH_MODE_4, SELUGRAD_TPL_SCH_MODE_5));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(
    schMode, ASCENDC_TPL_UI_LIST, SELUGRAD_TPL_SCH_MODE_0, SELUGRAD_TPL_SCH_MODE_1, SELUGRAD_TPL_SCH_MODE_2,
    SELUGRAD_TPL_SCH_MODE_3, SELUGRAD_TPL_SCH_MODE_4, SELUGRAD_TPL_SCH_MODE_5)));

#endif
