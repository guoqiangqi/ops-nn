/**
 * \file scatter_elements_with_sorted_tiling_key.h
 * \brief TilingKey definition for ScatterElementsWithSorted
 *
 * TilingKey mapping (schMode):
 * - SCATTER_TPL_SCH_MODE_FLOAT    (0): float
 * - SCATTER_TPL_SCH_MODE_HALF     (1): half (float16)
 * - SCATTER_TPL_SCH_MODE_INT32    (2): int32
 * - SCATTER_TPL_SCH_MODE_INT64    (3): int64
 * - SCATTER_TPL_SCH_MODE_BFLOAT16 (4): bfloat16
 * - SCATTER_TPL_SCH_MODE_INT16    (5): int16
 * - SCATTER_TPL_SCH_MODE_INT8     (6): int8
 * - SCATTER_TPL_SCH_MODE_UINT8    (7): uint8
 *
 * Iteration 3: All 8 modes active.
 */

#ifndef __SCATTER_ELEMENTS_WITH_SORTED_TILING_KEY_H__
#define __SCATTER_ELEMENTS_WITH_SORTED_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

#define SCATTER_TPL_SCH_MODE_FLOAT    0
#define SCATTER_TPL_SCH_MODE_HALF     1
#define SCATTER_TPL_SCH_MODE_INT32    2
#define SCATTER_TPL_SCH_MODE_INT64    3
#define SCATTER_TPL_SCH_MODE_BFLOAT16 4
#define SCATTER_TPL_SCH_MODE_INT16    5
#define SCATTER_TPL_SCH_MODE_INT8     6
#define SCATTER_TPL_SCH_MODE_UINT8    7

// Iteration 3: Register all 8 modes
ASCENDC_TPL_ARGS_DECL(
    ScatterElementsWithSorted,
    ASCENDC_TPL_UINT_DECL(schMode, 8, ASCENDC_TPL_UI_LIST,
                          SCATTER_TPL_SCH_MODE_FLOAT,
                          SCATTER_TPL_SCH_MODE_HALF,
                          SCATTER_TPL_SCH_MODE_INT32,
                          SCATTER_TPL_SCH_MODE_INT64,
                          SCATTER_TPL_SCH_MODE_BFLOAT16,
                          SCATTER_TPL_SCH_MODE_INT16,
                          SCATTER_TPL_SCH_MODE_INT8,
                          SCATTER_TPL_SCH_MODE_UINT8));

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST,
                             SCATTER_TPL_SCH_MODE_FLOAT,
                             SCATTER_TPL_SCH_MODE_HALF,
                             SCATTER_TPL_SCH_MODE_INT32,
                             SCATTER_TPL_SCH_MODE_INT64,
                             SCATTER_TPL_SCH_MODE_BFLOAT16,
                             SCATTER_TPL_SCH_MODE_INT16,
                             SCATTER_TPL_SCH_MODE_INT8,
                             SCATTER_TPL_SCH_MODE_UINT8)));

#endif // __SCATTER_ELEMENTS_WITH_SORTED_TILING_KEY_H__
