\
/**
 * softmax_grad tiling key declare (aligned with add_example_tiling_key.h style)
 */
#ifndef SOFTMAX_GRAD_TILING_KEY_H
#define SOFTMAX_GRAD_TILING_KEY_H

#pragma once
#include "ascendc/host_api/tiling/template_argument.h"

// 2-bit schMode: 0/1/2
#define SOFTMAX_GRAD_TPL_SCH_MODE_0 0
#define SOFTMAX_GRAD_TPL_SCH_MODE_1 1
#define SOFTMAX_GRAD_TPL_SCH_MODE_2 2

ASCENDC_TPL_ARGS_DECL(
  SoftmaxGrad,
  ASCENDC_TPL_UINT_DECL(schMode, 2, ASCENDC_TPL_UI_LIST,
                        SOFTMAX_GRAD_TPL_SCH_MODE_0,
                        SOFTMAX_GRAD_TPL_SCH_MODE_1,
                        SOFTMAX_GRAD_TPL_SCH_MODE_2)
);

#define GET_TPL_TILING_KEY(schMode) \
  ASCENDC_TPL_KEY(SoftmaxGrad, ASCENDC_TPL_ARG(schMode))


#endif // SOFTMAX_GRAD_TILING_KEY_H
