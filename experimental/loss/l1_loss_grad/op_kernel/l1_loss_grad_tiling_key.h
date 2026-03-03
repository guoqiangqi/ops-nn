/**
 * l1_loss_grad tiling key declare (single schedule mode).
 */
#include "ascendc/host_api/tiling/template_argument.h"

#define L1LOSSGRAD_TPL_SCH_MODE_0 0

ASCENDC_TPL_ARGS_DECL(
    L1LossGrad,
    ASCENDC_TPL_UINT_DECL(schMode, 1, ASCENDC_TPL_UI_LIST, L1LOSSGRAD_TPL_SCH_MODE_0));

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, L1LOSSGRAD_TPL_SCH_MODE_0)
    ),
);
