/*!
 * \file max_unpool3d_fused_tiling_key.h
 * \brief max_unpool3d_fused tiling key declare
 */
#ifndef __MAX_UNPOOL3D_FUSED_TILING_KEY_H__
#define __MAX_UNPOOL3D_FUSED_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

#define MAX_UNPOOL3D_FUSED_SCH_MODE_0 0

ASCENDC_TPL_ARGS_DECL(
    MaxUnpool3dFused,
    ASCENDC_TPL_UINT_DECL(schMode, 1, ASCENDC_TPL_UI_LIST, MAX_UNPOOL3D_FUSED_SCH_MODE_0));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, MAX_UNPOOL3D_FUSED_SCH_MODE_0)));

#endif
