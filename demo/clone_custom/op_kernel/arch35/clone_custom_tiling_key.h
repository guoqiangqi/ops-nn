#ifndef __CLONE_CUSTOM_TILING_KEY_H__
#define __CLONE_CUSTOM_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"
#include <cstdint>

/* Mode场景定义 */
#define ELEMENTWISE_TPL_SCH_MODE_0 0

namespace CloneCustomTilingKey {
    constexpr uint32_t TILING_KEY_MODE_0 = 0;
}

/* 模板参数 */
ASCENDC_TPL_ARGS_DECL(
    clone_custom,
    ASCENDC_TPL_UINT_DECL(schMode, 1, ASCENDC_TPL_UI_LIST, ELEMENTWISE_TPL_SCH_MODE_0));

/* 模板参数组合 */
ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, ELEMENTWISE_TPL_SCH_MODE_0)));

#endif // __CLONE_CUSTOM_TILING_KEY_H__
