#ifndef __PP_MATMUL_NZ_TILING_H__
#define __PP_MATMUL_NZ_TILING_H__

#include "exe_graph/runtime/tiling_context.h"
#include "register/tilingdata_base.h"

namespace optiling {

bool IsPpMatmulNzScenario(gert::TilingContext *context);
ge::graphStatus PpMatmulNzTilingFunc(gert::TilingContext *context);

} // namespace optiling

#endif
