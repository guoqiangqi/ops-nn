#pragma once

#include <cstdint>
#include "exe_graph/runtime/tiling_context.h"
#include "../../op_kernel/arch35/global_lp_pool_tiling_data.h"

namespace gert {
namespace tiling {

// Tiling function - called during graph compilation to compute split parameters
class GlobalLpPoolTilingFunc {
public:
    static ge::graphStatus ComputeTiling(gert::TilingContext* ctx);
};

}  // namespace tiling
}  // namespace gert
