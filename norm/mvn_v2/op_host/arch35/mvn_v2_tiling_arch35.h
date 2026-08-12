// =============================================================================
// mvn_v2_package/op_host/arch35/mvn_v2_tiling_arch35.h
// =============================================================================
//
// ROLE: Tiling compile-time info header for arch35 (Ascend 950 series).
//   Carries platform information (core count, UB size) from the compile-time
//   TilingPrepareForMvnV2 function to the runtime tiling function.
//
//   Now references the global reduction MvnV2TilingData (mvn_v2_tiling_data.h)
//   rather than the legacy scale/bias struct.
// =============================================================================

#ifndef OPS_MATH_SCALE_OP_HOST_ARCH35_MVN_V2_TILING_ARCH35_H
#define OPS_MATH_SCALE_OP_HOST_ARCH35_MVN_V2_TILING_ARCH35_H

#include "../../op_kernel/arch35/mvn_v2_tiling_data.h" // MvnV2TilingData (global reduction struct)

namespace optiling {

// MvnV2CompileInfo — platform info populated at compile time (TilingParse phase).
struct MvnV2CompileInfo {
    uint64_t coreNum;
    uint64_t ubSize;
};

} // namespace optiling

#endif
