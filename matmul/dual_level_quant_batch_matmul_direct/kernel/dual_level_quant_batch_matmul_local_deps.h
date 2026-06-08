/**
 * dual_level_quant_batch_matmul_local_deps.h
 *
 * Centralized SDK includes for the kernel implementation files.
 * Replaces all kernel_operator.h / kernel_basic_intf.h / kernel_cube_intf.h
 * and math_util.h includes across the kernel headers.
 */
#ifndef DUAL_LEVEL_QUANT_BATCH_MATMUL_LOCAL_DEPS_H
#define DUAL_LEVEL_QUANT_BATCH_MATMUL_LOCAL_DEPS_H

// SDK primary header
#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif

// Cube unit interface (for Mmad, Fixpipe, LoadData2D etc.)
#include "kernel_cube_intf.h"

// Matmul library interface (needed by tool_arch35.h for KFC registration)
#include "lib/matmul_intf.h"

// SDK math utilities (Ops::Base::CeilDiv, CeilAlign, etc.)
// Inlined from SDK op_kernel/math_util.h to avoid host-side include conflicts
#ifndef OPS_BASE_MATH_UTIL_INLINED
#define OPS_BASE_MATH_UTIL_INLINED
namespace Ops {
namespace Base {
template <typename T>
__aicore__ inline T CeilDiv(T a, T b)
{
    using type = typename std::conditional<sizeof(T) == sizeof(uint8_t) || sizeof(T) == sizeof(uint16_t), uint32_t, uint64_t>::type;
    type res = (static_cast<type>(a) + static_cast<type>(b) - 1) / static_cast<type>(b);
    return static_cast<T>(res);
}

template <typename T>
__aicore__ inline T FloorDiv(T a, T b)
{
    return a / b;
}

template <typename T>
__aicore__ inline T CeilAlign(T a, T b)
{
    using type = typename std::conditional<sizeof(T) == sizeof(uint8_t) || sizeof(T) == sizeof(uint16_t), uint32_t, uint64_t>::type;
    type res = (static_cast<type>(a) + static_cast<type>(b) - 1) / static_cast<type>(b) * static_cast<type>(b);
    return static_cast<T>(res);
}

template <typename T>
__aicore__ inline T FloorAlign(T a, T b)
{
    return a / b * b;
}
} // namespace Base
} // namespace Ops
#endif // OPS_BASE_MATH_UTIL_INLINED

#endif // DUAL_LEVEL_QUANT_BATCH_MATMUL_LOCAL_DEPS_H
