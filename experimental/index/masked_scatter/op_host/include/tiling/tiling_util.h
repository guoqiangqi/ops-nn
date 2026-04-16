#ifndef TILING_UTIL_H
#define TILING_UTIL_H

#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"

namespace platform_ascendc {

struct PlatformAscendC {
    void* platform_info_ = nullptr;
    PlatformAscendC(void*) {}
    PlatformAscendC() {}
    void GetCoreMemSize(int, uint64_t&) const {}
    uint32_t GetCoreNum() const { return 32; }  // Ascend 910B: 32 AI cores
};

}  // namespace platform_ascendc

#endif  // TILING_UTIL_H
