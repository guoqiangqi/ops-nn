#ifndef SWIGLU_GROUP_DUAL_QUANT_BACKWARD_TILING_ARCH35_H
#define SWIGLU_GROUP_DUAL_QUANT_BACKWARD_TILING_ARCH35_H

#include <cstdint>
#include "register/op_impl_registry.h"
#include "../op_kernel/swiglu_group_dual_quant_backward_tilingdata.h"

namespace optiling {

struct SwigluGroupQuantGradMxTilingParam {
    int64_t totalCoreNum = 0;
    int64_t usedCoreNum = 0;
    int64_t ubSize = 0;
    int64_t totalRows = 0;
    int64_t keepRows = 0;
    int64_t dimN = 0;
    int64_t numGroups = 1;
    int64_t hasGroupIndex = 0;
    int64_t hasWeight = 0;
    int64_t hasYOrigin = 0;
    int64_t hasClampLimit = 0;
    int64_t quantMode = 5;
    int64_t dstType = 36;
    float alpha = 1.702f;
    float clampLimit = -1.0f;
    float bias = 1.0f;
};

class SwigluGroupQuantGradMxTiling {
public:
    explicit SwigluGroupQuantGradMxTiling(gert::TilingContext* context) : context_(context) {}
    ge::graphStatus DoTiling();

private:
    ge::graphStatus GetPlatformInfo();
    ge::graphStatus ParseAttrs();
    ge::graphStatus CheckDtypes();
    ge::graphStatus CheckShapes();
    ge::graphStatus ComputeTiling();
    ge::graphStatus SaveTiling();
    void SetTilingKey();

    gert::TilingContext* context_ = nullptr;
    SwigluGroupQuantGradMxTilingParam param_;
};

ge::graphStatus TilingForSwigluGroupQuantGradMx(gert::TilingContext* context);

} // namespace optiling
#endif
