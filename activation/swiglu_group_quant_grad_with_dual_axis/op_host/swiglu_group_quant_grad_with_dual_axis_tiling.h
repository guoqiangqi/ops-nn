#ifndef SWIGLU_GROUP_QUANT_GRAD_WITH_DUAL_AXIS_TILING_H
#define SWIGLU_GROUP_QUANT_GRAD_WITH_DUAL_AXIS_TILING_H

#include <cstdint>
#include "register/op_impl_registry.h"
#include "../op_kernel/swiglu_group_quant_grad_with_dual_axis_tilingdata.h"

namespace optiling {

struct CoreCompileInfo {};

struct SwigluGroupQuantGradWithDualAxisMxTilingParam {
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
    int64_t quantMode = 1;
    int64_t dstType = 36;
    float alpha = 1.702f;
    float clampLimit = -1.0f;
    float bias = 1.0f;
};

class SwigluGroupQuantGradWithDualAxisMxTiling {
public:
    explicit SwigluGroupQuantGradWithDualAxisMxTiling(gert::TilingContext* context) : context_(context) {}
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
    SwigluGroupQuantGradWithDualAxisMxTilingParam param_;
};

ge::graphStatus TilingForSwigluGroupQuantGradWithDualAxisMx(gert::TilingContext* context);

} // namespace optiling
#endif
