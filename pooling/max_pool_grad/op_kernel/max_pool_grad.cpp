#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "arch35/max_pool_grad_struct.h"
#include "arch35/max_pool_grad_simt.h"

using namespace AscendC;
using MaxPoolGradWithArgmaxNHWCNameSpace::MaxPoolGradWithArgmaxNCHWTilingCommonData;
using MaxPoolGradWithArgmaxNHWCNameSpace::MaxPoolGradWithArgmaxSimtTilingCommonData;

template <
    uint64_t IS_SIMT = 0, uint64_t IS_CHANNEL_LAST = 0, uint64_t IS_CHECK_RANGE = 0, uint64_t IS_BIG_KERNEL = 0,
    uint64_t IS_BIGGER_THAN_INT32 = 0>
__global__ __aicore__ void max_pool_grad(
    GM_ADDR orig_x, GM_ADDR orig_y, GM_ADDR grads, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    if (workspace == nullptr || GetUserWorkspace(workspace) == nullptr || g_coreType == AIC) {
        return;
    }
    TPipe pipe;
    REGISTER_TILING_DEFAULT(MaxPoolGradWithArgmaxSimtTilingCommonData);
    // SIMT NCHW branches
    if constexpr (IS_SIMT == 1 && IS_BIGGER_THAN_INT32 == 0 && IS_CHANNEL_LAST == 0) {
        GET_TILING_DATA_WITH_STRUCT(MaxPoolGradWithArgmaxSimtTilingCommonData, tilingData, tiling);
        MaxPoolGrad::MaxPoolGradSIMT<DTYPE_X1, int32_t, IS_CHANNEL_LAST> op(&pipe, &tilingData);
        op.Init(orig_x, orig_y, grads, y, workspace);
        op.Process();
    } else if constexpr (IS_SIMT == 1 && IS_BIGGER_THAN_INT32 == 1 && IS_CHANNEL_LAST == 0) {
        GET_TILING_DATA_WITH_STRUCT(MaxPoolGradWithArgmaxSimtTilingCommonData, tilingData, tiling);
        MaxPoolGrad::MaxPoolGradSIMT<DTYPE_X1, int64_t, IS_CHANNEL_LAST> op(&pipe, &tilingData);
        op.Init(orig_x, orig_y, grads, y, workspace);
        op.Process();
    } else if constexpr (IS_SIMT == 1 && IS_BIGGER_THAN_INT32 == 0 && IS_CHANNEL_LAST == 1) {
        GET_TILING_DATA_WITH_STRUCT(MaxPoolGradWithArgmaxSimtTilingCommonData, tilingData, tiling);
        MaxPoolGrad::MaxPoolGradSIMT<DTYPE_X1, int32_t, IS_CHANNEL_LAST> op(&pipe, &tilingData);
        op.Init(orig_x, orig_y, grads, y, workspace);
        op.Process();
    } else if constexpr (IS_SIMT == 1 && IS_BIGGER_THAN_INT32 == 1 && IS_CHANNEL_LAST == 1) {
        GET_TILING_DATA_WITH_STRUCT(MaxPoolGradWithArgmaxSimtTilingCommonData, tilingData, tiling);
        MaxPoolGrad::MaxPoolGradSIMT<DTYPE_X1, int64_t, IS_CHANNEL_LAST> op(&pipe, &tilingData);
        op.Init(orig_x, orig_y, grads, y, workspace);
        op.Process();
    }
}