#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "arch35/max_pool3d_grad_small_kernel_impl_scatter.h"
#include "arch35/max_pool3d_grad_small_kernel_impl_gather.h"

using namespace AscendC;
using namespace MaxPool3DSmallKernelNameSpace;

template <uint64_t INDEX_DTYPE = TPL_INT32, uint64_t IS_SIMT = 0, uint64_t IS_CHANNEL_LAST = 0, uint64_t IS_CHECK_RANGE = 0>
__global__ __aicore__ void max_pool3d_grad(
    GM_ADDR orig_x, GM_ADDR orig_y, GM_ADDR grads, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    if (workspace == nullptr || GetUserWorkspace(workspace) == nullptr || g_coreType == AIC) {
        return;
    }
    TPipe pipe;
    if constexpr (INDEX_DTYPE == TPL_INT32 && IS_CHECK_RANGE == 1) {
        REGISTER_TILING_DEFAULT(Pool3DGradNCDHWTilingData);
        GET_TILING_DATA_WITH_STRUCT(Pool3DGradNCDHWTilingData, tilingData, tiling);
        Pool3DGradSmallKernel<DTYPE_ORIG_X, int32_t, int32_t, true> op(&pipe, &tilingData);
        op.Init(orig_x, grad, grads, y);
        op.Process();
    } else if (INDEX_DTYPE == TPL_INT64 && IS_CHECK_RANGE == 1) {
        REGISTER_TILING_DEFAULT(Pool3DGradNCDHWTilingData);
        GET_TILING_DATA_WITH_STRUCT(Pool3DGradNCDHWTilingData, tilingData, tiling);
        Pool3DGradSmallKernel<DTYPE_ORIG_X, int64_t, int64_t, true> op(&pipe, &tilingData);
        op.Init(orig_x, grad, grads, y);
        op.Process();
    }  else if (INDEX_DTYPE == TPL_INT32 && IS_CHECK_RANGE == 0) {
        REGISTER_TILING_DEFAULT(Pool3DGradNCDHWTilingData);
        GET_TILING_DATA_WITH_STRUCT(Pool3DGradNCDHWTilingData, tilingData, tiling);
        Pool3DGradSmallKernel<DTYPE_ORIG_X, int32_t, int32_t, false> op(&pipe, &tilingData);
        op.Init(orig_x, grad, grads, y);
        op.Process();        
    }  else if (INDEX_DTYPE == TPL_INT64 && IS_CHECK_RANGE == 0) {
        REGISTER_TILING_DEFAULT(Pool3DGradNCDHWTilingData);
        GET_TILING_DATA_WITH_STRUCT(Pool3DGradNCDHWTilingData, tilingData, tiling);
        Pool3DGradSmallKernel<DTYPE_ORIG_X, int64_t, int64_t, false> op(&pipe, &tilingData);
        op.Init(orig_x, grad, grads, y);
        op.Process();        
    }    
}
