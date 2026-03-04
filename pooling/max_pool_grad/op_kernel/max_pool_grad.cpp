#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "arch35/max_pool_grad_struct.h"
#include "arch35/max_pool_grad_nchw_small_kernel.h"
#include "arch35/max_pool_grad_nchw_big_kernel.h"
#include "arch35/max_pool_grad_simt.h"

constexpr int64_t NCHW = 0;
constexpr int64_t NHWC = 1;

using namespace AscendC;
using namespace MaxPoolGradNCHWSmallKernelNameSpace;
using namespace MaxPoolGradNCHWBigKernelNameSpace;
using namespace MaxPoolGradWithArgmaxNHWCNameSpace;

template <
    uint64_t INDEX_DTYPE = TPL_INT32, uint64_t IS_SIMT = 0, uint64_t IS_CHANNEL_LAST = 0, uint64_t IS_CHECK_RANGE = 0,
    uint64_t IS_BIG_KERNEL = 0>
__global__ __aicore__ void max_pool_grad(
    GM_ADDR orig_x, GM_ADDR orig_y, GM_ADDR grads, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    if (workspace == nullptr || GetUserWorkspace(workspace) == nullptr || g_coreType == AIC) {
        return;
    }
    TPipe pipe;

    // Big Kernel分支
    if constexpr (IS_BIG_KERNEL == 1) {
        REGISTER_TILING_DEFAULT(MaxPoolGradNCHWBigKernelTilingData);
        GET_TILING_DATA_WITH_STRUCT(MaxPoolGradNCHWBigKernelTilingData, tilingData, tiling);
        if constexpr (INDEX_DTYPE == TPL_INT32) {
            MaxPoolGradNCHWBigKernel<DTYPE_ORIG_X, int32_t, int32_t> op;
            op.Init(orig_x, grads, y, pipe, tilingData);
            op.Process();
        } else {
            MaxPoolGradNCHWBigKernel<DTYPE_ORIG_X, int64_t, int64_t> op;
            op.Init(orig_x, grads, y, pipe, tilingData);
            op.Process();
        }
    }
    // Small Kernel分支
    else if constexpr (IS_SIMT == 0 && INDEX_DTYPE == TPL_INT32 && IS_CHECK_RANGE == 1) {
        REGISTER_TILING_DEFAULT(MaxPoolGradWithArgmaxNCHWTilingCommonData);
        GET_TILING_DATA_WITH_STRUCT(MaxPoolGradWithArgmaxNCHWTilingCommonData, tilingData, tiling);
        PoolGradNCHWSmallKernel<DTYPE_ORIG_X, int32_t, int32_t, true> op(pipe, tilingData);
        op.Init(orig_x, orig_y, grads, y);
        op.Process();
    } else if constexpr (IS_SIMT == 0 && INDEX_DTYPE == TPL_INT64 && IS_CHECK_RANGE == 1) {
        REGISTER_TILING_DEFAULT(MaxPoolGradWithArgmaxNCHWTilingCommonData);
        GET_TILING_DATA_WITH_STRUCT(MaxPoolGradWithArgmaxNCHWTilingCommonData, tilingData, tiling);
        PoolGradNCHWSmallKernel<DTYPE_ORIG_X, int64_t, int64_t, true> op(pipe, tilingData);
        op.Init(orig_x, orig_y, grads, y);
        op.Process();
    } else if constexpr (IS_SIMT == 0 && INDEX_DTYPE == TPL_INT32 && IS_CHECK_RANGE == 0) {
        REGISTER_TILING_DEFAULT(MaxPoolGradWithArgmaxNCHWTilingCommonData);
        GET_TILING_DATA_WITH_STRUCT(MaxPoolGradWithArgmaxNCHWTilingCommonData, tilingData, tiling);
        PoolGradNCHWSmallKernel<DTYPE_ORIG_X, int32_t, int32_t, false> op(pipe, tilingData);
        op.Init(orig_x, orig_y, grads, y);
        op.Process();
    } else if constexpr (IS_SIMT == 0 && INDEX_DTYPE == TPL_INT64 && IS_CHECK_RANGE == 0) {
        REGISTER_TILING_DEFAULT(MaxPoolGradWithArgmaxNCHWTilingCommonData);
        GET_TILING_DATA_WITH_STRUCT(MaxPoolGradWithArgmaxNCHWTilingCommonData, tilingData, tiling);
        PoolGradNCHWSmallKernel<DTYPE_ORIG_X, int64_t, int64_t, false> op(pipe, tilingData);
        op.Init(orig_x, orig_y, grads, y);
        op.Process();
    } else if constexpr (IS_SIMT == 1 && INDEX_DTYPE == TPL_INT32 && IS_CHANNEL_LAST == 0) {
        REGISTER_TILING_DEFAULT(MaxPoolGradWithArgmaxSimtTilingCommonData);
        GET_TILING_DATA_WITH_STRUCT(MaxPoolGradWithArgmaxSimtTilingCommonData, tilingData, tiling);
        MaxPoolGrad::MaxPoolGradSIMT<DTYPE_ORIG_X, int64_t, NCHW, false, int32_t> op(&pipe, &tilingData);
        op.Init(orig_x, orig_y, grads, y, workspace);
        op.Process();
    } else if constexpr (IS_SIMT == 1 && INDEX_DTYPE == TPL_INT64 && IS_CHANNEL_LAST == 0) {
        REGISTER_TILING_DEFAULT(MaxPoolGradWithArgmaxSimtTilingCommonData);
        GET_TILING_DATA_WITH_STRUCT(MaxPoolGradWithArgmaxSimtTilingCommonData, tilingData, tiling);
        MaxPoolGrad::MaxPoolGradSIMT<DTYPE_ORIG_X, int64_t, NCHW, false, int64_t> op(&pipe, &tilingData);
        op.Init(orig_x, orig_y, grads, y, workspace);
        op.Process();
    } else if constexpr (IS_SIMT == 1 && INDEX_DTYPE == TPL_INT32 && IS_CHANNEL_LAST == 1) {
        REGISTER_TILING_DEFAULT(MaxPoolGradWithArgmaxSimtTilingCommonData);
        GET_TILING_DATA_WITH_STRUCT(MaxPoolGradWithArgmaxSimtTilingCommonData, tilingData, tiling);
        MaxPoolGrad::MaxPoolGradSIMT<DTYPE_ORIG_X, int64_t, NHWC, false, int32_t> op(&pipe, &tilingData);
        op.Init(orig_x, orig_y, grads, y, workspace);
        op.Process();
    } else if constexpr (IS_SIMT == 1 && INDEX_DTYPE == TPL_INT64 && IS_CHANNEL_LAST == 1) {
        REGISTER_TILING_DEFAULT(MaxPoolGradWithArgmaxSimtTilingCommonData);
        GET_TILING_DATA_WITH_STRUCT(MaxPoolGradWithArgmaxSimtTilingCommonData, tilingData, tiling);
        MaxPoolGrad::MaxPoolGradSIMT<DTYPE_ORIG_X, int64_t, NHWC, false, int64_t> op(&pipe, &tilingData);
        op.Init(orig_x, orig_y, grads, y, workspace);
        op.Process();
    }
}
