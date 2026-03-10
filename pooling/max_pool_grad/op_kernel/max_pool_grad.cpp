#include "kernel_operator.h"
#include "../inc/load_store_utils.h"
#include "../inc/platform.h"
#include "../inc/kernel_utils.h"
#include "../pool_grad_common/arch35/pool_grad_struct_common.h"
#include "../pool_grad_common/arch35/max_pool_grad_with_argmax_struct_common.h"
#include "arch35/max_pool_grad_simt.h"

using namespace AscendC;
using namespace  MaxPoolGradWithArgmaxNHWCNameSpace;
template <uint64_t INDEX_DTYPE = TPL_INT32, uint64_t IS_SIMT = 0, uint64_t IS_CHANNEL_LAST = 0, uint64_t IS_BIGGER_THAN_INT32 = 0>
__global__ __aicore__ void max_pool_grad(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR grad, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    if (workspace == nullptr || GetUserWorkspace(workspace) == nullptr || g_coreType == AIC) {
        return;
    }
    TPipe pipe;
    if constexpr (INDEX_DTYPE == TPL_INT32 && IS_SIMT == 1 && IS_BIGGER_THAN_INT32 == 1) {
        REGISTER_TILING_DEFAULT(MaxPoolGradWithArgmaxSimtTilingCommonData);
        GET_TILING_DATA_WITH_STRUCT(MaxPoolGradWithArgmaxSimtTilingCommonData, tilingData, tiling);
        MaxPoolGrad::MaxPoolGradSIMT<DTYPE_X1, int32_t, IS_CHANNEL_LAST, int64_t> op(&pipe, &tilingData);
        op.Init(x1, x2, grad, y, workspace);
        op.Process();
    } else if constexpr (INDEX_DTYPE == TPL_INT64 && IS_SIMT == 1 && IS_BIGGER_THAN_INT32 == 1) {
        REGISTER_TILING_DEFAULT(MaxPoolGradWithArgmaxSimtTilingCommonData);
        GET_TILING_DATA_WITH_STRUCT(MaxPoolGradWithArgmaxSimtTilingCommonData, tilingData, tiling);
        MaxPoolGrad::MaxPoolGradSIMT<DTYPE_X1, int64_t, IS_CHANNEL_LAST, int64_t> op(&pipe, &tilingData);
        op.Init(x1, x2, grad, y, workspace);
        op.Process();
    } else if constexpr (INDEX_DTYPE == TPL_INT32 && IS_SIMT == 1 && IS_BIGGER_THAN_INT32 != 1) {
        REGISTER_TILING_DEFAULT(MaxPoolGradWithArgmaxSimtTilingCommonData);
        GET_TILING_DATA_WITH_STRUCT(MaxPoolGradWithArgmaxSimtTilingCommonData, tilingData, tiling);
        MaxPoolGrad::MaxPoolGradSIMT<DTYPE_X1, int32_t, IS_CHANNEL_LAST, int32_t> op(&pipe, &tilingData);
        op.Init(x1, x2, grad, y, workspace);
        op.Process();
    } else if constexpr (INDEX_DTYPE == TPL_INT64 && IS_SIMT == 1 && IS_BIGGER_THAN_INT32 != 1) {
        REGISTER_TILING_DEFAULT(MaxPoolGradWithArgmaxSimtTilingCommonData);
        GET_TILING_DATA_WITH_STRUCT(MaxPoolGradWithArgmaxSimtTilingCommonData, tilingData, tiling);
        MaxPoolGrad::MaxPoolGradSIMT<DTYPE_X1, int64_t, IS_CHANNEL_LAST, int32_t> op(&pipe, &tilingData);
        op.Init(x1, x2, grad, y, workspace);
        op.Process();
    }
}