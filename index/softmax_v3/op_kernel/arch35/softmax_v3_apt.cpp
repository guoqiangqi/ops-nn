#include "kernel_operator.h"
#include "softmax_v3.h"
#include "softmax_v3_tiling_data.h"
#include "softmax_v3_tiling_key.h"

template <uint32_t schMode>
__global__ __aicore__ void softmax_v3(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SoftmaxV3TilingData);
    GET_TILING_DATA_WITH_STRUCT(SoftmaxV3TilingData, tiling_data, tiling);
    if constexpr (schMode == static_cast<uint32_t>(TPL_SCH_MODE_0)) {
        SoftmaxV2Ops::KernelSoftmax op;
        op.Init(x, y, tiling_data.tileLength, tiling_data.rowsPerCore);
        op.Process();
    }
}
