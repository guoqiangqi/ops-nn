#include "kernel_operator.h"
#include "./arch35/average_pooling2d_custom_tiling_data.h"
#include "./arch35/average_pooling2d_custom_tiling_key.h"
#include "./arch35/average_pooling2d_custom.h"

template <uint32_t schMode>
__global__ __aicore__ void average_pooling2d_custom(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(AveragePooling2dCustomTilingData);
    GET_TILING_DATA_WITH_STRUCT(AveragePooling2dCustomTilingData, tilingData, tiling);

    if constexpr (schMode == static_cast<uint32_t>(ELEMENTWISE_TPL_SCH_MODE_0)) {
        NsAveragePooling2dCustom::AveragePooling2dCustom op;
        op.Init(x, y, &tilingData);
        op.Process();
    }
}
