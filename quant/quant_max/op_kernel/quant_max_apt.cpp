#include "arch35/quant_max.h"
#include "arch35/quant_max_tiling_data.h"
#include "arch35/quant_max_tiling_key.h"

template <typename D_T_X, int DST_TYPE>
__global__ __aicore__ void quant_max(
    GM_ADDR x, GM_ADDR scale, GM_ADDR y, GM_ADDR amax,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(QuantMaxTilingData);
    GET_TILING_DATA_WITH_STRUCT(QuantMaxTilingData, tilingData, tiling);
    NsQuantMax::QuantMax<D_T_X, DST_TYPE> op;
    op.Init(x, scale, y, amax, workspace, &tilingData);
    op.Process();
}
