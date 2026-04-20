#include "arch35/quant_max_per_tensor_regbase.h"
#include "arch35/quant_max_tiling_data.h"
#include "arch35/quant_max_struct.h"

#define FLOAT_OVERFLOW_MODE_CTRL 60

using namespace AscendC;
using namespace  QuantMax;
template <uint64_t RoundMode>
__global__ __aicore__ void quant_max(
    GM_ADDR x, GM_ADDR scale, GM_ADDR y, GM_ADDR amax,
    GM_ADDR workspace, GM_ADDR tiling)
{
    int64_t oriOverflowMode = GetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>();
    REGISTER_TILING_DEFAULT(QuantMaxTilingData);
    GET_TILING_DATA_WITH_STRUCT(QuantMaxTilingData, tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    QuantMaxPerTensorRegbase<DTYPE_X, DTYPE_Y, RoundMode> op(&tilingData);
    op.Init(x, scale, y, amax, workspace);
    op.Process();
    op.MergeAmax();
    SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(oriOverflowMode);
}
