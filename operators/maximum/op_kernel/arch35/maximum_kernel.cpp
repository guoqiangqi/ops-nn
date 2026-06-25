#include "maximum_kernel.h"

using namespace AscendC::MaximumOps;

constexpr int32_t GE_DT_FLOAT = 0;
constexpr int32_t GE_DT_FLOAT16 = 1;
constexpr int32_t GE_DT_INT8 = 2;
constexpr int32_t GE_DT_INT32 = 3;
constexpr int32_t GE_DT_INT64 = 9;
constexpr int32_t GE_DT_BF16 = 27;

__global__ __aicore__ void maximum(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(MaximumTilingData);
    GET_TILING_DATA_WITH_STRUCT(MaximumTilingData, tilingData, tiling);

    int32_t dtype = tilingData.dtype;
    if (dtype == GE_DT_FLOAT) {
        AscendC::MaximumOps::Maximum<float> op;
        op.Init(x1, x2, y, &tilingData);
        op.Process();
    } else if (dtype == GE_DT_FLOAT16) {
        AscendC::MaximumOps::Maximum<half> op;
        op.Init(x1, x2, y, &tilingData);
        op.Process();
    } else if (dtype == GE_DT_BF16) {
        AscendC::MaximumOps::Maximum<bfloat16_t> op;
        op.Init(x1, x2, y, &tilingData);
        op.Process();
    } else if (dtype == GE_DT_INT8) {
        AscendC::MaximumOps::Maximum<int8_t> op;
        op.Init(x1, x2, y, &tilingData);
        op.Process();
    } else if (dtype == GE_DT_INT32) {
        AscendC::MaximumOps::Maximum<int32_t> op;
        op.Init(x1, x2, y, &tilingData);
        op.Process();
    } else if (dtype == GE_DT_INT64) {
        AscendC::MaximumOps::Maximum<int64_t> op;
        op.Init(x1, x2, y, &tilingData);
        op.Process();
    }
}
