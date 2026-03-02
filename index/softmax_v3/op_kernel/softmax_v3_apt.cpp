#include "kernel_operator.h"
#include "softmax_v3.h"

extern "C" __global__ __aicore__ void softmax_v3(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tiling_data, tiling);
    SoftmaxV2Ops::KernelSoftmax op;
    op.Init(x, y, tiling_data.tileLength, tiling_data.rowsPerCore);
    op.Process();
}
