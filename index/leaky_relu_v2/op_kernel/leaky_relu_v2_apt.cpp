#include "kernel_operator.h"
#include "leaky_relu_v2.h"

extern "C" __global__ __aicore__ void leaky_relu_v2(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tiling_data, tiling);
    KernelLeakyRelu op;
    op.Init(x, y, tiling_data.elementsPerCore, tiling_data.tileSize, tiling_data.innerLoops, tiling_data.alpha);
    op.Process();
}
