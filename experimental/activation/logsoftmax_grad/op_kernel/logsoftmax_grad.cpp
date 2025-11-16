#include "logsoftmax_grad.h"
#include "tiling/tiling_api.h"

using namespace logsoftmax_grad_k;

extern "C" __global__ __aicore__
void logsoftmax_grad(GM_ADDR y, GM_ADDR gy, GM_ADDR gx, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_VECTOR_CORE);

    optiling::LogSoftmaxGradTilingData td;
    GET_TILING_DATA(td, tiling);

#if __CCE_AICORE__ == 220
    if (TILING_KEY_IS(1)) {            // fp16
        Kernel<half> op;  op.Init(y, gy, gx, workspace, &td);  op.Process();
    } else if (TILING_KEY_IS(2)) {     // fp32
        Kernel<float> op; op.Init(y, gy, gx, workspace, &td);  op.Process();
    } else if (TILING_KEY_IS(3)) {     // bf16
        Kernel<bfloat16_t> op; op.Init(y, gy, gx, workspace, &td); op.Process();
    } else {
        Kernel<float> op; op.Init(y, gy, gx, workspace, &td);  op.Process();
    }
#else
    Kernel<float> op; op.Init(y, gy, gx, workspace, &td); op.Process();
#endif
}
