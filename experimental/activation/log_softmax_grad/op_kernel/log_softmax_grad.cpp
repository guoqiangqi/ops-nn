// op_kernel/log_softmax_grad_kernel.cpp
#include "log_softmax_grad.h"
#include "tiling/tiling_api.h"
#include "log_softmax_grad_tiling_key.h"  // 里面有 LOG_SOFTMAX_GRAD_TPL_SCH_MODE_*

using namespace NsLogSoftmaxGrad;

extern "C" __global__ __aicore__
void log_softmax_grad(GM_ADDR y, GM_ADDR gy, GM_ADDR gx, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_VECTOR_CORE);

    LogSoftmaxGradTilingData td;
    GET_TILING_DATA(td, tiling);

    if (TILING_KEY_IS(LOG_SOFTMAX_GRAD_TPL_SCH_MODE_FP16)) {
        LogSoftmaxGrad<half> op;
        op.Init(y, gy, gx, workspace, &td);
        op.Process();
    } else if (TILING_KEY_IS(LOG_SOFTMAX_GRAD_TPL_SCH_MODE_FP32)) {
        LogSoftmaxGrad<float> op;
        op.Init(y, gy, gx, workspace, &td);
        op.Process();
    } else if (TILING_KEY_IS(LOG_SOFTMAX_GRAD_TPL_SCH_MODE_BF16)) {
        LogSoftmaxGrad<bfloat16_t> op;
        op.Init(y, gy, gx, workspace, &td);
        op.Process();
    } else {
        // fallback：默认走 fp32 分支
        LogSoftmaxGrad<float> op;
        op.Init(y, gy, gx, workspace, &td);
        op.Process();
    }
}
