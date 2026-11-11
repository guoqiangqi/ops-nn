#include "lib/matmul_intf.h"
#include "chunk_loss_kernel.h"
#include "chunk_loss_tiling_data.h"

extern "C" __global__ __aicore__ void chunk_loss(GM_ADDR hidden, GM_ADDR weight, GM_ADDR labels, GM_ADDR loss,
    GM_ADDR maxOut, GM_ADDR sumOut, GM_ADDR dH, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(ChunkLossTilingData);
    GET_TILING_DATA_WITH_STRUCT(ChunkLossTilingData, tilingData, tiling);
    chunkloss::Params params;
    params.hidden = hidden;
    params.weight = weight;
    params.labels = labels;
    params.loss = loss;
    params.maxOut = maxOut;
    params.sumOut = sumOut;
    params.dH = dH;
    params.workspace = AscendC::GetUserWorkspace(workspace);
    params.m = tilingData.m;
    params.h = tilingData.h;
    params.v = tilingData.v;
    params.aicNum = tilingData.aicNum;
    params.nSplit = 1;
    params.rematZ = 0;
    params.skipMaxSum = 0;
    params.skipCe = 0;
    params.logitAsZ = 0;
    params.alpha = tilingData.alpha;
    params.ignoreIndex = tilingData.ignoreIndex;
    // Per-dtype binaries via DTYPE_HIDDEN (opc); avoid instantiating half+bf16 in one TU.
#if defined(DTYPE_HIDDEN)
    chunkloss::Kernel<DTYPE_HIDDEN> op;
    op(params);
#endif
}
