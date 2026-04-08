#include "smooth_l1_loss_grad_v2.h"

__global__ __aicore__ void smooth_l1_loss_grad_v2(GM_ADDR predict, GM_ADDR label, GM_ADDR dout,
                                                   GM_ADDR gradient, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SmoothL1LossGradV2TilingData);
    GET_TILING_DATA_WITH_STRUCT(SmoothL1LossGradV2TilingData, tilingData, tiling);

    using namespace MySmoothL1LossGradV2;
    KernelSmoothL1LossGradV2<DTYPE_PREDICT, DTYPE_LABEL, DTYPE_DOUT, DTYPE_GRADIENT> op;
    op.Init(predict, label, dout, gradient,
            tilingData.smallCoreDataNum, tilingData.bigCoreDataNum,
            tilingData.finalBigTileNum, tilingData.finalSmallTileNum,
            tilingData.tileDataNum, tilingData.smallTailDataNum, tilingData.bigTailDataNum,
            tilingData.tailBlockNum, tilingData.totalDataNum, tilingData.doutDataNum,
            tilingData.sigma, tilingData.reduction);
    op.Process();  
}