#include "l1_loss_grad.h"


extern "C" __global__ __aicore__ void l1_loss_grad(GM_ADDR grads, GM_ADDR predict, GM_ADDR label, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    // 注册并获取 TilingData，遵循指南推荐的注册与校验流程
    REGISTER_TILING_DEFAULT(L1LossGradTilingData);
    GET_TILING_DATA_WITH_STRUCT(L1LossGradTilingData, tilingData, tiling);

    // 使用宏获取的本地 tilingData（与开发指南一致）
    if (tilingData.dtype == 0) { // float
        MyL1LossGrad::KernelL1LossGrad<float> op;
        AscendC::printf("L1LossGrad+日期(2026-1-28)\n");
        op.Init(grads, predict, label, y, tilingData);
        op.Process();
    } else if (tilingData.dtype == 1) { // half
        MyL1LossGrad::KernelL1LossGrad<half> op;
        AscendC::printf("L1LossGrad+日期(2026-1-28)\n");
        op.Init(grads, predict, label, y, tilingData);
        op.Process();
    } else { // bfloat16 或其它，默认走 bf16 路径
        MyL1LossGrad::KernelL1LossGrad<bfloat16_t> op;
        AscendC::printf("L1LossGrad+日期(2026-1-28)\n");
        op.Init(grads, predict, label, y, tilingData);
        op.Process();
    }
}