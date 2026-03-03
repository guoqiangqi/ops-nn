#include "lp_loss.h"
#include "lp_loss_tiling_key.h"

#define DOUBLE_BUFFER_NUM 2
#define SINGLE_BUFFER_NUM 1

enum class LpLossTilingKey : uint32_t {
    TILING_KEY_DB = LPLOSS_TPL_SCH_MODE_0,
    TILING_KEY_NDB = LPLOSS_TPL_SCH_MODE_1,
};

template <uint32_t schMode>
__global__ __aicore__ void lp_loss(
    GM_ADDR predict, GM_ADDR label, GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(LpLossTilingData);
    GET_TILING_DATA_WITH_STRUCT(LpLossTilingData, tilingData, tiling);
    AscendC::TPipe pipe;

    if constexpr (schMode == static_cast<uint32_t>(LpLossTilingKey::TILING_KEY_DB)) {
        MyLpLoss::KernelLpLoss<DTYPE_PREDICT, DTYPE_Y, DOUBLE_BUFFER_NUM> op;
        op.Init(predict, label, output, &tilingData, &pipe);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(LpLossTilingKey::TILING_KEY_NDB)) {
        MyLpLoss::KernelLpLoss<DTYPE_PREDICT, DTYPE_Y, SINGLE_BUFFER_NUM> op;
        op.Init(predict, label, output, &tilingData, &pipe);
        op.Process();
    }
}