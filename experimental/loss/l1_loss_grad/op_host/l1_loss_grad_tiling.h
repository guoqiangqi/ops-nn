#ifndef L1_LOSS_GRAD_TILING_H
#define L1_LOSS_GRAD_TILING_H

#include "register/tilingdata_base.h"
#include "../op_kernel/l1_loss_grad_tiling_data.h"

namespace optiling {


struct L1LossGradCompileInfo {
    int32_t totalCoreNum = 0;
    int64_t ubSize = 0;
    bool isRegbase = false;
};

} // namespace optiling

#endif // L1_LOSS_GRAD_TILING_H