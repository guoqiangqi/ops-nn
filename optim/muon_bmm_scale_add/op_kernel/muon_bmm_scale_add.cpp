/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * Kernel entry.  Task decode and local memory ownership live below this
 * entry in the controller/basic-block/Cube/Vec/Sync layers.
 */
#include "kernel_operator.h"
#include "arch35/muon_bmm_scale_add_basic_block_controller.h"
#include "arch35/muon_bmm_scale_add_tiling_data.h"
#include "arch35/muon_bmm_scale_add_tiling_key.h"

using MuonBmmScaleAdd::Arch35::MuonBmmScaleAddBasicBlockController;

template <bool HAS_BETA>
__aicore__ inline void RunMuonBmmScaleAdd(GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR y,
                                          const MuonBmmScaleAddTilingData& tilingDataIn)
{
    MuonBmmScaleAddBasicBlockController<HAS_BETA> controller;
    controller.Init(reinterpret_cast<__gm__ bfloat16_t*>(x1), reinterpret_cast<__gm__ bfloat16_t*>(x2),
                    reinterpret_cast<__gm__ bfloat16_t*>(bias), reinterpret_cast<__gm__ bfloat16_t*>(y), &tilingDataIn);
    controller.Process();
}

template <bool HAS_BETA>
__global__ __aicore__ void muon_bmm_scale_add(GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR y, GM_ADDR workspace,
                                              GM_ADDR tiling)
{
    (void)workspace;
    AscendC::InitSocState();
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(MuonBmmScaleAddTilingData);
    GET_TILING_DATA_WITH_STRUCT(MuonBmmScaleAddTilingData, tilingDataIn, tiling);
    RunMuonBmmScaleAdd<HAS_BETA>(x1, x2, bias, y, tilingDataIn);
}
