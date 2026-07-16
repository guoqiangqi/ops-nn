/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */
#ifndef TEST_MUON_BMM_SCALE_ADD_TILING_DEF_H_
#define TEST_MUON_BMM_SCALE_ADD_TILING_DEF_H_

#include <cstring>

#include "kernel_tiling/kernel_tiling.h"
#include "optim/muon_bmm_scale_add/op_kernel/arch35/muon_bmm_scale_add_tiling_data.h"

inline void InitMuonBmmScaleAddTilingData(uint8_t* raw, MuonBmmScaleAddTilingData* data)
{
    memcpy(data, raw, sizeof(MuonBmmScaleAddTilingData));
}

#define GET_MUON_BMM_SCALE_ADD_TILING_DATA(tiling_data, tiling_arg) \
    MuonBmmScaleAddTilingData tiling_data;                          \
    InitMuonBmmScaleAddTilingData(tiling_arg, &tiling_data)

#endif // TEST_MUON_BMM_SCALE_ADD_TILING_DEF_H_
