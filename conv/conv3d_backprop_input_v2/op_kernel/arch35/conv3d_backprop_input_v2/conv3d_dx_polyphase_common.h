/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * Include closure for the shared Conv3D backprop-input polyphase kernel.
 * This file intentionally exposes only the device APIs and the shared
 * Conv3D backprop-input helper declarations.  The registered launch entry
 * supplies the native arch35 tiling-data definition.
 */
#ifndef CONV3D_DX_POLYPHASE_COMMON_H
#define CONV3D_DX_POLYPHASE_COMMON_H

#include "kernel_operator.h"
#include "conv3d_dx_rowc_block.h"
#include "conv3d_dx_polyphase_contract.h"

#endif // CONV3D_DX_POLYPHASE_COMMON_H
