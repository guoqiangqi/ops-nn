/*!
 * \file hard_swish_grad_tiling.h
 * \brief HardSwishGrad tiling 数据定义
 */

#ifndef _I_HARDSWISHGRAD_TILING_H_
#define _I_HARDSWISHGRAD_TILING_H_

#include <cstdint>
#include <cstring>
#include "../../../op_kernel/hard_swish_grad_tiling_data.h"
#include "tikicpulib.h"
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "graph/c_types.h"
#include "ascendc/host_api/tiling/template_argument.h"

#ifndef __aicore__
#define __aicore__
#endif

#ifndef __gm__
#define __gm__
#endif

#ifndef __ubuf__
#define __ubuf__
#endif

inline void InitTilingData(uint8_t *tiling, HardSwishGradTilingData *constData)
{
    memcpy(constData, tiling, sizeof(HardSwishGradTilingData));
}

#define GET_TILING_DATA_WITH_STRUCT(tilingStruct, tilingData, tilingArg) \
    tilingStruct tilingData;                                             \
    InitTilingData(tilingArg, &tilingData)

#define GET_TILING_DATA(tilingData, tilingArg) \
    HardSwishGradTilingData tilingData;          \
    InitTilingData(tilingArg, &tilingData)

#endif
