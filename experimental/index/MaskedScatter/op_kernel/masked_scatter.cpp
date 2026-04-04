/**
 * MaskedScatter 算子核函数入口
 *
 * 功能：根据布尔掩码张量 mask，将 updates 张量的元素按顺序散布到
 *       输入张量 x 中 mask 为 True 的位置，返回更新后的张量 y
 *
 * tilingkey 分支：
 *   tilingkey=0 (TILING_KEY_SCALAR): updates 为标量，所有 True 位置填同一个值
 *   tilingkey=1 (TILING_KEY_TENSOR): updates 为张量，按 True 顺序依次取值
 */

#include "masked_scatter.h"

using namespace NsMaskedScatter;

// 分支0: tilingkey=0, updates 为标量
template <>
__global__ __aicore__ void masked_scatter<TILING_KEY_SCALAR>(
    GM_ADDR x, GM_ADDR mask, GM_ADDR updates, GM_ADDR y,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(MaskedScatterTilingData);
    GET_TILING_DATA_WITH_STRUCT(MaskedScatterTilingData, tilingData, tiling);

    MaskedScatter<DTYPE_X> op;
    op.Init(x, mask, updates, y, &tilingData);
    op.Process();
}

// 分支1: tilingkey=1, updates 为张量
template <>
__global__ __aicore__ void masked_scatter<TILING_KEY_TENSOR>(
    GM_ADDR x, GM_ADDR mask, GM_ADDR updates, GM_ADDR y,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(MaskedScatterTilingData);
    GET_TILING_DATA_WITH_STRUCT(MaskedScatterTilingData, tilingData, tiling);

    MaskedScatter<DTYPE_X> op;
    op.Init(x, mask, updates, y, &tilingData);
    op.Process();
}
