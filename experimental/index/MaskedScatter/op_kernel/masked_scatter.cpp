/**
 * MaskedScatter 算子核函数入口
 *
 * 功能：根据布尔掩码张量 mask，将 updates 张量的元素按顺序散布到
 *       输入张量 x 中 mask 为 True 的位置，返回更新后的张量 y
 */

#include "masked_scatter.h"

using namespace NsMaskedScatter;

// tilingkey 固定为 0，无需分支，kernel 侧运行时处理所有数据规模
template <uint32_t schMode>
__global__ __aicore__ void masked_scatter(
    GM_ADDR x, GM_ADDR mask, GM_ADDR updates, GM_ADDR y,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(MaskedScatterTilingData);
    GET_TILING_DATA_WITH_STRUCT(MaskedScatterTilingData, tilingData, tiling);

    MaskedScatter<DTYPE_X> op;
    op.Init(x, mask, updates, y, &tilingData);
    op.Process();
}
