#ifndef SOFTPLUS_BACKWARD_TILING_H
#define SOFTPLUS_BACKWARD_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(SoftplusBackwardTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, smallCoreDataNum);
    TILING_DATA_FIELD_DEF(uint32_t, bigCoreDataNum);
    TILING_DATA_FIELD_DEF(uint32_t, finalBigTileNum);
    TILING_DATA_FIELD_DEF(uint32_t, finalSmallTileNum);
    TILING_DATA_FIELD_DEF(uint32_t, tileDataNum);
    TILING_DATA_FIELD_DEF(uint32_t, smallTailDataNum);
    TILING_DATA_FIELD_DEF(uint32_t, bigTailDataNum);
    TILING_DATA_FIELD_DEF(uint32_t, tailBlockNum);
    TILING_DATA_FIELD_DEF(uint32_t, bigprocessDataNum_computes);
    TILING_DATA_FIELD_DEF(uint32_t, smallprocessDataNum_computes);
    TILING_DATA_FIELD_DEF(uint32_t, tailbigprocessDataNum_computes);
    TILING_DATA_FIELD_DEF(uint32_t, tailsmallprocessDataNum_computes);
    // 数据类型标识：0=float16, 1=float32, 2=bfloat16
    TILING_DATA_FIELD_DEF(uint32_t, dataType);
    TILING_DATA_FIELD_DEF(uint32_t, typeLength);
    // Softplus反向传播参数
    TILING_DATA_FIELD_DEF(float, beta);
    TILING_DATA_FIELD_DEF(float, threshold);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(SoftplusBackward, SoftplusBackwardTilingData)
} // namespace optiling

#endif // SOFTPLUS_BACKWARD_TILING_H