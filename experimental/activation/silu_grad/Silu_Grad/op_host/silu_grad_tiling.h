/**
 * @file silu_grad_tiling.h
 */
#ifndef SILU_GRAD_TILING_H
#define SILU_GRAD_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(SiluGradTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, totalLength);      // 总元素数
  TILING_DATA_FIELD_DEF(uint32_t, ALIGN_NUM);        // 对齐数
  TILING_DATA_FIELD_DEF(uint32_t, tileDataNum);      // 每个tile处理的数据量
  TILING_DATA_FIELD_DEF(uint32_t, block_size);       // 块大小
  TILING_DATA_FIELD_DEF(uint32_t, aivNum);           // 使用的核心数
  TILING_DATA_FIELD_DEF(uint32_t, core_size);        // 每个核心处理的数据量
  TILING_DATA_FIELD_DEF(uint32_t, core_remain);      // 剩余数据量
  TILING_DATA_FIELD_DEF(uint32_t, ubDataNumber);     // 缓冲区数量
  TILING_DATA_FIELD_DEF(uint32_t, sizeofdatatype);   // 数据类型字节数
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(SiluGrad, SiluGradTilingData)
} // namespace optiling
#endif // SILU_GRAD_TILING_H