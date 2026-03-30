/**
 * MaskedScatter 算子 Tiling Key 定义
 *
 * tilingkey 规划策略：
 *   tilingkey=0: updates 为标量（元素数为1），无需广播，直接读取
 *   tilingkey=1: updates 为张量，按 mask 中 True 的顺序依次读取
 */

#ifndef MASKED_SCATTER_TILING_KEY_H
#define MASKED_SCATTER_TILING_KEY_H

// tilingkey=0: updates 为标量，无广播
constexpr uint32_t TILING_KEY_SCALAR = 0;
// tilingkey=1: updates 为张量，按索引读取
constexpr uint32_t TILING_KEY_TENSOR = 1;

#endif // MASKED_SCATTER_TILING_KEY_H
