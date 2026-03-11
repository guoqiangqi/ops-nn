#ifndef __SIGMOID_CROSS_ENTROPY_WITH_LOGITS_GRAD_V2_TILING_KEY_H__
#define __SIGMOID_CROSS_ENTROPY_WITH_LOGITS_GRAD_V2_TILING_KEY_H__

// -----------------------------------------------------------------------------
// 自定义 Tiling Key 常量定义
// 用于 Host 侧 TilingFunc 设置 dtype_enum，以及 Kernel 侧入口函数进行模板分发
// -----------------------------------------------------------------------------

// 对应 float16 (half)
#define TILING_KEY_HALF     0

// 对应 float (float32)
#define TILING_KEY_FLOAT    1

// 对应 bfloat16
#define TILING_KEY_BFLOAT16 2

#endif // __SIGMOID_CROSS_ENTROPY_WITH_LOGITS_GRAD_V2_TILING_KEY_H__