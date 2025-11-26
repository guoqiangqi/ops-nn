#define TILING_KEY_POLY_WITH_CAST 1      // 使用多项式计算且需要cast (310P + BF16)
#define TILING_KEY_POLY_NO_CAST 2        // 使用多项式计算但无需cast (310P + 其他类型)
#define TILING_KEY_COMMON_WITH_CAST 3    // 常规计算需要转为float
#define TILING_KEY_TINY_NANO 4           // Tiny/Nano平台(FP16)
#define TILING_KEY_COMMON_NO_CAST 5      // 常规计算无需转类型
#define TILING_KEY_CLIP_INPUT_OFFSET 10  // 需要裁剪输入时的偏移量(ASCEND910系列)
#define TILING_KEY_COMMON_WITH_CAST_CLIP 13  // 需要裁剪输入时的偏移量(ASCEND910系列)
#define TILING_KEY_COMMON_CLIP 15  // 需要裁剪输入时的偏移量(ASCEND910系列)