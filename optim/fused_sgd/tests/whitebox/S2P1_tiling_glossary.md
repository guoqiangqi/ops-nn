# Tiling 变量含义表

> 算子：fused_sgd
> 数据来源：tiling 源码变量提取

| tiling_var | semantic_name | category | source | type | desc |
|------------|--------------|----------|--------|------|------|
| `ORIG_DTYPE_PARAMS` | params_dtype | input_variable | framework_api | enum | params 输入 tensor 的 dtype 编译期宏，kernel 侧通过 #if 编译期特化选择 FusedSgdRegbase 模板实例（BF16/FP16/FP32），host tiling 侧仅约束为 float/bfloat16/float16 三选一 |
