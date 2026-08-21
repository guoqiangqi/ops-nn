# Tiling 变量含义表

> 算子：apply_ftrl
> 数据来源：tiling 源码变量提取

| tiling_var | semantic_name | category | type | desc | shape_contribution |
|------------|--------------|----------|------|------|--------------------|
| `dataType` | var_dtype | input_variable | enum | 输入 var 张量的数据类型 (ge::DataType)，唯一决定 tiling key 与 kernel 模板参数 D_T_VAR；限定为 float32/float16/bfloat16。 | - |
| `totalElements` | var_shape_size | input_variable | int64_t | 输入 var 张量的元素总数 (varShape.GetShapeSize())，决定多核/UB 切分；为 0 时进入空 tensor 单核短路分支。 | shape_relation=totalElements = product(var.shape) = GetInputShape(0).GetStorageShape().GetShapeSize(); representative=var.shape=[totalElements] is a rank-1 representative; any shape whose element-count equals totalElements is valid (accum/linear/grad must share the same shape). |
