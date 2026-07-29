# Tiling 变量含义表

> 算子：apply_ftrl
> 数据来源：tiling 源码变量提取

| tiling_var | semantic_name | category | source | type | desc |
|------------|--------------|----------|--------|------|------|
| `scheMode` | elewise_sche_mode | internal_variable | apply_ftrl_tiling.cpp:149 | int | ElewiseBaseTiling 框架产出的调度模式（0/1），编码 host 侧 tile 组织方式，经 GET_TPL_TILING_KEY 生成 tiling key；由框架 DoTiling 内部决定，非用户可控 |
