# ApplyCamePart3 ST 设计

## 验证范围

本算子仅提供 GE/图模式注册，`ACLNNTYPE` 为 `aclnn_exclude`，因此系统测试采用 Ascend 950 的 TTK kernel CSV 入口，不生成无效的 ACLNN 用例。

## 覆盖矩阵

| 因子 | 取值 |
|---|---|
| `m` dtype | float16、float32、bfloat16 |
| 切分方向 | `N >= M` 行切分、`N < M` 列切分 |
| `global_shape` | 缺省、提供 `[2]` |
| `use_first_moment` | false、true |
| VF 尾块 | 精确覆盖 count=65、127、368、369，以及单行、单列 |
| 规模 | 小/中/大，以及 A2 代表性 shape |

所有矩阵输入均为非空二维 Tensor；host UT 验证非法 shape/dtype。device Tensor 的数值不由 host 读取。ST 同时覆盖 `clip_threshold=0 && sum_square_u=0`（A2 的 0/0 比较分支）和 `clip_threshold=0 && sum_square_u>0`（逆缩放为 0）。

## 判定方法

- golden 使用标准入口 `tests/assets/golden.py` 的 NumPy FP32 组合实现，并通过 `__golden__` 注册。
- 输出 `m` 在 `use_first_moment=false` 时必须逐元素等于输入 `m`。
- 三个统计输出在 FP32 中累加；float32 用例使用 `1e-4` 相对/绝对容差，float16/bfloat16 用例使用 `1e-3`。
- 重复执行结果应一致；kernel 使用固定 producer 顺序归约并开启 deterministic 模式。
