# torchapi ForeachAddList 覆盖报告（与 CSV 行数同源统计）
- L0 用例数: 33
- L1 用例数: 174
- L2 用例数: 5

## L0 场景分组
- .List alpha 省略: 1 条
- .List 主链路: 7 条
- .Scalar 重载: 1 条
- .ScalarList 重载: 1 条
- .Tensor 重载: 1 条
- 0 维成员: 1 条
- TensorList 长度=1: 1 条
- TensorList 长度=16: 1 条
- TensorList 长度=2: 1 条
- TensorList 长度=32: 1 条
- TensorList 长度=4: 1 条
- alpha 变体: 4 条
- inplace .List 重载: 2 条
- inplace .Scalar 重载: 1 条
- rank 多样 list: 1 条
- 中 shape 成员: 1 条
- 单元素 Shape: 1 条
- 异构 list: 2 条
- 空张量成员: 2 条
- 非连续 TensorList: 2 条

## L1 场景分组
- .Scalar 重载 × dtype: 7 条
- .ScalarList 重载 × dtype: 7 条
- .Tensor 重载 × dtype: 7 条
- dtype×alpha: 35 条
- dtype×长度: 28 条
- inplace × dtype: 7 条
- 中 shape 成员 × dtype: 7 条
- 分批边界: 4 条
- 异构 list × dtype: 14 条
- 数值边界: 26 条
- 整型溢出 wrap: 6 条
- 特殊值组合: 4 条
- 空列表: 1 条
- 空张量成员 × dtype: 7 条
- 非连续 × dtype: 14 条

## dtype 覆盖（7 dtype 全覆盖）
- bfloat16: 26 条（dtype 声明）
- float16: 28 条（dtype 声明）
- float32: 58 条（dtype 声明）
- int16: 23 条（dtype 声明）
- int32: 24 条（dtype 声明）
- int8: 24 条（dtype 声明）
- uint8: 24 条（dtype 声明）
