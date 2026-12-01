# torchapi NonZero 覆盖报告（与 CSV 行数同源统计）
- L0 用例数: 32
- L1 用例数: 168
- L2 用例数: 4

## L0 场景分组
- Rank 覆盖: 9 条
- as_tuple=True: 2 条
- out= 输出参数位: 3 条
- 全零输入: 2 条
- 全非零输入: 1 条
- 基础功能: 10 条
- 空张量: 3 条
- 非连续视图: 2 条

## L1 场景分组
- as_tuple=True × dtype: 10 条
- dtype×rank 组合: 50 条
- dtype×特殊shape: 30 条
- out= × dtype: 10 条
- 中 shape: 6 条
- 低密度非零: 4 条
- 全非零 × dtype: 4 条
- 数值边界: 36 条
- 正零/负零/混合零: 2 条
- 负数范围: 2 条
- 非连续 × dtype: 14 条

## dtype 覆盖（输入槽计数）
- bfloat16: 21 条
- bool: 13 条
- float16: 24 条
- float32: 42 条
- float64: 20 条
- int16: 15 条
- int32: 18 条
- int64: 27 条
- int8: 18 条
- uint8: 15 条
