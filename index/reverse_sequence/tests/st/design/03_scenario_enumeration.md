# ReverseSequence 场景枚举

## 约束关系清单

| ID | 约束描述 | 涉及参数 | 关键词 | 需要枚举 | @solves target |
|----|---------|---------|--------|---------|---------------|
| C1 | y.dtype 与 x 一致 | x.dtype → y.dtype | 一致 | 否 | y.dtype |
| C2 | 轴约束（∈[0,rank) 且 ≠） | _rank/_seq_mode/_seq_hi/_batch_mode/_batch_hi.value → seq_dim.value, batch_dim.value | 不等 | 是 | solve_seq_dim_value, solve_batch_dim_value |
| C3 | seq_lengths 长度 = batch 维长度 | _batch_len.value → x.shape, seq_lengths.shape | 等于 | 否 | solve_x_shape, solve_seq_lengths_shape |
| C4 | seq_lengths 值域 [0, seq维长度] | x.shape, seq_dim.value → seq_lengths.value_range | 取值范围 | 否 | solve_seq_lengths_value_range |
| C5 | y.shape = x.shape | x.shape → y.shape | 一致 | 否 | y.shape |

## 子场景枚举

### C2: 轴组合（对应 arch35 不同合轴模板）

| 子场景 ID | 描述 | @solves 应生成的值示例（rank=3） |
|----------|------|------------------------------|
| C2-S1 | batch_dim=0 默认值 + seq_dim 相邻（BS/BSA 类模板） | batch=0, seq=1 |
| C2-S2 | seq_dim=0 + batch_dim 相邻（SB/SBA 类模板） | seq=0, batch=1 |
| C2-S3 | 两轴不相邻（SIMT 类模板） | batch=0, seq=2 |
| C2-S4 | 轴位于高维（rank>3） | batch=2, seq=4 |

## 边界值场景

| 子场景 ID | locked因子 | 约束来源 | 测试重点 |
|----------|-----------|---------|---------|
|BD-S1| _rank.value_range=[2,2] | 01 rank 下界 | 2 维输入 |
|BD-S2| _rank.value_range=[8,8] | 01 rank 上界 | 8 维输入 |
|BD-S3| _seq_mode.value=0 | 01 R2 seq_dim=0 下界 | seq 首轴 |
|BD-S4| _batch_mode.value=0 | 01 batch_dim 默认值 0 | batch 默认轴 |
|BD-S5| _batch_len.value_range=[1,1] | 01 R3 batch 长度下界 | 单批次 |

## 异常场景

| 子场景 ID | locked因子 | 预期错误码 | 测试重点 |
|----------|-----------|-----------|---------|
|EX-S1| _et_mode.value=8 | ACL_ERROR_INVALID_PARAM | seq_lengths 值超出 [0, seq维长度] |
|EX-S2| _et_mode.value=9 | ACL_ERROR_INVALID_PARAM | seq_lengths 长度与 batch 维长度不匹配 |

> 说明：locked 值一律使用扁平格式。EX 场景通过 _et_mode.value=8/9 触发 @solves 异常分支，该值不在 YAML 正向域 [0] 内，仅 L2 锁定可达。

## 场景覆盖验证

（步骤 4 阶段A 执行后回填）

| 子场景 ID | 是否出现 | 出现次数 | 备注 |
|----------|---------|---------|------|
