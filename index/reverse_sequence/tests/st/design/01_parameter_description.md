# ReverseSequence 参数说明

## 基本信息

- **算子名称**：ReverseSequence（REG_OP，kernel 模式）
- **目标产品系列**：Ascend 950PR / Ascend 950DT（reverse_sequence_def.cpp AddConfig("ascend950")；该算子无 README/docs，以 proto + def + arch35 tiling 为权威源）
- **功能说明**：沿 seq_dim 维反转变长切片。对 batch_dim 维上的每个批次 b，反转 x 中该批次沿 seq_dim 维的前 seq_lengths[b] 个元素；y 与 x 同形状。

## 参数列表

| 参数名 | 类型 | 输入/输出 | 必选/可选 | 维度/长度 | 数据格式 | 数据类型 | 取值范围 | 空tensor | 非连续 | 补充说明 |
|--------|------|-----------|-----------|-----------|----------|----------|----------|----------|--------|----------|
| x | aclTensor | 输入 | 必选 | 2-8维，各维 ≥1，总元素数 ≤ 2^24（测试预算） | ND | FLOAT16、FLOAT32、BFLOAT16、INT8、UINT8、INT16、UINT16、INT32、INT64、BOOL、FLOAT64、COMPLEX64 | 依赖具体数据类型 | 不支持（proto 2D~8D 且 batch 维长度须 ≥1 与 seq_lengths 匹配） | 支持 | 被反转的数据张量 |
| seq_lengths | aclTensor | 输入 | 必选 | 1维，长度 = x.shape[batch_dim] | ND | INT32、INT64 | 每个元素 ∈ [0, x.shape[seq_dim]]（proto 约束） | 不支持（长度须 = batch 维长度 ≥1） | 支持 | 值为各批次反转长度；数据值不影响 shape，按区间随机生成 |
| y | aclTensor | 输出 | 必选 | 2-8维，与 x 同形状 | ND | 同 x 的数据类型 | 不适用（输出参数） | 不支持（同 x） | 支持 | Elewise 形状推导：y.shape = x.shape；dtype 与 x 一致（tiling 强制） |
| seq_dim | int64_t | 输入 | 必选 | - | - | int64 | ∈ [0, rank)（proto "seq_dim < rank"），rank = x 维度数 | - | - | 反转执行的维度 |
| batch_dim | int64_t | 输入 | 可选（默认 0） | - | - | int64 | ∈ [0, rank) 且 ≠ seq_dim（proto "seq_dim != batch_dim"） | - | - | 批次维度 |

## 约束关系

### R1: y.dtype 与 x 一致
涉及参数: x.dtype → y.dtype
条件因子: 无
来源: arch35 tiling "The dtypes of x and y must be the same."

### R2: 轴约束
涉及参数: seq_dim.value, batch_dim.value, x.shape
条件因子: 无
来源: proto "seq_dim != batch_dim"、"seq_dim < rank, batch_dim < rank"

rank ∈ [2,8]；seq_dim/batch_dim ∈ [0, rank) 且互不相等。

### R3: seq_lengths 长度
涉及参数: x.shape, batch_dim.value → seq_lengths.shape
条件因子: 无
来源: proto "x.shape[batch_dim] = seq_lengths.shape(0)"

seq_lengths 长度 = x 的 batch 维长度。

### R4: seq_lengths 值域
涉及参数: x.shape, seq_dim.value → seq_lengths.value_range
条件因子: 无
来源: proto "The value range of seq_lengths is [0, x.shape[seq_dim]]"

### R5: y.shape 与 x 一致
涉及参数: x.shape → y.shape
条件因子: 无
来源: infershape Elewise 推导

## 约束提取反向校验表

| R{n} | 约束项 | 原文片段 | 符号化 | 转录结果 | 状态 |
|------|--------|---------|--------|---------|------|
| R1 | y.dtype=x.dtype | "The dtypes of x and y must be the same." | 一致 | y.dtype 与 x.dtype 一致 | EXACT_MATCH |
| R2 | 轴约束 | "seq_dim != batch_dim" / "< rank" | ≠ 且 <rank | 轴 ∈ [0,rank) 且不等 | EXACT_MATCH |
| R3 | seq_lengths 长度 | "x.shape[batch_dim] = seq_lengths.shape(0)" | 等于 | 长度 = batch 维长度 | EXACT_MATCH |
| R4 | seq_lengths 值域 | "[0, x.shape[seq_dim]]" | [0, d] | 元素 ∈ [0, seq维长度] | EXACT_MATCH |
| R5 | y.shape=x.shape | Elewise 推导 | 一致 | y.shape = x.shape | EXACT_MATCH |
