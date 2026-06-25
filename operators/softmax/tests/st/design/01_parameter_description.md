# Softmax 算子参数说明

## 基本信息

- **算子名称**: Softmax
- **ACLNN 接口**: aclnnSoftmax
- **目标产品**: Ascend950
- **功能说明**: 沿指定维度对输入张量计算 Softmax 归一化，输出张量 shape 和 dtype 与输入相同

## 参数列表

| 参数名 | 类型 | 输入/输出 | 必选/可选 | 维度/长度 | 数据格式 | 数据类型 | 取值范围 | 空tensor | 非连续 | 补充说明 |
|--------|------|----------|----------|----------|----------|----------|----------|----------|--------|----------|
| self | aclTensor | 输入 | 必选 | 0-8维 | ND | float16、float32、bfloat16 | 取值范围依赖具体数据类型（推断自：数据格式为ND） | 支持 | 支持 | 输入张量，ND格式；空tensor时算子行为未定义（推断自：约束说明"输入输出tensor必须非空或同时为空"） |
| dim | int64_t | 输入 | 必选 | - | - | INT64 | [-self.dim(), self.dim())（推断自：约束说明"dim取值范围：[-rank, rank-1]"） | - | - | 计算Softmax的维度；支持负数索引，-1表示最后一个维度 |
| out | aclTensor | 输出 | 必选 | 0-8维 | ND | float16、float32、bfloat16 | 数据类型必须与self相同（推断自：约束说明"输入输出dtype必须相同"）；shape必须与self相同（推断自：功能说明"输出张量shape和dtype与输入相同"） | 支持 | 支持 | 输出张量；空tensor时算子行为未定义（推断自：约束说明"输入输出tensor必须非空或同时为空"） |

## 参数间约束关系

1. **dtype 一致性**: self.dtype == out.dtype
   - 推断自：约束说明"输入输出dtype必须相同"

2. **shape 一致性**: self.shape == out.shape
   - 推断自：功能说明"输出张量shape和dtype与输入相同"
   - 隐含约束：Softmax是逐元素归一化，不改变shape

3. **dim 范围约束**: -self.dim() <= dim < self.dim()
   - 推断自：约束说明"dim取值范围：[-rank, rank-1]"
   - 负索引等价：dim < 0 等价于 dim + self.dim()

4. **空 tensor 一致性**: self存在性 == out存在性
   - 推断自：约束说明"输入输出tensor必须非空或同时为空"

5. **rank 上限**: self.dim() <= 8
   - 推断自：约束说明"rank 最大支持 8 维"
