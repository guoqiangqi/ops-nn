# EmbeddingDenseGradV2IndicesCast

EmbeddingDenseGradV2 在 A2/A3 上使用的内部索引预处理算子，用一次安全转换替换 INT64 到 INT32 的 Cast。
输入为连续 INT64 Tensor，输出为同形状 INT32 Tensor。非负且不超过 INT32_MAX 的值保持精确；
其他值转换为负 INT32 或 INT32_MAX，由主算子的负值和 numWeights 检查跳过。
该算子不提供独立 ACLNN 接口，不扩展主算子的合法索引范围。
