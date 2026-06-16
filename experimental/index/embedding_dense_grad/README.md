# EmbeddingDenseGrad (experimental, ascend310p)

Embedding 反向梯度算子，输入 grad(FLOAT) 与已升序排序的 sort_indices(INT32)，
输出 out = [numWeights, embedding_dim]，padding_idx 行为 0，
scale_grad_by_freq=true 时每行按索引出现频次取均值。

- 仅支持 Atlas 推理系列 (ascend310p)
- 第一阶段：原子加路径，tiling key 0(默认)/1(scale_grad_by_freq)
- aclnn 两段式：aclnnEmbeddingDenseGradGetWorkspaceSize / aclnnEmbeddingDenseGrad
- `examples/arch20/test_aclnn_embedding_dense_grad.cpp` 覆盖基础重复索引、padding_idx、
  scale_grad_by_freq、非 16 对齐 embedding_dim 等多组 aclnn 调用。
