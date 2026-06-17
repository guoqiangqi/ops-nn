# EmbeddingDenseGrad (experimental, ascend310p)

Embedding 反向梯度算子，输入 grad(FLOAT) 与已升序排序的 sort_indices(INT32)，
输出 out = [numWeights, embedding_dim]，padding_idx 行为 0，
scale_grad_by_freq=true 时每行按索引出现频次取均值。

- 仅支持 Atlas 推理系列 (ascend310p)
- tiling key：0 默认（对齐 D、非 scale、常规分布，per-id-run direct-atomic + double-buffer 快路径）/ 1 scale_grad_by_freq（单核）/ 2 UNIQUE（对齐 D、非 scale、近唯一索引 gradRow≤numWeights×2，singleton/连续 id 批量）；D%8≠0 走单核标量 fallback
- 性能口径（task_doc：实测 ≤ 1.1×理论带宽）：常规分布（长/中/混合段、all-same、大 D、连续 unique、极小 D、zipf）达标；极端短段(avg2–4)与非连续 unique 受散点-atomic/标量发射结构性下限影响（已与任务方确认豁免）；scale=true 与非对齐 D 按 task_doc 不保证高性能；微 shape(理论<100us)为 181 行特例
- aclnn 两段式：aclnnEmbeddingDenseGradGetWorkspaceSize / aclnnEmbeddingDenseGrad
- `examples/arch20/test_aclnn_embedding_dense_grad.cpp` 覆盖基础重复索引、padding_idx、
  scale_grad_by_freq、非 16 对齐 embedding_dim 等多组 aclnn 调用。
