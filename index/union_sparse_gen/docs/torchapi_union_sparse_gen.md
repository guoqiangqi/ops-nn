# torch_extension.union_sparse_gen

生成每组 query 的升序 KV 块并集与精确 token membership mask。
输入、输出和长度契约见 [输入契约](qwen_input_contract.md)。

```python
union_sparse_gen(
    sparse_idx, sparse_count, cu_sqlen_q, cu_sqlen_kv=None,
    seq_used_q=None, seq_used_kv=None, *,
    block_x=1, block_y=8, union_size=8, is_causal=True,
    max_q_seqlen=-1, max_kv_seqlen=-1, layout_sparse_pattern=4,
    is_input_idx_sorted=True, residual_block_mode=0,
) -> (union_sparse_idx, union_sparse_count, exact_mask)
```

sparse_idx/count 是同设备的 int32 NPU tensor。公共入口的长度参数为 CPU 可见的
int32/int64 一维元数据，入口校验其值并转为 NPU int32；正式低层入口使用 NPU int32
长度以及调用方预先验证的 G/Lmax，不增加 NPU 到 CPU 的 shape 推导同步。

输入 count 与每行有效前缀对应，前缀外不参与计算。重复块合并 membership；负 ID、
超出有效 KV 逻辑域的 ID 被过滤。mode 0 中合法但 causal 后全零的块仍保留在并集中。
mode 1 中只选择完整可见块，再自动补不完整 causal 尾部。

## 示例

```python
import torch
import torch_npu
import cann_ops_nn_custom as ops

idx = torch.tensor([[[2, 0, 1]] * 8], dtype=torch.int32).npu()
count = torch.full((1, 8), 3, dtype=torch.int32).npu()
cu_q = torch.tensor([0, 8], dtype=torch.int32)
used_kv = torch.tensor([19], dtype=torch.int32)
union_idx, union_count, mask = ops.union_sparse_gen(
    idx, count, cu_q, seq_used_kv=used_kv,
    block_y=4, is_input_idx_sorted=False, residual_block_mode=1,
)
assert union_idx.cpu().tolist() == [[[0, 1, 2, 3, 4]]]
assert union_count.cpu().tolist() == [[5]]
assert mask.shape == (1, 1, 20)
```

完整安装导出的模块名为 `cann_ops_nn`，选择性构建示例使用 `cann_ops_nn_custom`。
从旧接口迁移时需要重新编译 ACLNN/Torch 调用方，替换算子名和参数签名；
不保留手动容量参数或旧名称别名，输出三个 tensor 的语义保持一致。
