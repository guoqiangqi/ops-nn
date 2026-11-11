# UnionSparseGen

UnionSparseGen 将 sparse attention 的块并集、去重和逐 token query membership mask
生成融合在一个算子中。实现位于正式 `index/union_sparse_gen` 目录，包含 A2 SIMD 和
A5 SIMT 后端。算子不按模型名称或完整模型 shape 分发。

## 接口与语义

输入 `sparse_idx[H,T,K]` 和 `sparse_count[H,T]` 为 int32。每个请求内相邻的
`union_size` 个有效 query 组成一组，组不跨请求。只读取每行 count 指定的有效前缀，
输出块 ID 升序去重，保留每个块对应的 query membership。

| 输出 | shape | padding |
|---|---|---|
| `union_sparse_idx` | `[H,G,U]` | -1 |
| `union_sparse_count` | `[H,G]` | 0 |
| `exact_mask` | `[H,G,U*block_y]` | 0 |

`exact_mask` 的 bit i 表示组内第 i 个 query 对该 KV token 可见；bit31 是合法位，
因此 int32 mask 可以为负数。

- `block_x=1`，`block_y` 支持 4、8、16、128，`union_size` 支持 8、16、32。
- 本轮仅支持 `mask_type=1`、`layout_sparse_pattern=4`。
- `cu_sqlen_q`条件必传：前缀模式必传；省略时须有`seq_used_q/kv`，按T/B固定请求槽位寻址。seqUsed只决定有效长度。
- `cu_sqlen_kv` 可省略，此时必须提供 `seq_used_kv`，供 PA 场景使用。
- `max_q_seqlen/max_kv_seqlen` 在有实际长度tensor时数值被忽略，不能代替实际长度。
- `is_input_idx_sorted=True` 表示有效前缀已排序；False 时由算子处理无序输入。
- `residual_block_mode=0` 使用显式选择列表；1 为每个有效 query 自动补入缺失的
  causal 不完整尾块，不挤掉已选块。完整块是否出现仍由选择列表决定。

输出容量自动推导，不提供手动容量参数：

```text
G = sum_b ceil(effectiveQLen[b] / union_size)
Lmax = max(1, max_b ceil(effectiveKvLen[b] / block_y))
U = min(union_size * (K + residual_block_mode), Lmax)
```

右下对齐 causal 边界为 `V = effectiveKvLen - effectiveQLen + qLocal + 1`。
mode 1 仅在 `V>0` 且 `V%block_y!=0` 时补入块 `V//block_y`。

完整契约见 [输入契约](docs/qwen_input_contract.md)，接口见
[ACLNN](docs/aclnnUnionSparseGen.md) 和 [PyTorch](docs/torchapi_union_sparse_gen.md)。

## 接入

Step 保留调用方追加当前区域的行为，传 `sorted=True, residual=0`。
Qwen 传完整块 ID 部分及准确 count，使用 `block_y=4, sorted=False, residual=1`；
compact buffer 中尾部 token ID 不能当作块 ID 传入，分组使用原始请求边界。

A5 Union GBSA 使用同一份 union idx/count 生成 Metadata，并将 exact mask 作为
`attn_mask`，参数为 `mask_mode=3, residual_block_mode=0,
is_consistent_topk=False, softmax_precision=0`。该下游路径不能作为 A2 端到端验收。

## 构建与验证

[设计主文](docs/design.md) 从完整例子讲清数据流、A2/A5算法选择和并行组织；
[实现核对附录](docs/design_implementation.md) 保留精确公式、资源布局、地址生命周期和同步闭环。
[模型接入与编译调用指南](docs/model_integration_and_build.md) 覆盖Step/Qwen适配、构建安装、
Python/ACLNN调用、A5 GBSA对接及自检。
[构建、安装和调用](docs/build_install_and_call.md) 提供独立包与 wheel 的命令。
[实现与资源分发](docs/architecture.md) 说明保留的优化手段及边界。

本轮长度与接口整改见[逐项实施清单](docs/review/M01_M05_implementation_checklist.md)及
[M01～M05验证报告](docs/interface_contract_m01_m05_validation.md)。cuQ条件可选、max忽略及整数mask_type
已贯通A2/A5；调用方及安装包须同步重编译。M06规格收口、默认值和G更名暂缓。
此前486项组合回归、50规格和200项ATK属于旧接口历史证据，
不能替代本轮新接口验收，详见[历史验证结果与限制](docs/validation.md)。A3没有新增实机结论。
