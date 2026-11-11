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

- 本期仅支持`block_x=1, block_y=128, union_size=8, mask_type=1, layout_sparse_pattern=4, is_input_idx_sorted=True, residual_block_mode=0`，默认值即该集合，其他组合拒绝。
- cuQ有传时用于前缀存储定位；省略时seqUsedQ/KV均必传，按B个等容量槽位寻址。实际长度优先seqUsed，max数值忽略，不能代替缺失的实际长度。
- 低层G字段统一为`totalqUnionNum / totalq_union_num`，不保留旧关键字别名；属性序号和分组公式不变。
- 公开接口无手动容量参数；输入有效前缀需非降序，padding不参与。

输出容量自动推导，不提供手动容量参数：

```text
G = sum_b ceil(effectiveQLen[b] / union_size)
Lmax = max(1, max_b ceil(effectiveKvLen[b] / block_y))
U = min(union_size * (K + residual_block_mode), Lmax)
```

右下对齐 causal 边界为 `V = effectiveKvLen - effectiveQLen + qLocal + 1`。
本期不自动补尾；显式选择的末块仍受KV有效长度与causal共同屏蔽。

完整契约见 [输入契约](docs/qwen_input_contract.md)，接口见
[ACLNN](docs/aclnnUnionSparseGen.md) 和 [PyTorch](docs/torchapi_union_sparse_gen.md)。

## 接入

适配层须按模型的选择语义准备有序显式列表；不在Union中增加Step/Qwen分支。
原始Qwen Y4无序TopK及隐式尾部不属于本期子集，不能直接接入。下游GBSA的mask_mode=3
与本算子mask_type=1职责不同；本轮只验证前处理，不新增attention端到端结论。

## 构建与验证

[设计主文](docs/design.md) 从完整例子讲清数据流、A2/A5算法选择和并行组织；
[实现核对附录](docs/design_implementation.md) 保留精确公式、资源布局、地址生命周期和同步闭环。
[模型接入与编译调用指南](docs/model_integration_and_build.md) 覆盖Step/Qwen适配、构建安装、
Python/ACLNN调用、A5 GBSA对接及自检。
[构建、安装和调用](docs/build_install_and_call.md) 提供独立包与 wheel 的命令。
[实现与资源分发](docs/architecture.md) 说明保留的优化手段及边界。

本轮长度与接口整改见[逐项实施清单](docs/review/M01_M05_implementation_checklist.md)及
[M01～M05验证报告](docs/interface_contract_m01_m05_validation.md)。cuQ条件可选、max忽略及整数mask_type
已贯通A2/A5；M06规格收口、默认值和G更名见[本轮清单与验证](docs/m06_validation.md)。调用方及安装包须同步重编译。
此前486项组合回归、50规格和200项ATK属于旧接口历史证据，
不能替代本轮新接口验收，详见[历史验证结果与限制](docs/validation.md)。A3没有新增实机结论。
