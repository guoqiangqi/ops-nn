# 检视意见核查结论 01：DynamicRankSupportFlag(true) 与 ascend350/ascend950 配置一致性

- 来源：op-interface-review，[P3][待确认]
- 对象：`norm/in_training_reduce_grad`（PR：ascend350 平台适配，commit `1b1eca2a1`）

## 评审意见原文

> 新增 ascend350 直接复用同一 aicoreConfig，其中 DynamicRankSupportFlag(true) 与本次 InferShape 硬性只允许 rank=4（非4D 直接 GRAPH_FAILED）并存，作为 fixed-rank 算子建议确认该 flag 是否应为 false，并核对 ascend350 与 ascend950 在 arch35 下配置一致。

## 核查结论

**部分接纳：flag 保持 true（评审前提不成立）；"配置一致"核查发现一处真实不对称（binary config 目录仅 ascend350），建议对齐。**

### 1. flag 不应改为 false——InferShape 并非"硬性只允许 rank=4"

| 证据 | 位置 |
|---|---|
| unknown rank 显式透传返回 SUCCESS，rank=4 拒绝只作用于**已知 rank** | `op_host/in_training_reduce_grad_infershape.cpp:122-125`（透传）、`:127`（已知 rank 校验） |
| 专门 UT 见证透传分支与已知非 4D 拒绝 | `tests/ut/op_host/test_in_training_reduce_grad_infershape.cpp:67 infershape_unknown_rank_propagate`、`:102 infershape_reject_rank_not_4` |
| 二进制配置与 flag 配套：所有张量 `shape:[-2]`（未知 rank）；安装后 kernel config 同为 `-2`/`FormatAgnostic` | `op_host/config/ascend350/in_training_reduce_grad_binary.json`；实际安装 `.../kernel/config/ascend950/in_training_reduce_grad.json` |
| 惯例：`norm/` 127/128 个算子为 true（唯一 false 为 `in_training_update_v2`）；CANN 内置 277/278 为 true；flag 仅影响 opc 侧 `is_support_dynamic_rank`，不放宽运行期 rank 校验 | 仓内 grep；`opc_tool/op_info_store.py:220-227` |

若把 flag 置 false，将与透传分支、UT、`-2` 二进制注册三方矛盾。若产品确要收口为 fixed-rank，正确做法是**同时**删除透传分支、该 UT 与 `-2` 注册——属范围决策，非本 PR 缺陷。

### 2. ascend350 与 ascend950 配置一致性

- **AICore 配置：一致，正确。** `op_host/in_training_reduce_grad_def.cpp:74-78` 复用同一 `OpAICoreConfig`；两 soc 同为 dav_3510、共享 arch35 kernel/tiling（`cmake/func.cmake:1014` 明确）；与 `batch_norm_def.cpp:159-161`、`add_layer_norm_def.cpp:216-219` 做法相同。
- **发现的真实不对称（本条的可执行项）：** `op_host/config/` 下仅有 `ascend350/`、无 `ascend950/`——是 `norm/` 40 个含 ascend350 目录算子中唯一缺失 950 侧的。`cmake/func.cmake:1038` 按 `${ASCEND_COMPUTE_UNIT}` 查找该文件，`scripts/kernel/binary_script/*` 消费其 `op_list`/`bin_filename`，故两平台二进制打包路径行为不同（op_type 两边均解析为 `INTrainingReduceGrad`，编译本身不受影响）。

## 功能影响

**无。** flag=true 与实现、UT、二进制注册自洽；不改不影响任何运行行为。

## 处置建议

1. 不改 flag；在 def.cpp 该 flag 旁补一行注释说明语义（4D 为运行期约束，编译期允许 unknown rank 透传，附 UT 名），避免再次被当作矛盾提出。
2. 补 `config/ascend950/` 同内容 binary json 对齐两平台（或注明 ascend350 独有的原因）。
3. 可选跟进：def.cpp 未声明 `UnknownShapeFormat`（同仓 90 个 `DynamicShapeSupportFlag(true)` 算子中 87 个有）；动态 rank 目前仅 Host UT，无板级/GEIR 用例，建议补一条 unknown-rank 图用例。
