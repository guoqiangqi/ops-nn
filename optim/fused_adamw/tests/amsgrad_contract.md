# AMSGrad / TensorList 合同回归（准备中）

本测试补充 [#12306](https://gitcode.com/cann/ops-nn/merge_requests/12306)，
关联 FusedAdamw 空 Tensor / 可选列表讨论 #7887、#7882；不改动生产 API、tiling 或 kernel。

- `amsgrad=false` 时未使用的 `maxExpAvgSqsRef` 可以缺省或为空列表；
  `amsgrad=true` 时应提供与参数列表对应的有效状态。
- params、grads、expAvgs、expAvgSqs、stateSteps 必需列表不能为空，数量须一致。
  空列表、空 Tensor 和空指针分别构造，不把三者混同。
- 只有每个 stateSteps Tensor 要求恰含一个元素；有效对照保留多元素优化器状态、
  FLOAT32/INT64 step 和两个参数列表，防止把状态错误地限制为标量。
- phase-one 测试只调用 GetWorkspaceSize，不执行更新 kernel，不证明数值正确性。

## 运行

在具备原生 CANN SDK 和 UT 依赖的 Linux 环境从仓库根目录执行：

```sh
bash build.sh --opapi -u --ops=fused_adamw --soc=ascend910b -j4
```

检查 `UT_Test_opapi` 日志中 `L2FusedAdamwAmsgradContractTest.*` 的 13 个唯一 GTest。
CMake 现有 op_api 测试目录自动收集新文件。重复日志行不能算作不同测试。

## 当前边界

本补充已由纯测试改为「测试 + host 侧校验修复」：`optim/fused_adamw/op_api/aclnn_fused_adamw.cpp`
补齐了四条此前只有资料要求、实现未落实的契约，测试即这些契约的可执行形式：

| 契约 | 修复前 | 现在 |
| --- | --- | --- |
| `amsgrad=false` 时空的 `maxExpAvgSqsRef` 列表 | 计数校验判为数量不符，返回 `ACLNN_ERR_PARAM_INVALID` | 视为未使用，正常返回 `ACLNN_SUCCESS` |
| `amsgrad=true` 时空的 `maxExpAvgSqsRef` 列表 | 通过计数校验后在下发阶段失败 | 与空指针一样在 host 侧拒绝 |
| 必需列表中元素张量为空（含 `{0}` 形状） | 无校验，空状态被接受 | `CheckNotEmptyTensors` 统一拒绝 |
| `maxExpAvgSqsRef` 的 shape 与 `paramsRef` 不一致 | 只记录日志、继续执行 | 返回 `ACLNN_ERR_PARAM_INVALID`（补上缺失的 `return false`） |
| `stateSteps` 每个 Tensor 须恰含一个元素 | 无校验 | `CheckStateStepsShape` 按资料约束拒绝多元素 step |

改动仅落在 op_api 的 host 侧参数校验，不涉及 tiling、kernel、graph infer 或下发内容，
因此不影响合法输入的执行结果；非法输入现在在 host 侧被拒绝，不再进入下发路径。

验证状态（区分证据等级）：本地只有源码级检查（`clang-format 18.1.8 --style=file` 无差异、
人工核对每个用例的期望状态码与校验顺序），**没有**原生 SDK 构建、没有项目 CI 结果、没有 NPU 执行记录。
13 个用例的通过与否以 CI 的 `UT_Test_opapi` 为准。合入前仍需：原生 API/tiling CI 验证，
以及在支持的 NPU 上检查普通 AdamW 与 AMSGrad 的实际参数/动量更新、并确认非法输入不下发；
该数值验证尚未执行。
