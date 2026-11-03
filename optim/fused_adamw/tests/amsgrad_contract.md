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

该补充保留为 draft。13 个用例尚未在原生 SDK/项目 CI 执行，也没有 NPU 执行记录。
本地仅编译并执行了实际 GTest 源码和抽取的 CheckParams，使用显式 Tensor/SDK 元数据 doubles；
这不是完整 API、graph infer/tiling 或真机检查。主干源码仍存在预期失败路径：
未使用的空 max 列表被拒绝、空数据状态没有统一拒绝、max 状态 shape 错误只记录日志，
以及 stateSteps 元素数校验缺失。#12306 负责 stateSteps 生产修复；其余行为须与作者/维护者协调。
不会通过跳过这些用例或放宽预期状态码来掩盖它们。

合入前需要：原生 API/tiling CI 验证、解决测试暴露的生产契约差异并确认必需状态范围。
对随后涉及可选输入下发或 kernel 的生产修复，还应在支持的 NPU 上检查普通 AdamW 和 AMSGrad
的实际参数/动量更新及非法输入不下发；目前该数值验证未执行。
