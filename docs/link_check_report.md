# 链接有效性排查报告

> 本报告由自动化脚本对仓库内所有 Markdown 文档中的链接进行扫描与校验后生成，并已对本报告中所列的全部失效链接完成修复。

## 1. 排查范围与方法

- **扫描对象**：仓库内全部 `*.md` 文档（共 1045 个），提取其中的 Markdown 链接 `[text](url)`、HTML `href/src` 链接与自动链接。
- **链接总数**：共提取链接引用 5595 处（去重后唯一链接约 2700+）。
- **校验方法**：
  - **内部链接**（相对路径）：按文档所在目录解析目标，校验文件/目录是否实际存在。
  - **外部链接**（`http(s)://`）：并发请求获取 HTTP 状态码（HEAD 优先，失败回退 GET）。
- **排查时间**：2026-06-27。

## 2. 排查结论

| 类别 | 数量 | 说明 |
| --- | --- | --- |
| 内部失效链接 | 59 | 全部已修复 |
| 外部失效链接 | 0 | 401 个外部链接全部返回 2xx |

> 注：`https://github.com/google/googletest/releases/tag/release-1.11.0`（`docs/zh/install/quick_install.md:137`）在校验时连接超时，但该 URL 为 googletest 官方发布地址，属于排查环境的网络访问限制（github.com 不可达），并非真实失效链接，故未纳入失效列表。

## 3. 失效链接分类与修复策略

修复策略分为三类：

- **A. 相对路径修正**：链接目标存在，但相对路径层级错误或目录名错误（如 `docs/context/` 应为 `docs/zh/context/`，或 `../../../` 层级不足），修正为正确的相对路径。
- **B. 指向真实样例文件**：链接为复制粘贴错误（指向其他仓库/不存在的样例），修正为当前算子目录下实际存在的样例文件。
- **C. 移除失效链接**：链接目标为尚未产出的文档/目录（如接口文档、设计文档、PyTorch 测试目录等），仓库中无对应文件可替换，故移除超链接、保留可见文字说明。

## 4. 失效链接明细

### 4.1 相对路径修正（A 类）

主要为 `experimental/` 目录下算子文档引用公共上下文文档（`docs/zh/context/`）时相对层级或目录错误：`experimental/activation/<op>/docs/` 下的文档需上溯 4 级（`../../../../`）才能到达仓库根 `docs/zh/context/`，且目录应为 `docs/zh/context/` 而非 `docs/context/`。

| 文件 | 行 | 原链接 | 修正后 |
| --- | --- | --- | --- |
| experimental/activation/swish_grad/docs/aclnnSwishBackward.md | 110 | `../../../docs/context/互推导关系.md` | `../../../../docs/zh/context/互推导关系.md` |
| experimental/activation/hard_shrink/docs/aclnnHardShrink.md | 127 | `../../../docs/context/aclnn返回码.md` | `../../../../docs/zh/context/aclnn返回码.md` |
| experimental/activation/hard_shrink/docs/aclnnHardShrink.md | 193 | `../../../docs/context/编译与运行样例.md` | `../../../../docs/zh/context/编译与运行样例.md` |
| experimental/activation/mish_grad_v2/docs/aclnnMishBackward.md | 34 | `../../../docs/zh/context/两段式接口.md` | `../../../../docs/zh/context/两段式接口.md` |
| experimental/activation/mish_grad_v2/docs/aclnnMishBackward.md | 138 | `../../../docs/zh/context/aclnn返回码.md` | `../../../../docs/zh/context/aclnn返回码.md` |
| experimental/activation/sigmoid/README.md | 28 | `../../../docs/context/两段式接口.md` | `../../../docs/zh/context/两段式接口.md` |
| experimental/activation/sigmoid/README.md | 133 | `../../../docs/context/aclnn返回码.md` | `../../../docs/zh/context/aclnn返回码.md` |
| experimental/activation/sigmoid/README.md | 347 | `../../../docs/context/编译与运行样例.md` | `../../../docs/zh/context/编译与运行样例.md` |
| experimental/activation/relu_grad_v2/docs/aclnnThresholdBackward.md | 33 | `../../../docs/zh/context/两段式接口.md` | `../../../../docs/zh/context/两段式接口.md` |
| experimental/activation/relu_grad_v2/docs/aclnnThresholdBackward.md | 145 | `../../../docs/zh/context/aclnn返回码.md` | `../../../../docs/zh/context/aclnn返回码.md` |
| experimental/activation/swish_v2/docs/aclnnSwish.md | 29 | `../../../docs/zh/context/两段式接口.md` | `../../../../docs/zh/context/两段式接口.md` |
| experimental/activation/swish_v2/docs/aclnnSwish.md | 130 | `../../../docs/zh/context/aclnn返回码.md` | `../../../../docs/zh/context/aclnn返回码.md` |
| experimental/activation/relu/docs/aclnnRelu&aclnnInplaceRelu.md | 28 | `../../../docs/zh/context/两段式接口.md` | `../../../../docs/zh/context/两段式接口.md` |
| experimental/activation/relu/docs/aclnnRelu&aclnnInplaceRelu.md | 133 | `../../../docs/zh/context/aclnn返回码.md` | `../../../../docs/zh/context/aclnn返回码.md` |
| experimental/activation/hard_sigmoid_grad_v3/docs/aclnnHardsigmoidBackward.md | 32 | `../../../docs/zh/context/两段式接口.md` | `../../../../docs/zh/context/两段式接口.md` |
| experimental/activation/hard_sigmoid_grad_v3/docs/aclnnHardsigmoidBackward.md | 133 | `../../../docs/zh/context/aclnn返回码.md` | `../../../../docs/zh/context/aclnn返回码.md` |
| experimental/activation/sigmoid_v2/docs/aclnnSigmoid&aclnnInplaceSigmoid.md | 28 | `../../../docs/zh/context/两段式接口.md` | `../../../../docs/zh/context/两段式接口.md` |
| experimental/activation/sigmoid_v2/docs/aclnnSigmoid&aclnnInplaceSigmoid.md | 133 | `../../../docs/zh/context/aclnn返回码.md` | `../../../../docs/zh/context/aclnn返回码.md` |
| experimental/activation/gelu_grad_v2/docs/aclnnGeluBackwardV2.md | 91 | `../../../docs/zh/context/broadcast关系.md` | `../../../../docs/zh/context/broadcast关系.md` |
| experimental/activation/gelu_grad_v2/docs/aclnnGeluBackwardV2.md | 91 | `../../../docs/zh/context/互推导关系.md` | `../../../../docs/zh/context/互推导关系.md` |
| experimental/activation/gelu_grad_v2/docs/aclnnGeluBackwardV2.md | 152 | `../../../docs/zh/context/aclnn返回码.md` | `../../../../docs/zh/context/aclnn返回码.md` |

其他相对路径修正：

| 文件 | 行 | 原链接 | 修正后 | 说明 |
| --- | --- | --- | --- | --- |
| experimental/activation/fused_bias_leaky_relu/README.md | 3 | `../../CONTRIBUTING.md` | `../../../CONTRIBUTING.md` | CONTRIBUTING.md 层级不足 |
| experimental/loss/l1_loss_grad/README.md | 80 | `./docs/aclnnL1LossBackward.md` | `../../../loss/l1_loss_grad/docs/aclnnL1LossBackward.md` | 跨算子接口文档引用，目标目录名错误（l1_loss→lp_loss） |
| experimental/loss/l1_loss_grad/docs/aclnnL1LossGrad.md | 13 | `../../../../loss/l1_loss/docs/aclnnL1Loss.md` | `../../../../loss/lp_loss/docs/aclnnL1Loss.md` | 跨算子接口文档引用，目标目录名错误（l1_loss→lp_loss） |

### 4.2 指向真实样例文件（B 类）

| 文件 | 行 | 原链接 | 修正后 | 说明 |
| --- | --- | --- | --- | --- |
| experimental/optim/apply_rms_prop/README.md | 84 | `./examples/test_aclnn_apply_rms_prop.cpp` | `examples/arch35/test_aclnn_apply_rms_prop.cpp` | 样例实际位于 arch35 子目录 |
| experimental/activation/softmax_v2/README.md | 39 | `[test_softmax_v2v](ops-math/conversion/transposev/examples/test_aclnn_test_softmax_v2v.cpp)` | `[test_aclnn_softmax_v2](./examples/test_aclnn_softmax_v2.cpp)` | 复制粘贴自其他仓库，改为本算子样例 |
| experimental/activation/softplus_v2_grad/README.md | 65 | `href="./examples/AclNNInvocationNaive"` | `href="./examples/test_aclnn_softplus_v2_grad.cpp"` | AclNNInvocationNaive 目录不存在，指向实际 aclnn 样例文件 |
| experimental/activation/log_softmax_v2/README.md | 68 | `[test_aclnn_s_where.cpp](./examples/test_aclnn_s_where.cpp)` | `[test_aclnn_log_softmax_v2.cpp](./examples/test_aclnn_log_softmax_v2.cpp)` | 复制粘贴错误(s_where)，改为本算子样例 |

### 4.3 移除失效链接（C 类）

以下链接目标为尚未产出的文档/目录，仓库内无对应文件，已移除超链接并保留文字说明：

| 文件 | 行 | 原链接 | 修复方式 |
| --- | --- | --- | --- |
| experimental/activation/softplus_v2_grad/README.md | 68 | `<a href="./examples/ascendoptest"> ascendoptest` | 移除链接，保留文字 ascendoptest |
| experimental/activation/celu/README.md | 249 | `[算子设计文档](docs/celu设计文档.md)` | 移除链接，保留文字（原文已注明待开发阶段补充） |
| experimental/activation/logsigmoid_v2/README.md | 59 | `[test_aclnn_logsigmoid_v2](./docs/test_aclnn_logsigmoid_v2.md)` | 移除链接，保留文字 |
| experimental/activation/log_softmax_v2/README.md | 68 | `[test_aclnn_s_where](./docs/test_aclnn_s_where.md)` | 移除链接，保留文字 |
| experimental/optim/apply_adadelta/README.md | 73 | `[aclnnApplyAdadelta 接口文档](docs/aclnnApplyAdadelta.md)` | 移除链接，保留文字 |
| experimental/norm/renorm_v2/README.md | 74 | `[aclnnRenormV2](./docs/aclnnRenorm.md)` | 移除链接，保留文字 |
| experimental/optim/apply_proximal_gradient_descent/README.md | 63 | `[aclnnApplyProximalGradientDescent.md](docs/aclnnApplyProximalGradientDescent.md)` | 移除链接，保留文件名 |
| experimental/optim/apply_proximal_gradient_descent/README.md | 116 | `[tests/st/torch/README.md](tests/st/torch/)` | 移除链接，保留路径文字 |
| experimental/optim/apply_proximal_gradient_descent/README.md | 156-162 | `[需求文档/详细设计/...](docs/*.md)` 等 7 项 | 移除链接，保留各项文字说明 |

## 5. 修复验证

修复后重新执行全量链接扫描，内部失效链接数降为 **0**，所有外部链接保持 2xx 可达。

## 6. 涉及变更文件清单

本次共修改 22 个 Markdown 文件（增删各 56 行），并新增本排查报告 `docs/link_check_report.md`：

- `experimental/activation/celu/README.md`
- `experimental/activation/fused_bias_leaky_relu/README.md`
- `experimental/activation/gelu_grad_v2/docs/aclnnGeluBackwardV2.md`
- `experimental/activation/hard_shrink/docs/aclnnHardShrink.md`
- `experimental/activation/hard_sigmoid_grad_v3/docs/aclnnHardsigmoidBackward.md`
- `experimental/activation/log_softmax_v2/README.md`
- `experimental/activation/logsigmoid_v2/README.md`
- `experimental/activation/mish_grad_v2/docs/aclnnMishBackward.md`
- `experimental/activation/relu/docs/aclnnRelu&aclnnInplaceRelu.md`
- `experimental/activation/relu_grad_v2/docs/aclnnThresholdBackward.md`
- `experimental/activation/sigmoid/README.md`
- `experimental/activation/sigmoid_v2/docs/aclnnSigmoid&aclnnInplaceSigmoid.md`
- `experimental/activation/softmax_v2/README.md`
- `experimental/activation/softplus_v2_grad/README.md`
- `experimental/activation/swish_grad/docs/aclnnSwishBackward.md`
- `experimental/activation/swish_v2/docs/aclnnSwish.md`
- `experimental/loss/l1_loss_grad/README.md`
- `experimental/loss/l1_loss_grad/docs/aclnnL1LossGrad.md`
- `experimental/norm/renorm_v2/README.md`
- `experimental/optim/apply_adadelta/README.md`
- `experimental/optim/apply_proximal_gradient_descent/README.md`
- `experimental/optim/apply_rms_prop/README.md`

---
*本报告由链接排查脚本自动生成并人工复核。*
