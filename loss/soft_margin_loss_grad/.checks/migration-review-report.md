# SoftMarginLossGrad 迁移检视报告（experimental → built-in）

- 算子目录: `/workspace/cann_code_0624/ops-nn/loss/soft_margin_loss_grad`
- 平台: Ascend950 / arch35, CANN: `/workspace/Ascend`
- 检视范围: 仅检视，不修改。重点为迁移正确性（路径/命名/收敛/CMake/配置/头），兼带安全/API/精度抽检
- 对比基线: `operators/soft_margin_loss_grad`（experimental）

## 结论
迁移整体正确，无功能阻塞项。核心算子逻辑（kernel.h/tiling_data.h/infershape）与 experimental 字节级一致；def/tiling 仅差异化命名与 opFile.value 注入；L0 重构后语义等价。仅 1 个低风险阻塞项（op_graph 缺 CMakeLists 需确认）与若干建议项。

---

## ❌ 阻塞项

### B1 op_graph 缺少 CMakeLists.txt（需确认构建链）
- 文件: `op_graph/` 仅含 `soft_margin_loss_grad_proto.h` + `fusion_pass/.gitkeep`，无 `CMakeLists.txt`
- 证据: 同侧 `mse_loss_grad/op_graph`、`nll_loss_grad/op_graph` 均含 CMakeLists；`kl_div_loss_grad/op_graph` 同样无（参考实现）。proto 是否被编进 IR 取决于上层 add_modules_sources 是否自动收编 op_graph
- 修复建议: 确认根 `add_modules_sources` 是否自动纳入 op_graph proto；若需显式注册，补 `op_graph/CMakeLists.txt`（参考 mse_loss_grad）。若构建系统按目录约定自动收编（如 kl_div_loss_grad），可降级为通过。

---

## ⚠ 建议项

### W1 op_api/soft_margin_loss_grad.cpp:47 文件末尾缺换行
- `}  // namespace l0op` 无结尾 `\n`（diff 报 `\ No newline at end of file`），违反代码风格规范。建议补换行。

### W2 三个 op_api 文件 Copyright 头退回 2025
- `op_api/aclnn_soft_margin_loss_backward.{h,cpp}:2`、`op_api/soft_margin_loss_grad.cpp:2` 为 2025；root CMake/host/kernel/proto 为 2026。建议统一 2026。op_kernel_apt/tiling/def 头均正确。

### W3 op_api 注释“均方误差”表述错误
- `aclnn_soft_margin_loss_backward.h:23,52` 写“均方误差函数的反向传播”，本算子为 SoftMarginLoss，建议改为软间隔损失。

### W4 L0 dtype 列表仅 FLOAT/FLOAT16，OpDef/proto 含 BF16
- `op_api/aclnn_soft_margin_loss_backward.cpp:39-45` 910B 列表含 BF16，可走通；但 .h 注释及 910 列表无 BF16，与 def/proto（DT_FLOAT16/FLOAT/BF16）描述不完全一致。功能不受阻，建议文档对齐。

### W5 InferShape BroadcastDim 不校验冲突（infershape.cpp:23-27）
- a!=1 && b!=1 时直接取 a，冲突依赖 tiling CheckBroadcastShape 拦截。已在 tiling:187 兜底，建议保留注释说明，非阻塞。

---

## ✅ 迁移正确性逐项

1. kernel include 前缀 `arch35/`：`op_kernel/soft_margin_loss_grad_apt.cpp:20-21` 正确，文件名 _apt 与 opFile.value 一致。
2. tiling include 深度 `../../op_kernel/arch35/`：`tiling_arch35.cpp:23-24` 正确，与 kl_div_loss_grad 同款（相对路径合法）。
3. def 收敛：`def.cpp:53` opFile.value=soft_margin_loss_grad_apt；:54 AddConfig("ascend950")；aiCoreConfig 单配置收敛，正确。
4. 根 CMake：`CMakeLists.txt:13/15/16` SUPPORT_COMPUTE_UNIT=ascend950, SUPPORT_TILING_DIR=arch35, OPTYPE=soft_margin_loss_grad, ACLNNTYPE=aclnn_exclude，与全部 arch35 同侧算子一致。
5. proto.h Copyright/IR：2026 头，3 输入/1 输出/reduction 属性正确。
6. kernel.h/tiling_data.h/infershape.cpp 与 experimental 字节一致；L0 重构语义等价（OP_INPUT(self,target,gradOutput) 顺序保留）。
7. 安全/API/精度抽检：tiling 除零有保护(per_buf_elems<1兜底)、rank>8 拦截、空Tensor短路；kernel fp16/bf16 提升 fp32 + 数值稳定形 -y/(1+exp(xy)) 防上溢，CAST_RINT 回写，事件同步配对，未见红线问题。
