# Issue: TTK 验证被内置 DSL 算子抢占阻塞（INNER_NULLPTR）

## 状态
- 代码改动: ✅ 完成（kernel 去 ±88 钳位，golden 未改）
- 编译: ✅ 通过（fp32/fp16/bf16 三核二进制）
- TTK 上板: ❌ BLOCKED（dispatch 无法落到自定义 kernel）

## 根因
- aclnnSoftMarginLossBackward 调度到内置 op_proto `soft_margin_loss_grad.cc:79 SoftMarginLossGradParse`，
  报 `compile_info->dsl_compile_info is nullptr!` → 561103 / INNER_NULLPTR。
- 内置 ops-info 已含 `SoftMarginLossGrad`（DSL 算子）；自定义 AscendC kernel 的 kernel json `compileInfo={}`，
  内置 DSL TilingParse 拿不到 dsl_compile_info 而失败。
- 自定义 vendor 仅注册 `InferShape4SoftMarginLossGrad`，未注册 `TilingPrepareForSoftMarginLossGrad` 到 op_proto，
  无法覆盖内置 proto Parse；ThresholdGradV2D 因内置不存在同名算子故可用。
- 任务开始前原可用 vendor `soft_margin_loss_grad_custom` 已被删，无法用 `--ops` 单算子构建完整复刻覆盖。

## 已确认环境坑
- 工具链 asc_opc/opc.py 在 `LD_LIBRARY_PATH` 含 `/opt/buildtools/python-3.12.9/lib` 时 import 段 segfault；
  构建前需从 LD_LIBRARY_PATH 剔除该路径，否则 kernel 编译静默失败、bin 为空。

## 下一步建议
- 用完整 ops-nn opgraph 构建复刻原 vendor 使其 proto 覆盖内置；或确认 383-pass 时原始安装方式。
