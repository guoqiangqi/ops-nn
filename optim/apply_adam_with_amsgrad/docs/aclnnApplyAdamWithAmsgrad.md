# aclnnApplyAdamWithAmsgrad

[查看源码](https://gitcode.com/cann/ops-nn/tree/master/optim/apply_adam_with_amsgrad)

## 产品支持情况

| 产品 | 是否支持 |
|:--|:--:|
| <term>Ascend 950PR/Ascend 950DT</term> | 不涉及 |

## 功能说明

ApplyAdamWithAmsgrad 实现 Adam AMSGrad 变体单步参数更新。该算子维护二阶矩历史最大值 `vhat`，以 `max(v, vhat)` 替代当前二阶矩参与权重更新；`var` 作为显式输出，`m`、`v`、`vhat` 通过 inplace 语义写回输入内存。

当前交付的算子实现范围为 GEIR 图模式，算子 CMake 使用 `ACLNNTYPE aclnn_exclude`，未提供 `aclnnApplyAdamWithAmsgradGetWorkspaceSize` / `aclnnApplyAdamWithAmsgrad` 单算子 API 源码或导出符号。因此本文件作为资料占位说明 aclnn 通路不涉及，实际调用方式见算子 `README.md` 的 GEIR 图模式样例。

## 函数原型

不涉及。

## 参数说明

不涉及。GEIR 原型和参数约束见 `../README.md`。

## 约束说明

- 当前不提供 aclnn 单算子接口。
- 当前支持 GEIR 图模式，产品范围为 Ascend 950PR/Ascend 950DT。

## 调用说明

不涉及。请使用 `examples/arch35/test_geir_apply_adam_with_amsgrad.cpp` 中的 GEIR 图模式调用样例。
