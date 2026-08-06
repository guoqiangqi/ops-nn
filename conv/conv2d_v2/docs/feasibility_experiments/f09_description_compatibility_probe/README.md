# F-09 描述不一致目标图构造探针

## 目的

验证 `Conv output0` 与 `Add/BiasAdd input0` 的 TensorDesc 不完全一致时：

1. 源图是否仍可构造；
2. 删除 Tail 后，是否可以仅使用原 Conv 输出描述构造带 bias 的目标 Conv。

探针不调用生产 BiasAdd-Conv Pass，不修改生产代码和正式 UT。

## 构图

```text
x/filter -> Conv2D -----------------> Add -> graph output
             output0 desc = NHWC     input0 desc = NCHW
bias -------------------------------> Add input1
```

目标图只保留：

```text
x/filter/bias -> Conv2D(has_bias=true) -> graph output
```

## 结果判定

- 退出码 `0`：源图可构造，描述确实不一致，目标 Conv 图也可构造；说明描述完全相等不是新框架构图必要条件。
- 退出码 `2`：源图装置无效，不能据此判断功能差异。
- 退出码 `3`：源图可构造但目标图不能构造，需作为框架阻塞继续处理。

## 2026-07-30 实测结果

在当前 CANN 9.0.0 环境执行 `build_and_run.sh`：

```text
sourceValid=true, replacementValid=true
```

结论：描述完全相等不是当前新框架构造该目标 Conv 的必要条件。该结论只用于处置
`DIFF-D-007`，不能推导其他描述检查或其他融合场景也应放行。

## 隔离边界

- 源码和脚本仅用于本探针，产物写入 `/tmp`。
- 不进入生产插件、正式 UT、CMake 或 Pass 注册。
- 探针结果不能扩大或缩小旧融合白名单；只用于判断当前描述相等检查是否属于框架必要条件。
