# F-10 R shape/Reshape 描述构图探针

## 目的

仅验证 DIFF-D-008 中两项可能的新框架构图限制：

1. Reshape shape 输入的 TensorDesc 含动态维时，R 单输出和双输出目标图能否构造；
2. Reshape output 描述不可用时，不保留 Reshape 旁路的 R 单输出目标图能否构造。

shape dtype 和 Const 来源不由本探针决定：dtype 按 Reshape IR 合法类型判断；Const 来源按旧 Pass
权重候选数量判断。

## 隔离边界

- 不调用生产 BiasAdd-Conv Pass；
- 不进入生产插件、正式 UT、CMake 或 Pass 注册；
- 构建产物仅写入 `/tmp`；
- 结果只能用于 DIFF-D-008，不推导其他动态描述或 R 拓扑也应放行。

## 判定

程序分别输出 source、R single replacement 和 R double replacement 的构造结果。只有对应目标图
实际构造成功，才能说明当前统一静态/输出描述拒绝不是该目标结构的必要条件。

## 2026-07-30 实测结果

```text
dynamicShapeSource=true, dynamicShapeSingle=true, dynamicShapeDouble=true,
missingReshapeOutputSource=true, missingReshapeOutputSingle=true
```

动态 shape 输入的 R single/double 目标图均可构造并通过 `InferShape`；缺少 Reshape
output 描述时，R single 目标图仍可构造。R double 仍需可恢复的 Reshape output 描述，
因为该旁路是目标图的一部分。
