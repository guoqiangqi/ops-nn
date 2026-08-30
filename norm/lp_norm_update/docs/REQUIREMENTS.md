# LpNormUpdate 需求文档

本文件与转测交付件 `changwei_deliverables/LpNormUpdate/01_requirement.md` 使用同一需求真值。

## 需求背景

补齐 Ascend 950 上 `LpNormReduce -> LpNormUpdate` 旧 GEIR 链的后半段。只提供 GE 图通路，
不新增同名 aclnn。

## 运行环境与接口

- 芯片：Ascend950PR、Ascend950DT；架构 DAV_3510 / arch35。
- 输入 `x`、输出 `y`：FLOAT16、FLOAT、BFLOAT16，ND，shape/dtype 相同。
- 属性：`p:Int=2`、`epsilon:Float=1e-12`。
- 支持 dynamic shape/rank、rank-0 和空 Tensor。

## 数学语义

`p=0/1/INT32_MAX/INT32_MIN` 时根步骤为恒等，`p=2` 为 sqrt，其他有限 `p>=3` 为
`x ** (1/p)`，最后统一执行 `max(result, epsilon_eff)`。拒绝其他有限负 `p` 和负 epsilon。
FLOAT16 的小非零 epsilon 提升到 `1e-7`，FLOAT/BFLOAT16 原值使用。

## 完整旧链约束

Host按int64读取`p`，保留sentinel和`p=0`历史路径；补齐BF16 OpDef、tiling、kernel、
binary、golden 和测试。新图迁移到 `LpNormUpdateV2`。
