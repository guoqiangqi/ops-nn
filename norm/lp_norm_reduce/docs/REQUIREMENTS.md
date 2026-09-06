# LpNormReduce需求文档

本文件与转测交付件`changwei_deliverables/LpNormReduce/01_requirement.md`使用同一需求真值。
完整六节需求、A2证据和Ascend 950增量范围以该交付件为准；本目录保留供`spec.yaml`和
设计工具读取的摘要。

## 需求背景

主动兼容Ascend 950上仍可能固化的旧`LpNormReduce` GEIR节点，并补齐
`LpNormReduce -> LpNormUpdate`旧链。完整链使用目标CANN随包提供、与旧ABI匹配的
`LpNormUpdate`，本任务不修改该算子。只提供GE图通路，不新增同名aclnn。

## 运行环境

- 芯片：Ascend950PR、Ascend950DT。
- 架构：DAV_3510 / arch35。
- 输入输出格式：ND。
- 动态能力：dynamic shape、dynamic rank、rank-0。

## 接口与支持面

- 输入`x`：FLOAT16、FLOAT、BFLOAT16。
- 输出`y`：与`x`同dtype；shape由`axes`和`keepdim`推导。全轴归约且
  `keepdim=false`时InferShape产出rank-0，执行期兼容旧GEIR/Kernel直调以 `[1]`
  物化同一个标量。
- 属性：`p:Int=2`、`axes:ListInt={}`、`keepdim:Bool=false`、
  `epsilon:Float=1e-12`。
- `p`：`INT32_MAX/MIN`分别为 `+inf/-inf` sentinel；除此以外支持全部非负
  `ge::Int`，拒绝有限负值。
- `axes`：空表示全轴，支持负轴和重复轴去重，越界拒绝。
- `epsilon`：Reduce中数值no-op，由Update消费。
- 当前旧链`LpNormUpdate`只支持FLOAT16/FLOAT；BFLOAT16只属于`LpNormReduce`单节点能力。

## 数学与边界

`p=0`输出非零计数，`p=1`输出绝对值和，其他有限`p>=2`输出整数幂和，两个无穷sentinel
分别输出绝对值最大/最小；所有分支均为reduce-only。有限`p`的空归约域输出0；无穷
sentinel的空归约域拒绝；非归约零维导致的空输出允许。归约轴长度为1的结果按dtype容差验收。

## 完整旧链

完整旧链复用目标CANN随包提供的旧ABI `LpNormUpdate`，本次交付不修改该算子；链路
dtype限定为FLOAT16/FLOAT。新拆分图迁移到`LpNormReduceV2 + LpNormUpdateV2`，完整
单算子norm使用`LpNormV2`。

## 精度与约束

`p=0`是离散计数，回落到输出dtype后通过独立`binary_equal`用例集检查精确相等；其他数值
分支的FLOAT16/FLOAT/BFLOAT16验收容差来自`ops-precision-standard`。有限整数指数必须按完整
64位值执行，不能静默转成float；数值本身仍允许按目标dtype正常舍入或溢出。不新增一般
浮点分支的NaN/Inf传播和bitwise确定性承诺。
