# LpNormReduce 需求文档

本文件与转测交付件 `changwei_deliverables/LpNormReduce/01_requirement.md` 使用同一需求真值。
完整六节需求、A2 证据和 Ascend 950 增量范围以该交付件为准；本目录保留供 `spec.yaml` 和
设计工具读取的摘要。

## 需求背景

主动兼容 Ascend 950 上仍可能固化的旧 `LpNormReduce` GEIR 节点，并补齐
`LpNormReduce -> LpNormUpdate` 旧链。只提供 GE 图通路，不新增同名 aclnn。

## 运行环境

- 芯片：Ascend950PR、Ascend950DT。
- 架构：DAV_3510 / arch35。
- 输入输出格式：ND。
- 动态能力：dynamic shape、dynamic rank、rank-0。

## 接口与支持面

- 输入 `x`：FLOAT16、FLOAT、BFLOAT16。
- 输出 `y`：与 `x` 同 dtype；shape 由 `axes` 和 `keepdim` 推导。全轴归约且
  `keepdim=false` 时 InferShape 产出 rank-0，执行期兼容旧 GEIR/Kernel 直调以 `[1]`
  物化同一个标量。
- 属性：`p:Int=2`、`axes:ListInt={}`、`keepdim:Bool=false`、
  `epsilon:Float=1e-12`。
- `p`：`INT32_MAX/MIN` 分别为 `+inf/-inf` sentinel；除此以外支持全部非负
  `ge::Int`，拒绝有限负值。
- `axes`：空表示全轴，支持负轴和重复轴去重，越界拒绝。
- `epsilon`：Reduce中数值no-op，由Update消费。

## 数学与边界

`p=0` 输出非零计数，`p=1` 输出绝对值和，其他有限 `p>=2` 输出整数幂和，两个无穷 sentinel
分别输出绝对值最大/最小；所有分支均为 reduce-only。有限 `p` 的空归约域输出 0；无穷
sentinel 的空归约域拒绝；非归约零维导致的空输出允许。归约轴长度为 1 的结果按 dtype 容差验收。

## 完整旧链

配套 `LpNormUpdate` 在 Ascend 950 补齐 BF16。新拆分图迁移到
`LpNormReduceV2 + LpNormUpdateV2`，完整单算子 norm 使用 `LpNormV2`。

## 精度与约束

`p=0` 是离散计数，回落到输出 dtype 后通过独立 `binary_equal` 用例集检查精确相等；其他数值
分支的 FLOAT16/FLOAT/BFLOAT16 验收容差来自 `ops-precision-standard`。有限整数指数必须按完整
64 位值执行，不能静默转成 float；数值本身仍允许按目标 dtype 正常舍入或溢出。不新增一般
浮点分支的 NaN/Inf 传播和 bitwise 确定性承诺。
