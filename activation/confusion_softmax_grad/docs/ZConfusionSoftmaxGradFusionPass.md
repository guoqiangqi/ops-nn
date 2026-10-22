# ZConfusionSoftmaxGradFusionPass

## 融合模式

该融合规则将Mul、ReduceSum、Sub三个小算子组合识别并融合为ConfusionSoftmaxGrad算子，用于加速softmax梯度计算（交叉熵损失反向传播）。

- 场景一：基础场景，grad与x作为共享输入。

  ```
  grad[2,3,4] ──┬── Mul(grad,x) → ReduceSum(axis=-1, keep_dims) → Sub(grad, sum) → y
                └──────────────────────────────────────────────────┘
  ```

  **融合为**

  ```
  grad[2,3,4], x[2,3,4] → ConfusionSoftmaxGrad(grad, x) → y[2,3,4]
  ```

计算公式：`y = grad - sum(grad · x, axis=-1, keep_dims=true)`

## 使用约束

- grad与x的shape必须完全相同，且均不能包含动态shape（-1）。
- `axes`必须是ReduceSum的常量输入（非常量则不融合），且axis必须在最后一维。支持INT32和INT64。
- `keep_dims`必须为true。
- 输入数据类型仅支持FLOAT16、FLOAT、BFLOAT16。
- 输入最后一维不能超过30000（超过时kernel需要使用workspace且无法开启多核）。
- Mul的第一个输入和Sub的第一个输入必须来自同一个节点（共享输入约束）。
- 被替换的Sub节点的出度必须为1。
- Mul和ReduceSum的出度必须为1（由Pattern框架拓扑隐式保证）。
- 平台必须为regbase架构（NpuArch ∈ {3510, 5102}）。
- 输入不能为标量（dim_num > 0）。

## 融合后处理

- 融合节点的输出desc沿用原Sub节点的输出desc（dtype、format、shape）。
- 融合节点的shape/dtype推导使用`GeUtils::InferShape`（8.5.0接口）。

## 生效阶段

`kAfterBuiltinFusionPass`

## 支持的型号

<!-- npu="950" id1 -->
Ascend 950PR&950DT系列产品
<!-- end id1 -->
<!-- npu="950" id2 -->
Ascend 950系列MC62CM12A
<!-- end id2 -->
