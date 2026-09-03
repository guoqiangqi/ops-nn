# Centralization

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Ascend 950PR/Ascend 950DT</term> | √ |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term> | √ |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> | √ |
| <term>Atlas 200I/500 A2 推理产品</term> | √ |
| <term>Atlas 推理系列产品</term> | × |
| <term>Atlas 训练系列产品</term> | √ |

## 功能说明

- 算子功能：计算输入张量在指定轴上的均值，并从输入对应元素中逐元素减去。
- 计算公式：

  $$
  y = x - mean(x, axes)
  $$

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| :--- | :--- | :--- | :--- | :--- |
| x | 输入 | 待中心化的张量。rank为1至8，运行期维度必须为具体非负整数。 | FLOAT、FLOAT16 | ND |
| axes | 属性 | 均值归约轴，LIST_INT，默认值为 `{-1}`。支持负轴；轴必须唯一且位于 `[-rank, rank)`。未设置或设置为空时使用最后一个轴。 | LIST_INT | - |
| y | 输出 | 与x的shape、dtype相同，shape由infer shape复制x得到。 | FLOAT、FLOAT16 | ND |

## 约束说明

- <term>Ascend 950PR/Ascend 950DT</term>：
  - 输入和输出必须具有相同的shape与dtype；归约轴必须唯一且位于有效范围内。
  - 支持动态shape/rank的建图期推导；运行期tiling需要已具体化的维度，不接受 `-1` 或 `-2`。
  - 每个运行期维度取值范围为 `[0, 2147483647]`；total elements、keep/reduce派生元素数和任务数均不超过 `2147483647`，超出范围返回 `GRAPH_FAILED`。
  - 支持空tensor。任意单轴为0、多轴同时为0、以及1D shape `(0,)`均按空进空出处理，输出保持与输入相同的shape和dtype。
  - arch35 kernel仅支持ND格式。
- 其他产品：
  - Atlas A2/A3/训练系列等非Ascend 950PR/Ascend 950DT产品以既有canndev/TBE基线为准。
- A2 op_info_cfg中 `axes` 为required；使用这些产品时请显式传入归约轴。
  - A2 TBE的基础支持格式为ND；在特定形状上会由select_format选择FRACTAL_Z或FRACTAL_NZ，例如4D NCHW/NHWC的CHW归约场景、2D的轴0/1归约场景。该格式选择不适用于 Ascend 950PR/Ascend 950DT 的arch35实现。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
| :--- | :--- | :--- |
| 图模式调用 | [test_geir_centralization](examples/test_geir_centralization.cpp) | 通过[算子IR](op_graph/centralization_proto.h)构图方式调用Centralization算子。 |

当前支持GE图模式和TensorFlow解析通路，不提供aclnn、PyTorch或ONNX专用接口。
