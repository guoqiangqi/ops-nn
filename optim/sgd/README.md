# SGD

## 产品支持情况

| 产品 | 是否支持 |
| :----------------------------------------- | :------: |
| <term>Ascend 950PR&950DT系列产品</term> | √ |
| <term>Atlas A3系列产品</term>| √ |
| <term>Atlas A2系列产品</term> | √ |
| <term>Atlas 200I/500 A2推理产品</term> | √ |
| <term>Atlas推理系列产品</term> | √ |
| <term>Atlas训练系列产品</term> | √ |

本仓库当前仅交付 Ascend 950PR&950DT（arch35）的实现与注册链路；表中其余产品的算子支持随上游
CANN 发行版提供，本仓不含对应实现与注册，能力以所用发行版为准。

## 功能说明

- 算子功能：按照带动量的随机梯度下降（Stochastic Gradient Descent，SGD）算法更新权重，
  并原地更新动量累积量和首步标记。
- 计算公式：

  记$d$为`dampening`、$wd$为`weight_decay`、$lr$为`learning_rate[0]`、
  $m$为`momentum[0]`。首先计算：

  $$
  grad =
  \begin{cases}
  gradient + parameters \times wd, & wd \neq 0 \\
  gradient, & wd = 0
  \end{cases}
  $$

  $$
  accum_t = accum \times m + grad
  $$

  当$d \neq 0$时：

  $$
  accum_t = accum_t - grad \times (1 - stat) \times d
  $$

  权重更新为：

  $$
  parameters_{out} =
  \begin{cases}
  parameters - (grad + accum_t \times m) \times lr, & nesterov = true \\
  parameters - accum_t \times lr, & nesterov = false
  \end{cases}
  $$

  当$m \neq 0$时，将`accum`更新为`accum_t`并将`stat`更新为0；当$m=0$时，
  `accum`和`stat`保持输入值。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| --- | --- | --- | --- | --- |
| parameters | 输入 | 待更新的权重，必须为可写Tensor。 | FLOAT、FLOAT16、BFLOAT16 | NC1HWC0、NDC1HWC0、ND、FRACTAL_Z、FRACTAL_Z_3D |
| gradient | 输入 | 梯度，shape、数据类型和数据格式与`parameters`一致。 | FLOAT、FLOAT16、BFLOAT16 | NC1HWC0、NDC1HWC0、ND、FRACTAL_Z、FRACTAL_Z_3D |
| learning_rate | 输入 | 学习率，元素个数必须为1，数据类型与`parameters`一致。 | FLOAT、FLOAT16、BFLOAT16 | ND |
| accum | 输入 | 动量累积量，必须为可写Tensor；shape、数据类型和数据格式与`parameters`一致。 | FLOAT、FLOAT16、BFLOAT16 | NC1HWC0、NDC1HWC0、ND、FRACTAL_Z、FRACTAL_Z_3D |
| momentum | 输入 | 动量因子，元素个数必须为1，数据类型与`parameters`一致。 | FLOAT、FLOAT16、BFLOAT16 | ND |
| stat | 输入 | 逐元素首步标记，取值1表示不施加阻尼；必须为可写Tensor，shape、数据类型和数据格式与`parameters`一致。 | FLOAT、FLOAT16、BFLOAT16 | NC1HWC0、NDC1HWC0、ND、FRACTAL_Z、FRACTAL_Z_3D |
| parameters | 输出 | 更新后的权重，shape、数据类型和数据格式与输入`parameters`保持一致。 | FLOAT、FLOAT16、BFLOAT16 | NC1HWC0、NDC1HWC0、ND、FRACTAL_Z、FRACTAL_Z_3D |
| dampening | 可选属性 | 动量阻尼系数，默认值为0.0；当`nesterov=true`时必须为0。 | FLOAT | - |
| weight_decay | 可选属性 | 权重衰减系数，默认值为0.0，取值必须大于或等于0。 | FLOAT | - |
| nesterov | 可选属性 | 是否启用Nesterov动量，默认值为false。 | BOOL | - |

### 产品差异说明

| 产品 | 数据类型 | 静态shape格式 | 动态shape格式 | shape/rank及空Tensor限制 |
| --- | --- | --- | --- | --- |
| <term>Ascend 950PR&950DT系列产品</term> | 各输入、输出支持FLOAT、FLOAT16、BFLOAT16 | 各输入、输出均为ND | 支持动态shape和动态rank，各输入、输出均为ND | `parameters`的rank为1～8，不支持空Tensor |
| <term>Atlas A3系列产品</term><br><term>Atlas A2系列产品</term> | 各输入、输出支持FLOAT、FLOAT16、BFLOAT16 | `parameters`、`gradient`、`accum`、`stat`及输出支持NC1HWC0、NDC1HWC0、ND、FRACTAL_Z、FRACTAL_Z_3D；`learning_rate`和`momentum`为ND | 不支持 | `parameters`的rank为1～8，不支持空Tensor |
| <term>Atlas 200I/500 A2推理产品</term><br><term>Atlas推理系列产品</term><br><term>Atlas训练系列产品</term> | 各输入、输出支持FLOAT、FLOAT16 | `parameters`、`gradient`、`accum`、`stat`及输出支持NC1HWC0、NDC1HWC0、ND、FRACTAL_Z、FRACTAL_Z_3D；`learning_rate`和`momentum`为ND | 不支持 | `parameters`的rank为1～8，不支持空Tensor |

## 约束说明

- 图上仅声明一个`parameters`输出；`accum`和`stat`通过自身输入内存原地回写，不属于图输出。
  调用方必须将`parameters`、`accum`和`stat`三个输入作为可写Tensor。
- `parameters`的更新值写入图输出；图输出与输入`parameters`是否共享内存由图引擎的输出内存
  分配决定，调用方应以图输出为准，不应假设输入`parameters`缓冲一定被原地刷新。

## 调用说明

本算子不提供aclnn单算子接口，通过图引擎（Graph Engine，GE）图模式调用。

| 调用方式 | 样例代码 | 说明 |
| --- | --- | --- |
| GE图模式 | [test_geir_sgd.cpp](examples/test_geir_sgd.cpp) | 通过[SGD算子IR](op_graph/sgd_proto.h)构图并调用算子。 |

### 样例构建与运行

1. 环境准备：安装CANN-toolkit，并完成本算子包的编译与`.run`包正式安装。样例依赖的GE图构建
   头文件与库（`graph.h`、`ge_api.h`、`ge_ir_build.h`等）来自CANN-toolkit，由仓级构建脚本
   `build.sh`自动接入，无需手工配置。
2. 编译并执行样例（在仓库根目录执行）：

   ```bash
   bash build.sh --run_example sgd graph
   ```

   可执行文件输出在构建目录下；`--example_name`等参数见`bash build.sh --help`中run_example说明。
3. 分支选择：样例默认`momentum=0.9`，走`accum`/`stat`回写分支；对可执行文件追加参数`0`
   （如`./test_geir_sgd 0`）走掩码分支，`accum`/`stat`逐位保持输入原值。GEInitialize每进程
   仅能调用一次，两个分支须分两次独立运行。
