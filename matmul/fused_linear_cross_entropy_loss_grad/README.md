# FusedLinearCrossEntropyLossGrad

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term>                   |    √     |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>        |    √     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> |    √     |
| <term>Atlas 200I/500 A2推理产品</term>                   |    ×     |
| <term>Atlas 推理系列产品</term> |    ×     |
| <term>Atlas 训练系列产品</term> |    ×     |

## 功能说明

- 算子功能：本算子是词汇表并行场景下交叉熵损失计算模块中的一部分，解决超大规模词汇表下的显存和计算效率问题，当前部分为梯度计算实现，用于计算叶子节点`input`和`weight`的梯度。
  需要获得`aclnnFusedLinearOnlineMaxSum`、`aclnnFusedCrossEntropyLossWithMaxSum`的相关输出，以及`logits`相关的全局通信结果作为本接口输入。
- 计算公式：

&emsp;&emsp;高性能模式，softmaxOptional非nullptr：

$$
\text{softmax} \in \mathbb{R}^{BT \times V}
$$

$$
\text{arange\_1d} = [0, 1, \dots, BT-1] \in \mathbb{N}^{BT}
$$

$$
\text{softmax\_update} = \mathbf{1} - \text{target\_mask}.view(-1) \in \mathbb{R}^{BT}
$$

$$
\text{softmax}[\text{arange\_1d}, \text{masked\_target}] \leftarrow \text{softmax}[\text{arange\_1d}, \text{masked\_target}] - \text{softmax\_update}
$$

$$
\text{softmax} \leftarrow \text{softmax} \odot \text{grad}.unsqueeze(-1) \in \mathbb{R}^{BT \times V}
$$

$$
\text{grad\_input} = \text{softmax} \cdot \text{weight}^T \in \mathbb{R}^{BT \times H}
$$

$$
\text{grad\_weight} = \text{softmax}^T \cdot \text{input} \in \mathbb{R}^{V \times H}
$$

&emsp;&emsp;省显存模式，softmaxOptional为nullptr：

$$
\text{vocab\_parallel\_logits} = \text{input} \cdot \text{weight}^T \quad \in \mathbb{R}^{BT \times V}
$$

$$
\text{logits\_sub} = \text{vocab\_parallel\_logits} - \text{logits\_max}.unsqueeze(-1) \quad \in \mathbb{R}^{BT \times V}
$$

$$
\text{exp\_logits} = \exp(\text{logits\_sub}) \quad \in \mathbb{R}^{BT \times V}
$$

$$
\text{exp\_logits} \gets \frac{\text{exp\_logits}}{\text{sum\_exp\_logits}.unsqueeze(-1)} \quad \in \mathbb{R}^{BT \times V}
$$

$$
\text{grad\_logits} = \text{exp\_logits} \quad \in \mathbb{R}^{BT \times V}
$$

$$
\text{grad\_2d} = \text{grad\_logits}.view(-1, \text{partition\_vocab\_size}) \quad \in \mathbb{R}^{BT \times V}
$$

$$
\text{arange\_1d} = [0, 1, \dots, BT-1] \quad \in \mathbb{N}^{BT}
$$

$$
\text{softmax\_update} = 1 - \text{target\_mask}.view(-1) \quad \in \mathbb{R}^{BT}
$$

$$
\text{grad\_2d}[\text{arange\_1d}, \text{masked\_target\_1d}] \gets \text{grad\_2d}[\text{arange\_1d}, \text{masked\_target\_1d}] - \text{softmax\_update}
$$

$$
\text{grad\_logits} \gets \text{grad\_logits} \odot \text{grad}.unsqueeze(-1) \quad \in \mathbb{R}^{BT \times V}
$$

$$
\text{grad\_input} = \text{grad\_logits} \cdot \text{weight} \quad \in \mathbb{R}^{BT \times H}
$$

$$
\text{grad\_weight} = \text{grad\_logits}^T \cdot \text{input} \quad \in \mathbb{R}^{V \times H}
$$

## 约束说明

无

> A5（Ascend 950PR/Ascend 950DT）平台的参数、dtype、shape 约束与上述 A2/3 基线完全一致，不增不减（`V ≥ 128`、`labelSmoothing` 仅支持 0 等，详见 [aclnn 接口文档](./docs/aclnnFusedLinearCrossEntropyLossGrad.md)）。

## 调用说明

| 调用方式   | 调用样例                              | 说明                                |
|-----------|-------------------------------------|-------------------------------------|
| aclnn调用 | [test_aclnn_fused_linear_cross_entropy_loss_grad](./examples/test_aclnn_fused_linear_cross_entropy_loss_grad.cpp) | 通过aclnnFusedLinearCrossEntropyLossGrad接口方式调用FusedLinearCrossEntropyLossGrad算子。 |

> - aclnn 示例为两段式接口调用（`GetWorkspaceSize` + 执行），覆盖高性能模式（`softmaxOptional` 非空）与省显存模式（`softmaxOptional` 为空，由 `logitsMaxOptional`/`sumExpLogitsOptional` 重算）两种路径，并内置 CPU FP64 golden 精度校验；A5 环境下可一键构建运行：`bash examples/run.sh`（需已安装本算子 run 包，全程输出记录于 [examples/run.log](./examples/run.log)）。
> - 本算子无 GE 图模式（op_graph）原型与 `test_geir_*` 示例（spec 未定义 graph 原型），图模式调用随算子 registry 注册默认支持，不提供独立图模式样例。

## A5（Ascend 950PR/950DT）支持说明

### 构建说明

A5 适配随仓库标准构建系统交付，构建时指定 SoC 为 `ascend950`：

```bash
bash build.sh --pkg --soc=ascend950 --ops=fused_linear_cross_entropy_loss_grad
```

构建产物 run 包经官方安装器部署后，vendor 目录默认为 `custom_nn`：aclnn 头文件位于 `<CANN_ROOT>/vendors/custom_nn/op_api/include`，接口库为 `op_api/lib/libcust_opapi.so`（运行前需 source vendor 的 `bin/set_env.bash`，缺失 `ASCEND_CUSTOM_OPP_PATH` 时第二段接口报 561103）。

### 实现架构简介

A5（DAV_3510，目录后缀 arch35）实现与 A2/3 **物理隔离**——全部位于新增独立目录，未修改 A2/3 既有文件、未使用 `#ifdef` 条件编译承载 A5 逻辑：

| 目录 | 内容 |
|------|------|
| `op_kernel/arch35/` | A5 设备侧 Kernel（`fused_linear_cross_entropy_loss_grad.cpp` 及 GEMM/Vector 分段实现 `flceg_stage_gemm.h`、`flceg_stage_vector.h` 等） |
| `op_host/arch35/` | A5 Tiling（`fused_linear_cross_entropy_loss_grad_tiling_arch35.cpp/h`） |
| `op_host/config/ascend950/` | A5 二进制配置 `fused_linear_cross_entropy_loss_grad_binary.json` |
| `op_host/op_api/` | ACLNN 接口层（A2/3 与 A5 共享，参数校验逻辑零改动自动覆盖 A5） |

对外接口（签名、参数语义、dtype、shape 约束、高性能/省显存两种模式、错误码）与 A2/3 基线完全一致；GEMM/规约累加采用 float32 累加、固定累加顺序（默认确定性实现）。
