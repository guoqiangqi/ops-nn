## `SoftplusBackward`自定义算子样例说明 

本样例通过`Ascend C`编程语言实现了`SoftplusBackward`算子。

### 算子描述

`SoftplusBackward`是Softplus算子的反向传播。。

### 算子规格描述

| 名称       | 类别 | dtype          | format | shape |
| ---------- | ---- | -------------- | ------ | ----- |
| gradOutput | 输入 | fp16/fp32/bf16 | ND     | all   |
| self       | 输入 | fp16/fp32/bf16 | ND     | all   |
| beta       | 输入 | float          | -      | -     |
| threshold  | 输入 | float          | -      | -     |
| gradInput  | 输出 | fp16/fp32/bf16 | ND     | all   |

### 支持的产品型号

本样例支持如下产品型号：

- Atlas A3 训练系列产品/Atlas A3 推理系列产品。
- Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件

### 目录结构介绍

```
├── docs                        // 算子文档目录
├── example                     // 调用示例目录
├── op_host                     // host目录
├── op_kernel                   // kernel目录
├── opp_kernel_aicpu            // aicpu目录
└── tests                       // 测试用例目录
└── SoftplusBackward.json       // SoftplusBackward算子原型定义json
```

### 环境要求

编译运行此样例前，请参考[《CANN软件安装指南》](https://hiascend.com/document/redirect/CannCommunityInstSoftware)完成开发运行环境的部署。

### 算子包编译部署

  - 进入到仓库目录

    ```bash
    cd ${git_clone_path}/ops-nn/activation/softplus_v2_grad
    ```

  - 执行编译

    ```bash
    bash build.sh -n dequant_swiglu_quant
    ```

  - 部署算子包

    ```bash
    bash build_out/custom_opp_ubuntu_aarch64.run
    ```

### 算子调用

<table>
    <th>目录</th><th>描述</th>
    <tr>
        <td><a href="./examples/AclNNInvocationNaive"> AclNNInvocationNaive</td><td>通过aclnn调用的方式调用SoftplusBackward算子。</td>
    </tr>
    <tr>
        <td><a href="./examples/ascendoptest"> ascendoptest</td><td>通过ascendoptest调用的方式调用SoftplusBackward算子。</td>
    </tr>
    <tr>
        <td><a href="./examples/SoftplusBackwardTest"> SoftplusBackwardTest</td><td>通过PYBIND调用的方式调用SoftplusBackward算子。</td>
    </tr>
</table>


### 更新说明

| 时间       | 更新事项     |
| ---------- | ------------ |
| 2025/11/17 | 新增本readme |