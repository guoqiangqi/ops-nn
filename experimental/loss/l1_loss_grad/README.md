# L1LossGrad

## 贡献说明
| 贡献者 | 贡献方 | 贡献算子 | 贡献时间 | 贡献内容 |
|---|---|---|---|---|
| [赵昊] | [浙工大] | L1LossGrad | 2026/01/21 | 新增L1LossGrad算子 |

## 支持的产品型号

- Atlas A2训练系列产品 (Ascend 910B)

## 算子描述
- 功能描述

  `L1LossGrad` 算子用于计算 L1 Loss 的反向梯度。

  公式：$dx = \text{grads} \times \text{sign}(\text{predict} - \text{label})$
  
  如果是 mean 模式，结果还会除以元素总数 $N$。

- 原型信息

  <table>
    <tr><th align="center">算子类型(OpType)</th><th colspan="4" align="center">L1LossGrad</th></tr> 
    <tr><td align="center"> </td><td align="center">name</td><td align="center">Type</td><td align="center">data type</td><td align="center">format</td></tr>  
    <tr><td rowspan="3" align="center">算子输入</td>
    <td align="center">grads</td><td align="center">tensor</td><td align="center">float32,float16,bfloat16</td><td align="center">ND</td></tr>
    <tr><td align="center">predict</td><td align="center">tensor</td><td align="center">float32,float16,bfloat16</td><td align="center">ND</td></tr>  
    <tr><td align="center">label</td><td align="center">tensor</td><td align="center">float32,float16,bfloat16</td><td align="center">ND</td></tr>  
    <tr><td rowspan="1" align="center">算子输出</td>
    <td align="center">y</td><td align="center">tensor</td><td align="center">float32,float16,bfloat16</td><td align="center">ND</td></tr>  
    <tr><td rowspan="1" align="center">算子属性</td>
    <td align="center">reduction</td><td align="center">string</td><td align="center">mean, sum, none</td><td align="center">-</td></tr> 
    <tr><td rowspan="1" align="center">核函数名</td><td colspan="4" align="center">l1_loss_grad</td></tr>  
  </table>

## 约束与限制

- **数据类型**：`grads`, `predict`, `label`, `y` 的数据类型支持 `float32`, `float16`, `bfloat16`。
- **数据格式**：仅支持 ND 格式。
- **形状限制**：输入张量 `grads`、`predict` 和 `label` 的形状必须完全一致，不支持广播机制。
- **属性限制**：`reduction` 属性仅支持字符串 `"mean"`、`"sum"` 或 `"none"`（默认为 `"mean"`）。

## 算子使用
使用该算子前，请参考[社区版CANN开发套件包安装文档](https://www.hiascend.com/document)完成开发运行环境的部署。

### 编译部署
  - 进入到仓库目录

    ```bash
    cd ${git_clone_path}/l1_loss_grad
    ```

  - 执行编译

    ```bash
    bash build.sh --pkg --experimental --soc=ascend910b --ops=l1_loss_grad
    ```

  - 部署算子包

    ```bash
    ./build_out/custom_opp_<vendor_name>_ascend910b_1.0.run
    ```

### 算子调用
  - 执行调用

    ```bash
    bash build.sh --run_example l1_loss_grad eager cust --vendor_name=custom
    ```

## 调用说明

| 调用方式 | 调用样例 | 说明 |
|---|---|---|
| aclnn调用 | [test_aclnn_l1_loss_grad](./examples/test_aclnn_l1_loss_grad.cpp) | 通过[aclnnL1LossGrad](./docs/aclnnL1LossGrad.md)接口方式调用L1LossGrad算子。 |