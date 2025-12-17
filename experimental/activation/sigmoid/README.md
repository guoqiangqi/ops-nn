# Sigmoid

## 贡献说明
| 贡献者      | 贡献方              | 贡献算子 | 贡献时间       | 贡献内容     |
|----------|------------------|------|------------|----------|
| 严浩 | 中国科学技术大学 | Sigmoid | 2025/12/05 | 新增Sigmoid算子 |

## 支持的产品型号

- Atlas A2训练系列产品
- Atlas 200I/500 A2推理产品


## 算子描述
- 功能描述

  `Sigmoid`算子返回输入数据经过sigmoid(x) = 1 / (1 + e ^ (-x))运算的结果。

- 原型信息

  <table>
    <tr><th align="center">算子类型(OpType)</th><th colspan="4" align="center">Sigmoid</th></tr> 
    <tr><td align="center"> </td><td align="center">name</td><td align="center">Type</td><td align="center">data type</td><td align="center">format</td></tr>  
    <tr><td rowspan="2" align="center">算子输入</td>
     
    <tr><td align="center">x</td><td align="center">tensor</td><td align="center">float32,float16,bfloat16</td><td align="center">ND</td></tr>  
    
    <tr><td rowspan="1" align="center">算子输出</td>
    <td align="center">y</td><td align="center">tensor</td><td align="center">float32,float16,bfloat16</td><td align="center">ND</td></tr>  
    <tr><td rowspan="1" align="center">核函数名</td><td colspan="4" align="center">sigmoid</td></tr>  
  </table>

## 约束与限制

- x，y，out的数据类型仅支持float32,float16,bfloat16，数据格式仅支持ND

## 算子使用
使用该算子前，请参考[社区版CANN开发套件包安装文档](../../../docs/invocation/quick_op_invocation.md)完成开发运行环境的部署。

### 编译部署
  - 进入到仓库目录

    ```bash
    cd ${git_clone_path}/ops-math
    ```

  - 执行编译

    ```bash
    bash build.sh --pkg --experimental --soc=ascend910b --ops=sigmoid
    ```

  - 部署算子包

    ```bash
    ./build_out/cann-ops-<vendor_name>-linux.<arch>.run
    ```
### 算子调用
  - 执行调用

    ```bash
    bash build.sh --run_example sigmoid eager cust --vendor_name=custom
    ```    

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn调用 | [test_aclnn_sigmoid](./examples/test_aclnn_sigmoid.cpp) | 通过[aclnnSigmoid]或[aclnnInplaceSigmoid](./docs/aclnnSigmoid&aclnnInplaceSigmoid.md)接口方式调用Sigmoid算子。 |    
