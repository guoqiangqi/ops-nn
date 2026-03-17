# LpLoss

## 贡献说明
| 贡献者 | 贡献方 | 贡献算子 | 贡献时间 | 贡献内容 |
|---|---|---|---|---|
| [雷洋] | [浙工大] | LpLoss | 2025/01/21 | 新增LpLoss算子 |

## 支持的产品型号

- Atlas A2训练系列产品 (Ascend 910B)

## 算子描述
- 功能描述

  `LpLoss`算子用于计算预测值与标签值之间的 Lp 范数损失。当前仅支持 p=1 (L1 Loss)。

  公式：$y = |predict - label|^p$ (其中 p=1)

- 原型信息

  <table>
    <tr><th align="center">算子类型(OpType)</th><th colspan="4" align="center">LpLoss</th></tr> 
    <tr><td align="center"> </td><td align="center">name</td><td align="center">Type</td><td align="center">data type</td><td align="center">format</td></tr>  
    <tr><td rowspan="2" align="center">算子输入</td>
    <td align="center">predict</td><td align="center">tensor</td><td align="center">float32,float16,bfloat16</td><td align="center">ND</td></tr>  
    <tr><td align="center">label</td><td align="center">tensor</td><td align="center">float32,float16,bfloat16</td><td align="center">ND</td></tr>  
    <tr><td rowspan="1" align="center">算子输出</td>
    <td align="center">y</td><td align="center">tensor</td><td align="center">float32,float16,bfloat16</td><td align="center">ND</td></tr>  
    <tr><td rowspan="2" align="center">算子属性</td>
    <td align="center">p</td><td align="center">int</td><td align="center">1</td><td align="center">-</td></tr> 
    <tr><td align="center">reduction</td><td align="center">string</td><td align="center">mean, sum, none</td><td align="center">-</td></tr> 
    <tr><td rowspan="1" align="center">核函数名</td><td colspan="4" align="center">lp_loss</td></tr>  
  </table>

## 约束与限制

- predict, label, y 的数据类型支持 float32, float16, bfloat16，数据格式仅支持 ND。
- predict 与 label 的 shape 必须一致。
- 属性 p 目前仅支持 1。

## 算子使用
使用该算子前，请参考[社区版CANN开发套件包安装文档](https://www.hiascend.com/document)完成开发运行环境的部署。

### 编译部署
  - 进入到仓库目录

    ```bash
    cd ${git_clone_path}/lp_loss
    ```

  - 执行编译

    ```bash
    cd /root/ly/ops-nn && source /usr/local/Ascend/cann-9.0.0-beta.1/set_env.sh && bash build.sh --pkg --experimental --soc=ascend910b --ops=lp_loss --vendor_name=lp_loss
    ```

  - 部署算子包

    ```bash
    ./build_out/cann-ops-nn-lp_loss-linux.aarch64.run
    ```

### 算子调用
  - 执行调用

    ```bash
    bash build.sh --run_example lp_loss eager cust --vendor_name=custom
    ```    

### 本地验证
  - 执行调用

    ```bash
    bash build.sh --run_example lp_loss eager cust --vendor_name=lp_loss --experimental
    ``` 

### 精度测试
  - 执行调用

    ```bash
    cd /root/ly/ascendoptest && source /usr/local/Ascend/cann-9.0.0-beta.1/set_env.sh && export ASCEND_CUSTOM_OPP_PATH=/usr/local/Ascend/cann-9.0.0-beta.1/opp/vendors/lp_loss_nn/op_api && export LD_LIBRARY_PATH=/usr/local/Ascend/cann-9.0.0-beta.1/opp/vendors/lp_loss_nn/op_api/lib:$LD_LIBRARY_PATH && export CPLUS_INCLUDE_PATH=/usr/local/Ascend/cann-9.0.0-beta.1/aarch64-linux/include:/usr/local/Ascend/cann-9.0.0-beta.1/aarch64-linux/include/aclnnop:$CPLUS_INCLUDE_PATH  && python run_test.py -i /root/ly/case/l1_loss_prototype.json -c /root/ly/case/l1_loss_cases.json --op-path /usr/local/Ascend/ascend-toolkit/latest/opp/vendors/lp_loss_nn/op_api --op-type custom 
    ```  
    
### 性能测试
  - 执行调用

    ```bash
    source /usr/local/Ascend/cann-9.0.0-beta.1/set_env.sh && export LD_LIBRARY_PATH=/usr/local/Ascend/ascend-toolkit/latest/opp/vendors/lp_loss_nn/op_api/lib:$LD_LIBRARY_PATH && cd /root/ly/ascendoptest && python run_test.py -i /root/ly/case/l1_loss_prototype.json -c /root/ly/case/l1_loss_cases.json --msprof --op --op-path /usr/local/Ascend/ascend-toolkit/latest/opp/vendors/lp_loss_nn/op_api --op-type custom  -d msprof_lploss
    ```      
## 调用说明

| 调用方式 | 调用样例 | 说明 |
|---|---|---|
| aclnn调用 | [test_aclnn_l1_loss](./examples/test_aclnn_l1_loss.cpp) | 通过[aclnnL1Loss](./docs/aclnnL1Loss.md)接口方式调用LpLoss算子。 |