# ！！！<span style="color:#e60000;">重点，此处是有tanhx的版本</span>！！！
### 编译命令：
bash build.sh --pkg --experimental --soc=Ascend910B --ops=mish_grad
### 部署：
运行build_out路径下的run包，执行环境命令，截至此处编译部署均没有报错，/home/ma-user/Ascend/ascend-toolkit/latest/opp/custom_nn/目录下能找到.o文件
### ascendoptest测试
使用ascendoptest工具测试时，结果为0，kernel侧调试信息无法打印，host侧可以打印。
测试命令：

python run_test.py -i tbe_mish_grad.json -c case1.json --build --op-type custom --op-path /home/ma-user/Ascend/Ascend-toolkit/latest/opp/custom_nn/op_api

# MishGrad

## 产品支持情况


| 产品                                                               | 是否支持 |
| ------------------------------------------------------------------ | :------: |
| Atlas A3 训练系列产品/Atlas A3 推理系列产品                        |    √    |
| Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件 |    √    |

## 功能说明

- 算子功能：计算mish的梯度。
- 计算公式：

tanhx输入时：

$$
xgrad=grad*(tanhx-x*(1-tan^{2}x)*e^{x})/(1+e^{x})
$$

tanhx不输入时：

$$
y1=1.0 / ((1.0 + e^{x})^{2} + 1.0)

$$

$$
xgrad = grad * (4 * x * e^{x} * (e^{x} + 1.0) * y_{1} ^{2} - 2.0 * y_{1} + 1.0)
$$

## 参数说明

<table style="undefined;table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 280px">
  <col style="width: 330px">
  <col style="width: 120px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出/属性</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>grad</td>
      <td>输入</td>
      <td>待进行mishgrad计算的入参，公式中的grad。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND、NCHW、NHWC、NC1HWC0、FRACTAL_Z、FRACTAL_NZ</td>
    </tr>
    <tr>
      <td>x</td>
      <td>输入</td>
      <td>待进行mishgrad计算的入参，公式中的x。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND、NCHW、NHWC、NC1HWC0、FRACTAL_Z、FRACTAL_NZ</td>
    </tr>
    <tr>
      <td>tanhx</td>
      <td>输入</td>
      <td>待进行mishgrad计算的可选入参，公式中的tanhx。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND、NCHW、NHWC、NC1HWC0、FRACTAL_Z、FRACTAL_NZ</td>
    </tr>
    <tr>
      <td>x_grad</td>
      <td>输出</td>
      <td>待进行mishgrad计算的出参，公式中的xgrad。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND、NCHW、NHWC、NC1HWC0、FRACTAL_Z、FRACTAL_NZ</td>
    </tr>
  </tbody></table>

## 约束说明

无

## 调用说明


| 调用方式  | 调用样例                                                    | 说明                                                                   |
| --------- | ----------------------------------------------------------- | ---------------------------------------------------------------------- |
| aclnn调用 | [test_aclnn_mish_grad](./examples/test_aclnn_mish_grad.cpp) | 通过[aclnnMishGrad](./docs/aclnnMishGrad.md)接口方式调用MishGrad算子。 |
