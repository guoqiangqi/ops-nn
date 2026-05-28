# Elu

## 产品支持情况

| 产品                                                   | 是否支持 |
| ---------------------------------------------------- |:----:|
| Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件 | √    |

## 功能说明

- 算子功能：对输入张量中的每个元素调用指数线性单元激活函数ELU，并将得到的结果存入输出张量中。
- 计算公式：

$$
f(x) =
\begin{cases} 
\text{scale} \cdot x , \quad x > 0 \\ 
\text{scale} \cdot \alpha \cdot (e^{\text{input\_scale} \cdot x} - 1) , \quad x \leq 0 
\end{cases}

$$

## 参数说明

| 名称          | 类别  | dtype          | format | shape | 介绍       |
| ----------- | --- | -------------- | ------ | ----- | -------- |
| input       | 输入  | fp16/fp32/bf16 | ND     | all   | 输入tensor |
| alpha       | 输入  | float          | ND     | (1,)  | 属性输入     |
| scale       | 输入  | float          | ND     | (1,)  | 属性输入     |
| input_scale | 输入  | float          | ND     | (1,)  | 属性输入     |
| output      | 输出  | fp16/fp32/bf16 | ND     | 同输入   | 输出tensor |

## 调用说明

| 调用方式      | 样例代码                                                | 说明                         |
| --------- | --------------------------------------------------- | -------------------------- |
| aclnn接口调用 | [test_aclnn_elu.cpp](./examples/test_aclnn_elu.cpp) | 通过自动生成的aclnn接口调用EluGrad算子。 |

## 约束说明

无
