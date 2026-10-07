# ReluGrad

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>   |     √    |
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>     |     √    |
|  <term>Atlas训练系列产品</term>    |     √    |

## 功能说明

- 算子功能：对应Relu操作的反向传播梯度。

- 计算公式：

  $$
      gradInput = gradOutput *
      \begin{cases}
      1, \quad x > 0\\
      0,  \quad x \leq 0
      \end{cases}
  $$

## 参数说明

<table style="undefined;table-layout: fixed; width: 820px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 190px">
  <col style="width: 260px">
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
      <td>gradients</td>
      <td>输入</td>
      <td>传递给对应Relu操作的反向传播梯度</td>
      <td>INT8、INT32、UINT8、INT64、FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>features</td>
      <td>输入</td>
      <td>作为输入传递给对应Relu操作的特征</td>
      <td>INT8、INT32、UINT8、INT64、FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>backprops</td>
      <td>输出</td>
      <td>公式中的输出张量</td>
      <td>INT8、INT32、UINT8、INT64、FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

无

## 调用说明


| 调用方式   | 样例代码           | 说明                                            |
| ---------------- | --------------------------- |-----------------------------------------------|
| 图模式 | [test_geir_relu_backward.cpp](examples/test_geir_relu_backward.cpp)  | 通过[算子IR](op_api/relu_grad.h)构图方式调用ReluGrad算子。 |

## Kernel UT 数据生成

`tests/ut/op_kernel/relu_grad_data/gen_data.py` 需要 NumPy 和 CPU PyTorch。
生成器支持 `float16`、`float32`，输入和 golden 二进制均以指定 dtype 存储；
float16 的参考计算提升到 float32，写盘前仅将 golden 转回 float16。
仓库现有 kernel UT 调用的是 float32 模式。
在仓库根目录运行 Host 文件契约回归：

```bash
python3 activation/relu_grad/tests/host/test_kernel_ut_data.py
```

该回归运行真实生成器 CLI，检查两种 dtype 的一维、二维和空输入文件；
不执行 NPU kernel。


## C++ Kernel UT 数据完整性

既有 FP32 C++ 用例现在检查数据生成返回值和三个输入/标杆文件的完整长度；输出先填充 NaN，再逐元素比较 256 个 CPU 模拟结果与标杆。数据生成失败将使 GTest 失败。设备 NPU 运行及 FP16 Kernel 精度不属于该 C++ 用例的覆盖范围；FP16 写盘契约由已接入门禁的 Host CLI 回归验证。
