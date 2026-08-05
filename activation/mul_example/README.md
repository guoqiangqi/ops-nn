# MulExample

## 产品支持情况

| 产品 | 是否支持 |
| ---- | :----:|
|Ascend 950PR/Ascend 950DT|√|
|Atlas A3 训练系列产品/Atlas A3 推理系列产品|√|
|Atlas A2 训练系列产品/Atlas A2 推理系列产品|√|
|Atlas 200I/500 A2 推理产品|×|
|Atlas 推理系列产品|×|
|Atlas 训练系列产品|×|

## 功能说明

- 算子功能：完成逐元素乘法计算。

- 计算公式：

$$
y = x1 \times x2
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
      <td>x1</td>
      <td>输入</td>
      <td>待进行 mul_example 计算的入参，公式中的 x1。</td>
      <td>FLOAT、INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>x2</td>
      <td>输入</td>
      <td>待进行 mul_example 计算的入参，公式中的 x2。</td>
      <td>FLOAT、INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>待进行 mul_example 计算的出参，公式中的 y。</td>
      <td>FLOAT、INT32</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- 输入 x1 与 x2 的 shape 需保持一致。
- 输入 shape 维度固定为 4 维。

## 调用说明

<table><thead>
  <tr>
    <th>调用方式</th>
    <th>调用样例</th>
    <th>说明</th>
  </tr></thead>
<tbody>
  <tr>
    <td>aclnn调用</td>
    <td><a href="./examples/test_aclnn_mul_example.cpp">test_aclnn_mul_example</a></td>
    <td>参见<a href="../../../docs/zh/invocation/quick_op_invocation.md">算子调用</a>完成算子编译和验证。</td>
  </tr>
</tbody>
</table>

### 编译与运行

在项目根目录执行单算子编译命令（`${soc_version}` 替换为目标芯片版本）：

```bash
bash build.sh --pkg --experimental --soc=${soc_version} --ops=mul_example -j16
```

安装算子包：

```bash
./build_out/cann-ops-nn-*linux*.run
```

配置环境变量并运行样例：

```bash
export LD_LIBRARY_PATH=${ASCEND_HOME_PATH}/opp/vendors/custom_nn/op_api/lib:${LD_LIBRARY_PATH}
bash build.sh --run_example mul_example eager cust --vendor_name=custom --soc=${soc_version} --experimental
```

预期输出（两路全 1 输入相乘，结果仍为 1）：

```bash
mul_example first input[0] is: 1.000000, second input[0] is: 1.000000, result[0] is: 1.000000
...
```

## 算子工程结构

```text
experimental/activation/mul_example
├── CMakeLists.txt                 # 算子编译配置
├── README.md                      # 算子说明文档
├── examples                       # 算子调用样例
│   └── test_aclnn_mul_example.cpp
├── op_host                        # 算子 Host 侧实现
│   ├── CMakeLists.txt
│   ├── mul_example_def.cpp        # 算子定义
│   ├── mul_example_infershape.cpp # InferShape / InferDataType
│   └── mul_example_tiling.cpp     # Tiling 策略
├── op_kernel                      # 算子 Kernel 实现
│   ├── mul_example.cpp            # Kernel 入口
│   ├── mul_example.h              # Kernel 实现
│   ├── mul_example_tiling_data.h  # TilingData 结构
│   └── mul_example_tiling_key.h   # TilingKey 声明
└── tests/ut                       # 单元测试
    ├── op_host/
    │   ├── test_mul_example_infershape.cpp
    │   └── test_mul_example_tiling.cpp
    └── op_kernel/
        └── test_mul_example.cpp
```
