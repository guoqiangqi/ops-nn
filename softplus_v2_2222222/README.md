# SoftplusV2

## 产品支持情况

| 产品 | 是否支持 |
| ---- | :----:|
|Atlas A3 训练系列产品/Atlas A3 推理系列产品|x|
|Atlas A2 训练系列产品/Atlas A2 推理系列产品|√|

## 功能说明

- 算子功能：完成 Softplus 激活函数计算。Softplus 是 ReLU 的平滑近似，常用于深度学习模型中需要平滑非线性变换的场景。当输入值乘以 beta 超过阈值时，直接返回输入值，避免数值溢出。

- 计算公式：

$$
y_i = \begin{cases} \frac{1}{\beta} \cdot \ln(1 + e^{\beta \cdot x_i}) & \beta \cdot x_i \leq threshold \\ x_i & \beta \cdot x_i > threshold \end{cases}
$$

其中，beta 为缩放因子（默认值 1.0），threshold 为线性化阈值（默认值 20.0）。

## 目录结构

```
softplus_v2/
├── op_host/                    # Host 侧代码
│   ├── softplus_v2_def.cpp     # 算子定义
│   ├── softplus_v2_infershape.cpp  # 形状推导
│   └── arch32/                 # arch32 架构 Tiling
│       └── softplus_v2_tiling.cpp
├── op_kernel/                  # Kernel 侧代码
│   ├── softplus_v2_arch32.cpp  # Kernel 入口
│   └── arch32/                 # arch32 架构实现
│       ├── softplus_v2.h
│       ├── softplus_v2_tiling_data.h
│       └── softplus_v2_tiling_key.h
├── examples/                   # 调用示例
│   ├── test_aclnn_softplus_v2.cpp   # aclnn 调用示例
│   ├── test_geir_softplus_v2.cpp    # GE IR 图模式调用示例
│   ├── CMakeLists.txt               # aclnn 示例构建配置
│   ├── CMakeLists_geir.txt          # GE IR 示例构建配置
│   └── run.sh                       # 一键编译运行脚本
├── tests/                      # 测试代码
│   ├── ut/                     # 单元测试
│   └── st/                     # 系统测试
├── CMakeLists.txt              # 构建配置
└── build.sh                    # 构建脚本
```

## 快速验证

```bash
# 1. 设置环境变量
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 2. 编译算子
bash build.sh --soc=ascend910b -j8

# 3. 运行 UT 测试（编译后自动运行）
bash build.sh -u --soc=ascend910b

# 4. 运行 ST 测试（Real 模式，需 NPU；Mock 模式需进入 tests/st 目录运行）
bash build.sh -s --soc=ascend910b
```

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
      <td>x</td>
      <td>输入</td>
      <td>待进行 SoftplusV2 计算的输入张量，支持任意 shape，支持非连续 Tensor。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>beta</td>
      <td>属性</td>
      <td>缩放因子，默认值 1.0。</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>threshold</td>
      <td>属性</td>
      <td>线性化阈值，默认值 20.0。当 beta * x 超过此阈值时，输出直接等于输入。</td>
      <td>FLOAT</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输出</td>
      <td>SoftplusV2 计算的输出张量，shape 与输入 x 相同，dtype 与输入 x 相同。</td>
      <td>FLOAT、FLOAT16、BFLOAT16</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

- beta 不能为 0，否则会导致除零错误。
- 输入 x 和输出 y 的 dtype 必须一致。
- 输出 y 的 shape 必须与输入 x 的 shape 一致。
- 支持空 Tensor 输入（元素数为 0），输出为同 shape 空 Tensor。
- 支持非连续 Tensor 输入。
- Atlas A2 训练系列产品/Atlas A2 推理系列产品：支持 FLOAT、FLOAT16、BFLOAT16 数据类型。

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
    <td><a href="./examples/test_aclnn_softplus_v2.cpp">test_aclnn_softplus_v2</a></td>
    <td rowspan="2">参见<a href="../../docs/zh/invocation/quick_op_invocation.md">算子调用</a>完成算子编译和验证。</td>
  </tr>
  <tr>
    <td>图模式调用(GE IR)</td>
    <td><a href="./examples/test_geir_softplus_v2.cpp">test_geir_softplus_v2</a></td>
  </tr>
</tbody>
</table>
