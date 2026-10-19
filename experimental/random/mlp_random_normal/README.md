# MlpRandomNormal（experimental / random）

## 产品支持情况

| 产品 | 是否支持 |
| :--- | :---: |
| <term>Atlas A3系列产品</term> | √ |
| <term>Atlas A2系列产品</term> | √ |
| <term>Ascend 950PR&950DT系列产品</term> | × |
| <term>Atlas 200I/500 A2推理产品</term> | × |
| <term>Atlas推理系列产品</term> | × |
| <term>Atlas训练系列产品</term> | × |

## 功能说明

- 算子功能：MlpRandomNormal 在输入张量 `self` 上**原地**填充服从正态分布 $N(\text{mean}, \text{std\_val})$ 的随机数，并返回 `self` 自身（`Input("self")` / `Output("self")` 同名原地约定）。
- 随机数由 `seed` 决定，与分片方式无关：算子按元素在**全局张量**中的位置（由 `global_stride`、`global_start_offset` 与本地坐标共同确定）推导随机计数器，因此对同一全局张量做任意分片，各分片拼接后与整块生成结果一致（分片不变性）。
- 底层随机数与 GPU 参考实现对齐：Philox4x32-10 计数器随机流 + curand `curand_normal4` 风格的 Box-Muller 变换。
- 计算公式（对每个元素）：

  $$
  u = \text{uniform}(0, 1], \qquad s = \sqrt{-2 \ln u}, \qquad \theta = 2\pi v
  $$

  $$
  z = \sin(\theta)\cdot s \ \ \text{或}\ \ \cos(\theta)\cdot s, \qquad out = \text{mean} + \text{std\_val}\cdot z
  $$

  其中 $u, v$ 为同一 Philox 计数器对经 Box-Muller 变换得到的均匀随机数。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | 数据格式 |
| :--- | :---: | :--- | :--- | :---: |
| self | 输入/输出（原地） | 待填充的目标张量，输出与输入为同一张量。 | BFLOAT16、FLOAT16、FLOAT32 | ND |
| count | 属性 | `self` 的元素总数。 | INT | - |
| dims | 属性 | 张量维度数（`local_shape`/`global_stride`/`global_start_offset` 的长度）。 | INT | - |
| seed | 属性 | 随机数种子。 | INT | - |
| offset | 属性 | 随机流偏移（可选，默认 0）。 | INT | - |
| mean | 属性 | 正态分布均值（可选，默认 0.0）。 | FLOAT | - |
| std_val | 属性 | 正态分布标准差（可选，默认 1.0）。 | FLOAT | - |
| global_stride | 属性 | 全局张量各维步长。 | LISTINT | - |
| local_shape | 属性 | 本地分片各维大小，其乘积须等于 `count`。 | LISTINT | - |
| global_start_offset | 属性 | 本地分片在全局张量中的起始坐标。 | LISTINT | - |

## 约束说明

- 仅支持 `self` 原地读写（`Input("self")` 与 `Output("self")` 同名）。
- `count` 必须大于 0，且等于输入 `self` 的元素总数。
- `self` 的数据类型必须为 FP32、FP16 或 BFLOAT16；不同 dtype 通过 tilingKey 分发（FP16=1、BF16=2、FP32=3）。
- `local_shape` 各维乘积必须等于 `count`；`global_stride`/`local_shape`/`global_start_offset` 的长度必须均等于 `dims`，且 `dims <= 64`。
- 当前支持 Atlas A2 和 Atlas A3 系列产品（ascend910b、ascend910_93）。

## 调用说明

- aclnn 调用示例：[examples/test_aclnn_mlp_random_normal.cpp](./examples/test_aclnn_mlp_random_normal.cpp)

本算子为实验特性算子，提供由 opbuild 根据 OpDef 自动生成的 aclnn 两段式接口，也可通过内核方式调用与验证：

| 调用方式 | 调用样例 | 说明 |
| :--- | :--- | :--- |
| Kernel UT（ICPU 仿真） | [test_mlp_random_normal.cpp](./tests/ut/op_kernel/test_mlp_random_normal.cpp) | 覆盖 tilingKey 1/2/3（FP16/BF16/FP32）、多核与尾块非对齐分支。 |
| Infershape UT | [test_mlp_random_normal_infershape.cpp](./tests/ut/op_host/test_mlp_random_normal_infershape.cpp) | 校验原地输出 shape 与输入一致、输出 dtype 与输入一致。 |

## 编译与部署

```bash
cd /home/bailiang/ops-nn
# 真实 kernel 二进制编译
bash build.sh --opkernel --experimental --soc=ascend910b --ops=mlp_random_normal -j8
# 完整包编译（含 def/tiling/infershape 集成）
bash build.sh --pkg --experimental --soc=ascend910b --ops=mlp_random_normal -j8
# kernel 功能 UT（ICPU 仿真）
bash build.sh -u --opkernel --experimental --soc=ascend910b --ops=mlp_random_normal -j8
# host（infershape）UT
bash build.sh -u --ophost --experimental --soc=ascend910b --ops=mlp_random_normal -j8
```

## 贡献说明

| 贡献者 | 贡献方 | 贡献算子 | 贡献时间 | 贡献内容 |
| :--- | :--- | :--- | :--- | :--- |
| Meituan | 美团 | MlpRandomNormal | 2026/10/15 | 新增原地正态分布随机填充算子（Philox4x32-10 + Box-Muller，支持分片不变性）。 |
