# InTrainingReduceV2

## 算子简介

InstanceNorm 训练前向链路第一阶段的归约算子。对 NCHW 输入按 (H, W) 平面归约，得到每个 (n, c) 位置的 sum 与 square_sum。后续 `INTrainingUpdateV2` 用这两路统计量完成最终归一化。

数学定义（输入 $x \in \mathbb{R}^{N \times C \times H \times W}$）：

$$
\text{sum}[n, c] = \sum_{h, w} x[n, c, h, w]
$$

$$
\text{square\_sum}[n, c] = \sum_{h, w} x[n, c, h, w]^2
$$

输出 shape `(N, C, 1, 1)`，dtype 恒为 `float32`。

## 接口

```python
sum, square_sum = INTrainingReduceV2(x)   # x: (N, C, H, W)
```

| 参数 | 类型 | Shape | dtype | 描述 |
|------|------|-------|-------|------|
| x | Tensor | (N, C, H, W) | float16 / float32 | InstanceNorm 输入特征 |
| sum | Tensor | (N, C, 1, 1) | float32 | 每实例每通道求和 |
| square_sum | Tensor | (N, C, 1, 1) | float32 | 每实例每通道平方和 |

输出始终为 fp32（与上游 `reg_op.h` schema、下游 `INTrainingUpdateV2` 入参对齐）。fp16 输入路径在 kernel 内部 cast 到 fp32 后再累加，以避免长 reduce (HW=224×224, 5e4 项) 上的精度损失。

## 实现要点

| 维度 | 决策 |
|------|------|
| dtype 矩阵 | `{fp16, fp32}` 输入；输出恒 fp32（bf16 暂不支持） |
| layout | 逻辑 NCHW (4D)，FORMAT_ND（不复刻 TBE 私有 NDC1HWC0） |
| 并行 | N×C 切到 AIV (默认 48 核)，pivot 分配处理非整除余数 |
| 双策略 |  Path A：rowSize ≤ 64，按 240 行批量 WholeReduceSum；Path B：rowSize > 64，2-stage tree (W-then-H WholeReduceSum + ReduceSum) |
| 精度 | fp16→fp32 cast 用 `CAST_NONE`（widening 无损）；输出对齐 torch NPU `x.sum(dim=(2,3))` 行为 |
| 平台支持 | ascend910b / ascend910_93 / ascend950 |

## 文件结构

```
in_training_reduce_v2/
├── CMakeLists.txt
├── README.md
├── examples/
│   └── test_aclnn_in_training_reduce_v2.cpp
├── op_host/
│   ├── CMakeLists.txt
│   ├── in_training_reduce_v2_def.cpp        # OpDef 注册（2 dtype variants × 2 outputs）
│   ├── in_training_reduce_v2_infershape.cpp # InferShape + InferDataType
│   └── in_training_reduce_v2_tiling.cpp     # 双路径 Tiling
└── op_kernel/
    ├── in_training_reduce_v2.cpp            # __global__ 入口
    ├── in_training_reduce_v2.h              # Kernel 类（Path A + Path B）
    ├── in_training_reduce_v2_tiling_data.h  # POD TilingData
    └── in_training_reduce_v2_tiling_key.h   # ASCENDC_TPL 模板参数
```

## 编译与验证

```bash
# 编译（默认目标 Ascend950）
bash build.sh --pkg --ops=in_training_reduce_v2 --experimental --soc=ascend950 -j16

# 安装到本地 opp
mkdir -p opp
bash build_out/cann-ops-*-custom*.run --install-path=$(pwd)/opp --quiet
source opp/vendors/custom_*/bin/set_env.bash

# 950 sim 验证
cannsim record -s Ascend950 ./test_aclnn_in_training_reduce_v2

# 910b 真机验证（fallback）
bash build.sh --pkg --ops=in_training_reduce_v2 --experimental --soc=ascend910b -j16
ASCEND_RT_VISIBLE_DEVICES=7 ./test_aclnn_in_training_reduce_v2
```

## 参考

- Ulyanov et al. (2017). "Instance Normalization: The Missing Ingredient for Fast Stylization." arXiv:1607.08022
- 上游 schema：CANN `op_graph/inc/reduce_ops.h` `REG_OP(INTrainingReduceV2)`
