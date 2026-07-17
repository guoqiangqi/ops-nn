# SoftmaxCrossEntropyWithLogits

## 0717 检视版本状态

- 当前正式 kernel 源码 SHA256：`c290253353f7f71ce34832efd8db50794ea418184239a773195aa72d1fa05ee2`。
- 基于官方 100-case 规格完成精度回归：100/100 case、200/200 输出通过，NaN=0、Inf=0。
- 性能要求为 `built-in/custom >= 0.95`；重点复测后仍有 4 个 case 未达标：`Test_017`、`Test_029`、`Test_040`、`Test_100`。
- 完整检视结论和数据口径见 `review/REVIEW_STATUS.md`。

## 算子描述

`SoftmaxCrossEntropyWithLogits` 计算 softmax 交叉熵代价，与 TensorFlow 的 `SoftmaxCrossEntropyWithLogits` 及昇腾内置 TBE 算子语义一致。规约轴为最后一维（类别轴 C），对 features 先做减最大值的数值稳定处理。

数学定义（设输入形状 `[N, C]`，规约轴为 C）：

```
m        = max(features, axis=-1, keepdim)
sub      = features - m
exp      = e^sub
s        = sum(exp, axis=-1, keepdim)
softmax  = exp / s
logsm    = sub - log(s)
loss     = -sum(labels * logsm, axis=-1)   # 形状 [N]
backprop = softmax - labels                 # 形状 [N, C]
```

## 算子规格

<table>
<tr><th>算子类型</th><th colspan="4">SoftmaxCrossEntropyWithLogits</th></tr>
<tr><td rowspan="2">算子输入</td><td>name</td><td>shape</td><td>data type</td><td>format</td></tr>
<tr><td>features</td><td>[N, C]（支持 >2 维，前导维展平为 N）</td><td>float32 / float16 / bfloat16</td><td>ND</td></tr>
<tr><td></td><td>labels</td><td>与 features 同形状</td><td>与 features 同 dtype</td><td>ND</td></tr>
<tr><td rowspan="2">算子输出</td><td>loss</td><td>[N]（features 去掉末轴）</td><td>同输入</td><td>ND</td></tr>
<tr><td>backprop</td><td>[N, C]（同 features）</td><td>同输入</td><td>ND</td></tr>
<tr><td>核函数名</td><td colspan="4">softmax_cross_entropy_with_logits</td></tr>
</table>

约束：
- 两输入形状相同，不支持广播。
- 暂不支持 int64、double。
- 末轴 C 任意（含非 32B 对齐、极小 C）；当单行超出 UB 时自动走列切分两遍 online-softmax。

## 实现说明

- **多核**：按展平后的批 N 做行并行切分，每核负责一段连续行；loss 在 UB 累积后用 `DataCopyPad` 按核连续切片写回 GM。
- **多 dtype**：kernel 以输入 dtype 模板化，片上统一用 float32 计算，load/store 时 Cast；fp32 路径零额外开销。
- **大 C**：当一行的工作集超过 UB 时，host 置 `bigC` 标志并给出列切分参数，kernel 用两遍 online-softmax（pass1 求 max+sum，pass2 写 backprop 并累积 loss）。

## 目录结构

```
softmax_cross_entropy_with_logits/
├── op_host/
│   ├── softmax_cross_entropy_with_logits_def.cpp      # OpDef 原型定义
│   ├── softmax_cross_entropy_with_logits_proto.cpp    # InferShape / InferDataType
│   ├── softmax_cross_entropy_with_logits_tiling.cpp   # Tiling 实现
│   └── softmax_cross_entropy_with_logits_tiling.h     # TilingData 定义
├── op_kernel/
│   └── softmax_cross_entropy_with_logits.cpp          # 核函数（Init/Compute/CopyOut）
├── examples/AclNNInvocationNaive/                     # aclnn 调用样例模板（含精度自验证）
├── examples/AclNNInvocation_float32_4096x1024/        # 多组 aclnn 调用用例
├── examples/AclNNInvocation_float16_4096x1024/
├── examples/AclNNInvocation_float32_8192x4096/
├── examples/AclNNInvocation_float16_8192x4096/
├── examples/AclNNInvocation_float32_65536x512/
├── examples/AclNNInvocation_float32_16x32768/
├── examples/AclNNInvocation_float32_1024x256/
├── examples/AclNNInvocation_float32_512x1001/
├── examples/AclNNInvocation_float16_512x1001/
├── examples/AclNNInvocation_float32_2048x10/
├── examples/AclNNInvocation_float16_2048x10/
├── examples/AclNNInvocation_float32_64x8192/
├── examples/AclNNInvocation_float16_64x8192/
├── examples/AclNNInvocation_float32_1x1024/
├── examples/AclNNInvocation_bfloat16_1x1024/
├── docs/aclnnSoftmaxCrossEntropyWithLogits.md         # aclnn 接口文档
├── tests/{st,ut}/                                     # 系统/单元测试
└── CMakeLists.txt                                     # 构建接入
```

## 编译与部署

将本目录放入 `cann/ops-nn`（或 `cann-ops`）对应分类目录下（如 `src/loss/` 或 `experimental/activation/`），在仓库根目录执行 `bash build.sh`，生成并安装 `custom_opp_*.run` 自定义算子包。

## aclnn 调用与精度自验证

```bash
cd examples/AclNNInvocationNaive
bash run.sh
```

`run.sh` 会生成随机 features/labels 与 CPU golden，编译并运行 `aclnnSoftmaxCrossEntropyWithLogits`，再用 `verify_result.py` 按 AscendOpTest 默认阈值（fp32 atol/rtol≈9.77e-4）比对 loss 与 backprop。

`examples/` 下共有 16 组完整、独立的 aclnn 调用测试目录（包含 `AclNNInvocationNaive`），每个目录均可脱离其他 case 单独构建和运行：

| 目录 | shape | dtype |
|---|---:|---|
| `AclNNInvocation_float32_4096x1024` | `[4096,1024]` | float32 |
| `AclNNInvocation_float16_4096x1024` | `[4096,1024]` | float16 |
| `AclNNInvocation_float32_8192x4096` | `[8192,4096]` | float32 |
| `AclNNInvocation_float16_8192x4096` | `[8192,4096]` | float16 |
| `AclNNInvocation_float32_65536x512` | `[65536,512]` | float32 |
| `AclNNInvocation_float32_16x32768` | `[16,32768]` | float32 |
| `AclNNInvocation_float32_1024x256` | `[1024,256]` | float32 |
| `AclNNInvocation_float32_512x1001` | `[512,1001]` | float32 |
| `AclNNInvocation_float16_512x1001` | `[512,1001]` | float16 |
| `AclNNInvocation_float32_2048x10` | `[2048,10]` | float32 |
| `AclNNInvocation_float16_2048x10` | `[2048,10]` | float16 |
| `AclNNInvocation_float32_64x8192` | `[64,8192]` | float32 |
| `AclNNInvocation_float16_64x8192` | `[64,8192]` | float16 |
| `AclNNInvocation_float32_1x1024` | `[1,1024]` | float32 |
| `AclNNInvocation_bfloat16_1x1024` | `[1,1024]` | bfloat16 |

每个目录均包含独立的 `gen_data.py`、`main.cpp`、`run.sh`、`verify_result.py` 和 `CMakeLists.txt`，其中 `gen_data.py` 与 `main.cpp` 已硬编码对应 dtype/shape。进入任一目录执行：

```bash
bash run.sh
```

## 支持的型号

- Atlas A2 训练系列产品（Ascend910B）
