# situ_glu_group_quant

## 产品支持情况

<!-- npu="950" id1 -->

- <term>Ascend 950PR&950DT系列产品</term>：支持

<!-- end id1 -->

<!-- npu="A3" id2 -->

- <term>Atlas A3系列产品</term>：不支持

<!-- end id2 -->

<!-- npu="910b" id3 -->

- <term>Atlas A2系列产品</term>：不支持

<!-- end id3 -->

<!-- npu="310b" id4 -->

- <term>Atlas 200I/500 A2推理产品</term>：不支持

<!-- end id4 -->

<!-- npu="310p" id5 -->

- <term>Atlas推理系列产品</term>：不支持

<!-- end id5 -->

<!-- npu="910" id6 -->

- <term>Atlas训练系列产品</term>：不支持

<!-- end id6 -->

## 功能说明

- 接口功能：稀疏 SiTU 门控激活与 MXFP8（e4m3fn，blocksize=32）尾轴动态量化融合算子，面向 MoE 分组场景。输入 `x` 末维为拼接的 gate/up 两半（2\*EPR），输出量化结果 `y`（float8_e4m3fn）与缩放因子 `y_scale`（float8_e8m0）；激活结果驻留片上，与串联两个小算子 `npu_situ_and_mul_sparse -> npu_dynamic_mx_quant(dst=e4m3fn)` 在有效行内逐位一致。
- 计算公式：同 [aclnnSituGluGroupQuant](./aclnnSituGluGroupQuant.md) 功能说明（激活在 fp32 域单次退出舍入；每 32 元素一组按 OCP MX 语义量化；可选 weight 按行缩放）。

## 函数原型

```python
cann_ops_nn.ops.quant.situ_glu_group_quant.situ_glu_group_quant(
    x,
    weight=None,
    group_index=None,
    *,
    beta=1.0,
    linear_beta=0.0,
    activate_left=False,
    axis=-1,
    quant_mode=0,
    dst_type=36,
    dst_type_max=0.0,
    round_mode='rint',
    group_list_type=0
) -> Tuple[Tensor, Tensor]
```

说明：基础包名为 `cann_ops_nn`，厂商包名为 `cann_ops_nn_custom`，接口路径一致；安装对应 torch 扩展 whl 并 source 算子 OPP 包环境后可调用。

## 参数说明

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| `x` | Tensor | 必选 | 待激活量化的数据，末维为拼接的 gate/up 两半（2*EPR），末维必须为正偶数。 | float16、bfloat16 | 1-25 维；EPR=末维/2 ∈ [128, 3072] 且为 32 的倍数 |
| `weight` | Tensor | 可选 | 逐 token（行）缩放因子，按全局行号索引；元素个数必须等于 `x` 展开后的总行数；不传则不缩放。 | float32 | 1 维 |
| `group_index` | Tensor | 可选 | 每个专家分到的 token 行数；不传为全行模式，传入为分组语义（validRows = min(sum, 总行数)，padding 行不写出）。必须配合 `group_list_type=1`。 | int64 | 1 维 |
| `beta` | float | 可选 | gate 支路的 SiTU 激活参数，必须大于 0。默认 `1.0`。 | - | - |
| `linear_beta` | float | 可选 | up 支路软限幅参数：`<=0` 禁用（up 直通），`>0` 启用（幅度钳位 ±linear_beta）。默认 `0.0`（禁用）。 | - | - |
| `activate_left` | bool | 可选 | gate/up 方向选择：`True` 表示 gate 为前半、up 为后半；`False` 表示 gate 为后半、up 为前半。默认 `False`。 | - | - |
| `axis` | int | 可选 | 量化轴，当前仅支持 `-1`。默认 `-1`。 | - | - |
| `quant_mode` | int | 可选 | 量化模式，当前仅支持 `0`（MX 量化）。默认 `0`。 | - | - |
| `dst_type` | int | 可选 | 目标量化数据类型，当前仅支持 `36`（FLOAT8_E4M3FN）。默认 `36`。 | - | - |
| `dst_type_max` | float | 可选 | 目标数据类型数值上限，取值 >= 0，当前不参与计算。默认 `0.0`。 | - | - |
| `round_mode` | str | 可选 | 舍入模式，当前仅支持 `'rint'`。默认 `'rint'`。 | - | - |
| `group_list_type` | int | 可选 | `group_index` 语义模式，当前必须显式传 `1`（count 模式）；`0` 为预留模式（拒收）。 | - | - |

## 返回值说明

| 参数名 | 参数类型 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- |
| `y` | Tensor | 量化结果。 | float8_e4m3fn | `x.shape[:-1] + [EPR]` |
| `y_scale` | Tensor | MX 量化缩放因子，每 32 个元素一组对应一个 scale。 | float8_e8m0 | `x.shape[:-1] + [ceil(ceil(EPR/32)/2), 2]` |

## 约束说明

- 该接口支持训练、推理场景下使用。
- 该接口支持单算子模式和 TorchAir 图模式调用（converter 见 `torch_extension/graph_convert_situ_glu_group_quant.py`）。
- `x` 末维必须为正偶数，EPR ∈ [128, 3072] 且为 32 的倍数（防呆拒收）。
- `weight` 元素个数必须等于 `x` 展开后的总行数（防呆拒收）。
- `beta` 必须大于 0；`linear_beta` 任意取值合法（≤0 禁用软限幅，>0 启用）；`axis`/`quant_mode`/`dst_type`/`round_mode`/`group_list_type` 当前仅支持默认合法值，非法值防呆拒收。
- 分组语义下 padding 行不写出，其内容为分配器残留，调用方不应读取。

## 确定性计算

- 默认支持确定性计算。

## 调用示例

- 单算子模式调用：

  ```python
  import torch
  import torch_npu
  from cann_ops_nn.ops.quant.situ_glu_group_quant import situ_glu_group_quant

  M, EPR = 128, 512
  x = torch.randn(M, 2 * EPR, dtype=torch.bfloat16).npu()
  group_index = torch.full((28,), M // 28, dtype=torch.int64).npu()

  # 分组量化（28 专家，MoE 场景）
  y, y_scale = situ_glu_group_quant(x, group_index=group_index, group_list_type=1)
  print(y.shape, y_scale.shape)  # torch.Size([128, 512]) torch.Size([128, 8, 2])

  # 全行模式 + 逐 token weight 缩放
  w = torch.rand(M, dtype=torch.float32).npu() + 0.5
  y, y_scale = situ_glu_group_quant(x, weight=w, beta=1.0, linear_beta=2.0, activate_left=False)
  ```
