# quant_max

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR/950DT</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>：不支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>：不支持
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2 推理产品</term>：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas 推理系列产品</term>：不支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas 训练系列产品</term>：不支持
<!-- end id6 -->

## 功能说明

- 接口功能：`quant_max` 按 `group_list` 给出的分组（`group_list=None` 时整个 tensor 视为单组，即 Per-Tensor）对输入 `x` 求每组 `|x|` 的最大值 `amax`，并输出量化结果 `y`。传入 `scale` 时为静态量化；不传（`None`）时为动态量化，此时额外输出量化系数 `y_scale`。`amax` 恒为必选输出。底层封装 aclnnQuantMaxV2，详细参数契约参见 [aclnnQuantMaxV2](aclnnQuantMaxV2.md)。

- 计算公式：

  `group_list` 沿 dim-0 将 `x` 切分为 `numGroups`（记 `G`）组，`group_list[g]` 为前 `g+1` 组在 dim-0 上的累计结束位置（cumsum 语义）。对每组：

  $$
  a_g = \max\left(|x_g|\right)
  $$

  静态量化（传入 `scale`，`scale[g] = 1/s` 为常规量化系数的倒数）：

  $$
  q_g = scale[g], \qquad y_g = \mathrm{Cast}\left(x_g \times q_g,\ dstType,\ roundMode\right)
  $$

  动态量化（不传 `scale`）：

  $$
  q_g = \begin{cases}
  \dfrac{dstTypeMax}{a_g}, & a_g > 0 \\[4pt]
  0, & a_g = 0
  \end{cases}, \qquad
  y_g = \mathrm{Cast}\left(x_g \times q_g,\ dstType,\ roundMode\right)
  $$

  输出：

  $$
  amax[g] = a_g\ (\text{恒输出}), \qquad
  yScale[g] = \dfrac{1}{q_g}\ (\text{仅动态量化输出}), \qquad
  y = \mathrm{Concat}\left(y_0, \ldots, y_{G-1}\right)
  $$

## 函数原型

```python
cann_ops_nn.quant_max(
    x,
    scale=None,
    group_list=None,
    *,
    round_mode,
    dst_type,
    dst_type_max=15.0,
) -> (Tensor, Tensor, Tensor)
```

也可以直接使用已注册的PyTorch算子：

```python
torch.ops.cann_ops_nn.quant_max(
    x, scale, group_list,
    round_mode=round_mode,
    dst_type=dst_type,
    dst_type_max=dst_type_max,
)
```

## 参数说明

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| x | Tensor | 必选 | 待量化张量，对应公式中的 `x`。 | float32、float16、bfloat16 | 2-8 维 |
| scale | Tensor | 可选 | 量化系数 `s` 的倒数，对应公式中的 `scale`。`None` 表示动态量化（系数按本组 `amax` 现算）；传入表示静态量化。 | float32 | `[numGroups]`（Per-Tensor 为 `[1]`） |
| group_list | Tensor | 可选 | 输入 `x` 在 dim-0 上各分组的累计结束位置（cumsum 语义），对应公式中的 `group_list`。`None` 表示 Per-Tensor。 | int64 | `[numGroups]`，`numGroups ∈ [1, 384]` |
| round_mode | str | 必选 | 量化结果转换到目标类型时的舍入模式。`dst_type=34` 支持 `"round"`、`"hybrid"`；`dst_type=35/36` 仅 `"rint"`。 | - | - |
| dst_type | int | 必选 | 量化输出类型：`34` = HIFLOAT8、`35` = FLOAT8_E5M2、`36` = FLOAT8_E4M3FN。 | - | - |
| dst_type_max | float | 可选 | 目标类型最大有限值，仅动态量化参与系数计算，取值 `0 ~ 32768`，默认 `15.0`。 | - | - |

## 返回值说明

| 输出名 | 输出类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
| y | Tensor | 必选 | 量化结果，对应公式中的 `y`，shape 与 `x` 一致。`dst_type=34` 时为承载 HIFLOAT8 位模式的 `torch.uint8`（PyTorch 无原生 HIFLOAT8 类型）。 | uint8（34）、float8_e5m2（35）、float8_e4m3fn（36） | 与 `x` 相同 |
| y_scale | Tensor | 可选 | `y` 的量化系数（`1/q`，动态量化下为 `amax/dstTypeMax`），满足 `x ≈ y × y_scale`。仅动态量化输出；静态量化返回 shape 为 `[0]` 的占位张量（不写入）。 | float32 | `[numGroups]`（静态为 `[0]` 占位） |
| amax | Tensor | 必选 | 各组 `x` 的绝对值最大值，对应公式中的 `amax`，恒输出。 | 与 `x` 一致 | `[numGroups]`（Per-Tensor 为 `[1]`） |

## 约束说明

- 输入和输出必须位于 NPU，`scale`/`group_list` 必须与 `x` 同设备。
- `group_list` 的取值（单调不减、位于 `[0, x.shape[0]]`、末值等于 `x.shape[0]`）由调用方保证，与 V1 一致，接口不做同步 D2H 校验；相邻元素相等表示空组。
- `dst_type_max` 仅对 `dst_type=34` 生效；`35/36` 场景在 tiling 内覆盖为类型最大有限值（57344/448）。
- 该接口支持训练、推理场景下使用。
- 支持单算子模式（eager）与 aclgraph 捕获/重放（`torch.npu.graph`）；**不支持 TorchAir（GE）图模式**（`torch.compile(backend="npu")`）——当前交付形态的 vendor 算子信息未提供图编译所需的 kernel-lib 与 op_select_format 字段，GE 图编译会退回 TBE 动态编译并失败。

## 确定性计算

默认支持确定性计算。

## 调用示例

- 单算子模式调用（eager）

    ```python
    import torch
    import torch_npu
    import cann_ops_nn

    x = (torch.randn((8192, 2048)) * 2).to(torch.bfloat16).npu()

    # 动态 Per-Tensor：不传 scale，按 amax 现算系数，输出 y_scale
    y, y_scale, amax = cann_ops_nn.quant_max(
        x, None, None, round_mode="round", dst_type=34, dst_type_max=15.0)
    print("y:", y.shape, y.dtype)            # [8192, 2048] uint8（HIFLOAT8 位模式）
    print("amax:", amax.shape, amax.dtype)   # [1] bfloat16
    print("y_scale:", y_scale.shape)          # [1] float32

    # 动态 Per-Group：group_list 为 48 组的累计结束行
    group_list = torch.tensor([((i + 1) * 8192) // 48 for i in range(48)], dtype=torch.int64).npu()
    y, y_scale, amax = cann_ops_nn.quant_max(
        x, None, group_list, round_mode="round", dst_type=34, dst_type_max=15.0)
    print("amax:", amax.shape)               # [48] bfloat16
    print("y_scale:", y_scale.shape)          # [48] float32

    # 静态量化：传入 scale（= 1/s），不输出 y_scale（返回 [0] 占位）
    scale = torch.full((48,), 0.125, dtype=torch.float32).npu()
    y, y_scale, amax = cann_ops_nn.quant_max(
        x, scale, group_list, round_mode="round", dst_type=34, dst_type_max=15.0)
    print("static y_scale:", y_scale.shape)   # [0]
    ```

- aclgraph 捕获/重放

    ```python
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        y, y_scale, amax = torch.ops.cann_ops_nn.quant_max(
            x, None, group_list, round_mode="round", dst_type=34, dst_type_max=15.0)
    graph.replay()   # 采集窗口内输出不可读，重放后结果有效
    ```
