# MultiScaleDeformableAttentionGrad

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR&950DT系列产品</term>   |     √    |
|  <term>Atlas A3系列产品</term>  |     √    |
|  <term>Atlas A2系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2推理产品</term>    |     ×    |
|  <term>Atlas推理系列产品</term>    |     ×    |
|  <term>Atlas训练系列产品</term>    |     ×    |

## 功能说明

- 算子功能：

  MultiScaleDeformableAttention正向算子功能主要通过采样位置（sample location）、注意力权重（attention weights）、映射后的value特征、多尺度特征起始索引位置、多尺度特征图的空间大小（便于将采样位置由归一化的值变成绝对位置）等参数来遍历不同尺寸特征图的不同采样点。而反向算子的功能为根据正向的输入对输出的贡献及初始梯度求出输入对应的梯度。

- 布局约定（kernel视角）：

  本算子kernel按照**转置后的排布**实现。sampling_locations与attention_weights的查询维（num_queries）被移动到最后一维，即kernel收到的输入为：

  - `sampling_locations = (bs, num_heads, num_levels, num_points, 2, num_queries)`，其中倒数第2维为采样点坐标分量（恒为2，第0、1个元素分别对应x、y方向），最后一维为查询维；
  - `attention_weights = (bs, num_heads, num_levels, num_points, num_queries)`。

  aclnn对外接口接受公开排布 `(bs, num_queries, num_heads, num_levels, num_points, 2)` / `(bs, num_queries, num_heads, num_levels, num_points)`，由aclnn适配层完成上述转置后下发kernel；图模式（GE）下调用方需直接按转置排布连接本算子节点。

- 计算公式：

    设$b \in [0, bs)$、$q \in [0, num\_queries)$、$h \in [0, num\_heads)$、$\ell \in [0, num\_levels)$、$p \in [0, num\_points)$、$c \in [0, channels)$，分别为batch、查询、头、特征图、采样点、通道的索引。第$\ell$层特征图的高和宽为$H_\ell$、$W_\ell$，即$\mathrm{spatialShape}[\ell] = (H_\ell, W_\ell)$；第$\ell$层特征图像素$(y, x)$在$\mathrm{value}$的$num\_keys$维上的展平索引为$k_\ell(y, x) = \mathrm{levelStartIndex}[\ell] + y \cdot W_\ell + x$。采样点$\mathrm{location}[b, q, h, \ell, p] = (u, v)$（最后一维第0、1个元素分别对应$x$、$y$方向）映射到像素坐标$x = u \cdot W_\ell - 0.5$、$y = v \cdot H_\ell - 0.5$；记$x_0 = \lfloor x \rfloor$、$x_1 = x_0 + 1$、$y_0 = \lfloor y \rfloor$、$y_1 = y_0 + 1$，$\alpha_x = x - x_0$、$\alpha_y = y - y_0$，双线性插值权重$w_{00} = (1-\alpha_y)(1-\alpha_x)$、$w_{10} = (1-\alpha_y)\alpha_x$、$w_{01} = \alpha_y(1-\alpha_x)$、$w_{11} = \alpha_y\alpha_x$，并记四邻点特征向量$V_{y_i, x_j} := \mathrm{value}[b,\; k_\ell(y_i, x_j),\; h,\; :]$（$i, j \in \{0, 1\}$，越界邻点按0处理）。

    - 反向算子根据梯度$\mathrm{gradOutput}$计算$\mathrm{value}$、$\mathrm{location}$、$\mathrm{attnWeight}$三个输入的梯度。记$\mathrm{gradOutput}$中head $h$的切片为$G_{b,q,h,c} := \mathrm{gradOutput}[b,\; q,\; h \times channels + c]$（gradOutput布局为$(bs, num\_queries, num\_heads \times channels)$，kernel不转置该输入）。
      1. 按注意力权重展开：

         $$
         \tilde{G}_{b,q,h,\ell,p,c} = \mathrm{attnWeight}[b, q, h, \ell, p] \cdot G_{b,q,h,c}
         $$

      2. 计算$\mathrm{value}$的梯度$\mathrm{gradValue}$（shape与value一致）：对每个采样点$(b, q, h, \ell, p)$，将其展开梯度按双线性权重累加到四个邻点位置（对所有$q$、$p$累加，越界邻点不累加）：

         $$
         \begin{aligned}
         \mathrm{gradValue}[b,\; k_\ell(y_0, x_0),\; h,\; c] &+= w_{00} \cdot \tilde{G}_{b,q,h,\ell,p,c}, \\
         \mathrm{gradValue}[b,\; k_\ell(y_0, x_1),\; h,\; c] &+= w_{10} \cdot \tilde{G}_{b,q,h,\ell,p,c}, \\
         \mathrm{gradValue}[b,\; k_\ell(y_1, x_0),\; h,\; c] &+= w_{01} \cdot \tilde{G}_{b,q,h,\ell,p,c}, \\
         \mathrm{gradValue}[b,\; k_\ell(y_1, x_1),\; h,\; c] &+= w_{11} \cdot \tilde{G}_{b,q,h,\ell,p,c}
         \end{aligned}
         $$

      3. 计算$\mathrm{attnWeight}$的梯度$\mathrm{gradAttnWeight}$，为输出梯度与采样得到的特征向量的内积：

         $$
         \mathrm{gradAttnWeight}[b, q, h, \ell, p] =
         \sum_{c} G_{b,q,h,c} \cdot
         \left( \sum_{i,j \in \{0,1\}} w_{ij} \cdot V_{y_i, x_j}[c] \right)
         $$

      4. 计算$\mathrm{location}$的梯度$\mathrm{gradLocation}$。采样点像素坐标$(x, y)$的梯度由双线性插值的一阶偏导得到：

         $$
         \nabla x_{b,q,h,\ell,p} =
         \sum_{c} \tilde{G}_{b,q,h,\ell,p,c} \,
         \big[ (V_{y_0, x_1}[c] - V_{y_0, x_0}[c])(1-\alpha_y)
             + (V_{y_1, x_1}[c] - V_{y_1, x_0}[c])\alpha_y \big]
         $$

         $$
         \nabla y_{b,q,h,\ell,p} =
         \sum_{c} \tilde{G}_{b,q,h,\ell,p,c} \,
         \big[ (V_{y_1, x_0}[c] - V_{y_0, x_0}[c])(1-\alpha_x)
             + (V_{y_1, x_1}[c] - V_{y_0, x_1}[c])\alpha_x \big]
         $$

      5. 由$x = u \cdot W_\ell - 0.5$、$y = v \cdot H_\ell - 0.5$，按链式法则缩放回归一化坐标的梯度：

         $$
         \mathrm{gradLocation}[b, q, h, \ell, p] = (\nabla u, \nabla v), \qquad
         \nabla u = W_\ell \cdot \nabla x_{b,q,h,\ell,p}, \qquad
         \nabla v = H_\ell \cdot \nabla y_{b,q,h,\ell,p}
         $$

    - 上述公式按逻辑排布（query维在第1维）书写；kernel收发的`sampling_locations`、`attention_weights`、`grad_sampling_locations`、`grad_attention_weights`四个tensor的物理排布为转置排布（见"布局约定"），语义相同，仅在维度顺序上相差一次`transpose(0, 2, 3, 4, 5, 1)`（attnWeight侧为`transpose(0, 2, 3, 4, 1)`）。

## 参数说明

<table style="undefined;table-layout: fixed; width: 970px"><colgroup>
  <col style="width: 181px">
  <col style="width: 144px">
  <col style="width: 273px">
  <col style="width: 256px">
  <col style="width: 116px">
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
      <td>value</td>
      <td>输入</td>
      <td>特征图的特征值，shape为(bs, num_keys, num_heads, channels)。对应公式中的`value`。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>value_spatial_shapes</td>
      <td>输入</td>
      <td>存储每个尺度特征图的高和宽，shape为(num_levels, 2)。对应公式中的`spatialShape`。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>value_level_start_index</td>
      <td>输入</td>
      <td>每张特征图在value的num_keys维上的起始索引，shape为(num_levels)。对应公式中的`levelStartIndex`。</td>
      <td>INT32</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>sampling_locations</td>
      <td>输入</td>
      <td>采样点位置tensor，shape为(bs, num_heads, num_levels, num_points, 2, num_queries)，倒数第2维为坐标分量（恒为2）。对应公式中的`location`。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>attention_weights</td>
      <td>输入</td>
      <td>采样点权重tensor，shape为(bs, num_heads, num_levels, num_points, num_queries)。对应公式中的`attnWeight`。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>grad_output</td>
      <td>输入</td>
      <td>正向输出output的上游梯度（反向算子的初始梯度），shape为(bs, num_queries, num_heads × channels)。对应公式中的`gradOutput`。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>grad_value</td>
      <td>输出</td>
      <td>输入value对应的梯度，shape与value一致。对应公式中的`gradValue`。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>grad_sampling_locations</td>
      <td>输出</td>
      <td>输入sampling_locations对应的梯度，shape与sampling_locations一致，即(bs, num_heads, num_levels, num_points, 2, num_queries)。对应公式中的`gradLocation`。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>grad_attention_weights</td>
      <td>输出</td>
      <td>输入attention_weights对应的梯度，shape与attention_weights一致，即(bs, num_heads, num_levels, num_points, num_queries)。对应公式中的`gradAttnWeight`。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

Ascend910B 和 Ascend910_93（910C）系列启用专用核，仅 Ascend910B2 经过真机验证，其余型号待测。此构建的 ACLNN 接口也能处理下列通道、查询、层数、头数和采样点范围以外的形状。张量维数和各输入共享维度仍须匹配。低精度特化反向覆盖 1–4 个尺度、8 个头、每头 32 通道、每层 4 个采样点，要求特征与上游梯度同为 FP16 或同为 BF16。坐标、注意力权重和梯度累加在内部使用 FP32。每层高宽须为正，整层索引区间须位于特征范围内。合法特征层上的越界采样使用零填充。

对紧凑索引形状，头数不超过 16、每头通道为 16、32、48 或 64、每头总采样点数（尺度数乘以每尺度点数）不超过 64 时，可按查询头分块。特征、坐标、权重及上游梯度可独立使用 FP16、BF16 或 FP32。确定性反向在每个查询分区内顺序累加，再按分区顺序求和，额外特征梯度缓冲区最多 64 MiB。对 FP16 和 BF16 的小特征图，前向可跨查询复用片上特征，空间总位置数最多 2048，每个头的缓存最多 65536 个特征元素，每图至少 32 个查询。单头、8 通道、单尺度、单采样点形状在每图至少 4096 个查询时也可复用此缓存。单采样点反向在非确定性模式且特征与上游梯度同精度时，可同时从缓存计算坐标与权重梯度。

- 通道数channels % 8 = 0，且channels <= 256
- 查询的数量num_queries < 500000
- 特征图的数量num_levels <= 16
- 头的数量num_heads <= 16
- 采样点的数量num_points <= 16

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                             |
|--------------|------------------------------------------------------------------------|----------------------------------------------------------------|
| aclnn调用 | [test_aclnn_multi_scale_deformable_attention_grad](./examples/test_aclnn_multi_scale_deformable_attention_grad.cpp) | 通过[aclnnMultiScaleDeformableAttentionGrad](./docs/aclnnMultiScaleDeformableAttentionGrad.md)接口方式调用aclnnMultiScaleDeformableAttentionGrad算子。    |

## 910B 和 910_93 系列前反向实现与测试

前向使用 `aclnnMultiScaleDeformableAttnFunction`，反向使用 `aclnnMultiScaleDeformableAttentionGrad`。令 B 表示批量，Q 表示每张图的查询数，S 表示各尺度空间位置数之和。ACLNN 按设备、形状、类型和确定性设置选择实现，启动块数取自当前设备的向量核数。

- 对八头、每头 32 通道、每尺度 4 个采样点的一至四尺度形状，当特征和上游梯度同为 FP16 或同为 BF16、关闭确定性模式且批量与查询数之积至少为 2000 时，可按八头一组计算反向。编码地址要求 `value.numel() < INT32_MAX` 且 `sampling_locations.numel() / 2 < INT32_MAX / 3`，后一上限使用整数除法。
- 三尺度稀疏反向让同一向量核连续处理 16 个查询，并按原子写回所需布局计算四邻点的特征梯度。`B * Q >= 4000` 且满足 `Q >= S` 或 `Q >= 4000 且 2 * Q >= S` 时，快速反向改用按头组织的特征布局。稀疏前向另外要求 `Q < S`。四尺度反向每次处理四个头，限制片上存储用量。
- 可变形状核以 16 个采样点、64 个通道为块，支持跨尺度、非对齐尾部和 64 位索引。查询头较少时可将长采样序列进一步分给多个核，前向按固定顺序合并部分和。反向默认用 FP32 原子加累加特征梯度。确定性模式由同一核按顺序处理一个批次内同一头的全部查询。常规形状仍可由原有向量核处理。

尺度数、头数、每头通道数和每尺度采样点数均由输入张量给出。同一次调用中各层共享头数、每头通道数和采样点数，各层空间高宽可以不同。实际可处理的大小取决于输入、输出与工作区能否放入设备内存。

加载 CANN 开发环境后，可在 ops-nn 根目录构建包含两个公共入口的共享库：

```bash
bash build.sh --pkg --soc=ascend910b --ops=multi_scale_deformable_attn_function,multi_scale_deformable_attention_grad
```

构建 910C 版本时将 `--soc` 设为 `ascend910_93`。两个系列共用 `dav-2201` 设备代码。

系统测试直接构造带真实形状、步长及存储偏移的 ACL 张量描述符。测试依赖 PyTorch、TorchNPU、pytest 和一张 910B 或 910_93 系列设备。设置 `MSDA_TEST_LIBRARY` 为本次构建的算子库绝对路径，`MSDA_TEST_DEVICE` 为可见设备中的逻辑编号。例如：

```bash
MSDA_TEST_LIBRARY="$PWD/build/libcust_opapi.so" MSDA_TEST_DEVICE=0 \
    python -m pytest -q vfusion/multi_scale_deformable_attention_grad/tests/st/test_aclnn_msda_dav2201.py
```

用例同时核对输出、特征梯度、采样坐标梯度和注意力权重梯度。CPU 对照用 FP64 实现四邻点插值，并复现设备对采样位置的 FP32 舍入。方向导数另由 FP64 `grid_sample` 的中心差分检查。覆盖范围包括混合精度、越界坐标、重复采样、零查询、非连续输出及相邻存储保护、快速路径阈值和跨流并发。确定性测试对重复调用的输出逐位比较。

在安装了 msSanitizer 的开发环境中，还可以运行以下设备插桩检查。它用带边界和越界坐标的真实设备输入，分别执行 FP16/BF16、1–4 个尺度、两种特征布局以及跨点、跨通道和分段归约。脚本检查四种工具的逐核结果并保留原始日志。

```bash
bash vfusion/multi_scale_deformable_attention_grad/tests/st/check_msda_dav2201_sanitizer.sh 0 /tmp/msda-device-check
```
