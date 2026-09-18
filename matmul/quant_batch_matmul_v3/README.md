# QuantBatchMatmulV3

## 产品支持情况

| 产品 | 是否支持 |
| ---- | :----:|
|Ascend 950PR/Ascend 950DT|√|
|Atlas A3 训练系列产品/Atlas A3 推理系列产品|√|
|Atlas A2 训练系列产品/Atlas A2 推理系列产品|√|
|Atlas 200I/500 A2 推理产品|x|
|Atlas 推理系列产品|√|
|Atlas 训练系列产品|x|
|Kirin X90 处理器系列产品|√|
|Kirin 9030 处理器系列产品|√|

## 功能说明

- 算子功能：完成量化的矩阵乘计算，最小支持输入维度为2维，最大支持输入维度为6维。
- 计算公式：

  - <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>、<term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>、<term>Ascend 950PR/Ascend 950DT</term>：
    - 无pertoken无bias：

      $$
      out = x1@x2 * scale + offset
      $$

    - bias INT32：

      $$
      out = (x1@x2 + bias) * scale + offset
      $$

    - bias BFLOAT16/FLOAT32（此场景无offset）：

      $$
      out = x1@x2 * scale + bias
      $$

    - pertoken无bias：

      $$
      out = x1@x2 * scale * pertokenScaleOptional
      $$

    - pertoken， bias INT32（此场景无offset）：

      $$
      out = (x1@x2 + bias) * scale * pertokenScaleOptional
      $$

    - pertoken， bias BFLOAT16/FLOAT16/FLOAT32（此场景无offset）：

      $$
      out = x1@x2 * scale * pertokenScaleOptional + bias
      $$

  - <term>Atlas 推理系列产品</term>：
    - 无pertoken、无bias：

      $$
      out = x1@x2 * scale + offset
      $$

    - 无pertoken、bias INT32：

      $$
      out = (x1@x2 + bias) * scale + offset
      $$

    - 有pertoken、无bias

      $$
      out = x1@x2 * scale * pertokenScaleOptional
      $$

    - 有pertoken、bias INT32

      $$
      out = (x1@x2 + bias) * scale * pertokenScaleOptional
      $$

    - 有pertoken、bias FLOAT32

      $$
      out = x1@x2 * scale * pertokenScaleOptional + bias
      $$

## 参数说明

<table class="tg"><thead>
  <tr>
    <th class="tg-hlb2"><span style="font-weight:700;color:var(--theme-text);background-color:var(--theme-table-header-bg)">参数名</span></th>
    <th class="tg-hlb2"><span style="font-weight:700;color:var(--theme-text);background-color:var(--theme-table-header-bg)">输入/输出/属性</span></th>
    <th class="tg-hlb2"><span style="font-weight:700;color:var(--theme-text);background-color:var(--theme-table-header-bg)">描述</span></th>
    <th class="tg-hlb2"><span style="font-weight:700;color:var(--theme-text);background-color:var(--theme-table-header-bg)">数据类型</span></th>
    <th class="tg-hlb2"><span style="font-weight:700;color:var(--theme-text);background-color:var(--theme-table-header-bg)">数据格式</span></th>
  </tr></thead>
<tbody>
  <tr>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">x1</span></td>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">输入</span></td>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">矩阵乘运算中的左矩阵。</span></td>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">INT8, INT4, HIFLOAT8, FLOAT8_E5M2, FLOAT8_E4M3FN, FLOAT4_E2M1</span></td>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">ND, FRACTAL_NZ</span></td>
  </tr>
  <tr>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">x2</span></td>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">输入</span></td>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">矩阵乘运算中的右矩阵。</span></td>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">INT8, INT4, HIFLOAT8, FLOAT8_E5M2, FLOAT8_E4M3FN, FLOAT4_E2M1</span></td>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">ND, FRACTAL_NZ</span></td>
  </tr>
  <tr>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">scale</span></td>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">输入</span></td>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">量化参数的缩放因子，对应公式的scale。</span></td>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">UINT64, FLOAT32, INT64, BF16, FLOAT8_E8M0</span></td>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">ND</span></td>
  </tr>
  <tr>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">offset</span></td>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">输入</span></td>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">量化参数的偏置因子，对应公式的offset。</span></td>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">FLOAT32</span></td>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">ND</span></td>
  </tr>
  <tr>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">bias</span></td>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">输入</span></td>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">矩阵乘运算后累加的偏置，对应公式中的bias。</span></td>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">INT32, BF16, FLOAT16, FLOAT32</span></td>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">ND</span></td>
  </tr>
  <tr>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">pertoken_scale</span></td>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">输入</span></td>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">量化参数的缩放因子，对应公式中的pertokenScaleOptional。</span></td>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">FLOAT32, FLOAT8_E8M0</span></td>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--devui-base-bg, #ffffff)">ND</span></td>
  </tr>
  <tr>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">y</span></td>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">输出</span></td>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">矩阵乘运算的计算结果。</span></td>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">FLOAT16, INT8, BF16, INT32, FLOAT32</span></td>
    <td class="tg-22a9"><span style="color:var(--theme-aide-text);background-color:var(--theme-table-header-bg)">ND</span></td>
  </tr>
</tbody></table>

- <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>、<term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>：
  - x1只支持INT8、INT4数据类型。
  - x2只支持INT8、INT4数据类型。
  - scale只支持UINT64、FLOAT32、INT64、BF16数据类型。
  - bias只支持INT32、BFLOAT16、FLOAT16、FLOAT32数据类型。
  - offset只支持FLOAT32数据类型。
  - pertoken_scale只支持FLOAT32数据类型。
  - y只支持FLOAT16和BFLOAT16数据类型。
- <term>Atlas 推理系列产品</term>：
  - x1只支持INT8数据类型。
  - x2只支持INT8数据类型。
  - scale只支持UINT64、FLOAT32数据类型。
  - bias只支持INT32数据类型，pertoken场景额外支持FLOAT32数据类型。
  - pertoken_scale只支持FLOAT32数据类型。
  - y只支持FLOAT16和INT32数据类型。
- Kirin X90/Kirin 9030 处理器系列产品：
  - x1、x2只支持INT8数据类型。
  - scale只支持UINT64、INT64数据类型。
  - offset只支持FLOAT32数据类型。
  - bias只支持INT32数据类型。
  - pertoken_scale只支持FLOAT32数据类型。
  - y只支持FLOAT16和INT8数据类型。

## 约束说明

- 不支持空tensor。
- 支持连续tensor，[非连续tensor](../../docs/zh/context/non_contiguous_tensor.md)只支持转置场景。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn接口  | [test_aclnn_quant_matmul_v3](examples/test_aclnn_quant_matmul_v3_at.cpp) | 通过<br>[aclnnQuantMatmulV3](docs/aclnnQuantMatmulV3.md)<br>[aclnnQuantMatmulV4](docs/aclnnQuantMatmulV4.md)<br>[aclnnQuantMatmulWeightNz](docs/aclnnQuantMatmulWeightNz.md)<br>[aclnnQuantMatmulV5](../quant_batch_matmul_v4/docs/aclnnQuantMatmulV5.md)<br>等方式调用QuantBatchMatmulV3算子。 |

### Arch35 MXFP8 ND 示例

[test_aclnn_quant_matmul_v5_mxfp8_nd.cpp](examples/arch35/test_aclnn_quant_matmul_v5_mxfp8_nd.cpp) 演示 Ascend 950PR/Ascend 950DT 上 M=4096、N=4096、K=128 的 MXFP8 全量化矩阵乘：

- 通过 [aclnnQuantMatmulV5](../quant_batch_matmul_v4/docs/aclnnQuantMatmulV5.md) 调用，x1、x2 均直接使用 ND 格式 `[4096, 128]`，`transposeX1=false`、`transposeX2=true`。
- x1、x2 使用 `FLOAT8_E4M3FN`；x1Scale、x2Scale 使用 `FLOAT8_E8M0`，shape 均为 `[4096, 2, 2]`；`groupSizeM/N/K = 1/1/32`。
- 使用 `std::mt19937` 和固定种子 `20260914`，在同一标准库实现中可复现。x1、x2 从 `[-2, 2]`、步长 `0.125` 的 33 个 E4M3FN 可精确表示的数值中均匀抽样；每个 K 分组的 scale 从 `{0.5, 1.0, 2.0}` 中均匀抽样，反量化后的输入范围为 `[-4, 4]`。
- 输出为 BF16 `[4096, 4096]`。CPU 从实际 FP8 数据及分组 scale 计算参考结果，逐项检查全部输出，容差为 `abs(reference) / 256 + 1e-6`，并拒绝非有限值。成功打印最大绝对误差及 `PASS`，失败返回非零状态；全量 CPU 校验开销为 `O(M*N*K)`，不应计入 NPU 性能耗时。

编译与运行请参考[编译与运行样例](../../docs/zh/context/compile_and_run_sample.md)，将示例源文件替换为上述文件。

### Arch35 MXFP8 WeightNZ 示例

下面两个独立示例均使用 M=4096、N=4096、K=128，保持上述 ND 示例的随机输入、scale、转置属性和 BF16 全量 CPU 校验规则。x1 为 ND，x2 从 ND `[4096, 128]` 经 `aclnnNpuFormatCast` 转换为 NZ 后接入 `aclnnQuantMatmulWeightNz`，NZ 内存按接口返回的物理 shape 分配。

| 示例 | 执行方式 |
| --- | --- |
| [test_aclnn_quant_matmul_weight_nz_mxfp8.cpp](examples/arch35/test_aclnn_quant_matmul_weight_nz_mxfp8.cpp) | ACLNN 两段式接口，直接执行 WeightNZ。 |
| [test_aclgraph_quant_matmul_weight_nz_mxfp8.cpp](examples/arch35/test_aclgraph_quant_matmul_weight_nz_mxfp8.cpp) | ACL Graph 捕获一次 WeightNZ 计算，回放 3 次，然后校验最后一次输出。 |

ACL Graph 示例要求 CANN 提供 `aclmdlRICaptureBegin`、`aclmdlRICaptureEnd`、`aclmdlRIExecuteAsync` 和 `aclmdlRIDestroy` 接口。参考[捕获接口说明](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/920beta2/API/runtimeapi/aclcppdevg_03_1782.html)。权重格式转换、数据拷贝、workspace 查询及分配均在捕获前完成；每次回放前清空输出，回放后同步，模型在张量及 workspace 释放前销毁。

两个文件分别作为独立可执行程序编译，编译流程同上。CPU 校验及权重格式转换不应计入矩阵乘性能耗时。
