# ApplyAdamD

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR/Ascend 950DT</term>   |     √    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>  |     √    |
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2 推理产品</term>    |     ×    |
|  <term>Atlas 推理系列产品</term>     |     √    |
|  <term>Atlas 训练系列产品</term>    |     √    |

## 功能说明

- 算子功能：根据Adam算法更新变量"var"。此算子与ApplyAdam计算逻辑相同，但额外输出更新后的m和v。

- 计算公式：

  $$
  lr\_t = lr \times \frac{\sqrt{1 - beta2\_power}}{1 - beta1\_power}
  $$

  $$
  m = m + (1 - beta1) \times (grad - m)
  $$

  $$
  v = v + (1 - beta2) \times (grad \times grad - v)
  $$

  - 若use_nesterov = True:

    $$
    var = var - lr\_t \times \frac{m \times beta1 + (1 - beta1) \times grad}{\epsilon + \sqrt{v}}
    $$

  - 若use_nesterov = False:

    $$
    var = var - lr\_t \times \frac{m}{\epsilon + \sqrt{v}}
    $$

  **说明**: 上述公式中的 regrouped 形式与教科书形式 `m_new = beta1 * m + (1 - beta1) * grad` 数值等价，golden 参考实现采用等价的教科书形式。

## 参数说明

<table style="table-layout: fixed; width: 910px"><colgroup>
<col style="width: 170px">
<col style="width: 170px">
<col style="width: 200px">
<col style="width: 200px">
<col style="width: 170px">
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
    <td>var</td>
    <td>输入</td>
    <td>待更新的参数张量，应来自Variable。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>m</td>
    <td>输入</td>
    <td>一阶矩估计，应来自Variable。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>v</td>
    <td>输入</td>
    <td>二阶矩估计，应来自Variable。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>beta1_power</td>
    <td>输入</td>
    <td>beta1的幂次，标量。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>beta2_power</td>
    <td>输入</td>
    <td>beta2的幂次，标量。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>lr</td>
    <td>输入</td>
    <td>学习率，标量。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>beta1</td>
    <td>输入</td>
    <td>一阶矩估计的衰减率，标量。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>beta2</td>
    <td>输入</td>
    <td>二阶矩估计的衰减率，标量。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>epsilon</td>
    <td>输入</td>
    <td>用于数值稳定性的小常数，标量。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>grad</td>
    <td>输入</td>
    <td>梯度张量。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>use_locking</td>
    <td>属性</td>
    <td>是否使用锁机制保护更新操作，默认为False。</td>
    <td>Bool</td>
    <td>-</td>
    </tr>
    <tr>
    <td>use_nesterov</td>
    <td>属性</td>
    <td>是否使用Nesterov加速梯度，默认为False。</td>
    <td>Bool</td>
    <td>-</td>
    </tr>
    <tr>
    <td>var</td>
    <td>输出</td>
    <td>更新后的参数张量。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>m</td>
    <td>输出</td>
    <td>更新后的一阶矩估计。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>v</td>
    <td>输出</td>
    <td>更新后的二阶矩估计。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
</tbody></table>

## 约束说明

**形状约束**：
- 张量输入 `var`、`m`、`v`、`grad` 必须具有相同的形状。
- 标量输入 `beta1_power`、`beta2_power`、`lr`、`beta1`、`beta2`、`epsilon` 必须为标量（shape 为 `()` 或 `(1,)`）。
- 支持 rank 范围：`var`/`m`/`v`/`grad` 的 rank ∈ [0, 8]；标量输入 rank ∈ {0, 1}。
- 支持每维大小范围：[1, INT64_MAX]。
- 不支持空 Tensor（任一维为 0 的张量）：tiling 阶段检测到零长度维将返回失败。

**动态 Shape 支持**：
- 支持动态维度（-1）：张量输入可声明部分或全部维度为 -1，运行时绑定实际大小。
- 支持动态 Rank（[-2]）：张量输入可声明为动态 Rank，运行时绑定实际秩。
- 标量输入支持 shape 为 `(1,)` 或 `()` 的静态/动态描述。

**数据类型约束**：
- 全部输入（10 个）与全部输出（3 个）必须与 `var` 的 dtype 保持一致。
- 支持的 dtype：FLOAT16、BFLOAT16、FLOAT32。
- FP16/BF16 输入在 kernel 内部升精度至 FP32 计算，结果舍入回写至原 dtype。

**存储布局**：
- 数据格式：仅支持 FORMAT_ND（连续内存）。
- 非连续 Tensor：不支持非连续存储布局（stride 非默认、带偏移视图）的输入，若传入将返回错误。
- 输出独立：输出 `var`/`m`/`v` 为独立分配的输出张量，不与输入共享内存（非原地操作）。

**数值边界行为**：
- `beta1_power = 1` 时分母 `1 - beta1_power = 0`，除法产生 Inf 或 NaN（按 IEEE 754 语义）。
- `v < 0` 时 `sqrt(v)` 未定义，结果为 NaN。
- NaN/Inf 输入按 IEEE 754 传播规则传播至输出；计算为确定性实现（相同输入产生相同输出）。

**属性语义**：
- `use_locking`：当前实现中该属性被 tiling 读入但 kernel 无锁操作，暂不生效。
- `use_nesterov`：为 True 时使用 Nesterov 动量公式计算 var 更新。

**错误处理**：
- dtype 不一致：Host tiling 阶段检查，返回错误码 EZ9999997（PARAM_INVALID）并记录日志 "Their dtypes should be the same"。
- 标量参数非标量：tiling 阶段检查，返回 EZ9999997 并记录 "Input {param} must be scalar."。
- 形状不一致：由共享 ElewiseTiling 框架检查，失败返回 GRAPH_FAILED。
- 零长度维：ElewiseTiling 检测到零维返回 "elewiseTiling dim can not be 0"。
- 错误码参考：参见仓库根目录 `docs/error_codes.md`（待补充）。

## 调用说明

| 调用方式 | 样例代码 | 说明 |
|----------|---------|------|
| GE图模式 | [test_geir_apply_adam_d](./examples/test_geir_apply_adam_d.cpp) | 通过[算子IR](./op_graph/apply_adam_d_proto.h)构图方式调用ApplyAdamD算子。 |

**编译与运行**：

1. 编译示例：
   ```bash
   cd /path/to/ops-nn
   bash build.sh --only=apply_adam_d
   ```
   编译产物：`build/intermediates/host/optim/apply_adam_d/examples/test_geir_apply_adam_d`

2. 运行示例（需在配置 CANN 环境后执行）：
   ```bash
   source /usr/local/Ascend/ascend-toolkit/set_env.sh
   ./build/intermediates/host/optim/apply_adam_d/examples/test_geir_apply_adam_d dummy
   ```
   注：示例需要一个命令行参数（内容无实际意义，仅作占位），如上述 `dummy`。

3. 输出：示例将打印 3 个输出张量的内容并保存为 bin 文件（`tc_ge_irrun_test_0008_npu_output_*.bin`）。
