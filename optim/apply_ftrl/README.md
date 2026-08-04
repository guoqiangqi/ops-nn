# ApplyFtrl

## 产品支持情况

|产品             |  是否支持  |
|:-------------------------|:----------:|
|  <term>Ascend 950PR/Ascend 950DT</term>   |     √    |
|  <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>   |     √    |
|  <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>     |     √    |
|  <term>Atlas 200I/500 A2 推理产品</term>    |     ×    |
|  <term>Atlas 推理系列产品</term>     |     √    |
|  <term>Atlas 训练系列产品</term>    |     √    |

## 功能说明

- 算子功能：根据Ftrl-proximal方案更新变量"var"。

- 计算公式：

  $$
  accum\_new = accum + grad \times grad
  $$

  $$
  linear = linear + grad - \frac{accum\_new^{-lr\_power} - accum^{-lr\_power}}{lr} \times var
  $$

  $$
  quadratic = \frac{accum\_new^{-lr\_power}}{lr} + 2 \times l2
  $$

  - 若 $|linear| > l1$:

    $$
    var = \frac{sign(linear) \times l1 - linear}{quadratic}
    $$

  - 否则:

    $$
    var = 0.0
    $$

  $$
  accum = accum\_new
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
    <td>var</td>
    <td>输入</td>
    <td>待更新的参数张量，应来自Variable。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>accum</td>
    <td>输入</td>
    <td>梯度累积值，应来自Variable。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>linear</td>
    <td>输入</td>
    <td>校正项，应来自Variable。</td>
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
    <td>lr</td>
    <td>输入</td>
    <td>缩放因子，标量。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>l1</td>
    <td>输入</td>
    <td>L1正则化系数，标量。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>l2</td>
    <td>输入</td>
    <td>L2正则化系数，标量。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>lr_power</td>
    <td>输入</td>
    <td>缩放因子的幂次，标量。</td>
    <td>BFLOAT16、FLOAT16、FLOAT</td>
    <td>ND</td>
    </tr>
    <tr>
    <td>use_locking</td>
    <td>属性</td>
    <td>是否使用锁机制保护更新操作，默认为False。仅支持False。</td>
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
</tbody></table>

## 约束说明

- 输入张量 var/accum/linear/grad 必须具有相同的形状和数据类型。
- lr/l1/l2/lr_power 为标量（0D 或 shape size 为 1），数据类型须与 var 一致。
- var/accum/linear 为原地（in-place）更新，输出即回写到原输入张量。

## 实现说明

本算子面向 <term>Ascend 950PR</term>（DAV_3510 / arch35）的核内实现要点如下：

- **计算 kernel 路线**：手写 RegBase（SIMD-Regbase）kernel（`op_kernel/arch35/apply_ftrl_regbase.h`，`ApplyFtrlRegbase::Kernel<DTYPE_VAR>`），采用 **depth-2 ping-pong 双缓冲（DB）+ 三路 VF 拆分**：
  - VF1：accum 累积 + 双 Power（`accum^(-lr_power)`，经 `Exp((-lr_power)*Ln(accum))` 分解）
  - VF2：linear 更新 + quadratic 计算
  - VF3：sign 分支 + var 回写
  - 跨 VF 中间量通过 fp32 carrier（单缓冲）传递以保证位精度。DB 用于隐藏 MTE2→V→MTE3 的 DMA 时延（非带宽瓶颈，HBM 利用率 <2.5%）。
- **图入口派发**：图算子入口（`op_kernel/arch35/apply_ftrl.cpp`）派发上述生产 RegBase kernel（`ApplyFtrlRegbase::Kernel<DTYPE_VAR>`），**不再走 atvoss DAG（ElementwiseSch）**，使 DB+3vf 优化随部署图路径生效。
- **Host Tiling**：核间切分（blockNum/blockFormer，最多 56 核）仍复用 atvoss `ElewiseBaseTiling::DoTiling`；在其基础上通过 `ClampUbFormerForRegbase` 将 ubFormer 回夹到 RegBase kernel 的真实 UB 占用（fp32=3072/216KB，fp16&bf16=4096/176KB；arch35 UB 248KB），避免大 shape 下 UB 溢出。
- **TilingKey**：schMode key 空间收敛为**单值**（仅保留 `SCH_MODE_0`），每 dtype 仅注册唯一 kernel 实例（消除冗余的 `apply_ftrl<1>`）。
- **性能概览**：相较此前 RegBase 基线（numel=4194304），fp32 约 **2.02×**、fp16&bf16 约 **1.77×**；图算子级 fp32/fp16/bf16 × {4096, 4194304} 共 6 用例精度重验全部通过。
- **调用路线**：Route-B（不暴露 aclnn / op_api / torch_npu），通过图模式或 Kernel 直调工程验证。

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| 图模式调用 | [test_geir_apply_ftrl](./examples/test_geir_apply_ftrl.cpp)   | 通过[算子IR](./op_graph/apply_ftrl_proto.h)构图方式调用ApplyFtrl算子。 |
| Kernel 直调 | [kernel_direct_apply_ftrl](./examples/kernel_direct_apply_ftrl/)   | Kernel 直调工程，直接 `#include` 生产 RegBase kernel（反映 DB+3vf），在 NPU 上验证三路原地回写精度。 |
