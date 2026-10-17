# SoftmaxGradExt

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id1 -->

- soc_version `ascend350`（与 ascend950 同为 arch35 架构）：支持

## 功能说明

- 接口功能：SoftmaxGradExt 是 softmax 反向梯度与缩放因子的融合计算算子（Mul + ReduceSum + Sub + Mul 四元子图的算子级融合形态），沿 `axes` 指定的归约轴 R 完成 softmax 反传梯度计算，并逐元素乘以缩放因子 x2。
- 计算公式：记 `grad` 为上游梯度、`x1` 为 softmax 前向输出、`x2` 为缩放因子，沿 R 轴的归约和为

  $$
  s = \sum_{r \in R} (grad \odot x1)
  $$

  则输出为

  $$
  y = (grad \odot x1 - x1 \odot s) \odot x2
  $$

  上述公式等价于 $y = x1 \odot (grad - s) \odot x2$，其中 $\odot$ 为逐元素乘，$s$ 沿 `axes` 指定的单一归约轴做求和（其余轴保持）。
- 归约轴 `axes` 支持输入 shape 内的**任意单一合法轴**（取值域 `[-ndim, ndim-1]`，负轴自动归一化，属性缺省取 -1 即最后一维）。按归约轴位置不同分为两类计算场景：
  - **ar 场景（尾轴归约）**：`axes` 指向最后一维，归约轴位于数据尾部；
  - **ara 场景（中间轴归约）**：`axes` 指向非最后一维，归约轴位于数据中间，此时输入按合轴规则折叠为 `[A1, R, A0]` 三段（A1 为 axes 之前各维乘积、R 为 axes 维、A0 为之后各维乘积），A0 > 1。
- 该算子通常经图优化入口产生：网络中的 Mul + ReduceSum + Sub + Mul 子图可由 [SoftmaxGradExtFusionPass](./SoftmaxGradExtFusionPass.md) / [SoftmaxGradExtV2FusionPass](./SoftmaxGradExtV2FusionPass.md) 自动融合为本算子（融合入口的 axes 约束见[约束说明](#约束说明)）；也可通过 GE 原生算子接口直接构图调用，此时 `axes` 可取任意单一合法轴。

## 接口原型

本算子无独立的 aclnn 两段式接口，调用入口为 GE 图（原生算子原型或 fusion pass 融合产物）：

```cpp
// GE 原生算子原型（op_graph/softmax_grad_ext_proto.h）
REG_OP(SoftmaxGradExt)
    .INPUT(grad, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .INPUT(x1, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .INPUT(x2, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .ATTR(axes, Int, 1)
    .ATTR(keep_dims, Bool, true)
    .OP_END_FACTORY_REG(SoftmaxGradExt)
```

```cpp
// kernel 侧入口（op_kernel/softmax_grad_ext_apt.cpp，tiling key 分发）
extern "C" __global__ __aicore__ void softmax_grad_ext(
    GM_ADDR grad, GM_ADDR x1, GM_ADDR x2, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);
```

> 关于 `axes` 缺省值的说明：算子 OP 定义（`op_host/softmax_grad_ext_def.cpp`）中 `axes` 为可选属性、注册默认值为 -1，属性未下发时 tiling 按 -1 处理（归一化后为最后一维）；上述 GE 原生原型（proto.h）的注册默认值为 1，两处默认值存在差异。因此**构造图时建议显式设置 `axes`**，避免依赖缺省行为产生歧义。

## 参数说明

| 参数 | 输入/输出/属性 | 类型 | 描述 |
|------|----------------|------|------|
| grad | 输入 | Tensor（FLOAT16/FLOAT32/BFLOAT16） | 上游梯度，即上一层传回的 dy。shape 任意 1D~6D，格式 ND。 |
| x1 | 输入 | Tensor（FLOAT16/FLOAT32/BFLOAT16） | softmax 前向输出（乘子）。与 grad 同 shape、同 dtype，格式 ND。 |
| x2 | 输入 | Tensor（FLOAT16/FLOAT32/BFLOAT16） | 逐元素缩放因子。支持两种形态：与 grad 同 shape 同 dtype 的张量；或 shape 为 (1,) 的单元素张量（标量形态，kernel 内广播到全量）。 |
| y | 输出 | Tensor（FLOAT16/FLOAT32/BFLOAT16） | 输出梯度，与 grad 同 shape、同 dtype，格式 ND。 |
| axes | 属性 | Int，缺省 -1 | 归约轴。取值域 [-ndim, ndim-1]（ndim 为输入维度数），负轴自动归一化（如 -1 即最后一维）；仅支持单一轴。越界时 tiling 校验报错。 |
| keep_dims | 属性 | Bool，缺省 true | 是否保留归约维。当前仅支持 true，输出恒与输入同 shape。 |

## 支持数据类型

| 数据类型 | 说明 |
|----------|------|
| float32 | kernel 内以 fp32 寄存器直接计算并存储。 |
| float16 | 载入后按 `DIST_UNPACK_B16` 展开并 Cast 到 fp32 计算，结果经 `CAST_RINT`（RNE 舍入）回转 fp16 存储。 |
| bfloat16 | 与 float16 相同的展开/Cast 计算路径，结果回转 bfloat16 存储。 |

三个输入与输出的 dtype 必须一致（tiling 侧校验）；fp16/bf16 的中间计算均在 fp32 精度完成。

## 约束说明

- shape 约束：
  - 输入维度为 1D~6D，超过 6 维 tiling 校验报错。
  - 不支持空 Tensor（维度数为 0 报错），且每一维长度必须大于 0。
  - grad、x1、y 三者 shape 必须一致；x2 为与 grad 同 shape 的张量，或 shape 为 (1,) 的单元素张量。
- 数据类型约束：grad、x1、x2、y 四者 dtype 一致，且仅支持 FLOAT16、FLOAT32、BFLOAT16。
- 格式约束：输入输出均为 ND 格式。
- 属性约束：
  - `axes` 仅支持单一轴，取值范围 [-ndim, ndim-1]；属性缺省时按 -1 处理（归一化后为最后一维）。
  - `keep_dims` 仅支持 true；无论取值如何，输出恒与输入同 shape（infershape 直接透传输入 shape）。
- 归约维长度 R == 1 时，输入按 `(1, 1, A1·A0)` 退化处理（A0 吸收 A1），正常路由计算。
- workspace：算子运行不依赖额外 workspace（tiling 下发 workspace 大小为 0）。

**与融合入口（fusion pass）的 axes 差异**：本算子的原生接口已支持任意单一合法轴（含中间轴的 ara 场景）；但 [SoftmaxGradExtFusionPass](./SoftmaxGradExtFusionPass.md) / [SoftmaxGradExtV2FusionPass](./SoftmaxGradExtV2FusionPass.md) 融合入口的匹配约束**仍要求 ReduceSum 的 axis 为 -1 或最后一维**，即融合入口仅覆盖 ar（尾轴归约）场景，未随算子本体放开。需要中间轴归约（ara 场景）时，应通过 GE 原生算子接口直接构图调用本算子并显式传入 `axes`。

## 计算场景与实现路由（arch35）

tiling 阶段将输入 shape 按 `axes` 归一化后合轴为 `(A1, R, A0)`：axes 之前各维乘积为 A1，axes 维为 R，之后各维乘积为 A0。R == 1 时退化为 `(1, 1, A1·A0)`。arch35（ascend950 / ascend350）按下列五模板互斥路由（priority 升序逐一探测，首个 capable 且 tiling 成功的模板生效）：

| 序 | 模板 | priority | tilingKey | 触发条件（合轴后） | 适用场景 |
|----|------|----------|-----------|--------------------|----------|
| 1 | ar_small_r | 50 | 500 | A0 == 1 且 R ≤ 16 且（R ≤ 8 或 dtype 非 fp32） | 尾轴归约、归约长度很小 |
| 2 | ar_full_load | 100 | 1000 | A0 == 1 且 R ≤ 16384 | 尾轴归约、R 全量载入 UB |
| 3 | ar_recompute | 200 | 2000 | A0 == 1 | 尾轴归约、大 R 重计算 |
| 4 | ara_full_load | 300 | 10000 | A0 > 1，且 R 可全量载入 UB（见下表） | 中间轴归约、R 全量载入 |
| 5 | ara_recompute | 400 | 20000 | A0 > 1 | 中间轴归约、大 R 重计算 |

ara 两个模板（tilingKey 10000 / 20000）为本版本新增。模板 4 在 `DoOpTiling` 中按 UB 容量推导 `factorMax`，若 `factorMax ≤ 0`（R 过大无法全量载入）则以 `GRAPH_PARAM_INVALID` 让位，流转到模板 5。三输入（grad/x1/x2）的 in-queue UB 计量按每元素 `dtypeSize × 3` 计，两模板的 R 分界如下（按 ascend950 AIV 单核可用 UB 245760B、向量寄存器宽 256B 推导，分界由 UB 容量公式推导而非硬编码）：

| 数据类型 | ara_full_load（tilingKey 10000） | ara_recompute（tilingKey 20000） |
|----------|----------------------------------|----------------------------------|
| float32 | R ≤ 119 | R ≥ 120 |
| float16 / bfloat16 | R ≤ 95 | R ≥ 96 |

两模板的归约实现与同仓 [softmax_grad](../../softmax_grad/README.md) 算子 ara 场景完全一致：ara_full_load 使用框架归约 `AscendC::ReduceSum`（RA pattern）对 `[R, A0]` 布局单次归约；ara_recompute 按 128 行二分累加分块（ProcessMainBlock / ProcessFoldBlock / ProcessSummation + cache 二分树累加）后归约，并以重读输入的方式分块输出。x2 为 (1,) 标量形态时，kernel 仅搬运 1 个元素并整块广播（Duplicate），节省一份搬入量。

## 返回值 / 错误码

算子经 GE 图调用，tiling 阶段完成入参校验，出现以下场景时报错（VECTOR_INNER_ERR_REPORT_TILIING 上报，图编译/执行失败）：

| 校验项 | 报错场景 |
|--------|----------|
| 维度数 | 输入维度数大于 6。 |
| 维度数 | 输入为空 Tensor（维度数为 0）。 |
| shape | 某一维长度 ≤ 0。 |
| shape | grad / x1 / y（x2 非标量形态时含 x2）的 shape 不一致。 |
| dtype | 三输入与输出 dtype 不一致。 |
| dtype | dtype 不属于 FLOAT16 / FLOAT32 / BFLOAT16。 |
| axes | axes 越界，不在 [-ndim, ndim-1] 范围内。 |

## 调用示例

通过 GE 原生构图调用（中间轴归约的 ara 场例，`axes=1`）：

```cpp
#include "graph.h"
#include "op_graph/softmax_grad_ext_proto.h"  // REG_OP(SoftmaxGradExt)

using namespace ge;

// 输入 shape (205, 76, 204)，axes=1：A1=205, R=76, A0=204 → ara 场景
auto grad = op::Data("grad");
auto x1   = op::Data("x1");
auto x2   = op::Data("x2");     // 与 grad 同 shape；标量形态时 shape 为 (1,)

auto softmaxGradExt = op::SoftmaxGradExt("softmaxGradExt_1");
softmaxGradExt.set_input_grad(grad);
softmaxGradExt.set_input_x1(x1);
softmaxGradExt.set_input_x2(x2);
softmaxGradExt.set_attr_axes(1);         // 任意单一合法轴，此处为中间轴；建议始终显式设置
softmaxGradExt.set_attr_keep_dims(true);

// 输出描述：与 grad 同 shape、同 dtype（如 (205, 76, 204), ND, DT_FLOAT）
TensorDesc yDesc(ge::Shape({205, 76, 204}), FORMAT_ND, DT_FLOAT);
softmaxGradExt.update_output_desc_y(yDesc);

// 将 softmaxGradExt 作为图输出节点，随 Graph 编译执行
```

完整的最小可运行工程（构图 + 输入构造 + GE 执行）可参考仓内同类原生算子示例 `activation/confusion_softmax_grad/examples/test_geir_confusion_softmax_grad.cpp` 的结构，替换算子类型、输入个数与属性即可。x2 标量形态时，输入数据为长度 1 的张量，kernel 内自动广播。

仓内 ST 用例（`tests/st/arch35/ttk_kernel_softmax_grad_ext_st.csv`）覆盖 fp16/fp32/bf16 × ar/ara 各模板 × x2 标量/同 shape 形态，axes 取值含中间轴（0/1/2/3）与负轴归一化场景，可作为入参组织的参照。

## 支持芯片

| 项目 | 内容 |
|------|------|
| soc_version | ascend950、ascend350 |
| 架构 | arch35（DAV_3510），AIV 矢量算子（RegBase 实现） |
| CANN 版本 | cann-9.3.0 及以上 |

## 性能说明

本算子 ara 场景的实现与同仓 softmax_grad 算子 ara 场景同构（tiling 切分与归约路径完全移植），其分界策略与多核均分设计见上文路由表。本仓当前无 NPU 环境，性能实测数据待上板采集后补充；ara 场景的备跑采集框架与用例说明见 `tests/perf/README.md`。
