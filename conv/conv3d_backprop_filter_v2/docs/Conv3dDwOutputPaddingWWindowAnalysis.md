# Conv3DBackpropFilterV2 dw output_padding W 窗口修正分析

## 1. 范围与结论

- 算子：`Conv3DBackpropFilterV2`（dw / gradWeight）
- 路径：arch35（Ascend 950PR/950DT），非 splitKernelHW
- 关联提交：`c4867d0a8 fix(conv3d_backprop_filter_v2): 修复 arch35 dw 非切分路径 outputPadding>=stride 的 W 维精度错误`

核心结论：

- `output_padding` 只参与 host shape 校验，没有传入 kernel。
- 当 `output_padding` 使 W 方向的自然反推宽度与真实 `wo` 不一致时，旧的非切分 B1 装载仍按自然宽度 `wi` 拷贝，导致 B 矩阵每行的 K 元素数与 A 矩阵不一致，表现为 W 边界精度错误。
- 修复方式：在 kernel 内用真实 `wo` 反算 B1 的 W 窗口，复用 splitW 的 `updateParasForSplitW` 逻辑，修正 `l1W`、`padList` 和 B 的 GM 起始地址；A 矩阵保持不变。

## 2. GEMM 维度

dw 计算逻辑上是一个 GEMM：

```text
dW[M, N] = A[K, M]^T * B[K, N]      // 逻辑形状
```

| 维度 | 含义 | 代码来源 |
|---|---|---|
| M | `Cout` | `singleShapeCout_` |
| N | `Cin * Dk * Hk * Wk` | `singleShapeCin_ * singleShapeDk_ * hwK_`，其中 `hwK_ = hk * wk` |
| K | `dout * ho * wo` | `dout` 由 `batchDout` 循环处理，每个 `dout` 的 K = `ho * wo` |

关键点：

- 卷积核的 `Dk/Hk/Wk` 不是 K 维，它们是输出权重的展开维，属于 N。
- 真正被归约的是前向输出空间位置 `(dout, ho, wo)`。
- 每个 `dout` 的 K 在代码中为：

```cpp
singleCoreHoWo = singleShapeHo_ * tiling_->wo;
kIter_ = Ceil(singleCoreHoWo, baseK);
tailK_ = singleCoreHoWo - baseK * (kIter_ - 1);
```

`dout` 通过 `batchDout` 循环累加到同一个 L0C，因此总 K = `dout * ho * wo`。

K 的展开顺序是 H 外层、W 内层：

```text
K_index = ho * wo + wo_idx
```

因此从 K 块反查 H 起点时使用：

```cpp
b1SrcKAlign = kbStepIdx * kbl1_;
b1SrcHo     = b1SrcKAlign / singleShapeWo_;
```

只要 `wo` 与 B 实际每行生成的 W 元素数不一致，K 的展开就会错位。

## 3. 关键字段解释

### 3.1 形状与卷积参数

| 字段 | 含义 |
|---|---|
| `di / hi / wi` | kernel 输入 0（`x`）的 D/H/W |
| `dout / ho / wo` | kernel 输入 2（`out_backprop`）的 D/H/W |
| `dk / hk / wk` | 卷积核 D/H/W |
| `strideD / strideH / strideW` | 步长 |
| `dilationD / dilationH / dilationW` | 膨胀系数 |
| `padFront / padBack` | D 方向前后 pad |
| `padUp / padDown` | H 方向上下 pad |
| `padLeft / padRight` | W 方向左右 pad |

注意：转置卷积 dw 在 aclnn 层做了角色互换：

```cpp
CallConv3DBackpropFilter(inputTensor.gradOutput, weight, inputTensor.input, ...)
```

因此 kernel 侧：

- `wi/hi/di` 对应前向输出（gradOutput），通常较大；
- `wo/ho/dout` 对应前向输入（input），通常较小。

### 3.2 展开步长

| 字段 | 公式 | 用途 |
|---|---|---|
| `hwK_` | `hk * wk` | 单 D 平面的卷积核面积 |
| `dhwK_` | `hk * wk * dk` | 整个卷积核体积 |
| `hwO_` | `ho * wo` | 单 D 平面的输出面积 |
| `dhwO_` | `ho * wo * dout` | 整个输出体积 |
| `hwI_` | `hi * wi` | 单 D 平面的输入面积 |
| `dhwI_` | `hi * wi * di` | 整个输入体积 |

这些字段主要用作 GM 地址步长，例如 A（out_backprop）按 `dhwO_` 跨 batch/dout，B（x）按 `dhwI_` 跨 batch/di。

### 3.3 `strideKernelDilationW`

定义：

```cpp
strideKernelDilationW = (wk - 1) * dilationW + 1 - strideW;
```

记：

```text
dilatedKernelW = (wk - 1) * dilationW + 1
strideKernelDilationW = dilatedKernelW - strideW
```

它的作用是把 `(wo - 1) * stride` 中的 `-1` 吸收掉：

```text
(wo - 1) * strideW + dilatedKernelW
= wo * strideW + (dilatedKernelW - strideW)
= wo * strideW + strideKernelDilationW
```

因此代码可以直接用：

```cpp
singleShapeWi = singleShapeWo_ * strideW + strideKernelDilationW;
```

得到“产生 `singleShapeWo_` 个输出列所需的输入宽度”。

H 方向同理：

```cpp
hiCopyLen = ho * strideH + strideKernelDilationH;
```

`strideKernelDilationW` 可以为负数。例如 `wk=1, dilationW=1, strideW=2` 时：

```text
strideKernelDilationW = 1 - 2 = -1
singleShapeWi = wo * 2 - 1 = (wo - 1) * 2 + 1
```

对 1x1 卷积是正确的。

### 3.4 `b1WEff` 与 `b1NaturalW`

定义：

```cpp
b1WEff = wi + padLeft + padRight;
b1NaturalW = (b1WEff - strideKernelDilationW - strideW) / strideW + 1;
```

化简：

```text
b1NaturalW
= (wi + padLeft + padRight - dilatedKernelW) / strideW + 1
```

其中除法是整数除法（向下取整）。

`b1NaturalW` 是给定输入宽度 `wi`、pad、卷积核、dilation、stride 时，W 方向自然应该有多少个输出位置。

- `b1` 指 B1（L1 上的 B 矩阵缓冲区）；
- `Natural` 表示“不考虑 output_padding 的自然反推宽度”。

当 `output_padding = 0` 时，host 的 `CheckGradOutputShape` 会保证：

```text
b1NaturalW == wo
```

当 `output_padding != 0` 且它让整数除法的 floor 结果发生变化时：

```text
b1NaturalW != wo
```

此时旧的 B1 装载路径与 A 矩阵的 K 维不再一致。

### 3.5 W 窗口相关字段

| 字段 | 含义 |
|---|---|
| `splitWo` | tiling 给定的 W 切分大小 |
| `isSplitWo_` | `splitWo != wo`，表示 W 方向被切分 |
| `woIterateTimes` | W 方向迭代次数：`Ceil(wo, splitWo)`；非切分时为 1 |
| `splitWoIdx` | 当前 W 窗口编号 |
| `startWo` | 当前 W 窗口在输出 W 方向的起点：`splitWoIdx * splitWo` |
| `singleShapeWo_` | 当前窗口覆盖的输出 W 列数；非切分时等于 `wo` |
| `singleShapeWi` | 产生 `singleShapeWo_` 列所需的输入 W 宽度：`(singleShapeWo_-1)*strideW + dilatedKernelW` |
| `b1SrcWiLeftOffGm` | 窗口左边界相对 GM 输入起始的偏移：`startWo*strideW - padLeft` |
| `b1SrcWiRightOffGm` | 窗口右边界超出输入右界的量：`singleShapeWi - padLeft - wi` |
| `load3d_.padList[0]` | 左 pad，由 `b1SrcWiLeftOffGm < 0` 得到 |
| `load3d_.padList[1]` | 右 pad，由 `b1SrcWiRightOffGm > 0` 得到 |
| `load3d_.padList[2]` | 上 pad（H 方向） |
| `load3d_.padList[3]` | 下 pad，初始化时置 255 作为兼容上限 |
| `load3d_.l1W` | L1 上实际有效的输入 W 宽度：`singleShapeWi - padList[0] - padList[1]` |
| `out2B1SrcAddr` | 当前窗口 B 在 GM 上的起始地址 |

`padList` 表示当前窗口实际需要的 pad，而不是原始 pad。

B1 从 GM 只拷贝有效像素，LOAD3D 在 L1 展开为 im2col 时再把 pad 补回。

### 3.6 K 循环字段

| 字段 | 含义 |
|---|---|
| `baseK` | 一次 Mmad 的 K 基本块大小 |
| `kIter_` | 当前 `dout` 下 K 的迭代次数：`Ceil(singleShapeHo_*wo, baseK)` |
| `tailK_` | 最后一个 K 基本块的实际长度 |
| `stepKa / stepKb` | A/B 在 L1 上一次驻留几个 K 基本块 |
| `kal1_` | `stepKa * baseK` |
| `kbl1_` | `stepKb * baseK` |
| `stepKaRound` | `Ceil(kIter_, stepKa)` |
| `stepKbRound` | `Ceil(kIter_, stepKb)` |
| `curMKL1Idx` | `stepKaRound * curMIdx_`，当前 M 块在 K 方向的 L1 起始 step |
| `curNKL1Idx` | `stepKbRound * curNIdx_`，当前 N 块在 K 方向的 L1 起始 step |
| `baseUseK_` | 本次 Mmad 实际使用的 K 长度（尾块时为 `tailK_`） |

### 3.7 H 窗口字段

| 字段 | 含义 |
|---|---|
| `b1SrcKAlign` | 当前 B1 的 K 块起始位置：`kbStepIdx * kbl1_` |
| `b1SrcHo` | 该 K 块对应的输出 H 行：`b1SrcKAlign / singleShapeWo_` |
| `b1SrcHoGm` | `b1SrcHo + hoStartIdx_` |
| `b1SrcHiGm` | 对应输入 H 起点：`b1SrcHoGm * strideH - padUp` |
| `ho` | 当前 K 块覆盖的输出 H 行数（`CalRows2Copy`） |
| `hiCopyLen` | 需要拷贝的输入 H 行数：`ho*strideH + strideKernelDilationH` |
| `padUp` | `b1SrcHiGm < 0` 时产生的上 pad |

H 方向按真实 `singleShapeWo_` 反推 `b1SrcHo`，因此 H 的 K 展开没有类似问题。

### 3.8 N 方向与 `curSingleCoreDk_`

| 字段 | 含义 |
|---|---|
| `singleShapeCin_` | 当前 core 的 Cin 范围 |
| `singleShapeDk_` | 当前 core 的 N 范围包含多少个 Dk slice |
| `nIter_` | N 方向总迭代次数（含 Cin/Hk/Wk 循环和 Dk 循环） |
| `curSingleCoreDk_` | 每次 N 迭代实际处理多少个 Dk slice：`Ceil(singleShapeDk_, nIter_)` |
| `cinHkWkLoop_` | 每轮 Cin*Hk*Wk 对应的 N 迭代数：`Ceil(nIter_, singleShapeDk_)` |

B1 的窗口拷贝分支使用：

```cpp
dnNum = hiCopyLen;
```

它假设一次拷贝只处理一个 D slice。因此新路径要求：

```cpp
curSingleCoreDk_ == 1
```

### 3.9 状态标志

| 字段 | 含义 |
|---|---|
| `isSplitWo_` | `splitWo != wo` |
| `needWWindow_` | 非 splitW 且 `b1NaturalW != wo` |
| `b1WWindow_` | 本次是否使用 W 窗口修正：`isSplitWo_ \|\| (needWWindow_ && curSingleCoreDk_ == 1)` |
| `isSplitKernelHW` | tiling 选择“切卷积核 H/W”路径；该路径使用独立的 `LoadToB1*SplitKernelHW`，本身按真实 `wo` 和 `wkIdx` 重算窗口 |

## 4. 问题推导

### 4.1 自然宽度与真实宽度

旧的 B1 非切分装载：

```cpp
dn2NzParams.nValue = hiCopyLen * tiling_->wi;
```

即每个 H 行按完整 `wi` 拷贝。

但 A 矩阵的 K 使用真实 `wo`：

```cpp
dn2NzParams.dValue = singleShapeHo_ * tiling_->wo - kaIdx * baseK;
```

见 A 装载函数 `LoadToA1Fp16Dn2Nz` / `LoadToA1Fp32Dn2Nz`。

如果 `b1NaturalW != wo`，B 每行生成的 W 元素数与 A 期望的 K 每行元素数不一致，K 展开错位。

### 4.2 为什么表现为 W 边界错误

K 按 `ho * wo + wo_idx` 展开。如果 B 每行多/少一个元素：

```text
B 实际位置(ho, wo_idx) = ho * naturalW + wo_idx
A 期望位置(ho, wo_idx) = ho * wo + wo_idx
```

对于 `naturalW = wo + 1`：

- `ho = 0` 时对齐；
- `ho = 1` 时整体偏移 1；
- 后续行继续累积偏移。

因此误差集中在 W 方向的边界元素，表现为仅 W 维边界行/列超差。

## 5. 具体例子

假设：

```text
wo = 4                 // 前向输入 W
wk = 3
dilationW = 2
strideW = 1
padLeft = padRight = 0
output_padding = 1
```

前向输出宽度：

```text
wi = (wo - 1) * stride + (wk - 1) * dilation + 1 + output_padding
   = 3 * 1 + 2 * 2 + 1 + 1
   = 9
```

kernel 侧：

```text
dilatedKernelW = (3 - 1) * 2 + 1 = 5
strideKernelDilationW = 5 - 1 = 4
b1NaturalW = (9 - 5) / 1 + 1 = 5
```

真实 `wo = 4`：

```text
b1NaturalW (5) != wo (4)
```

旧路径会让 B 每行按 9 像素铺设，K 与 A 错位。

新路径：

```text
singleShapeWi = wo * stride + strideKernelDilationW
              = 4 * 1 + 4
              = 8
padLeft = padRight = 0
l1W = 8
```

B 每行只拷贝 8 个像素，正好去掉 `output_padding = 1` 带来的那一列。

## 6. 代码修改说明

### 6.1 新增状态位

`conv_bp_impl_base.h`：

```cpp
DEFINE_STUCT_FIELD(bool, needWWindow_);
DEFINE_STUCT_FIELD(bool, b1WWindow_);
```

### 6.2 InitParams 计算 `needWWindow_`

`impl/conv_bp_filter_sub_func.h`：

```cpp
isSplitWo_ = !(splitWo == wo);
b1WEff = wi + padLeft + padRight;
b1NaturalW = (b1WEff - strideKernelDilationW - strideW) / strideW + 1;
needWWindow_ = (!isSplitWo_) && (b1NaturalW != wo);
b1WWindow_ = false;
```

条件不是判断 `output_padding` 的值，而是判断形状反推结果是否与真实 `wo` 一致。

这样可以覆盖 `output_padding < stride` 但整数除法结果仍然发生偏移的情况。

### 6.3 ComputeNormal 选择 B1 路径

`conv_bp_func_arch35.h`：

```cpp
b1WWindow_ = isSplitWo_ ||
             (needWWindow_ && curSingleCoreDk_ == 1);
```

原来只在 splitW 时调用：

```cpp
if (unlikely(isSplitWo_)) {
    updateParasForSplitW(...);
}
```

改为：

```cpp
if (unlikely(b1WWindow_)) {
    updateParasForSplitW(...);
}
```

非切分时 `woIterateTimes == 1`、`startWo == 0`，复用 splitW 的窗口计算。

### 6.4 B1 装载改用窗口布局

`impl/conv_bp_filter_sub_func_load_b1.h`：

- `LoadToB1Dn2Nz`
- `LoadToB1Nd2Nz`

条件从 `isSplitWo_` 改为 `b1WWindow_`：

- 旧路径：`nValue = hiCopyLen * wi`，整宽拷贝；
- 新路径：`nValue = singleShapeWi - padList[0] - padList[1]`，窗口拷贝。

`updateParasForSplitW` 会重算：

- `load3d_.padList[0/1]`；
- `load3d_.l1W`；
- `out2B1SrcAddr`；
- `singleShapeWi`；
- `kIter_`、`tailK_`、`stepKaRound`、`stepKbRound`。

A 矩阵不动，因为 A 的 non-split 路径本来就使用真实 `wo`。

### 6.5 splitKernelHW 路径

`ComputeSplitKernelHW` 使用独立的：

- `LoadToB1Dn2NzSplitKernelHW`
- `LoadToB1Nd2NzSplitKernelHW`
- `updateParasForSplitKernelHW`

该路径本身按真实 `singleShapeWo_` 和 `wkIdx` 重算 W 窗口，不依赖这次新增的 `b1WWindow_`。

## 7. 风险评估

### 7.1 总体判断

对原有正常路径的回归风险较低：

- `needWWindow_ == false` 时，行为与旧代码完全一致；
- `output_padding == 0` 时，host 的 `CheckGradOutputShape` 会保证 `b1NaturalW == wo`，不会进入新分支；
- 新分支只影响 `b1NaturalW != wo` 的场景，即本来就存在 K 维不一致的场景。

但修复覆盖不完整，存在部分组合仍然静默算错的风险。

### 7.2 高风险：`curSingleCoreDk_ > 1` 未覆盖

`b1WWindow_` 要求：

```cpp
needWWindow_ && curSingleCoreDk_ == 1
```

当 `curSingleCoreDk_ > 1` 时：

- `b1WWindow_ == false`；
- 仍走旧的 `nValue = hiCopyLen * wi` 整宽拷贝；
- `b1NaturalW != wo` 的错位依然存在。

提交说明中已注明“遗留：dk>1 且 opW>=sW 场景待单独验证”。

影响：

- 如果线上存在 `curSingleCoreDk_ > 1` 且 `output_padding` 导致 W 宽度不一致的 shape，会继续静默精度错误。
- 该场景不会报错，属于高风险正确性缺口。

建议：

- 在 tiling 侧判断同样的条件，如果不支持则明确报错；
- 或调整 tiling 参数强制 `curSingleCoreDk_ == 1`；
- 或在 kernel 中扩展窗口路径以支持多个 D slice。

### 7.3 中风险：无 host 侧 fail-fast

当前 `SetOutputPaddingAttr` 只校验 `output_padding` 的取值范围，不校验 kernel 是否支持当前组合。

如果 `curSingleCoreDk_ > 1` 且 `b1NaturalW != wo`，host 仍会正常下发，结果是“算错但不出错”。

建议在 tiling 中增加：

- 计算 `b1NaturalW`；
- 判断 `needWWindow_`；
- 若 `needWWindow_ && curSingleCoreDk_ != 1`，则报错或选择其他 tiling 策略。

### 7.4 中低风险：缺少自动化用例

该提交只修改了 4 个 kernel 文件，没有新增 UT/ST。

提交说明中的验证为手工回归：

- case0323；
- ones_cases 4/4；
- hw_rand 3/3；
- hw_k1 2/2；
- case0013 1/1。

建议补充：

- `opW >= strideW`、`curSingleCoreDk_ == 1` 的数值用例；
- `curSingleCoreDk_ > 1` 的期望行为用例（当前应为报错或明确标记不支持）；
- `opH/opD` 非零的用例；
- `isSplitKernelHW == true` 的用例；
- 非 950 路径不受影响的用例。

### 7.5 低风险：splitKernelHW 组合未显式验证

`updateParasForSplitKernelHW` 每次按真实 `wo` 重算窗口，理论上可以自然覆盖 output_padding。

但本次提交没有修改它，也没有在提交说明中给出该路径的验证结果。

建议在 output_padding 场景下单独确认 tiling 是否会选择 `isSplitKernelHW=true`，并补充对应用例。

### 7.6 低风险：条件 `b1NaturalW != wo` 是隐式契约

该条件在数学上表示“B 的自然反推宽度与真实输出宽度不一致”，方向正确。

但它没有校验不一致的原因一定是 `output_padding`。

如果未来 padding 语义、SAME 重算、动态 shape 或 tiling 改动导致该不等式在非 output_padding 场景成立，也会切换到窗口路径。

建议增加调试日志，打印：

```text
wi, wo, padLeft, padRight, strideW, wk, dilationW, strideKernelDilationW, b1NaturalW
```

便于定位。

### 7.7 低风险：性能

新路径的 B1 GM -> L1 拷贝从“整宽连续拷贝”变为“按 `hiCopyLen` 行、带 pad/stride 的窗口拷贝”。

影响范围：

- 仅 `needWWindow_ == true` 的少数 shape；
- 通常是存在 output_padding 的转置卷积 dw。

建议：

- 如果该场景是性能热点，补充一次上板性能对比；
- 关注 MTE2 拷贝效率是否下降。

### 7.8 低风险：状态位耦合

`b1WWindow_` 只在 `ComputeNormal` 中赋值，`LoadToB1Dn2Nz/Nd2Nz` 直接读取 context。

当前调用链是安全的：

- 非 splitKernelHW 的 `LoadToB1` 只从 `ComputeNormal -> ComputeLoop` 进入；
- 赋值发生在 `ComputeLoop` 之前。

但后续如果新增其他 Compute 路径直接调用 `LoadToB1`，忘记设置 `b1WWindow_`，就会静默走旧路径。

建议：

- 将 `b1WWindow_` 作为参数传入 `LoadToB1`；
- 或在统一的 `Compute` 入口赋值。

### 7.9 低风险：D/H 方向未显式覆盖

本次只修复 W。

- D 方向通过 `dout` 索引和 padding 跳过逻辑处理；
- H 方向通过真实 `ho/wo` 驱动；
- 理论上不像 W 那样直接导致 K 错位。

但 `opD/opH` 非零时仍建议单独验证，尤其是 `opD` 与 `dk` 的边界组合。

## 8. 结论与建议

- 改动方向正确：用形状反推结果而不是 `output_padding` 值判断，覆盖面更全；复用 splitW 的窗口逻辑，改动小；A 矩阵不动。
- 不建议直接视为完全修复：`curSingleCoreDk_ > 1` 是明确的未覆盖区，且没有 host 侧拦截，失败模式是静默精度错误。
- 合并前建议补充：
  - `curSingleCoreDk_ > 1` 的 fail-fast 或 tiling 规避；
  - `isSplitKernelHW == true` 的验证；
  - `opH/opD` 非零的验证；
  - 至少一个 `opW >= strideW` 的自动化数值用例。

## 9. 代码索引

| 内容 | 文件 |
|---|---|
| 状态位定义 | `op_kernel/arch35/conv3d_backprop/conv_bp_impl_base.h` |
| `needWWindow_` / `b1NaturalW` 计算 | `op_kernel/arch35/conv3d_backprop/impl/conv_bp_filter_sub_func.h` |
| `b1WWindow_` 选择与 `updateParasForSplitW` 调用 | `op_kernel/arch35/conv3d_backprop/conv_bp_func_arch35.h` |
| W 窗口参数计算 | `op_kernel/arch35/conv3d_backprop/conv_bp_func_common.h` |
| B1 装载分支 | `op_kernel/arch35/conv3d_backprop/impl/conv_bp_filter_sub_func_load_b1.h` |
| H 窗口计算 | `op_kernel/arch35/conv3d_backprop/impl/conv_bp_filter_sub_func_load_b1.h` |
| A 装载 | `op_kernel/arch35/conv3d_backprop/impl/conv_bp_filter_sub_func_load_a1.h` |
| splitKernelHW 路径 | `op_kernel/arch35/conv3d_backprop/conv_bp_large_kernel_func.h` |
| host output_padding 解析 | `op_host/op_tiling/common/conv_backprop_filter_context_utils.cpp` |
