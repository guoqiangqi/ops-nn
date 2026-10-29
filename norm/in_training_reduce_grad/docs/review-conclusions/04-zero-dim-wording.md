# 检视意见核查结论 04：头注释「无零长维（含 H*W=0 空 Tensor）」措辞

- 来源：op-interface-review，[P3]
- 对象：`norm/in_training_reduce_grad/op_host/in_training_reduce_grad_infershape.cpp:19`

## 评审意见原文

> 文件头注释「无零长维（含 HW=0 空 Tensor）」措辞自相矛盾（既称无零长维又括注 HW=0 空 Tensor），且与 Tiling ValidateShape 提示一致——实际是拒绝任一维度为 0。建议改为「不支持任一维度为 0 的输入（含 H*W=0 空 Tensor）」。

## 核查结论

**接纳（措辞优化，纯注释）。** 两点修正评审表述：

1. "自相矛盾"定性偏重——括注与主句是**包含关系**而非矛盾（H*W=0 ⇔ H=0 或 W=0，本就属于"存在零维"的子集，括注意在点出该典型场景），但"无零长维"以肯定式陈述约束、叠加"含……空 Tensor"确实易误读；
2. 评审对实际语义的判断正确：**拒绝任一维度为 0**，建议措辞与实现、日志一致，应采纳。

## 证据（实际语义 = 拒绝任一维度为 0）

| 关口 | 位置 | 行为 |
|---|---|---|
| InferShape dy/x | `infershape.cpp:134`（`HasZeroDim(dyShape)` / `HasZeroDim(xShape)`，`:134` 拒绝日志 "does not support empty tensor (dim value 0)"） | 任一维为 0 → `GRAPH_FAILED` |
| InferShape 通道张量 | `infershape.cpp:152`（`HasZeroDim(paramShape)`，5 个通道张量逐一检查） | 同上 |
| Tiling dy 逐维 | `in_training_reduce_grad_tiling_arch35.cpp:373-377`（"invalid dim value 0: dy dim[%ld]=0 (empty tensor is not supported)"） | 同上 |
| Tiling num 短路 | `in_training_reduce_grad_tiling_arch35.cpp:242-245`（"invalid dim value 0. (num=H*W=0)"） | H*W=0 → `GRAPH_FAILED` |

即：N=0、C=0、H=0、W=0 任一命中都会被拒，"H*W=0 空 Tensor"只是其中最典型的一类（num 为归约元素数）。

## 功能影响

**无（纯注释，不影响编译与运行）。**

## 处置建议

1. `infershape.cpp:19` 按评审建议改为：

   ```diff
   -  *   dy/x rank=4（NCHW/NHWC）、x 与 dy 同 shape、无零长维（含 H*W=0 空 Tensor）、
   +  *   dy/x rank=4（NCHW/NHWC）、x 与 dy 同 shape、不支持任一维度为 0 的输入（含 H*W=0 空 Tensor）、
   ```

2. 顺带核对（同主题、非本条评审要求）：`README.md:64` 仅写"不支持空 Tensor（H×W=0，即 num=0），此时 Tiling 阶段报错"，未提 InferShape 对 N=0/C=0 的更早拒绝，可补一句对齐"任一维度为 0 即拒绝"；Tiling 侧日志（`:244`）表意已达，保持现状即可。
3. 与 02 号结论（def.cpp:19 soc 注释）同属注释修正，可合并为一个文档小补丁。
