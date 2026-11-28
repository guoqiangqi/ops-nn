# Conv2DBackpropInput SAME padding Infershape 复现用例

修复 `CheckFilterShapeForConv2DBackpropInput` 误用零占位 pads 反算 SAME 节点
out_backprop 尺寸的图模式复现材料。缺陷机制、修复与完整验证记录见
`conv2d_backprop_input_infershape.cpp` 的修改及对应 UT。

## 用例说明

`geir_same_zero_pads_infershape.csv` 为 TTK GEIR（图）模式用例，构造与原始
训练日志相同的场景：`Conv2DBackpropInput` 的 `input_size` 不是直接常量，而是
`Shape → StridedSlice → Mul → Pack` 计算链（图编译时折叠为常量），
节点携带 private `padding=SAME`、`pads=[0,0,0,0]`（占位值）。

| 用例 | 差异 | 修复前 | 修复后 |
|------|------|--------|--------|
| `same_8_zero_pads` | SAME + 零占位 pads（复现例） | Infershape 早期拒绝：`Hout=8/Wout=8` vs `Hout'=2/Wout'=2`（与原始日志签名一致） | 通过（RunGraph + golden 正常） |
| `same_8_padded` | 仅 pads 改为等效 `[1,2,1,2]`（单变量对照） | 通过 | 通过 |

两用例除 pads 外完全一致：对照例证明旧公式本身正确、缺陷只在 SAME 节点
pads 为占位值时被误用；复现例验证修复后合法 SAME 反卷积不再被拒。

图规格（两例相同）：dy `NHWC [128,4,4,1024]` fp32，filter `HWCN
[5,5,512,1024]` fp32，strides `[1,2,2,1]`，dilations `[1,1,1,1]`，
output `[128,8,8,512]`；输入数据范围全零（零值 golden）。

## 运行方式与限定

- 运行入口为 TTK GEIR 模式（`ttk geir -i <csv>`），需 Ascend950 CANN 环境。
- **已知限定**：冻结版本 TTK（commit `705bb630`）的图 builder 会过滤
  `@padding` 私有属性，直接投喂本 CSV 时 SAME 属性可能不生效；本目录用例的
  已验证路径是任务侧注入 private 属性后运行（pre-AddGraph protobuf 读回确认
  `padding=SAME` 与 pads 值均生效）。使用方若用标准 TTK 运行，需先确认其
  builder 对 `@padding` 的处理，或自行注入该属性。
- 单元级可直接运行的回归见 `tests/ut/op_host/test_conv2d_backprop_input_infershape.cpp`
  （`sameNhwcInt32ZeroPadsSuccess`、`sameNhwcInconsistentDedyFails` 等，
  覆盖 SAME 正/负路径与原 VALID/显式 pads 路径）。
- 本目录为参考复现材料，不接入 CMake 与 ST 门禁扫描。

## 验证环境（已验证轮次）

- CANN 2026-11-26 toolkit + Ascend 950 ops；基线 `libophost_nn.so`
  `701e733d...`，修复候选 `3ac4a8ec...`（逐例经 serve 进程加载记录核对）。
- SoC Ascend950DT_9592；正向数值为全零 smoke 口径。
- 属性取值（SAME/stride=2）是经 TensorFlow CPU 2.19.1 语义对照与日志签名
  匹配验证的假设；原始训练图的实际属性未被原始日志披露。
