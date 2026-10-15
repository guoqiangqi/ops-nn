# GroupedMatmulSituQuant 跨算子 include 编译失败与 Vector 本地化

> 日期：2026-10-15
> 报错：`#include "quant/situ_mx_quant/op_kernel/arch35/situ_mx_quant_tiling_data.h" not found`
> 结论：融合算子不能依赖另一个算子的私有 `op_kernel` 目录；本轮已将完整 A5
> SituMxQuant Vector 实现和 tiling DTO 本地化到融合算子。

## 1. 为什么源码存在，编译仍然找不到

报错头文件在仓内确实存在：

```text
quant/situ_mx_quant/op_kernel/arch35/situ_mx_quant_tiling_data.h
```

但 AscendC kernel 不是直接以整个 Git 仓为 include 根编译。仓内
`cmake/gen_ops_info.cmake::kernel_src_copy()` 对每个算子执行的关键步骤是：

```text
<当前算子>/op_kernel/*
    -> <build>/tbe/ascendc/<当前算子>/
```

构建 `grouped_matmul_situ_quant` 时，只会复制该融合算子的 `op_kernel`，再附加公共
`common/inc/op_kernel`、AscendC 和 ops-tensor 头文件。`quant/situ_mx_quant/op_kernel`
不是公共头文件目录，也不会因为两个算子在同一源码仓就自动进入融合算子的构建包。

因此原 include 在两个环境中的结果不同：

```text
Git 源码树：   仓根/quant/situ_mx_quant/...     存在
AscendC 包：   grouped_matmul_situ_quant/quant/... 不存在
```

`situ_mx_quant_tiling_data.h` 只是第一个暴露的错误。即使只把这个 DTO 抄到本地，入口
文件原来的 `situ_mx_quant_axis_last.h` 跨算子 include 随后也会失败；再只处理 axis
头文件，还会继续依赖它的 `situ_mx_quant_common.h`。所以不能只修当前一行报错。

## 2. 为什么上一版用了跨算子 include

上一版的目标是快速消除历史自研 INT8 后处理和 A5 单算子之间的数值漂移，直接复用
`SituMxQuantAxisLast<BF16,E4M3,RINT>` 能保证以下关键步骤一致：

1. Situ 的 gate/up 顺序和 `linearBeta` 模板分支；
2. 每 32 个输出提取最大 exponent；
3. E8M0 scale 编码和 reciprocal scale；
4. BF16 到 E4M3 的量化和 RINT 规则；
5. M×N 核网格、N-tail、UB batch 和输出 stride。

这个方向在计算逻辑上是对的，错误在于把“同仓源码可见”误当成了“另一个算子的私有
实现是公共构建依赖”。算子 kernel 没有设备端动态链接机制；融合入口里的模板代码必须在
本次编译单元可见。直接链接已编译的 `SituMxQuant` 单算子还会变成第二次 kernel launch，
也就不再是当前的一次 mixed launch 融合实现。

## 3. 为什么这次选择在融合算子中实现完整 Vector

可选方案有三种：

| 方案 | 能否独立打包 | 数值一致性 | 本轮选择 |
| --- | --- | --- | --- |
| 给编译器临时增加另一个算子源码 include path | 差，安装包/按算子编译仍脆弱 | 高 | 否 |
| 把 SituMxQuant 提升成仓级公共组件并让两个算子共同依赖 | 好 | 高 | 长期更优，但改动面大 |
| 在融合算子目录保存 A5 实现的等价快照 | 好 | 高，可直接 diff | **是** |

本轮优先解决确定的构建阻塞，并避免扩大公共组件改造范围。因此本地化的是完整 Vector
计算，不是重新写一份近似算法：

- `gmsq_situ_mx_quant_common.h`：包含 Situ、MX exponent/scale、FP8/FP4 数据转换的完整
  RegBase 函数；
- `gmsq_situ_mx_quant_axis_last.h`：包含 GM/UB 搬运、双 buffer、M×N 分核、tail 和
  `SituMxQuantAxisLast` 完整流程；
- `grouped_matmul_situ_quant_tiling_data.h`：本地定义布局一致的
  `SituMxQuantTilingData`，并用 `static_assert(sizeof(...) == 112)` 固定 ABI；
- `grouped_matmul_situ_quant.cpp`：只 include 本算子目录内的
  `gmsq_situ_mx_quant_axis_last.h`。

两个本地 Vector 文件只修改了文件名、include guard、本地 include 名和来源说明；计算函数体
保持与 `quant/situ_mx_quant/op_kernel/arch35` 基线一致。命名空间和类模板名也保持不变，
所以融合入口的实例化和运行路径没有变化。

## 4. 当前完整计算流程

一次 `grouped_matmul_situ_quant` mixed launch 内仍然是两段：

```text
Stage 1 / ops-tensor
  MXFP8 x + MXFP4 weight + E8M0 scaleA/scaleB
    -> AIV weight prologue 与 AIC MMAD 流水
    -> BF16 [M,2H] workspace

AscendC::SyncAll()

Stage 2 / 融合目录内完整 Vector
  BF16 gate/up 搬入 UB
    -> Situ(gate, up)
    -> 每 32 值取最大 exponent
    -> 生成 E8M0 scale 和 BF16 reciprocal scale
    -> 乘 reciprocal scale 并转 E4M3
    -> E4M3 y 与 E8M0 yScale 搬回 GM
```

“完整 Vector”指 Stage 2 所需的设备端 tiling 消费、搬运、计算和写回全部在融合算子
`op_kernel` 包内。它不复制 standalone 算子的 OpDef、host 注册和 ACL API，因为这些是
独立算子外壳，不是融合 kernel 的 Vector 计算部分。

## 5. 本次修改如何解决报错

修改前的依赖图：

```text
grouped_matmul_situ_quant/op_kernel
  -> quant/situ_mx_quant/op_kernel/private headers   # 打包后断裂
```

修改后的依赖图：

```text
grouped_matmul_situ_quant/op_kernel
  -> local gmsq_situ_mx_quant_axis_last.h
       -> local gmsq_situ_mx_quant_common.h
       -> local grouped_matmul_situ_quant_tiling_data.h
  -> public AscendC/common/ops-tensor headers
```

`kernel_src_copy()` 复制融合算子 `op_kernel` 时会把上述三个本地头文件一起带入构建包，
因此不再依赖是否同时选择了 `quant/situ_mx_quant`、源码仓根是否在 include path、或者
安装包中是否碰巧包含另一算子的私有源码。

## 6. 对性能和精度的影响

本轮是源码依赖修复，不改变 kernel 算法：

- 没有增加第二次 launch；
- 没有新增 GM 中间张量或 memcpy；
- 没有改变 Stage 1/Stage 2 的 `SyncAll()`；
- 没有改变 UB buffer 数量、tile 大小、分核或指令顺序；
- 没有改变 E4M3/E8M0 输出契约。

因此理论上生成的 Stage 2 设备指令应与直接 include 基线版本一致，性能不应因本次本地化
发生变化。精度也不应变化；上板仍需用 regression 和业务 shape 做最终确认。

## 7. 已完成的静态检查

1. 融合算子目录内已不存在 `#include "quant/situ_mx_quant/op_kernel/..."`；
2. 本地 common 与基线 common 的差异只允许来源注释和 include guard；
3. 本地 axis-last 与基线 axis-last 的差异只允许来源注释、include guard、本地 header 名；
4. tiling DTO 固定为 112 bytes，并继续被 host tiling、UT 和 device kernel 共同 include；
5. 对本轮修改文件执行 `git diff --check`。

当前开发机仍无法完成真正的 Ascend 950 kernel 编译和板端运行：系统 GNU bash 3.2 不支持
项目构建脚本使用的 `declare -A`，且本机无 950 环境。这一限制不再掩盖原始 include 问题，
因为跨算子私有 include 已从源码中彻底移除。

## 8. 板端闭环命令

```bash
bash build.sh -R matmul/grouped_matmul_situ_quant -cu ascend950

python matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py \
  --suite regression

python matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py \
  --suite all-business
```

构建首先应确认不再出现任何 `quant/situ_mx_quant/op_kernel` not found；精度按现有 E4M3
1 ULP 和 E8M0 code 差不超过 1 的门限验证。性能重点复测 M=1024 和 A5 M=1539，理论上
应与本地化前相同；若明显变化，应比较生成 kernel/编译选项，而不是先改 tiling。

## 9. 当前局限与后续建议

本地快照的局限是未来 standalone `situ_mx_quant` 修复后不会自动同步。后续若两个实现稳定，
更干净的长期方案是把这组纯设备端 RegBase 模板提升到仓级公共组件，让两个算子的
`op_kernel` 都依赖公共、可安装的头文件，而不是互相 include 私有目录。

在完成这个公共化之前，每次修改 standalone SituMxQuant 的 `axis_last/common` 时，应对融合
本地文件做一次函数体 diff，并同时跑两边精度回归。不能重新引入跨算子私有 include 来规避同步。
