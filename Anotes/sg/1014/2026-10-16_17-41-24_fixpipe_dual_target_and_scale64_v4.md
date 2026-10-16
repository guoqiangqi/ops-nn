# stage 2 故障定位：非法双目标转换及遗漏 ×64，v4 修复（2026-10-16 17:41:24 CST）

记录时间：2026-10-16 17:41:24 CST（Asia/Shanghai）。依据用户 `IMG_7849.jpg`，继续复查，而非把前轮 v3 当作已成功。起始 ops-nn HEAD=`3f54187dc`，ops-tensor HEAD=`9383fc8`，两个工作区均干净。本轮没有修改其他算子、standalone SiTU、SDK、全局 CMake；没有回退到 GM workspace 方案。

## 1. 现在真正卡在哪里（2026-10-16 17:41:24 CST）

截图的关键执行证据：

```text
DEVICE-PREFLIGHT-PASS
DIAGNOSTIC-SYNC-PASS ... device v3 stage=1
DEVICE-PREFLIGHT-PASS
DIAGNOSTIC-LAUNCH ... stage=2
507015 at synchronize
PIPELINE-DIAG-STOP stage=2
```

这次设备初始化正常，测试在 device 2 运行。stage1 的设备标记已确认 v3 分支真实执行，不能继续主要归因为“设备还没恢复”或“只更新了 Python 没更新 kernel”。截图上方 CMake CMP0135 是开发者 warning，不是本次阻塞点，不应为此修改全局构建。

stage1 已执行同样的 group/tile 调度、FP4 权重展开、scale 搬运、双 L0C MMAD、M→FIX 栅栏、UB release、READY/DONE 和退出。stage2 新增的核心工作是两次 L0C→UB 数据搬运；SiTU、MX quant 和正常 GM 输出没有执行。**故障已收窄到结果搬运新增路径及其交互，不能再主要往 SiTU 数学、MX scale 写回或输入 dtype 上猜。**

stage1 完成不证明 MMAD 数值正确；stage2 异常仍不能单靠上层同步栈得到精确故障 PC。但下面找到的不是泛泛猜测，而是能由 SDK 约束和旧/新代码直接交叉证明的两个缺陷。

## 2. 已确认缺陷一：双目标模式与转换模式组合非法（2026-10-16 17:41:24 CST）

v3 及更早 UB 路径：

```text
源：L0C float
目的：UB bfloat16
trait：dual_dst_mode::split_m
未传 scalar：Tensor API 自动选择 F322BF16
```

对照本地 SDK：

- `asc-devkit/impl/tensor_api/arch/cube/utils/l0c2out_utils.h:229`：`get_cast_quant_mode()` 对 float→bfloat16 返回 `F322BF16`，不是 `NoQuant`。
- `asc-devkit/impl/basic_api/dav_3510/kernel_operator_fixpipe_impl.h:238`：`FixpipeL0cToUB()` 的断言禁止 `dualDstCtl != 0` 与 `quantPre != NoQuant`、ReLU、NZ2DN 等功能组合。
- `asc-devkit/impl/tensor_api/arch/cube/l0c_to_ub/copy_impl/instruction.h` 把 trait 和推导出的转换模式直接交给 `asc_copy_l0c2ub`；C API 最终发出 `copy_matrix_cc_to_ub`，不是调用上述带断言的完整 Basic API 检查流程。

因此，**一个 API 可接受 FP32→BF16、也可接受双目标，并不代表两项可以同时打开。** 本地 SDK/Tensor API 路径没有在调用点替本算子拦住这个组合，不表示组合合法。源码调用者应遵守这一约束。

开发工具包的[双目标模式官方源码文档](https://asc.gitcode.com/api/SIMD-API/c_api/cube_datamove/cube_store_key_features/L0C_to_UB_dual_target_mode.html)同样说明只支持普通 NZ2NZ/NZ2ND，不支持随路功能组合。该在线页面是持续开发文档，不冒充服务器 CANN9.2 已安装头文件的逐字副本；本轮更具体的依据是上述 SDK 实现和实际传参链。

这与“stage1通过，打开两次 Fixpipe 才异常”高度一致。**可以确定旧代码违反接口约束，但尚无板端 PC/新版本实测，不能宣布所有507015只可能由这一条指令造成。**

## 3. 已确认缺陷二：从 GM 改成 UB 时漏掉 ×64（2026-10-16 17:41:24 CST）

最初的 GM 输出函数并非普通 cast：

```cpp
constexpr uint64_t FP32_64_AS_UINT64 = 0x42800000;
asc::te::copy(gmAtom.with(...), tensorC, tensorL0C, FP32_64_AS_UINT64);
```

这个参数是 FP32 `64.0f` 的位表示，不是“整数64”、地址或可删除的魔数。相关来源：

1. `ops-tensor/include/blaze/gemm/tile/arch35/shift_w4_to_w8.h` 的 E2M1 位移展开，不是数值等价 cast；展开后的 E4M3 数值是原 FP4 数值的 **1/64**。
2. `ops-tensor/include/blaze/gemm/block/block_mmad_wqgmm_mx_mix.h:460`，旧 `CopyCL0c2Gm()` 用 scalar `0x42800000` 恢复结果。
3. A5 GMM 基线 `ops-transformer/gmm/grouped_matmul/op_kernel/arch35/weight_quant_basic_block/basic_api/weight_quant_basic_api_v1.h:223`，`GetTensorC()` 明确使用 `QF322BF16_PRE` 和同一个 `deqScalar`。
4. `scale_mx_bias.h` 的 bias 在展开阶段也乘 `0.015625f`，进一步印证这套缩放约定。当前公开融合接口没有 bias，未扩大功能范围。

简单数值例子：FP4 E2M1 中 `1.0` 的 nibble 是 `0x2`。展开得到 FP8 E4M3 code `0x08`，其数值是 `1/64`。若 X=1、scaleA=scaleB=1，则内部积是 `1/64`；旧 GM 结果搬出乘64得到1，新 UB 路径却只 cast，得到 BF16 `1/64`。

用公式表达：

```text
W_expand = W / 64
L0C = (X · scaleA) @ (W · scaleB) / 64
正确SiTU输入 = BF16(L0C × 64)
旧UB错误输入 = BF16(L0C)
```

SiTU 是非线性的，后面输出 MX quant 的 scale 不能普遍抵消这个输入错误。即便先消除非法 Fixpipe 让 kernel 能执行，不补 ×64 仍会得到错误数值。

本轮沿链路检查时先定位非法双目标，再检查旧 GM 搬出语义发现缩放遗漏，在交付前一并修正；没有等下一轮板端精度失败才补。

## 4. 为什么初始版本能过，原本代码是不是有问题（2026-10-16 17:41:24 CST）

需要区分“原来已验证的 GM 路径”和“后来新增的 UB 路径”：

| 项目 | GM workspace 版本 | 之前的 tile-fused UB 版本 | 本轮 v4 |
| --- | --- | --- | --- |
| GMM结果搬运 | L0C→GM BF16 | L0C→两个UB BF16 | L0C→UB0、UB1，各自单目标 |
| 双目标与转换组合 | 不涉及 | split_m + F322BF16，违规 | dual disabled + scalar BF16 conversion |
| FP4展开补偿 | scalar ×64 | 遗漏 | scalar ×64，沿用基线 |
| 两阶段交接 | BF16 GM + SyncAll + standalone SiTU | tile READY/DONE、共享UB | 保留 v3 UB-release/READY/DONE |
| BF16中间GM | 有 | 无 | 无 |

仓内可查的 `a6851be61`、`476eed05b` 等 MX workspace 版本其实已经调用过 ops-tensor GMM；后一个还使用 fusion-local standalone SiTU 快照。用户说的“没有改 ops-tensor 的版本”应理解为当时已验证的执行路径，不应由我擅自等同于“完全未引用组件”。更早其他实现也不能与当前版本混为一谈。

`ops-nn 717c47352` / `ops-tensor eb3b3ec` 的“新增L0C2UB支持”引入了 BF16 UB 路径；早期新增 UB 输出中已经能查到 SplitM trait 和没有 scalar 参数的 copy。后续 v2/v3 的 paired 路径仍保留这两个问题。

**结论：新增/修改到 ops-tensor 的融合结果搬出路径确实有错误；最初 GM 版本通过是合理的，两者不是数学语义和硬件参数都等价的代码。不能由此断言整个 ops-tensor 原有 GMM 都错，也不能将用户旧版本精度通过说成无效。** 本轮只改本融合使用的 paired 入口，未改其他算子调用的普通 GM/UB 入口。原普通 UB 入口若用于同样 BF16+dual组合，仍需其调用者单独审计，但不擅自扩大修改范围。

## 5. 前几轮为什么没有修对（2026-10-16 17:41:24 CST）

- include、CeilAlign、CMPMODE 和输入 descriptor 的修复只消除了相应编译/host问题，不代表设备搬运组合合法。
- M尾块、空专家、scale字节归属、UnitFlag、pipeline drain/UB所有权各自是应检查的维度；即便修正部分问题，也不会把 `F322BF16 + split_m` 自动变成合法组合。
- 把 GM→UB 当成“改目标地址、删 workspace、换copy atom”，漏审了旧 GM copy 的 scalar恢复和新 copy 的 trait×dtype组合，这是本轮最明确的设计/审核遗漏。
- 之前 CPU测试主要覆盖符号可解析、shape/stride、同步发令；没有真正实例化“结果搬运 helper”并检查子目标、转换模式、补偿因子。单纯增加同步断言无法发现数据语义丢失。
- 在没有阶段对比证据前，过多围绕同步/尾块假设修改，定位效率不好。现在 stage1/2 的对照把调查方向转到了正确的结果搬运链路。
- 历史上不同版本的 int8 精度错误、旧测试数据覆盖问题和当前 UB MX 路径不能全部归因成同一bug。本文只确认当前路径的上述两个缺陷，不声称为过去每个失败找到了唯一原因。

## 6. v4 具体实现（2026-10-16 17:41:24 CST）

新增 ops-tensor 融合专用 tile helper：`include/blaze/gemm/tile/arch35/situ_l0c_to_ub.h`，仍调用公开 `asc::te::copy_l0c_to_ub`，不直接修改 SDK、不写私有指令：

```text
firstRows = ceil(realM/2)
secondRows = floor(realM/2)
copy 默认 trait（dual disabled）
source[0:firstRows]           -- scalar64→BF16 --> UB0[0:firstRows]
source[firstRows:realM]       -- scalar64→BF16 --> UB1[0:secondRows]
```

两次 copy 分别通过 `l0c_to_ub_params(disable, 0/1)` 指定目标，用 `0x42800000ULL` 标量参数让 Tensor API 选择 `QF322BF16_PRE`。×64在BF16舍入之前，与旧 GMM/A5基线一致，不在SiTU之后补偿。

每个 gate/up 各做这一组搬运，所以 realM>1 时一对tile从原2条双目标copy改成4条单目标copy；M=1时只向UB0发2条，UB1没有无效数据搬运，但仍参与READY/DONE，避免Cube等待空AIV。

**不能重建一张“半M的NZ源矩阵”来指向下半段。** L0C N分形步长依赖完整 M 的 align16，必须 slice 原始 NZ descriptor 保持步长。例如 M=55 时：完整源 strideM=64，首AIV取28行、另一AIV取27行；第二份数据首地址增加 `28×16×4=1792B`（64B对齐），源的 N分形步长仍为64，而不是按27行重建成32。目的两个UB都从各自局部第0行开始写。

去掉 `GetInputTensor()` 中为了双目标搬运强制M向偶数补齐的行为，完整 descriptor 使用真实 M。M=3对应UB0两行、UB1一行；M=1对应UB0一行、UB1零行。A/scaleA GM读取仍只取真实行，不扩大末专家读范围。

保持 tiling、公开输入/输出、BF16边界、SiTU/MX数学、精度阈值、K内 prologue/MMAD双buffer、v3交接协议不变。没有中间BF16落GM，也没有回退旧实现。协议/设备诊断标记提升为4，adapter要求组件版本>=4，ST必须看到 `device v4`。

## 7. 验证：这次新增真正针对结果搬运的检查（2026-10-16 17:41:24 CST）

`tests/compile/situ_l0c_store_test.cpp` **实例化生产 helper**，通过明确的 host instrumented Tensor API 记录实际 copy 调用，并在宿主数组上验证搬运行归属和 BF16 结果。覆盖：

- M=1..256、N=32/64/96/128，共1024组；两个128KiB L0C half。
- AIV0/1目标选择、真实行数、odd-M与M=1空AIV、不写多余行/尾部。
- 保留源NZ完整M步长、第二AIV源地址偏移及64B对齐。
- scalar位模式必须为 `0x42800000`；预期为 `BF16(source×64)`，不是无缩放cast。
- 256种packed FP4字节×2个nibble=512项独立位映射，证明展开数值×64恢复原始FP4。
- 负向检查：旧 dual+转换组合明确被拒绝，防止测试将它当合法。

此 fixture 不模拟NPU流水/指令，只测生产helper发令参数和几何/数值契约；禁止作为设备编译和精度通过的替代证据。

已执行 `check_situ_header.sh`：上述1024组/512映射、原960组scale字节归属、48组reference descriptor、SiTU两个include分支、同步helper检查均通过。Python16项契约及8项故障流程检查通过，shell语法、Python语法、两个仓库 `git diff --check` 通过。未执行CANN编译、真实stage2、19项NPU精度和性能，不能宣布它们已通过。

## 8. 文件和复测步骤（2026-10-16 17:41:24 CST）

ops-tensor改动：新增 `situ_l0c_to_ub.h`；paired `CopyStoredL0cToUb()` 转调它；fusion epilogue用真实M；组件版本4。原普通GM/UB输出入口、其他算子运行路径不改。

ops-nn改动：adapter版本检查、ST设备标记版本、C++结果搬运fixture及其专用stubs、契约检查、编译辅助脚本、移除过时的偶数padding同步测试表述，以及本文/历史文档更新。

同时同步两个仓库，重新打包并安装**本次生成的包**，随后source安装环境。仅JIT Python adapter不会编译设备kernel：

```bash
cd /home/100957539/ori/ops-nn
unset GMSQ_DIAGNOSTIC_STAGE
bash build.sh --pkg --ops=grouped_matmul_situ_quant,situ_mx_quant --soc=ascend950
# 安装本次实际生成的.run到原前缀，再source：
source /home/100957539/ori/custom/vendors/custom_nn/bin/set_env.bash
python3 matmul/grouped_matmul_situ_quant/tests/st/test_grouped_matmul_situ_quant_precision.py --diagnose-pipeline
```

应先看到 stage1/2/3 各自 `device v4` 标记，再是 stage0 的完整对照。截图设备为2，复测应保持使用同一健康设备/原有设备选择配置，不应将其他设备的初始化错误混入对照。若设备因当前异常失效，先由维护者按正常流程恢复；脚本不擅自reset整卡。

最小case通过后再执行：

```bash
bash matmul/grouped_matmul_situ_quant/tests/st/verify_installed_arch35.sh /home/100957539/ori/custom
```

wrapper仍依次执行分段定位、shared-UB精度、example、19项精度及A5/M1024性能；任何设备错误即停。不得将 stage1/2/3 的完成标记当精度通过，只有正常stage0比较通过才是该case数值通过。

## 9. 性能和剩余边界（2026-10-16 17:41:24 CST）

本轮仍尽量复用ops-tensor：权重prologue、scheduler、MMAD、Tensor API数据搬运、SiTU和MX组件均保留。单目标copy增加了结果搬运指令数，但没有增加结果总有效字节数（两个半矩阵相加就是完整矩阵），没有加BF16 GM中转；标量恢复在Fixpipe中完成，不增加一次Vector全量乘法。

因此有合理依据认为它比退回完整GM中间结果更适合作为当前正确性修复；但新增copy开销、硬件调度和端到端性能都必须实测，不能承诺140us或不劣化于A3。当前第一目标是健康设备上stage2和完整精度闭环。

若v4 stage2仍失败，应查合法单目标copy的实际参数/PC，而不是撤掉×64或继续放宽精度阈值；若stage2通过而stage3/0失败，再按新的第一失败阶段调查。**本轮已经修正了有源码证据的缺陷，但不是已取得950通过结果的公告。**
