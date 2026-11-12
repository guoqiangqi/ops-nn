# SoftmaxFocalLoss：A5 极端规格性能修改与验证

## 问题与证据

问题单 #44 使用 GEIR，CANN/TTK/golden 版本为 20261028。附件包含 142 个性能用例和 2 个单 case 性能失败；两个失败结果的精度、确定性均为 PASS。

| 用例 | 输入与属性 | 原始 NPU / GPU 耗时 | 静态定位 |
| --- | --- | --- | --- |
| `SoftmaxFocalLoss_L1_accuracy_perf_d_b_041` | pred `(4,6,9,7,4,7,6,1)` FP16，target INT32，weight FP32；gamma 缺省 2，alpha 0.25 | 230.779 / 30.200 us | A=254016，R=1。逐行搬运时，每行有效数据很少却需要补齐，仍逐行执行向量计算、两次行归约与广播，指令和搬运效率低。 |
| `SoftmaxFocalLoss_L1_accuracy_perf_d_b_118` | pred `(8374558,)` FP16，target INT32，无 weight；gamma 2，alpha 0.25 | 4366.737 / 785.000 us | A=1，R=8374558。按行分核只能启用一个 AIV，全部列块的计算、求和和输出集中在一个核。 |

单 case 门槛均为 GPU/NPU >= 0.185。上述是附件的原始记录，不是修改后结果。问题单中 041 有“仅采到 2/3 轮 PROF，未排除首轮”的警告，必须重新采集完整轮次才能判断真实收益。

源码起点为 ops-nn 的 `d1d5c991c`。问题单引用的外部 golden、完整用例仓库当前账号无读取权限；本次语义核对依据当前内核和仓内 `tests/assets/golden.py`，不能声称已核对外部 20261028 golden 的文件内容。

## 修改及隔离条件

| 调度模式 | 门控 | 执行方式 |
| --- | --- | --- |
| 0 | 其余规格 | 保留原分核、UB 分块、计算和归约代码；旧 tiling key 数值不变。 |
| 1 | `R == 1 && A >= VL_FP32` | 多行合成连续向量；核起点按 VL 对齐；复用原 `CeFwOfSeg`，最终仍 FP32 乘法、原输出转换。 |
| 2 | `A == 1 && coreNum > 1 && 原 chunkNum >= 2*coreNum` | 保留原列块边界，按列块商余数均衡分核；保存未合并的补偿求和结果；一次全核同步后，各核按原顺序合并，再并行输出。 |

只追加调度维度，不增加 TilingData 字段，不改变输入/输出/属性定义。mode 2 使用 MIX_AIV_1_0，其他模式保持 AIV_ONLY；host 已有的 batch schedule 保留。

mode 1 的 UB 预算逐项对应 `pred + target + optional weight + y + yF32`：

`tile * (2 * sizeof(pred) + 4 + sizeof(optional weight) + 4)`。

tile 和核起点均为 VL 的整数倍，末尾只搬运有效元素；整向量 UB 读取不越过已分配 tile。不会为每个单元素行制造补齐数据，也不依赖 target、weight 或 pred 的特定取值。

mode 2 保持原 UB 分配和 `colsPerChunk`，复用输出队列发布 partial，复用输入队列批量读取 partial。每个原列块使用 128B 用户工作区，分别保存 CE hi、FW hi、CE lo、FW lo；每槽 32B。host 同时申请平台系统工作区，kernel 从 `GetUserWorkspace` 起使用用户区域。

## 原性能补丁的隔离策略

- 不把 `exp(gamma*log(1-p))` 改成乘方或近似运算；不改变输入、工作精度或最终 FP16 转换。
- 不用“118 的 target 全为 0”作优化条件；所有数据仍参加原公式计算，保留非法值和非有限值传播。
- 长行保留每个原列块内的向量归约与补偿步骤。工作区存的是 `MergeRowSlots2` 之前的原始 hi/lo；不提前与零合并，不按核生成新的大块归约树。
- 块间严格按原 chunk 顺序执行相同的 TwoSum/残差 NaN 保护；普通求和块（包含短尾块）保持原裸 Add。
- mode 1 为有效单元素计算。原实现中 padding 的 `0 * inf` 在极端负 gamma 下可能产生额外 NaN，不能把这种 padding 副作用当数学语义保留；新增 nonfinite/极端属性验证需对照 golden。
- 所有 mode 2 核在发布完各自 partial 后统一进入一次 SyncAll；没有在同步前提前退出。输出区间按完整原列块分配，只允许全局最后块有非对齐尾部。

按 `UB=253952B、预留32768B、VL_FP32=64、AIV=64` 的显式分析模型，全量 CSV 路由如下。实际参数仍由平台 API 查询，不能由性能 CSV 的“核数=32”直接推出 AIV 数。

| 修改后路径 | 数量 | 用例后缀 |
| --- | ---: | --- |
| mode 1 | 5 | 021、041、136、267、356 |
| mode 2 | 7 | 001、019、099、109、117、118、119 |
| mode 0 | 130 | 其余用例，包括 4 个单元素标量规格与 3 个较短单行规格 |

前两组预期减少结构性开销；提升幅度与是否存在下降必须实测。130 条保留原路径，不能仅凭静态隔离承诺它们的二进制性能绝无波动。

## 119 / 389 有限值误差修复（2026-11-12）

本节补充后续精度修改，覆盖上文“归约保持原实现”的原性能补丁说明。
119 的实际 dump 表明 NPU 与 GPU 相差一个 FP32 ULP；仅将最终低位补回不能在不同归约树模型中稳定通过。
公共 `ExactRowSum2` 原来先将每 64 个元素归约为一个 FP32 值，再做块间补偿；块内已经舍弃的误差无法由块间 TwoSum 恢复。
最终输出又只使用 CE/FW 高位，舍弃了已有的低位。

- 仅对 FP32 pred 的补偿归约，将叶子按 12 位尾数拆分成 high/low，分别 Reduce，低位接入原 TwoSum；分核、UB、列块边界及跨块合并顺序保持不变。
- mode 0 / 2 最终乘法保留 CE/FW 低位，并用 FMA 恢复高位乘积残差；只清非有限补偿项，保留主值 NaN/Inf 和无补偿时的有符号零。
- FP16 路径、mode 1 和 FP32 普通短行求和不增加这套计算，原性能失败 041 / 118 不受此计算改动影响。已通过的 384 尾部 mask 修复保留。
- API 依据：[Ascend 950 Reg 精度规范](https://asc.gitcode.com/api/appendix/reg_vector_compute_interface_precision_standard_summary.html)规定 `MulAddDst` 等效 FMA，Add/Sub/Mul 支持非正规数；乘法补偿参考同仓 `batch_norm3d_compensated_math.h::MulPair`。

实际 119 数据的三种归约树 × 三种列宽 CPU 模型均得到 GPU 输出 `-886883634642944`，三方误差比值由 `1.937203` 降至 `1.0`。
389 的实际 dump 中，旧模型（相邻二叉归约）逐位复现全部 121 行 NPU 输出，RMSE 比值 `1.5003242607` 与失败日志一致。
候选修改的三种归约树 × 三种列宽模型均得到精确 FP32 叶子和的最终乘积舍入，RMSE 比值降至 `0.4397636323`；
Log 取相邻两个 FP32 值时，模型比值分别为 `1.4334626540` 和 `0.8782887321`，共 27 组模型均低于 `1.5`。
两条实际 dump 已检查 NPY 长度并校验本地副本 SHA256。上述结果均为 CPU 数据重放，尚未验证修改后 A5 二进制的 cross_check。
模型不模拟设备 Log/Exp。尾数拆分不是任意动态范围下的精确求和保证，FP32 长行增加了 Reduce 和补偿运算；精度及耗时均须在 A5 上复测。

优先复测 119、389，随后回归 384、L0_020、041、118，并执行全量 142 条性能用例和 L0 功能用例。
必须使用同一组输入、golden、CANN、TTK 做 cross_check；不能只验收两个新失败用例。

## 已完成的本地验证

- NumPy 模型当前 10 项测试通过：原调度验证，以及 FP32 高低位归约/乘法、三种归约树、长短尾块、非正规数、NaN/Inf、有符号零和 384/L0_020 padding 回归。
- 分核/UB 静态检查覆盖现有两种 pred dtype 和三种 weight 状态；新增 6 项 host UT，覆盖失败规格、路由门槛、UB、工作区以及普通规格旧路由。
- 新增 GEIR CSV 60 条：2 个原失败用例，以及 dtype/weight 组合、VL±1、非对齐尾部、较大单行、gamma=0/负 gamma 和 nonfinite 用例。
- `git diff --check` 通过。

NumPy 模型不执行 AscendC 指令，不能证明设备 Log/Exp 的误差、同步正确性或真实耗时。当前 Windows 无 CANN 编译器与 NPU；host UT、设备编译、GEIR、memcheck 尚未执行。

## A5 环境待执行

从仓库根目录编译全部新增变体，不能仅编译原 tiling key：

```bash
bash build.sh --pkg --soc=ascend950 --ops=softmax_focal_loss
bash build.sh -u --soc=ascend950 --ops=softmax_focal_loss
```

安装对应包并确认 GEIR 加载的是修改后的二进制，再执行：

```bash
python3 -m ttk geir \
  -i loss/softmax_focal_loss/tests/st/arch35/ttk_geir_softmax_focal_loss_extreme_shapes.csv \
  --plugin loss/softmax_focal_loss/tests/assets/ \
  --device-whitelist=0 -d -b -c=false --xpu-perf --dl=1
```

新增 CSV 中 `_nonfinite` 用例依赖仓内 golden 的 `customize_inputs` 注入钩子。若测试环境使用问题单的外部插件，应先确认该钩子存在，否则这些行不会自动生成 NaN/Inf。

使用相同 golden、软件版本、频率和设备状态分别运行基线与修改版的原始全量 142 条 CSV，保存逐 case 精度、确定性及性能结果。验收要求：两个原失败用例达到门槛；原已过性能用例不得变失败；全量精度与确定性全部通过；检查所有受影响规格的性能变化。重新采集完整 PROF 轮次，并进行非对齐尾块及多核工作区的 memcheck。

本地模型重跑：

```bash
python loss/softmax_focal_loss/tests/ut/op_kernel/arch35/test_softmax_focal_loss_schedule_model.py -v
```
