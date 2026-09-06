# MultiAddRmsNormDynamicQuant · 设计（02，arch35/Ascend950 移植）

> 支持面对齐 01/A2；本文只写 arch35 实现设计。**黄金参照 = 同族 `norm/add_rms_norm_dynamic_quant`（= 本算子去掉 multi-add 的版本，已完成 arch35/Ascend950 移植）**。

## 1. 范式与模板选型

- **arch35 内核 = regbase**（非照抄 A2 的 TQue 式 normal/single_row/cut_d）。依据：同族 rms_norm 系（`add_rms_norm_dynamic_quant`/`rms_norm`/`deep_norm`/`add_rms_norm`/`add_rms_norm_quant`）arch35 全部 regbase 化。
- **参照模板 = `add_rms_norm_dynamic_quant/op_kernel/arch35/`**：`*_regbase.h`（normal）/`*_regbase_perf.h`/`*_regbase_single_row.h`/`*_regbase_split_reduce.h`/`*_regbase_common.h`/`*_empty.h`，入口 `*_apt.cpp` 按 TilingKey 分发，kernel 模板 `<DTYPE_X1, DTYPE_Y1>`。
- **复用面**：RmsNorm + DynamicQuant（0/1/2 smooth_scale 三分支、row_max/127 对称量化、scale1/scale2 fp32）与参照**语义完全相同 → 参照 regbase 核心可直接复用**。
- **唯一差异（本算子增量）**：① 前置 **multi-add**：`x = Σ(x1List[0..x1Num-1]) + x2`（参照是单 `x1+x2`）；② **无 beta**（参照有 beta 输入，本算子无）。
- **声明**：不照抄 A2 arch22 TQue 内核；regbase 化以取 arch35 性能。

## 2. 算法 → arch35 映射

每行（归一化维 D）：
1. **Multi-Add（增量）**：CopyIn `x1List` 各 tensor + `x2`，逐元素累加成 `x`（TensorList 长度 `x1Num`∈[1,5] 由 tiling 给）。A2 kernel 已有 `x1GmList[i]=GetTensorAddr<T>(i,x1)` + `x1Num` 逻辑，arch35 沿用（regbase 下用 reg 向量累加，`x1Num` 循环上界静态）。输出 `x`（fp16/bf16，pre-norm 和）。
2. **RmsNorm**：`Rms(x)=sqrt(mean(x²)+eps)`，末维归约；`y = x/Rms·gamma`。中间量 fp32。输出 `y`。
3. **DynamicQuant**：按 smooth_scale 个数三分支（见 01 §2），`row_max(|·|)/127` → scale，`round(·/scale)` → int8。输出 `y1/y2`（int8）、`scale1/scale2`（fp32，逐行标量）。

参照 regbase 的 step2/3 直接用；step1 从"单 add"扩成"多 add 累加"。

## 3. 调度结构与 TilingKey（镜像参照）

| TilingKey | kernel | 场景 |
|---|---|---|
| 100 | `...RegbasePerf` | 主性能路径 |
| 101 | `...Regbase` | 通用 normal |
| 102 | `...RegbaseSingleRow` | 单行/小 N |
| 103 | `...RegbaseSplitReduce` | 大 D 跨核归约 |
| 500 | Empty | **不设独立 empty 内核分支**——空输入由 tiling 统一短路：`numM==0 或 numN==0` 时置 `needRun=false`，`GetTilingKey()` 返回 `TILING_KEY_UNRUN`，入口三个 `TILING_KEY_IS(1/2/3)` 均不命中，内核不执行，输出保持同形空张量（空进空出） |

入口 `op_kernel/arch35/multi_add_rms_norm_dynamic_quant.cpp`（现代 `add_kernel_sources` 接线，非 `_apt.cpp`——见 §7）按 TilingKey 分发，kernel 模板 `<DTYPE_X1, DTYPE_Y1>`（DTYPE_X1=fp16/bf16，DTYPE_Y1=int8）。

## 4. Tiling 设计

- 沿用现 A2 tiling 的 `numFirstDim(N)/numLastDim(D)/numLastDimAligned` + `lastDimSliceLen/lastDimLoopNum`（大 D 切分）+ `x1Num`（multi-add 个数）+ `smoothNum`（0/1/2 决定量化分支）+ `useCore`。
- arch35 tiling 放 `op_host/multi_add_rms_norm_dynamic_quant_tiling_arch35.cpp`（**顶层，文件名带 `_arch35` 后缀，无 `op_host/arch35/` 子目录**；参照 `add_rms_norm_dynamic_quant` 同为顶层 `*_tiling_arch35.cpp`），host struct 用 plain struct，TilingKey 选择按 N/D/core 规模（perf/single_row/split_reduce）。
- UB 反推：regbase 每行需 x/y(fp32 中间)/gamma/smooth/quant 中转，按 `lastDimSliceLen` 切；multi-add 额外常驻 x1Num 个输入行的累加缓冲（复用累加寄存器，不额外多份）。

## 5. Kernel 实现要点 / 改造点（相对参照 add_rms_norm_dynamic_quant）

1. **加 multi-add 前置**：参照 `CopyInX(x1)+CopyInX(x2)` 后单次 Add；改为 `for i in [0,x1Num): CopyIn x1List[i] → 累加`，再 +x2。`x1Num` 静态循环上界（≤5）。
2. **删 beta**：参照有 `CopyInBeta`/beta 加法；本算子 def/proto 无 beta，全部删除（Init 签名、CopyInBeta、beta 参与的计算）。
3. **DynamicQuant 三分支**：0/1/2 smooth_scale——直接复用参照（语义相同）。
4. **cleancode**：multi-add 累加与参照 rms 主体抽共享 common（别复制两份）；`x1Num` 除法/索引守卫（`if(x1Num==0) `不可能但守 divisor）。
5. **regbase 红线**：VF 同步配对、`__VEC_SCOPE__` 融合不拆、32B/VL 对齐（int8 落盘 32B 行对齐，量化窄化后 `Pack` 再 UnAlign 写——gnsq 血泪）、归约前清 slack（防 NaN/Inf 过读，gnsq 血泪）。

## 6. 支持范围（对齐 A2）

见 01 §4。dtype/shape/attr/通路边界一律对齐 A2；A5 仅新增 ascend950。

### 6.x DFX / 边界与异常输入声明（行为契约）

- **空 tensor**：**支持**，空进空出。任一轴为 0（含末维/归约轴为 0、多轴同时为 0）均由 tiling 短路（见 §3 的 500 行），不需要独立 empty 内核分支。
- **inf/nan**：RmsNorm/量化为算术，inf/nan 按 IEEE 传播（含 Rms=inf/nan、量化位），与竞品/golden 一致；归约前清 slack 防未初始化 NaN 污染。
- **确定性**：多核归约（split_reduce）跨核 partial + SyncAll，需保证确定；参照已处理。
- **-1/-2 动态 shape**：infershape 传播（y1/y2/x/y=x shape、scale=去末维）；动态 rank 按框架。

## 7. 交付物（arch35）

- **op_kernel/arch35/**：`*_regbase{,_perf,_single_row,_split_reduce,_common}.h` + `*_empty.h`（empty.h 存在但**未被 include / 未接入**，dispatch 无 empty 分支）；入口 `op_kernel/arch35/multi_add_rms_norm_dynamic_quant.cpp`。**接线 = 现代 `add_kernel_sources`**（`op_kernel/CMakeLists.txt` 双 `add_kernel_sources` 路由 910b·910_93 与 ascend950；def `opFile.value`=算子名，非 `_apt`）。**未沿用参照的旧 `_apt.cpp`**——按 [[ops-nn-arch35-kernel-convention]]『接线一律现代 add_kernel_sources，别因语义参照用 _apt 就跟 _apt』。
- **op_host/**（顶层，无 arch35 子目录）：`multi_add_rms_norm_dynamic_quant_tiling_arch35.cpp`（无 tiling_empty）；**def 加 `AddConfig("ascend950", aicoreConfig)`** + `opFile.value`=算子名。
- **config/**：仅 `ascend910b`/`ascend910_93`（**未建 `config/ascend950`**）；ascend950 binary 闸门 = def `AddConfig("ascend950")`，无需 config——见 [[ops-nn-arch35-kernel-convention]]（闸门是 def AddConfig，非 config/ascendc_config）。
- **通路**：GE proto（`op_graph/` 已有）+ fusion_pass（已有）；**无 aclnn/tf/onnx**（对齐 A2）。
- **UT/ST/docs**：arch35 tiling UT（照 deep_norm arch35/ 子目录）+ README 补 Ascend950 产品支持行 + 图模式调用。

## 8. 风险与待澄清

- **[已定案] 空 tensor / 500 empty 分支**：入口 tilingKey 仅 1/2/3（normal/single_row/cut_d），**不设独立 empty 内核分支**；空输入由 tiling 短路（`needRun=false` → `TILING_KEY_UNRUN`，三个分支均不命中）实现空进空出，语义与参照 `add_rms_norm_dynamic_quant` 的 Empty 分支一致，只是实现位置在 tiling 而非内核。
- **[已定案] 接线 = add_kernel_sources**（现代法）：参照族虽用 _apt，但实现按 [[ops-nn-arch35-kernel-convention]]『接线一律现代 add_kernel_sources、别因语义参照用 _apt 就跟 _apt』选了 add_kernel_sources（入口 `arch35/<op>.cpp` + def `opFile.value`=op名），未沿用参照的 _apt。
- **[风险] multi-add TensorList regbase**：x1Num 变长（1~5）在 regbase 下的 CopyIn/累加循环——静态上界展开，注意 UB 缓冲复用不越界。
- **[风险] 无 beta 的删除要干净**：Init 签名/CopyInBeta/beta 计算全删，别留悬挂引用。

## 9. 测试与精度验证建议

- **golden**：竞品接口/拼接（torch：Σx1+x2 → rms_norm → dynamic quant；per-row scale=max(abs)/127），禁 numpy 纯公式。
- **判据**：y1/y2 int8 `abs≤1` 单标杆 + bitwise；x/y、scale1/scale2（fp32/fp16/bf16）三方 ratio 或 dtype 阈值。
- **DFX**：inf/nan（IEEE 传播，manual 注入，对齐 golden）；确定性（多核 split_reduce 多跑）。
- **泛化**：x1Num∈{1..5} × smoothNum∈{0,1,2} × dtype{fp16,bf16} × N/D 规模（含大 D split_reduce、单行、对齐/非对齐）；~whitebox 提取。
- **通路**：GE geir 图模式真机 RunGraph（照 gnsq/参照 examples/arch35/test_geir）。
