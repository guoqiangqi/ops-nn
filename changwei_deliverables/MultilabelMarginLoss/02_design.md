# MultilabelMarginLoss — arch35 (Ascend950) 实现设计

> 对齐 01 需求；支持面全对齐 A2（fp32/fp16/bf16、int32 target、reduction none/mean/sum、2D[N,C]/1D[C]）。
> 结构参照：`loss/soft_margin_loss`（arch35 骨架/tiling/CMake/config，margin 家族最近）+ `loss/nll_loss`（索引+reduction 参照）；算法参照 CANNBot 通用 kernel（`op_kernel/multilabel_margin_loss_impl.h` 的逐行 Process）。

## 1. 算法 → NPU 映射

逐样本（行）独立。对第 n 行（长度 C 的向量 `x`、`target`）：

1. **解析有效标签集 `T`**：顺扫 `target`，遇首个 `-1` 停；有效值 `t_k ∈ [0,C)` 即标签下标。
2. **is_target 掩码**：`isTgt[i] = 1 if i∈T else 0`（输出 dtype 随路径：GE int32 / aclnn 跟随 x）；同时得 float 掩码 `notT[i] = 1 - isTgt[i]`。
3. **行损失（向量化内层）**：对每个标签 `j = t_k`（标量 `xj = x[j]`）：
   ```
   margin_i = (1 - xj) + x[i]                       # 全 C 向量化: Adds(x, 1-xj)
   margin_i = CompareScalar(margin_i>0) + Select    # relu(严格>0=torch z>0,非 Maxs:nan→0 不传播)
   margin_i = Select(notTMask, margin_i, 0)         # 掩 i∈T:用 Select 非乘 notT(避 target 位 inf*0=NaN)
   accVec  += margin_i                              # 跨标签累加
   ```
   行末一次归约 `rowLoss = ReduceSum(accVec) / C`（`Σ_k Σ_i == Σ_i Σ_k`，省去每标签 ReduceSum）。**外层标量循环 over |T|(数据依赖),内层全 C 向量化** —— 把 CANNBot 的 O(|T|·C) 标量嵌套改成 |T| 次 C 宽向量算子。
   > **两处 Select 非算术**（非 `*notT`/`Maxs`）是关键：`Maxs(0,nan)` 会传播 nan、`inf*0` 会造 NaN，均偏离 torch/A2 golden（`if(z>0)`）；Select 只选值不算术，对齐 torch（DFX inf/nan 已真机验证）。
4. **reduction**：`none`→`y[n]=rowLoss`；`mean`→`Σ rowLoss / N`；`sum`→`Σ rowLoss`。

## 2. 范式选型

- **regbase 手写 kernel（非纯 DAG）**:margin 内层可向量化,但**外层 target 循环长度数据依赖**(每行有效标签数不定),不适合 soft_margin_loss 那种全 elementwise DAG。采用 regbase：每行 CopyIn → Cast→fp32 → BuildMask → 标量循环×向量内层 → ReduceSum → reduction 折叠。
- **低精度**:x/y 为 fp16/bf16 时,**CopyIn 后 Cast 到 fp32 做全部中间计算**(margin/relu/reduce),末位 `y`/中间不回退;输出 `y` 再 Cast 回 x dtype（对齐 A2 fp32 中间量）。**`is_target` 输出 dtype 由调用路径决定：GE 图 int32(对齐 A2 IR)、aclnn 跟随 x(fp32/fp16/bf16,torch is_target==self)**——kernel 按 `DTYPE_IS_TARGET` 模板化(`impl.h` 的 `IsTgtT`),按目标 dtype **直接产出**对应 0/1 掩码,**全程零 Cast**(fp16/bf16 亦直接产,不经 int32→float);单算子级由 `op_host` tiling `CheckDtypeValid` 守护 `is_target∈{int32,=x}`。

## 3. Tiling 切分

- **按行 N 切核**:`numCore = min(N, maxCoreNum)`;每核 `myRows = ceil(N/numCore)` 段(尾核可少),`myStartRow` 偏移。1D 输入视为 `N=1, C=len`。
- **每行 UB 预算**:x 行(fp32 C) + target 行(int32 C) + isTgt(int32 C) + notT/margin(fp32 C) + reduce 工作区。C 超 UB 时按列分块循环(tile over C);否则单块。
- **reduction 分路(tilingKey)**:
  | tilingKey | reduction | 输出/调度 |
  |---|---|---|
  | none | `none` | 每核直接写自己行的 `y[myStartRow..]`;无跨核归约 |
  | reduce | `mean`/`sum` | 每核 partial `coreSum`(mean 先折 1/N)→ workspace atomic add → `SyncAll` → core0 `Finalize`(cast+写标量) |
- **is_target 输出**:每行都要写(与 target 同 shape),两路都写。
- host tiling 放 `op_host/arch35/multilabel_margin_loss_tiling_arch35.{cpp,h}`;reduction String→int 解析(`STR_2_INT`,照 soft_margin_loss,**别按 Int 解 String**——那是 CANNBot 踩过的坑:silently mis-decode → none/mean 失败)。

## 4. Kernel 调度（op_kernel/arch35）

- 入口 `op_kernel/multilabel_margin_loss.cpp` 按 tilingKey 分发；regbase 头 `op_kernel/arch35/multilabel_margin_loss_{base,reduce,none}.h` + 共用 base（Init/CopyInRow/CastToFp32/BuildMask/AccumulateRowLoss 抽基类,变体只写差异 —— cleancode 去重,别复制两份）。
- tiling 结构 `op_kernel/arch35/multilabel_margin_loss_tiling_def.h`、key `..._tiling_key.h`。
- 归约:mean 的 `1/N` 折进每核 partial(`coreSum/N`),使 sum-of-partials == mean,Finalize 只 cast+写(照 CANNBot 思路,已验证正确)。
- 除零守卫:`C==0`→rowLoss=0;`N==0`→mean 不除;每个作除数的量入口 `if(divisor==0) return` (codecheck G.EXP.22)。

## 5. 交付物（arch35 规范）

- **build 路由**(CANNBot 版全缺,必补):`op_kernel/CMakeLists.txt` `add_kernel_sources(COMPUTE_UNITS ascend950 AUTO_SYNC false)`;`op_host/CMakeLists` 走 `SUPPORT_COMPUTE_UNIT=ascend950 / SUPPORT_TILING_DIR=arch35` + `add_modules_sources(... COMPUTE_UNIT ... TILING_DIR ... DISABLE_IN_OPP TRUE)`;`config/ascend950/binary.json`;`ascendc_config.json` 补 ascend950。
- **def/proto**:def 对齐 A2(x/target→y/is_target,attr reduction;dtype fp32/fp16/bf16 复用 910b config);`op_graph` proto REG_OP 已在 A2 nn_norm_ops,A5 GE infershape 照 A2。
- **通路**:GE + aclnn(对齐 A2);无 tf/onnx。
- **examples**(test_aclnn + test_geir)、**tests/ut**(op_host arch35 tiling + infershape + op_api + op_kernel arch35 分支)、**tests/st**、**docs**(aclnnMultilabelMarginLoss.md)。
- **tests/assets/golden.py**(`__golden__`,签名照 def:x,target,reduction→y,is_target)。

## 6. 支持范围（对齐 A2）

| 维度 | A5 arch35 | 相对 A2 |
|---|---|---|
| x/y dtype | fp32 / fp16 / bf16(中间 fp32) | 一致 |
| target | int32 | 一致 |
| **is_target** | **int32(GE 图)/ 跟随 x fp32·fp16·bf16(aclnn)** | **🆕 aclnn 跟随 self(torch is_target==self),kernel 直接产 self dtype、零 Cast;见 `design_decision_is_target_dtype.md`** |
| shape | 2D[N,C] / 1D[C],x==target | 一致 |
| reduction | none / mean / sum | 一致 |
| 通路 | GE + aclnn | 一致 |

### 6.x 边界与异常（行为契约）

- **空 tensor：仅支持 N(batch)轴为空**。`[0,C]`(C≥1) → tiling `N==0` 走零行、空进空出（`y` 空 `[0]`/0 标量、`is_target` 空 `[0,C]`）。**类别维 C=0 不支持**（`[N,0]`/`[0,0]`/1D `[0]`），aclnn CheckShape 以 `C≠0` 拒绝为非法（`161002`），对齐 torch/A2。
- **inf/nan**：relu 用 `CompareScalar(>0)+Select`（非 `Maxs`）复现 torch `if(z>0)` 语义，nan 不传播；Select 掩 target（非 `*notT`）避 `inf*0=NaN`。
- **-1/-2 动态 shape**：infershape 支持动态维（-1 传播）+ 动态 rank（-2 UNKNOWN_RANK 透传，照 nll_loss）。

## 7. 风险与对策

- **[风险] target 越界/无 `-1` 终止**:按 A2 语义(A2 TIK 如何处理边界,以其 golden 逐位对齐为准);解析越界下标做 clamp/跳过对齐 A2。
- **[风险] 数据依赖外层循环 → 变长**:kernel 内 `for k in [0,C): if target[k]==-1 break`,循环上界 C 静态,break 提前退出;无动态分配。
- **[已明确] reduction 解析**:String→int(STR_2_INT),非 Int 直解(CANNBot bug 教训)。
- **[已明确] 低精度**:fp32 中间量,输出 cast 回,对齐 A2。
- **[需评估] is_target atomic**:A2 `is_target` 声明 `is_atomic_add`;A5 每行独占写自己行,无跨核冲突,应无需 atomic(待 ST 验证多核不踩踏)。
