# GroupNormSiluQuant arch35 设计文档

## 1. 范式与模板选型

- 范式：**regbase**（Reg 矢量），对齐 norm 族 arch35 既有实现。
- **参照模板：`norm/group_norm_silu/op_kernel/arch35/`**（完整 regbase，含 4 调度 + empty_tensor）。
  - 理由：GroupNormSiluQuant = GroupNormSilu + 静态量化输出。GroupNorm+仿射+SiLU 段与 group_norm_silu **完全一致**，只在输出段增加"量化→int8"与新增 `quantScale` 输入。
- 不照抄 A2 arch22（`group_norm_silu_quant_b16.h` 仅用于提取量化语义，不复制其 TQue 结构）。

## 2. 调度结构（沿用 group_norm_silu regbase）

入口 `op_kernel/arch35/group_norm_silu_quant.cpp` 按 TilingKey 分发以下模板类（**仅 same-type，T2=DTYPE_X，无 mix-type**）：

| TilingKey | 模板类 / 文件 | 适用 |
|---|---|---|
| 1000 | `...RegbaseEmpty` / empty_tensor.h | 空张量(elemNum=0) |
| 1100 | `...RPartialLoad` / r_partial_load.h | R 轴部分载入 + Welford,主路径 |
| 1110 | `...RFullLoad` / r_full_load.h | R 轴全载 + 两遍 |
| 1120 | `...RPartialLoadGeneralized` / r_partial_load_generalized.h | 大 channel(>4096) 逐通道,部分载入 |
| 1130 | `...RFullLoadGeneralized` / r_full_load_generalized.h | 大 channel 全载 |
| **1140** | `...SplitReduce` / split_reduce.h | **少组+大 reduce**(N*num_groups<核数 且 elemNum≥65536 且 shapeD≥2):按 shapeD 通道把单组切到多核,两阶段跨核 Welford(需 userWorkspace) |
| **1150** | `...ManyTinyGroups` / many_tiny_groups.h | **多小组+tiny reduce**(N*num_groups≥核数 且 shapeD==1 且 elemNum≤32 且 shapeC>4096):把"组"放到向量 lane,一条 WholeReduceSum 批量算多组,摊薄 per-group 开销(无 workspace) |

> 命名 `GroupNormSiluQuant*`；tiling struct `GroupNormSiluQuantRegbaseTilingData`（在 group_norm_silu 基础上加 `shapeQuantScale`；1140/1150 另加 `coresPerGroup`/`groupInvCnt` 字段）。1140/1150 为纯性能优化,在主 tilingKey 选定后以窄守卫条件覆盖,不满足即回落,不扩不缩支持范围。

## 3. 相对 group_norm_silu 的改造点（核心）

1. **新增输入 quantScale (fp32)**：kernel Init 增 `quantScaleGm`；per-tensor(shapeQuantScale==1) 读标量,per-channel 读 gammaBuf 同结构的 per-cIdx。
2. **输出 dtype T1 → int8**：`siluGm` 改 `GlobalTensor<int8_t>`；输出段在 SiLU 结果后插量化。
3. **量化段（reg 内联，替换 group_norm_silu 的直接写回）**：
   ```
   yf = silu * (1 / quantScale[c])     // Muls, reg
   yh = Cast<half>(yf, CAST_NONE)      // 或直接 fp32→int8 的 reg 路径
   y_int8 = CastFromF16ToI8(yh, -128)  // 下溢钳 -128,对齐 A2 语义
   ```
   优先用 regbase 原生 `Cast` reg 路径（fp32→int8 带 round），核实 asc-devkit 是否有直接接口；否则走 fp32→half→int8 两段（对齐 A2）。
4. **量化输出对齐/搬运**：int8 输出的 DataCopyPad blockLen 按 int8 字节数；rightPadding 按 32B block 对齐（norm 族红线,见 op-family-lessons）。
5. **def / tiling**：attr 相同（num_groups/eps/activate_silu），tiling 增 shapeQuantScale 推导。

## 3b. 精确改造点（已通读 group_norm_silu regbase 定位）

基座已拷贝：`op_kernel/arch35/group_norm_silu_quant_regbase_{base,welford,two_pass,empty_tensor}.h`（generalized 两个先缓，主路径跑通再补）。

**kernel 数据流**（welford.h 为例）：`CalMeanAndRstdByWelford` → `NormalizeAndSwish` →（按 channel/HW）`VFNormalizeAndSwishAlign<T1,T2>` 算 silu 写 `yTensor`(T1) → `CopySilu2Gm<T1>` 拷到 `siluGm`(T1)。

**base.h 里 silu 的 VF 核心链**：
`VFNormalizeAndSwishAlign` → `VFInnerNormalizeAndSwishAlign<T1,T2,activateSilu,hasGamma,hasBeta>`（base.h:1370）→ 循环内 `VFInnerNormalizeAndSwish`(出 fp32 reg `y`) + **`StoreOutputData<T1>(yLocal,y,pregLoop,off)`(base.h:138, fp32→b16 存)**。

**量化改造（精确到函数）**：
1. **新增 `StoreQuantData`**：替代 `StoreOutputData<T1>`——`Mul(y, y, invQuantScaleReg)` → `Cast<int8_t,float,castTrait>`(round) → `DataCopy<int8_t, StoreDist::...>` 存。**invQuantScale reg**：per-tensor 用标量广播,per-channel 按 cIdx 载。
2. **`yTensor`/`siluGm` 类型 T1→int8**（welford.h:217/230/288/301,two_pass 同）。`CopySilu2Gm` 特化 int8(blockLen 单位=1B)。
3. **新增 quantScale plumbing**：Init 增 `quantScaleGm`(fp32)+`quantScaleTensor`;`ParseTilingData` 读 `shapeQuantScale`;VF 函数签名多传 quantScale。
4. **裁 mix-type（已完成）**：kernel 入口只实例化 same-type `<DTYPE_X, DTYPE_X>`；tiling 的 mix 分支(CheckMixType/CheckMixRegBase/isMixType + mixType 三目设 key + `*_MIX_TYPE=110x/111x/112x/113x` 枚举)已全部删除；gamma/beta dtype 校验改为严格 == x。与 A2 一致仅 same-type。
5. **mean/rstd 输出保持 x dtype**（A2 语义,别跟 gamma 走）。

**int8 量化 store 权威范式(已从仓内真实代码定位)**：
- 参考 `norm/rms_norm_quant_v2/op_kernel/arch35/rms_norm_quant_v2_regbase_common.h`(rmsnorm→量化→int8 的 regbase 范例):
  - 量化 cast：`Cast<int8_t, half, castTraitFp162Int8>(xOut, xRegFp16, preg)`（需先 fp32→half 或直接定义 fp32→int8 的 castTrait,含 round 模式）
  - int8 store：`DataCopy<int8_t, StoreDist::DIST_NORM_B8>(dst, xOut, preg)`（另见 add_rms_norm_dynamic_mx_quant:608 一致用法;add_rms_norm_dynamic_quant_regbase_perf:403 用 DIST_PACK4_B32）
- `StoreQuantData` 照此实现:`Mul(y, y, invQuantScaleReg)` → (fp32→half→)int8 cast → DIST_NORM_B8 store。下溢钳位由 int8 cast 饱和语义保证(核对 A2 的 -128 行为一致)。

## 4. Tiling 设计

- 沿用 `GroupNormSiluRegbaseTilingData` 字段（numPerCore/innerNumPerCore/shapeC/shapeD/hwNum/elemNum/numGroups/epsilon/...）。
- 新增 `shapeQuantScale`（1 或 shapeC）。
- 核间：按 N*numGroups 切分到 64 核；UB：processSize 由 UB(240KB) 反推，含 x(T1)+fp32 中间×若干+gamma/beta(fp32)+quantScale(fp32)+int8 输出。
- host tiling 放 `op_host/arch35/`，用 gert::TilingContext + IMPL_OP_OPTILING；顶层不留 `*_tiling*.cpp`。

## 5. 支持范围（对齐 A2）—— 已核实：仅 same-type，无 mix-type

x/gamma/beta = bf16/fp16（**三者强制同 dtype**）；quantScale=fp32；yOut=int8；mean/rstd 与 x 同 dtype。

**mix-type 结论（已核实 A2，四处一致）**：A2 **不支持** fp32 gamma/beta。
- def：gamma/beta 仅 bf16/fp16；
- kernel：唯一 TilingKey 1031 → `GroupNormSiluQuantB16<DTYPE_X, DTYPE_X>`（T2≡T1）；
- tiling：`OP_CHECK_IF(xDtype != gammaDtype, "The dtype of x and gamma must be consistent.")`，且 gamma==beta；
- aclnn：`OP_CHECK_DTYPE_NOT_MATCH(gamma, self->GetDataType())`。

→ **arch35 只实现 same-type（T2=DTYPE_X）**，裁掉 group_norm_silu 模板的 mix-type(T2=float) TilingKey（1101/1111/1121/1131/1001），TilingKey 集减半：仅保留 1100/1110/1120/1130 + empty 1000。

## 6. 交付物（arch35）

**文件命名（按仓内现代约定 deep_norm/foreach_add_list/hard_swish_grad_v2，非旧 _apt）**：
- 入口：`op_kernel/arch35/group_norm_silu_quant.cpp`（与顶层 A2 同名，arch35/ 子目录；**不用 `_apt.cpp`**）
- 调度头：`arch35/group_norm_silu_quant_regbase_{base,r_partial_load,r_full_load,empty_tensor}.h`
  - **调度命名用自解释的载入策略名（用户明确要求，非族默认 welford/two_pass）**：
    - `r_partial_load`（原 welford）= R(reduce)轴部分载入 + Welford 单遍算 mean/rstd；类 `GroupNormSiluQuantRPartialLoad`
    - `r_full_load`（原 two_pass）= R 轴全载 + two-pass 两遍；类 `GroupNormSiluQuantRFullLoad`
    - 文件名=分派意图(载入策略)，内部方法名保留 Welford(实际算法)——两层各表其义
  - TilingKey 名同步 `TILINGKEY_R_PARTIAL_LOAD`(1100)/`TILINGKEY_R_FULL_LOAD`(1110)/…(数值不变)
- tiling：host `op_host/arch35/group_norm_silu_quant_tiling_arch35.{cpp,h}`（tilingKey 枚举内含于 .h）；kernel 侧 struct `op_kernel/arch35/group_norm_silu_quant_tiling_data.h`
- def `opFile.value = "group_norm_silu_quant"`（纯名）
- CMakeLists：`add_kernel_sources(COMPUTE_UNITS ascend910b ascend910_93 ...)` + `add_kernel_sources(KERNEL_SRC arch35/group_norm_silu_quant.cpp COMPUTE_UNITS ascend950)`
- op_host: `arch35/` tiling + def.cpp config_regbase + AddConfig("ascend950") + config/ascend950/binary.json
- scripts/kernel/binary_config/ascendc_config.json 补 `{"name":"GroupNormSiluQuant",...,"ascend950"}`
- **图模式（GE 图）交付件（2026-07-16 补齐，转测走图模式必需）**：
  - **算子 IR proto**：`op_graph/group_norm_silu_quant_proto.h`（`REG_OP(GroupNormSiluQuant)`，名字对齐 def.cpp：x/gamma(opt)/beta(opt)/quantScale → yOut(INT8)/meanOut/rstdOut）+ `op_graph/CMakeLists.txt`（`add_graph_plugin_sources()`）
  - **graph infershape**：`op_host/group_norm_silu_quant_infershape.cpp`（`IMPL_OP_INFERSHAPE`：yOut=x/INT8，mean/rstd=(N,num_groups)/x dtype；共享注册，A2 亦生效但只增图推导不改 aclnn）
  - **geir example**：`examples/arch35/test_geir_group_norm_silu_quant.cpp`（ascend950 的 `--run_example graph` 只找 `examples/arch35/`）；README「图模式调用」行链接之。**真机图模式调测通过**（fp16 per-tensor + bf16 per-channel 两图 RunGraph success）
- examples/：`examples/test_aclnn_group_norm_silu_quant.cpp`（aclnn）+ `examples/arch35/test_geir_group_norm_silu_quant.cpp`（图模式）
- tests/ut/op_host/：**arch22/（A2 tiling UT）+ arch35/（tiling 14 例 + infershape 2 例，per-SoC 子目录路由）** + test_aclnn_*（aclnn UT）；tests/ut/op_kernel/（平铺）；docs
- 支持范围守卫（对齐 A2）：x 维度 2-8（arch35 补齐 `X_SHAPE_MAX_LEN=8` 上限校验）、num_groups>0 且整除 C、quantScale∈{1,C}、gamma/beta dtype==x
- 产品支持表（README + docs/aclnn md）：Ascend 950PR/950DT = √（本次交付新增）
- 交付件: 本目录 golden(竞品接口) + 功能泛化/新精度/性能 xlsx

## 7. 已核实/已解决（原风险项）

- fp32→int8 量化：走 `fp32→int16(CAST_RINT)→fp16→int8` 高精度 idiom（int16 中转对齐 golden round，避免大值 fp16 分辨率翻边界）；无 fp32→int8 单步 reg 路径。
- int8 下溢/上溢钳位：量化前 `Maxs(-128)/Mins(127)` 钳位，再 Cast。
- quantScale 形态：per-tensor(1)/per-channel(shapeC) 均支持；已在 tiling 加长度校验（≠1 且 ≠shapeC → GRAPH_FAILED）。
- int8 输出 DataCopyPad：blockLen 按 int8 字节数；逐通道/逐行 32B 对齐已处理（见各 generalized 模板）。
- mix-type：A2/A5 均仅 same-type，tiling 残留 mix 死代码已删。

## 8. 测试与精度验证建议（含踩坑沉淀）

### 8.1 精度判据（按 compute dtype 分级，逐元素口径）
- **fp16：双千分之一** = 逐元素相对误差与绝对误差均 ≤ 2⁻¹⁰(≈9.77e-4)。
- **bf16：双千分之四** = 逐元素相对/绝对误差 ≤ 4e-3（注：TTK 默认阈用 2⁻⁷≈7.8e-3，比 4e-3 松；交付判定以 4e-3 为准，bf16 连续输出因尾数仅 8 位，mean/rstd 的 mare 可能到 5~6e-3，需结合三方真值确认是否为固有舍入）。
- **fp32：双万分之一**。
- **判据不是"通过率%"**，是逐元素 mare/mabe 上限。用 TTK 的 `stat_rel_err`(mere+mare)看，别用 `binary_equal`（对浮点/量化过严）。

### 8.2 int8 量化输出的判据（±1 是正常的）
- int8 的 ±1 差异是**量化边界 tie 的正常现象**：silu/affine 输出除以 scale 后落在 k.5±ulp 时，round 方向由亚 ulp 噪声决定，NPU/GPU/CPU 各实现都可能不同。
- **不要用 binary_equal 判 int8**（任何 ±1 都挂）。用**失配率**（1−precision% ≤ 双千分之一/四）或**反查连续值**确认。
- **确认方法（务必做，别默认 ±1 就是对的）**：dump 量化前连续值 `out/scale`，检查所有 int8 差异位置的连续值距 .5 边界 < ~1e-3（贴边界即正常 tie）；反之若差异位连续值远离 .5，则是真 bug。

### 8.3 三方真值比对（NPU / GPU / CPU-fp64）
- 用**同一份输入**（从 NPU dump 取 x/gamma/beta/quantScale），分别在：① NPU（部署 binary）② GPU（A100 torch fp32，`gnsq_gpu_perf/`）③ CPU（numpy **fp64** 高精度真值）算 int8，三方交叉比。
- 三方逐位一致 ⟹ 算法正确；仅在连续值 = k.5±ulp 的边界元素上偶有 ±1 ⟹ fp 固有、非 bug（gnsq_071/gnsq_183 均以此定案）。
- bf16 输入需按位解码：`(uint16<<16).view(float32)`。注意 `activate_silu` 开关（False 时不加 silu）。

### 8.5 inf/nan 行为契约（DFX，2026-07-20 补验）
- **契约**：group norm 为纯算术，inf/nan 按 **IEEE 语义自然传播**——含 inf/nan 的 group 其 mean/rstd 与归一化输出为 inf/nan，int8 量化位随之（与 numpy/torch 一致）。NPU 不做特殊屏蔽。
- **已真机验证**：manual 输入注入 inf/-inf/nan，TTK `-b release` 对 golden(numpy fp64) 逐元素比 —— fp16 + bf16 各 1 case **BIN_GOLD 100% PASS**（y int8 `binary_equal`、mean/rstd `mare=0.0`）。harness/结果落 `05_test_result/precision/inf_nan/`。
- 注：gnsq 曾修过 slack 残留致 NaN/Inf 的 bug（见 §踩坑），此验证同时守护该回归。

### 8.4 偶现（flakiness）排查——必须多跑
- **同 seed 多跑 ≥3 遍**；若 pass%/mere 逐次变化 = 非确定 = 读到未初始化 UB 残留（context-dependent）。
- 常见根因：① 归约按满向量寄存器(VL_FP32=64)过读到未初始化 slack（残留可能 NaN/Inf，掩码归约未必屏蔽）→ 归约前清 slack；② 复用 buffer 的 gap/slack 残留（如量化中转 buffer 复用）；③ UB→UB DataCopy(PIPE_MTE2) 与消费 Mul(PIPE_V) 缺 V↔MTE2 同步 → 读到未写完的数据。

### 8.5 数值稳定性
- 方差**必须两遍法** `Σ(x-mean)²/N`，不要用 `E[x²]-mean²`（低方差组 catastrophic cancellation，rstd 偏差且放大微抖成偶现）；对齐 golden `np.var` 的两遍算法。
- rstd 用**精确 `Sqrt+Div`**，不用 `Rsqrt`（half 不满足双千分之一）。

### 8.6 host/kernel UB 布局一致性（同地址写）
- host 预留 UB **必须逐 buffer 对齐 kernel 实际分配**。踩过的坑：kernel 对 quantScale 按 rows 个 fp32 常驻，host 却按 shapeQuantScale 预留 → per-tensor 少预留 → dichotomyAddLocal 溢出覆盖 meanTensor（mean 被 var 分块和覆盖成常量）。**症状：某输出确定性错成近似常量、相邻输出却正确 → 强烈提示同地址覆盖**。

### 8.7 验证走部署 binary
- 泛化/精度定论走 `--binary=release`（测部署 .o），dyn/JIT 只用于快迭代调试（编译更宽松，可能放过 --pkg 会报的错，且缓存需 `rm kernel_meta/*`）。
