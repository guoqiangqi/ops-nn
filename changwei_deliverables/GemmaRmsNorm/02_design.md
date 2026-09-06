# GemmaRmsNorm arch35 设计文档

> 版权年份:2026。A5(arch35 / Ascend950)移植;A2(910b/910_93)不动。

## 1. 范式与模板选型

- 范式:**regbase**(Reg 矢量),对齐 norm 族 arch35 既有实现。
- **参照模板 = 直接复用 `norm/rms_norm/op_kernel/arch35/`**:GemmaRmsNorm 与 RmsNorm 数学上仅差 gamma 的 `+1`,故 arch35 不新写 kernel,直接 `#include` rms_norm 的 regbase 头,靠 tiling 的 `is_gemma=1` 标志在乘 gamma 前插一步 `Adds(gamma, 1.0f)`。
  - 入口 `op_kernel/gemma_rms_norm_apt.cpp` include:
    - `../rms_norm/arch35/rms_norm_regbase_perf.h`(`KernelRmsNormRegBasePerf`,R 全载 + 二分树归约)
    - `../rms_norm/arch35/rms_norm_regbase_split_d.h`(`KernelRmsNormRegBaseSplitD`,R 切分/NDDMA)
  - tiling 复用 `norm/rms_norm/op_host/rms_norm_tiling_arch35.cpp`;op_host `CMakeLists.txt` 声明 `DEPENDENCIES rms_norm`。gemma 自身 op_host 只有 `gemma_rms_norm_def.cpp` + config,**无独立 tiling 文件**。
- **命名说明(重要)**:本算子 arch35 入口用**旧 `_apt` 约定**——`op_kernel/gemma_rms_norm_apt.cpp`(而非现代 `op_kernel/arch35/gemma_rms_norm.cpp`),def 里 `ExtendCfgInfo("opFile.value", "gemma_rms_norm_apt")` 指向之;A2 入口是同目录 `gemma_rms_norm.cpp`。两代靠文件名 `_apt` 后缀区分,非 `arch35/` 子目录。若后续统一到现代约定需改 opFile.value + 文件路径。
- 声明:**不照抄 A2 arch22/TIK**(`gemma_rms_norm.cpp` 走 `../rms_norm/rms_norm.h`,仅用于提取语义)。

## 2. 算法到 arch35 的映射(方案总述)

规则归约算子,映射直白:

- **核间切分**:按归约行 `num_row` 均分到多核(`block_factor` = 每核行数,`last_block_factor` = 尾核)。行间无依赖,天然确定性。
- **行内归约**:每行 `num_col` 个元素求 `Σx²`。
  - 5000(全载):整行载入 UB,fp32 平方后走**二分树折叠归约**(`col_flod_factor`/`powerFactor`)一次算完 `Σx²` → `mean=Σx²·avg_factor` → `rstd=1/sqrt(mean+eps)`。
  - 2001(切分):`num_col` 超单次 UB 容量时按列分块(`ub_factor`/`ub_loop`),分块累加 `Σx²`(可选 NDDMA 搬运,`is_nddma` 由 `num_col ≥ NDDMA_BETTER_STAGE` 决定),再统一 rstd。
- **Gemma 仿射**:gamma 载入 → `is_gemma?` `Adds(+1.0f)`(fp32)→ 乘 `x·rstd` → cast 回 y dtype 写回。mix-type(fp32 gamma)与同型(gamma==x)分别走 `GemmaWithFloat` / `GemmaWithOutFloat`(`rms_norm_regbase_common.h`)。
- **关键点**:平方和/mean/rstd 全 fp32;rstd 走精确 `Sqrt+Div`。

## 3. 调度结构与 TilingKey

入口 `op_kernel/gemma_rms_norm_apt.cpp` 按 TilingKey 分发(数值沿用 rms_norm):

| TilingKey | 宏 | 模板类 / 文件 | 适用条件 |
|---|---|---|---|
| 5000 | `RMSNORM_REGBASE_NORMAL` | `KernelRmsNormRegBasePerf<DTYPE_X, DTYPE_GAMMA>` / rms_norm_regbase_perf.h | R 轴可全载:`ubFactor≥1 且 numColAlignFullLoad ≤ FULL_LOAD_R_MAX`,主性能路径,二分树归约 |
| 2001 | `RMSNORM_REGBASE_SPLIT` | `KernelRmsNormRegBaseSplitD<DTYPE_X, DTYPE_GAMMA>` / rms_norm_regbase_split_d.h | R 轴过大需切列:上面条件不满足,列分块累加(可选 NDDMA) |

- 选择判据在 host `rms_norm_tiling_arch35.cpp`:先算全载 `ubFactor`,`≥1 && numColAlignFullLoad ≤ FULL_LOAD_R_MAX` → 5000,否则 → 2001。
- 无独立空张量 tilingKey(`num_col==0` 时 `avg_factor=0`,走主路径)。

## 4. Tiling 设计

- 核间:按 `num_row` 切核,`block_factor`/`last_block_factor`。
- UB:5000 用 `ubFactor` 由 `(ubSize − RETAINED_SIZE_1K − gamma 常驻)/(x 双缓 + fp32 中间 + 二分折叠区)` 反推;2001 用 `ComputeTotalBufSize` 迭代求 `ubFactor`/`ub_loop`/`col_buffer_length`/`multi_n_num`。
- TilingData 字段(复用 rms_norm 两套 struct):
  - `RMSNormArch35TilingData`(5000):num_row/num_col/num_col_align/block_factor/col_flod_factor/ub_factor/epsilon/avg_factor/last_block_factor/**is_gemma**。
  - `RMSNormTilingData`(2001):num_row/num_col/num_col_align/block_factor/row_factor/ub_factor/epsilon/ub_loop/col_buffer_length/multi_n_num/is_nddma/**is_gemma**。
  - **`is_gemma` 恒置 1**(`set_is_gemma(isGemma)`,gemma 调用方传 1),是 Gemma 与普通 RmsNorm 共用 tiling 的唯一区分位。
- host tiling 复用 `op_host/…/rms_norm_tiling_arch35.cpp`(gemma 无自有 tiling)。

## 5. Kernel 实现要点 / 改造点

因**完全复用 rms_norm regbase kernel**,GemmaRmsNorm 侧无独立 kernel 逻辑,「改造点」即 rms_norm kernel 中由 `is_gemma` 选通的 Gemma 分支:

1. **gamma +1**:`rms_norm_regbase_perf.h:189` `if (is_gemma) Adds(gammaAddReg, gammaReg, 1.0f, preg)`;common 头 `GemmaWithFloat`/`GemmaWithOutFloat`(common.h:182/198)对 mix/同型两路各自在 fp32 域 `Adds(...,1.0f)`。**必须在 fp32 下 +1 再乘**,避免 bf16/fp16 下 `1+gamma` 精度损失。
2. **dtype 分派**:`DTYPE_X`/`DTYPE_GAMMA` 由框架按索引 config 实例化;同型走 `GemmaWithOutFloat`,fp32-gamma 走 `GemmaWithFloat`。
3. **rstd 恒 fp32**:与 x dtype 无关,单独 fp32 输出 buffer。
4. **搬运/对齐**:num_col 按 block/512B 对齐(`num_col_align`);2001 的 NDDMA 由 `is_nddma` 选。
5. **同步**:沿用 rms_norm regbase 的 Reg/MTE 流水,无 gemma 专属新增同步。

> Gemma 相对 RmsNorm 的**唯一改造** = tiling 传 `is_gemma=1` + kernel 内 `Adds(+1)`;其余数据流、归约、tiling 计算 100% 复用。

## 6. 支持范围(对齐 A2)

- dtype:x/gamma/y 同型 {fp16, bf16, fp32};rstd 恒 fp32(对齐 A2;交付面按同型)。
- shape:1D~8D,`gamma_shape = x_shape[n:]`,ND。
- attr:epsilon(默认 1e-6)。
- 边界守卫:`x.dims() ≥ gamma.dims()`(否则 GRAPH_FAILED,见 infershape);gamma 为 x 末尾连续维。
- **mix-type(fp32 gamma + fp16/bf16 x)**:🆕 **A5 新增**(gemma-A2 只同型,A5 config 声明 2 组 mix-type;底层 rms_norm-A2 已量产同款 mix-type kernel,aclnn 由 def 生成放行 —— 已核实,见 01 §6.3)。走 kernel `GemmaWithFloat` fp32-gamma 路径。**运行期精度待实测坐实**(见 §9)。

### 6.x DFX / 边界与异常输入支持声明

| 项 | 声明 |
|---|---|
| 确定性 | ✅ 确定性实现(docs「aclnnGemmaRmsNorm 默认确定性实现」)。按行切核、行内单遍/两遍归约,输出与核调度无关,不做跨核累加顺序敏感操作 |
| 空 tensor | ✅ 支持(docs)。`num_col==0` → `avg_factor=0`,无独立 tilingKey;走主路径 / aclnn 短路,行为对齐 A2 |
| inf/nan | 输入 inf → 输出 inf;输入 nan → 输出 nan(docs 约束)。全零行 → `rstd=1/sqrt(eps)` 有限值,不产生 inf/nan |
| 非连续 / -1/-2 动态 shape | 非连续:✅(def `AutoContiguous()`,docs 非连续 √)。动态 shape:✅ regbase config `DynamicShapeSupportFlag/DynamicRankSupportFlag/DynamicCompileStaticFlag` 全开;infershape 透传 `[-2]` |

## 7. 交付物(arch35)

- **kernel**(旧 `_apt` 约定):入口 `op_kernel/gemma_rms_norm_apt.cpp`(include rms_norm/arch35 两个 regbase 头);A2 入口 `op_kernel/gemma_rms_norm.cpp`。
- **def / op_host**:`op_host/gemma_rms_norm_def.cpp` 内 `config_regbase` + `AddConfig("ascend950")` + `ExtendCfgInfo("opFile.value","gemma_rms_norm_apt")`;op_host `CMakeLists.txt` `DEPENDENCIES rms_norm`;`op_host/config/ascend950/gemma_rms_norm_binary.json`。
- **tiling**:复用 `norm/rms_norm/op_host/rms_norm_tiling_arch35.cpp`(gemma 无自有 tiling)。
- **通路**:GE(proto `op_graph/gemma_rms_norm_proto.h` + infershape `gemma_rms_norm_graph_infer.cpp`)、aclnn(`docs/aclnnGemmaRmsNorm.md`)。无 tf/onnx/caffe。
- **tests**:`tests/ut/op_kernel/`(test_gemma_rms_norm.cpp + tiling_def.h + gen_tiling.py)、`tests/ut/op_host/test_gemma_rms_norm_tiling.cpp`、`tests/st/aclnnGemmaRmsNorm/`。
- **docs/examples**:README、docs/aclnnGemmaRmsNorm.md、examples/test_aclnn_gemma_rms_norm.cpp;产品表新增 Ascend 950PR/950DT = √。
- **交付件**:本目录 `04_golden/` + `05_test_result/{generalization,precision,performance}/`。

## 8. 风险与已解决

- **复用 rms_norm 的耦合**:gemma arch35 完全依赖 rms_norm 的 regbase kernel/tiling;rms_norm 侧改动会连带影响 gemma。已解决:靠 `is_gemma` 标志隔离语义差,数值路径共用、经同一测试基线覆盖。
- **`(1+gamma)` 精度**:低精度 dtype 下必须 fp32 域 +1;kernel 已在 fp32 `Adds(1.0f)`(perf.h:191 / common GemmaWith*),规避 bf16 `1+gamma` 精度塌陷。
- **mix-type(fp32 gamma)= A5 新增**(01 §6.3 / 02 §6):已核实 gemma-A2 无、A5 有、底层 rms_norm-A2 已量产验证同款 kernel、aclnn 由 def 生成放行 → 作为 A5 新增交付。**剩余风险 = 运行期精度未实测**(gemma 的 `+1` 偏置 × fp32-gamma × 低精度 x 的组合,rms_norm 侧无 `+1` 未必等价覆盖)→ §9 精度实测重点验证,验过即闭环。
- **`_apt` 旧命名**:与现代 `arch35/` 约定不一致,已在 §1 记录,后续统一时需同改 opFile.value + 路径。
- **空张量无独立 tilingKey**:已确认 `num_col==0` 主路径可安全出 avg_factor=0,不越界。

## 9. 测试与精度验证建议

### 9.1 精度判据(按 compute dtype,逐元素口径)
- **fp16:双千分之一**(相对/绝对误差 ≤ 2⁻¹⁰≈9.77e-4)。
- **bf16:双千分之四**(≤ 4e-3;bf16 尾数仅 8 位,mean/rstd 连续输出的 mare 可能 5~6e-3,需三方真值确认为固有舍入)。
- **fp32:双万分之一**。
- 全程 fp32 计算 → 用**三方比对法**(NPU 部署 binary / CPU-fp64 numpy 高精度 golden / GPU torch benchmark)+ ratio 判定(见 verification.md §7.2)。bf16/fp16 是精度敏感 dtype,重点看这两档。

### 9.2 覆盖矩阵
- dtype **同型 {fp16,bf16,fp32} + mix-type {x=fp16/gamma=fp32, x=bf16/gamma=fp32}**(共 5 组,mix-type 是 A5 新增必覆盖)× TilingKey {5000 全载, 2001 切分}× shape(小 num_col 命中 5000 / 大 num_col 命中 2001)× rank 1~8(gamma 覆盖不同末尾维数)。
- 边界:num_col 非对齐(非 block/512B 整数倍)、单行(num_row=1)、单列。

### 9.3 DFX 怎么测
- 空 tensor:num_col=0 / num_row=0,确认输出空且不崩。
- inf/nan:x 含 ±inf → y 对应 inf;x 含 nan → y nan;全零行 → rstd=1/sqrt(eps) 有限。
- 非连续:transpose/slice 后的 x/gamma。
- -1/-2 动态 shape:dynamic rank 图,验 infershape 透传。
- **mix-type(fp32 gamma)必验**(A5 新增,见 §6):构造 x=bf16/fp16 + gamma=fp32 用例,三方比对确认 `+1` 在 fp32 域 + 低精度 x 的乘法路径精度达标;与同型档对比无退化。

### 9.4 踩坑沉淀
- golden 禁纯 numpy 公式,用竞品:`torch` 侧 `x*torch.rsqrt(x.pow(2).mean(-dims)+eps)*(1+gamma)` fp32/fp64 拼接(RMSNorm 无单一 torch 直出 Gemma 变体,用算子拼接,注意 gamma 先 +1)。
- 验证走部署 binary(`--binary=release`),别用 JIT 下结论。
- gemma 与 rms_norm 共 kernel:回归时两个算子一起跑,避免改 rms_norm 打破 gemma。
