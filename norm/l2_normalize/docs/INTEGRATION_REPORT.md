# L2Normalize 迭代二 A1-Main 整合报告（主线整合：6 TilingKey 全实现 + 双 dtype binary）

> 任务：PLAN.md `iterations[2].wave1.a1_main` —— 整合迭代一穿刺结果 → 6 TilingKey 全实现（含 EMPTY 兜底）+ float16/float32 双 binary
> 执行人：CANNBot（ascendc-ops-developer） | 日期：2026-09-03
> 运行环境说明：实机 Ascend950PR_9579 仍处 NPU Alarm（npu-smi 复核：Health=Alarm），全部数值验证以 **cannsim 仿真（camodel, Ascend950PR_9599, CANN 9.2.0）** 执行，如实标注、不冒充 NPU 实测；NPU 实测待设备恢复后于联调阶段补跑。

## 1. 整合策略执行记录

按 PLAN.md 穿刺结果判定：4 项穿刺全部「成功」→ **直接复用穿刺 kernel 实现逻辑到主线模板头文件**，适配主线工程结构。实际执行：

| 适配维度 | 处理 |
| --- | --- |
| TilingData struct | 穿刺各自的 tiling 字段并入主线 `L2NormalizeElewiseTilingData` / `L2NormalizeReductionTilingData`；MULTI_SEG 专属字段（`dimCount/endsWithA/accTotal/alignedAcc/accStrides[9]`）按 issue 要求追加到 Reduction struct 尾部（不扰动既有字段偏移，UT 全结构 memcmp 兼容） |
| kernel 类形态 | 统一为主线形态：`namespace L2Normalize` + 成员 `TPipe`（非穿刺的构造传参式）+ `Init(x, y, const <Struct>*)` + `Process()`；由 `l2_normalize.cpp` 单入口经 `ASCENDC_TPL` 模板参数（`if constexpr (partition, mode)`）编译期分发实例化 |
| dtype 泛化 | `template <typename T_X>` + `if constexpr (IsSameType<T_X, float>)`；fp32 无 Cast 直算（`LoadAndCast/StoreY` 的 float 直通分支），fp16 保留寄存器 Cast 链（b16→b32 widening ZEROING / CAST_RINT 收缩 + DIST_PACK_B32），与主线 AR_FULLLOAD 现有形态一致；dtype 不进 TilingKey，经 binary.json 双变体（`L2Normalize_float16/float32`）+ `DTYPE_X` 编译期实例化 |
| 取数方式 | 生产入口 `REGISTER_NONE_TILING` + 分区内 `GET_TILING_DATA_WITH_STRUCT`（未改动，迭代一已就位）；直调冒烟侧以 GM→栈局部逐字段拷贝等价复刻（CANN 9.2.0 `__gm__` 地址空间约束） |
| CANN 9.2.0 四处 API 差异 | 全量落实（PROBE_SUMMARY「迭代二整合必读」第 1 条）：① `RoundMode` 取 `AscendC` 顶层命名空间（common.h CastTrait 用非限定名）；② 直调入口不把 `__gm__` 指针传入局部形参（逐字段拷贝）；③ 直调单文件编译不用 `KERNEL_TASK_TYPE_DEFAULT`（生产入口保留该宏，走框架编译链验证通过）；④ `__VEC_SCOPE__` 循环归纳变量一律 `uint16_t` |
| 公共组件收敛 | 穿刺各自私有的 `LoadAndCast/StoreY/Min/ComputeReduceBufSize` 全部收敛到 `l2_normalize_regbase_common.h` 单一定义；模板头只保留模板私有逻辑（AraStrided 的 `AlignUpT`、MultiSeg 的 `MinT/AlignUpT` 静态私有助手，避免与 common 重名冲突） |

## 2. 每穿刺复用情况

| 穿刺 | 复用判定 | 落点 | 复用要点与适配改动 |
| --- | --- | --- | --- |
| probe_elewise（ELEWISE，cannsim 3/3 bitwise 级） | ✅ 直接复用 | `op_kernel/arch35/l2_normalize_regbase_elewise.h` | `Mul→Maxs(eps)→Sqrt→Div` VF 链、首/尾 block 区分（`isLastBlock`）、`UpdateMask` 滑动掩码（POST_UPDATE）、多 tile DB=2 流水原样移植；替换公共组件为 common.h 版本 |
| probe_ar_split_d（AR_SPLIT_D，cannsim 4/4 含 eps=1e6 顺序判别） | ✅ 直接复用 | `op_kernel/arch35/l2_normalize_regbase_ar_split_d.h` | 两遍扫描 + 行累加器 + Level 2 `ReduceSum` + `V_S` 事件同步 `GetValue(0)` 回读原样移植；**结构等价偏离保留并留痕**（Pass2 每个 chunk 的 VF scope 内现算 Maxs→Sqrt，替代 DESIGN §3.5(3) 的 Pass1 末尾写回——公式顺序与逐行数值等价，probe RESULT「关键发现」已记录）；适配：`tmpBufSize` 由 host 下发改为 kernel 侧 `ComputeReduceBufSize(chunkCols)` 推导（主线 struct 无该字段）；队列 buffer 增加 `VREG_SLACK_BYTES`（主线 chunkCols 为 8 对齐而非穿刺的 2VL 对齐，末 repeat 满 VL 载入需裕量） |
| probe_ara_strided（ARA_STRIDED，cannsim 5/5 含分载跨批 Add） | ✅ 直接复用 | `op_kernel/arch35/l2_normalize_regbase_ara_strided.h` | RA 列向归约（`srcShape[1]` 用 32B 对齐列宽）、rChunk 两步推导参数化全载/分载、分载跨批 `Add` 合并（dst=src 头部别名 + isReuseSource=true）、全载 `xKeep` 免二次搬入、分母向量常驻寄存器逐行复用原样移植；适配：`tilesPerCore`→主线 `blockFactor` 字段、`tmpBufSize` kernel 侧推导 |
| probe_multi_seg（MULTI_SEG，cannsim 9 case × 2 轮 bitwise 一致） | ✅ 直接复用 | `op_kernel/arch35/l2_normalize_regbase_multi_seg.h` | `Traverse<kDim>` 编译期嵌套展开、AR/ARA 局部策略双形态、段间累加器、BRC 广播例外全部保留；**issue 32B 对齐五条对策全量采纳**（见 §3）；**fp32 泛化修正**：穿刺 `xRowStride = AlignUp(cols, 16)` 为 fp16 专属，主线改为 dtype 感知 `AlignUp(cols, fp32?8:16)`——fp32 下 DataCopyPad dstStride=0 的 32B 打包行距为 8 元素，沿用 16 会错位（fp16 冒烟 case 已验证该修正的正确性） |
| （主线）AR_FULLLOAD（迭代一已全实现） | 不涉及 | `l2_normalize_regbase_ar_full_load.h` | 本迭代零改动；Host `ComputeReduceBufSize` 公式修复后与 kernel 侧推导完全同式（原先 host 保守预留、kernel 按设计式分配，方向安全；现双向一致） |
| EMPTY（无穿刺，DESIGN 规定不穿刺） | 兜底确认 | `l2_normalize_empty.h` + 入口 MODE_EMPTY 分支 | 入口由裸 `return` 改为实例化 no-op 类（`Init/Process` 均空实现），`empty.h` 由死代码变为实际接线；语义不变：不访问任何 GM/UB 数据，不对外承诺（spec `pending_device_probe`） |

**无桩残留核验**：`op_kernel/arch35/` 全部 5 个计算模板均为真实实现（grep 无 "interface stub / Iteration 2:" 残留）；EMPTY 为设计内 no-op 兜底。

## 3. Issue 处置

### 3.1 issue_20260903_multi-seg-acc-alignment_01（MULTI_SEG 累加器 32B 对齐）——✅ 已采纳于主线

| Issue 要求 | 主线落实 |
| --- | --- |
| 1. `accStrides[]/alignedCols` 按物理填充布局口径定义 | `L2NormalizeReductionTilingData` 增设 `accStrides[9]/alignedAcc/accTotal/dimCount/endsWithA`：最内 extent 块物理宽度 = `CeilAlign(extent, 8)` fp32 槽位，外层段间 A 维步进 = 内层物理块宽度（递归 8 倍数）；`alignedAcc` 即 accBuf/denBuf 物理宽度 |
| 2. Host 推导 `ubFactorN/tileA0Len/rChunk` 加 8 元素对齐 | `FillMultiSegTiling` Step 3：AR 行批 `AlignDown(rowsB, 8)`（≥8 下限）、ARA 列 tile 8 倍数收敛；`rChunk` 不对齐（R 行批偏移只影响 GM 地址，按 issue 说明豁免） |
| 3. 单段模板同类任意偏移整 VL 装载排查 | ARA_STRIDED 复核结论：所有向量装载地址均为 VL（64 元素 = 256B）倍数（denBuf/sq 批合并/分母向量均按 `i*VL` 索引），天然满足 32B；MULTI_SEG 段间合并/分母装载按 accStrides（8 倍数）+ 行批/列 tile（8 倍数）槽位偏移，满足 32B；host ARA `alignedCols` 同步改为 dtype 感知（fp32 8 / fp16 16），消除 fp16 下 host 预算与 kernel 实际 buffer 宽度的口径差 |
| 4. 填充区无害性 | kernel `Duplicate(accLocal, 0, alignedAcc_)` 清零覆盖物理宽度，填充槽位得 `sqrt(max(0, eps))` 不参与有效输出 |
| 5. BRC 例外 | `DataCopy<float, DIST_BRC_B32>` 行分母广播保留 4B 对齐用法（probe 实测容忍，与同族 grad 一致） |

验证：cannsim 冒烟含 bc4 对齐触发 case（`[2,3,4]×[0,2]`，fp16/fp32 双 dtype）零 misalign、零错误，两轮独立复跑 bitwise 一致。

### 3.2 issue_20260903_reduce-tmpbuf-formula_01（ComputeReduceBufSize 公式分叉）——✅ 已闭环（处置建议方案 1）

- **处置**：host `ComputeReduceBufSize` 由 `CeilAlign(repeats, 8) * 8 * 4` 改为 **`CeilDiv(repeats, 8) * 8 * 4`**（DESIGN §3.9 权威公式），与代码注释、kernel 侧 `L2NormalizeRegbase::ComputeReduceBufSize` 三方一致——选保守方向需反向修订 DESIGN/注释，与「严格遵循设计方案」原则冲突，故取方案 1。
- **影响复核**：rSize=12032（fp32, UB 248KB）边界带按设计不等式回到 **AR_FULLLOAD（U=1）**（修复前保守式路由 AR_SPLIT_D）；既有 UT 全部标定点（R=768/1024/4096/11904/12288、fp16 R=1024/4096）两侧本就一致，不受影响——复跑证实 47/47 通过。
- **回归看护**：UT 新增 `arfullload_threshold_narrow_band_12032`（期望 AR_FULLLOAD、U=1、预算内且极大性双断言），**48/48 PASSED**。
- **遗留协调项**：`tests/st/direct_invoke/op_host/l2n_arfullload.asc`（ST 会话维护的直调 harness）内嵌的公式复刻仍为旧保守式（:68），其推导方向安全（ubFactorN 偏小），建议 ST 工程师会话在下一次维护时同步为设计式——本任务不代改（该目录正被并行会话活跃修改，见 §6）。

## 4. 编译与产物证据

| 验证项 | 命令 | 结果 |
| --- | --- | --- |
| Kernel 编译 | `bash build.sh --opkernel --ops=l2_normalize --soc=ascend950 -j16` | ✅ SUCCESS（10:18） |
| 打包 | `bash build.sh --pkg --ops=l2_normalize --soc=ascend950 -j16` | ✅ SUCCESS（10:19）；产物 `build_out/cann-ops-nn-custom_linux-x86_64.run`（2,085,267 B，SHA-256 `6cb8f86c…d2ee42`），包内含全部整合后 arch35 模板头 + 双 dtype binary + op_host |
| **12 变体核生成** | binary_info_config.json / kernelList 解析 | ✅ `L2Normalize_float16`（.o sha256 `a0aadddd…`）与 `L2Normalize_float32`（.o sha256 `36b02fa9…`）各含 **6 个 TilingKey 变体核**（编码 1/256/513/769/1025/1281，与迭代一基线一致）＝ **6 TilingKey × 2 dtype = 12 个变体核** |
| Host UT | `bash build.sh -u --ophost --ops=l2_normalize --soc=ascend950 -j16` | ✅ **48/48 PASSED**（47 既有无回归 + 1 新增 12032 边界守卫；日志 `tests/reports/ut_iter2_op_host_tiling_gtest.log`） |
| A2/A3 影响 | 变更范围审查 | ✅ 全部改动限于 `norm/l2_normalize/**`（arch35 + ascend950 单配置）；未触碰任何 A2/A3（arch22 等）代码路径、Kernel 选择与配置 |

## 5. cannsim 数值验证证据（整合后主线模板，零拷贝引用）

冒烟工程：`tests/st/direct_invoke_smoke/`（独立目录，动机见 §6）——单二进制 `l2n_smoke`，env 驱动（`L2N_TMPL/L2N_DTYPE/L2N_SHAPE/L2N_AXIS/L2N_EPS`），host 侧公式为主线 tiling 的逐行复刻（含本迭代全部修订），kernel 为主线模板类**零拷贝引用**（include path 指向 `op_kernel/arch35`）。判据：FP64 golden（spec numpy_expr 语义、float64 求值）+ 混合容差双门槛（fp16：rtol=atol=2⁻⁹、max_abs≤0.1；fp32：rtol=2⁻¹⁰、atol=2⁻¹⁶、max_abs≤0.01；matched_ratio≥0.99）。

**结果：13/13 PASS（三轮复跑均全绿；日志 `tests/reports/iter2_smoke_cannsim.log`）**

| Case | 模板 | dtype | 覆盖特征 | matched_ratio | max_abs_error |
| --- | --- | --- | --- | --- | --- |
| elewise_f16_multicore_tail | ELEWISE | fp16 | 多核（3 核）+ 尾 block 904 + 尾 tile 部分掩码 | 1.000000 | 2.14e-04 |
| elewise_f32_multicore_tail | ELEWISE | fp32 | 同上（fp32 无 Cast 直算） | 1.000000 | 1.19e-07 |
| arfull_f16_pad2vl_multibatch | AR_FULLLOAD | fp16 | rSize=100 非 2VL 对齐（colsAlign2VL=128 补零）+ 多批次 | 1.000000 | 2.43e-04 |
| arfull_f32_pad2vl_multibatch | AR_FULLLOAD | fp32 | 同上 | 1.000000 | 7.36e-08 |
| arsplit_f16_twochunk | AR_SPLIT_D | fp16 | rSize=20000 超全载阈值，2 chunk×2 遍扫描 | 1.000000 | 1.51e-05 |
| arsplit_f32_twochunk | AR_SPLIT_D | fp32 | 同上 | 1.000000 | 3.02e-09 |
| ara_f16_fullload | ARA_STRIDED | fp16 | 全载形态（rChunk=rSize=64） | 1.000000 | 2.43e-04 |
| ara_f16_rowsplit | ARA_STRIDED | fp16 | **分载形态**（rChunk=255<300，跨批 Add 合并） | 1.000000 | 1.76e-04 |
| ara_f32_fullload | ARA_STRIDED | fp32 | 全载形态 | 1.000000 | 1.22e-07 |
| mseg_f16_bc4_arar | MULTI_SEG | fp16 | spec boundary case 4（`[2,3,4]×[0,2]`，**32B 对齐触发 case**，AR 内段） | 1.000000 | 1.83e-04 |
| mseg_f16_rar_ara | MULTI_SEG | fp16 | R 开头前置 A[1] + endsWithA（ARA 内段，RA 归约） | 1.000000 | 2.37e-04 |
| mseg_f32_bc4_arar | MULTI_SEG | fp32 | fp32 行距泛化修正验证（AlignUp(cols,8)） | 1.000000 | 4.95e-08 |
| mseg_f16_eps0 | MULTI_SEG | fp16 | eps=0 边界（spec boundary eps=0） | 1.000000 | 1.89e-04 |

验收口径核对：**5 个模板 × ≥1 case ✅（每模板 fp16/fp32 双份）+ fp32 ≥1 case ✅（6 条 fp32）**；全部 matched_ratio=1.000000，fp16 max_abs ≤ 2.43e-04（门槛 0.1）、fp32 max_abs ≤ 1.22e-07（门槛 0.01）。

**确定性（spec determinism.bitwise_reproducible）**：同 tiling 双跑 3 模板（arfull_f32 / ara_f16_rowsplit / mseg_f16_bc4）输出 **bitwise 一致**；驱动 seed 固定（crc32）后跨进程复跑输出 md5 一致（mseg_f16_bc4_arar：`1b1ccbee…` 两轮相同）。

## 6. 过程问题与协调记录

1. **并行会话目录冲突（环境问题，非代码问题）**：`tests/st/direct_invoke/` 由 ST 工程师会话（B 任务）并行维护，期间其构建（l2n_st_* 穿刺引用目标 + `rm -rf build`）与首轮冒烟运行相撞——表现为 1 条 case「exit=0 无输出」+ 后续 case 输入写入失败 + 构建产物被清。处置：本轮冒烟 harness 迁移至独立目录 `tests/st/direct_invoke_smoke/`（独立 CMakeLists/build 树，互不干扰），复跑 13/13 全绿证实首轮异常纯属环境冲突、非 kernel 缺陷；ST 会话的 l2n_st_* 文件与共享 CMakeLists/run.sh **原样保留未动**。
2. **共享 harness 公式漂移**：见 §3.2 遗留协调项（ST 会话侧 l2n_arfullload.asc 公式复刻待同步）。
3. **实机未验证**：NPU Alarm 未恢复，本报告全部数值证据为 cannsim 指令级仿真（bit-accurate）等级；NPU e2e 随迭代二联调/设备恢复补跑（对齐迭代一验收口径）。

## 7. 交付清单

| 文件 | 变更 |
| --- | --- |
| `op_kernel/arch35/l2_normalize_tiling_data.h` | 修改：追加 MULTI_SEG 专属字段（32B 填充布局口径） |
| `op_kernel/arch35/l2_normalize_regbase_common.h` | 修改：新增 `CHUNK_RESULT_BYTES/TMP_SUM_BYTES` 常量 |
| `op_kernel/arch35/l2_normalize_regbase_elewise.h` | **替换桩为真实实现**（probe_elewise 移植） |
| `op_kernel/arch35/l2_normalize_regbase_ar_split_d.h` | **替换桩为真实实现**（probe_ar_split_d 移植） |
| `op_kernel/arch35/l2_normalize_regbase_ara_strided.h` | **替换桩为真实实现**（probe_ara_strided 移植） |
| `op_kernel/arch35/l2_normalize_regbase_multi_seg.h` | **替换桩为真实实现**（probe_multi_seg 移植 + fp32 行距泛化） |
| `op_kernel/arch35/l2_normalize_empty.h` / `l2_normalize.cpp` | 修改：EMPTY 兜底实际接线（no-op 类实例化） |
| `op_host/arch35/l2_normalize_tiling.cpp` | 修改：ComputeReduceBufSize 对齐设计公式；Fill* 全路径 struct 确定性复位；ARA alignedCols dtype 感知；FillMultiSegTiling 重写（A[1] 前置 + accStrides 填充布局 + 成本模型求解 + 分组切分） |
| `tests/ut/op_host/arch35/test_l2_normalize_tiling.cpp` | 修改：新增 12032 窄带边界守卫用例 |
| `tests/st/direct_invoke_smoke/`（新目录 6 文件） | 新增：整合冒烟工程（CMakeLists / op_host/l2n_smoke.asc / op_kernel/l2n_smoke_entry.asc / scripts/run_smoke_all.py / run_smoke.sh / data_utils.h 副本） |
| `tests/reports/ut_iter2_op_host_tiling_gtest.log`、`tests/reports/iter2_smoke_cannsim.log` | 新增：验证证据日志 |
| `issues/issue_20260903_multi-seg-acc-alignment_01.md`、`issues/issue_20260903_reduce-tmpbuf-formula_01.md` | 修改：状态更新为已采纳/已闭环 |
| `docs/INTEGRATION_REPORT.md` | 新增：本报告 |

## 8. Design Contract 红线终检

| 红线 | 核验 |
| --- | --- |
| **先 Maxs 后 Sqrt**（eps 位于 sqrt 内部；与同族 grad 顺序相反） | ✅ 5 模板逐处核验：elewise :152-153 / ar_full_load :159-160 / ar_split_d :196-197 / ara_strided :223-224 / multi_seg :423-424，全部 Maxs 在前；无任何 Sqrt→Maxs 残留 |
| `axis=[]` 时 `s=x²` 不归约，禁止隐式替换 | ✅ ELEWISE 模板逐元素 `Mul(x,x)` 直入 Maxs，无归约调用 |
| eps 原样下发，无值域校验 | ✅ host `ResolveAttrs` 不变；kernel 侧 `eps_` 直用 |
| TilingKey 分发仅 `ASCENDC_TPL`（禁 `TILING_KEY_IS/BEGIN_TILING_DATA_DEF`） | ✅ 全文 grep 零命中（全工程未使用废弃宏） |
| FP16 全链 FP32 中间计算（寄存器 Cast，不物化） | ✅ 全模板经 common.h `LoadAndCast/StoreY`；UB 只按原生 dtype 申请 |
| 核数/UB 运行时获取，禁止硬编码 | ✅ host `GetCoreNumAiv/GetCoreMemSize`；冒烟 harness 亦为运行时查询（camodel 实测 UB=216KB，非 248KB 典型值） |
| 无 workspace | ✅ `workspaceSize=0`（UT 断言保持） |
