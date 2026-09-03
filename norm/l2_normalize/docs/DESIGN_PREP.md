# L2Normalize 设计准备结论（DESIGN_PREP）

> **文档状态**：design-prepare 完成，供分段生成（generate-section-01~05）承接。
> **上游输入**：`docs/REQUIREMENTS.md`（CP1 已批准）、`docs/spec.yaml`（L0 数学契约，9-stage PASS）。
> **事实来源声明**：本文所有技术结论均可追溯到：① 本地 CANN 9.2.0 SDK header（`ASCEND_HOME_PATH=/workspace/cannbot-debug/L2Normalize/Ascend/cann-9.2.0`）；② 同族参考实现 `ops-nn/norm/l2_normalize_grad/`；③ canndev 权威基线（`nn_batch_norm_ops.h` + `tbe/impl/l2_normalize.py`）；④ `ascendc-tiling-design` / `ascendc-regbase-best-practice` / `npu-arch` 技能参考。无凭训练记忆推断的结论。

---

## 1. 路线决策（RegBase vs SIMD/MemBase）

| 项目 | 结论 |
|---|---|
| 目标产品 | Ascend 950PR、Ascend 950DT（仅此两种，非目标：A2/A3） |
| SocVersion | ASCEND950 |
| NpuArch | DAV_3510 |
| Device 编译宏 | `__NPU_ARCH__=3510`（构建宏 `__DAV_C310__` 等价，不可按数值推断） |
| 仓库架构目录 | `arch35`；目标配置名 `ascend950` |
| 实机环境 | Ascend950PR_9579，CCE AIV `dav-c310-vec`，CANN 9.2.0 |
| 算子类型 | Reduction 复合向量算子（归约 + 广播 + 逐元素，Norm 类；无 Cube/MatMul 成分） |
| **触发条件** | 目标架构为 `DAV_3510` **且** 算子类型为 vector 类 → 命中 RegBase 路线默认分支 |
| **最终路线** | **RegBase（SIMD-Regbase）路线**：Host/tiling 层 → kernel outer shell（TPipe/TQue/TBuf）→ UB 层 `CopyIn → Compute → CopyOut` → VF 层（`__VEC_SCOPE__` 内 `RegTensor`/`MaskReg` 寄存器计算） |

**选择依据**：

1. **路线决策规则命中**：DAV_3510 + vector 类算子，按架构优先规则默认走 RegBase，并已加载 `ascendc-regbase-best-practice` 完成辅助判断。
2. **同族工程实证**：三仓唯一同族 `l2_normalize_grad` 的 arch35 实现即为 RegBase 工程（`AscendC::Reg` 命名空间 + `RegTensor`/`MaskReg`/`Cast`/`DataCopy` VF 链 + `ReduceSum<Pattern::Reduce::AR>` 行归约），证明该路线在本仓 arch35 环境编译、上板可行。
3. **计算链全部落在 VF-safe API 白名单**：本算子核心链 `Mul → ReduceSum → Maxs → Sqrt → Div（+分母广播）` 的每个环节均有 `basic_api/reg_compute/` 下的 `__simd_callee__` VF-safe 签名（详见 §3 API 验证记录）。
4. **精度路径契合**：FP16 输入要求 FP32 中间计算（spec `numerical_stability.fp16_upcast_to_fp32`）。RegBase 在 VF 寄存器内完成 `Cast`（b16→b32 / b32→b16），FP32 中间值无需物化 UB buffer，比 MemBase（LocalTensor 中间 tensor）更省 UB 且与 canndev 数值意图一致。
5. **未选择路线的定位**：通用 SIMD/MemBase（LocalTensor 高阶 API 为主体）仅作备选说明，不覆盖最终路线。注意 RegBase 并非"只有 VF"：outer shell 的 GM↔UB 搬运（`DataCopyPad`）与批量行归约（`ReduceSum<Pattern::Reduce::AR>`，kernel-side 高阶 API）仍属 RegBase 工程的合法组成（RegBase 开发指南四层模型）。

**路线结论对分段生成的约束**：

- §2 架构设计、§3.1 技术路径决策必须直接承接本节结论，禁止重新决策。
- 设计中出现的参考代码片段若来自同族 grad（其 kernel 入口使用旧式 `TILING_KEY_IS` 分发），只允许借鉴计算写法，**分发机制必须换成新模板参数机制**（见 §2 TilingKey 分发机制）。

---

## 2. Kernel 模板选型

### 2.1 范式命中与模板路由

spec.yaml `op.paradigms: [Reduction, Broadcast, Elementwise, NumericalStable, DynamicShape, FusedComposite]`；存在 `op.paradigm_groups`（`kind: combination` 条目 ×2），按附加要求**逐条独立选型**：

#### 分区子表（paradigm_groups combination）

| 分区 | switch/when | 激活范式 | 对应 patterns.md（skill_home: ascendc-tiling-design） | 模板选择 | 独立 TilingKey 基线 |
|---|---|---|---|---|---|
| **分区 A** | `axis == []`（含默认 `{}`） | Elementwise | `references/elewise/patterns.md`（展平 dim0 一维线性处理；多核对齐 512 元素、UB 256B 对齐） | **ElewiseNorm 模板**：`y = x / sqrt(max(x², eps))`，纯逐元素一元复合链；FP16 经 VF 寄存器 Cast 升 FP32 计算、写回前 Cast 回 FP16 | 1 个：`ELEWISE` |
| **分区 B** | `axis != []`（`when: non_empty`） | Reduction + Broadcast（算子内部 broadcast：keepdims 分母 → x.shape，spec `broadcast.internal_broadcast`） | `references/reduction/patterns.md`（合轴 → A/R 标记 → 消除冗余维 → 合并相邻同类型轴 → AR/ARA/多段路由）+ `references/broadcast/patterns.md`（UB 内部广播，DAV_3510）+ `references/reduction/multi-axis-transform.md`（多段 R 嵌套展开） | **归约族模板**：AR-FullLoad / AR-SplitD / ARA-Strided / MultiSeg 四个形态 + Empty 兜底（见 2.2） | 5 个：`AR_FULLLOAD` / `AR_SPLIT_D` / `ARA_STRIDED` / `MULTI_SEG` / `EMPTY` |

> Broadcast 范式说明：spec `broadcast.kind: none`（工具语义针对输入 Tensor 间广播，本算子单输入）；归约路径的分母广播由 `broadcast.internal_broadcast` 显式描述，属算子内部广播，实现采用 VF 寄存器广播（`DataCopy<LoadDist::DIST_BRC_B32>` 标量→全 lane，AR 每行场景）或 repeat 形态 `src1RepStride=0`（ARA/多段场景），不引入独立 broadcast 模板。

### 2.2 TilingKey 划分基线

**总量：6 个**（分区 A 1 个 + 分区 B 5 个）。dtype（float16/float32）**不进 TilingKey DECL**（DECL 仅 `partition`/`mode` 两个 uint 维度）：经 `binary.json` 双 binary 变体（`L2Normalize_float16` / `L2Normalize_float32`）+ 框架按输入 dtype 选择变体，kernel 侧以编译期 `DTYPE_X` 实例化区分——与同族 grad 形态一致（grad `binary.json` 按输入 dtype 双变体、无 dtype TilingKey 维度，`l2_normalize_grad.cpp:17` 注释同机制）；bnll 为 `ASCENDC_TPL_DATATYPE_DECL`（dtype 进 DECL）的另一机制（`bnll_tiling_key.h:18`），本设计未采用。

| TilingKey（语义名） | 参考编码 | 模板 | 触发条件（Host tiling 判定） | 计算策略 |
|---|---|---|---|---|
| `EMPTY` | 8000 | Empty 兜底 | `totalNum == 0`（任一维为 0） | 不访问数据、直接返回；行为属 `pending_device_probe`（spec boundary empty_tensor），仅作 Host tiling 不越界的保护分支，**不对外承诺语义** |
| `ELEWISE` | 1000 | ElewiseNorm | 规范化后 `axis` 为空列表 | 展平 1D：`VF: Mul(x,x) → Maxs(eps) → Sqrt → Div`，逐元素，无归约 |
| `AR_FULLLOAD` | 7000 | AR 全载 | 合轴后单段 R 且 R 为尾轴（inner==1），`R ≤ 全载阈值`（tiling 运行时按 UB 推导） | 整行驻留 UB：`Mul(x,x)` 物化 sq → `ReduceSum<Pattern::Reduce::AR>` 批量行归约 → 每行 `Maxs → Sqrt` → `DIST_BRC_B32` 广播分母 → `Div` → 写回 |
| `AR_SPLIT_D` | 7010 | AR 分载（D 方向分块） | 合轴后单段 R 且 R 为尾轴（inner==1），`R > 全载阈值` | 两遍扫描：Pass1 对每行按 D 分块累加 sq（跨 chunk 合并 partial sum）；Pass2 重读 x 各块、按完整分母 `Div` 写 y |
| `ARA_STRIDED` | 7020 | ARA（R 非尾轴） | 合轴后单段 R 且 R 非尾轴（inner>1） | `[outer, R, inner]` 分解，`[R, colAlign]` 块搬入 → `ReduceSum<Pattern::Reduce::RA>` 列向归约 → `[1, colAlign]` 分母 → repeat 形态 `src1RepStride=0` 广播 → `Div` |
| `MULTI_SEG` | 7030 | 多段 R 嵌套展开 | 合轴后 R 段数 ≥ 2（ARAR/ARARA…，非连续归约轴） | 按 multi-axis-transform 嵌套展开：每段 R 依"右侧是否还有 A 维"独立走 AR/ARA 局部策略，段间 partial 累加到分组累加器；正确性优先，允许多遍扫描 |

**TilingKey 分发机制（强制）**：

- 采用**新模板参数机制**：`op_kernel/arch35/l2_normalize_tiling_key.h` 中 `ASCENDC_TPL_ARGS_DECL(L2Normalize, ASCENDC_TPL_UINT_DECL(MODE, 8, ...), ...)` 声明维度；Host tiling 侧 `ASCENDC_TPL_SEL_PARAM(context, ...)` 编码并 `SetTilingKey`；kernel 入口写成 `template <typename T_X, int MODE> __global__ __aicore__ void l2_normalize(...)`，以编译期 `if constexpr` 分发。仓内参照：`ops-nn/activation/celu/op_kernel/arch35/celu_tiling_key.h`、`ops-nn/activation/bnll/`（Host `ASCENDC_TPL_SEL_PARAM` + kernel 模板参数）。
- **全文禁用废弃宏 `TILING_KEY_IS` / `BEGIN_TILING_DATA_DEF`**——同族 grad 的 `TILING_KEY_IS(8000/7000/7010/7020)` 是旧式写法，仅作模板划分参考，禁止照抄分发代码。
- `ASCENDC_TPL_*` 机制在本 CANN 9.2.0 已验证：`x86_64-linux/asc/include/utils/tiling/template_argument.h`（含 `ASCENDC_TPL_ARGS_DECL` L262、`ASCENDC_TPL_SEL_PARAM` L327-331）。

**iteration_count 依据**：TilingKey 数量 = 6 → 落入 4~6 区间 → **iteration_count = 2（必须穿刺）**。§7 迭代规划与 PLAN.md 必须按 2 个迭代划分，且与本文一致。

### 2.3 工程形态基线（模板选型的落点）

目录结构完全对齐同族 `l2_normalize_grad`（arch35 registry-invoke 工程形态）：

```text
ops-nn/norm/l2_normalize/
├── CMakeLists.txt                  # SUPPORT_COMPUTE_UNIT=ascend950, SUPPORT_TILING_DIR=arch35, ACLNNTYPE=aclnn_exclude
├── op_graph/l2_normalize_proto.h   # GE IR：REG_OP 与 canndev 权威基线逐 token 一致（x/y/axis{}/eps 1e-4f）
├── op_host/
│   ├── l2_normalize_def.cpp        # OpDef + AICore().AddConfig("ascend950", ...)，动态 shape flag
│   ├── l2_normalize_infershape.cpp # 一进一出：shape/shape range/dtype 传播（对齐 canndev OneInOneOutDynamicInfer）
│   ├── arch35/l2_normalize_tiling.{h,cpp}  # TilingFunc + TilingParse；PlatformAscendC 动态取核数/UB
│   └── config/ascend950/l2_normalize_binary.json  # float16/float32 双 binary
├── op_kernel/
│   ├── CMakeLists.txt              # add_kernel_sources(COMPUTE_UNITS ascend950 AUTO_SYNC false OPTIONS "--cce-no-dcache-flush")
│   ├── l2_normalize.cpp            # kernel 入口（模板参数分发）
│   └── arch35/
│       ├── l2_normalize_tiling_key.h        # ASCENDC_TPL_ARGS_DECL/ASCENDC_TPL_SEL
│       ├── l2_normalize_regbase_common.h    # 公共常量 + LoadAndCast/StoreY（FP16↔FP32 寄存器 Cast）
│       ├── l2_normalize_regbase_elewise.h   # ELEWISE 模板
│       ├── l2_normalize_regbase_ar_full_load.h  # AR_FULLLOAD
│       ├── l2_normalize_regbase_ar_split_d.h    # AR_SPLIT_D
│       ├── l2_normalize_regbase_ara_strided.h   # ARA_STRIDED
│       ├── l2_normalize_regbase_multi_seg.h     # MULTI_SEG
│       ├── l2_normalize_empty.h                 # EMPTY 兜底
│       └── l2_normalize_tiling_data.h           # TilingData 结构
└── tests/
    ├── st/arch35/ttk_kernel_l2_normalize_st.csv
    └── ut/op_host/...                # tiling UT + infershape UT
```

**Host tiling 处理要点**（承接 spec 契约）：

- 负轴按 `rank(x)` 转正；越界（∉ `[-rank, rank)`）报 `attribute_value_out_of_range`（GRAPH_FAILED）。
- 重复轴做等价去重（`list(set(axis))`，与 canndev classifier 一致，保证等价结果），但不作为对外承诺能力。
- `eps` 不做任何值域校验（spec：Host 不得新增 `eps>0` 或有限值拦截）。
- rank ∉ [1,8] 拒绝（`shape_mismatch`）；dtype 限 FLOAT16/FLOAT32。
- 合轴（DimensionCollapse）：A/R 标记 → 消除 size=1 冗余 A 维（**size=1 的 R 维保留**：归约轴长度 1 时 `sum(x²)=x²`，由 AR 以 `rSize=1`、ARA 以 `rChunk=1` 覆盖，避免非空 axis 出现 `segCount=0` 无匹配死角——spec boundary case 2 承接，消歧详见 DESIGN §3.4 Step 3）→ 合并相邻同类型轴 → 得到 A/R 交替序列，据此选 TilingKey。

---

## 3. API 验证记录

> 验证方式：逐项核对本 CANN 9.2.0 SDK header 真实签名（编译时真值源），并与 `ascendc-regbase-best-practice` 的 RegBase API 白名单交叉验证；同族 grad 工程用法作旁证。**未在本表登记为"已验证"的 API，分段生成一律标"待验证"。**

### 3.1 VF 层（`AscendC::Reg::*`，`__VEC_SCOPE__` 内调用）

| API | 用途 | 验证状态 | SDK 来源（相对 `x86_64-linux/ascendc/include/`） | 关键约束 |
|---|---|---|---|---|
| `Mul(dstReg, src0, src1, mask)` | x²（平方） | ✅ 已验证 | `basic_api/interface/reg_compute/kernel_reg_compute_vec_binary_intf.h:40` | 二元寄存器运算；同族 grad 已用 |
| `Sub` / `Div` / `Max` | 除法 / 备用 | ✅ 已验证 | 同上 `:37` / `:43` / `:46` | `Div(dst, x, denominator)` 为最终归一化步 |
| `Maxs(dstReg, srcReg, scalar, mask)` | **max(sq, eps)** —— eps 下限在 sqrt 内部 | ✅ 已验证 | `basic_api/interface/reg_compute/kernel_reg_compute_vec_binary_scalar_intf.h:40` | 标量 helper，勿写成 Duplicate+Max |
| `Sqrt(dstReg, srcReg, mask)` | sqrt(max(sq, eps)) | ✅ 已验证 | `basic_api/interface/reg_compute/kernel_reg_compute_vec_unary_intf.h:48` | unary；注意本算子先 Maxs 后 Sqrt（与 grad 的先 Sqrt 后 Maxs **顺序相反**，勿照抄 grad） |
| `Cast<dstT, srcT, trait>(dstReg, srcReg, mask)` + `CastTrait`/`RoundMode::CAST_RINT` | FP16↔FP32 寄存器转换 | ✅ 已验证 | `basic_api/interface/reg_compute/kernel_reg_compute_vec_vconv_intf.h:35`；trait 定义同文件/`kernel_reg_compute_common_intf.h` | b16→b32 widening（ZEROING）与 b32→b16 narrowing（CAST_RINT）trait 参照同族 `l2_normalize_grad_regbase_common.h:62-75` |
| `DataCopy<T, dist>(dstReg, __ubuf__ T* srcAddr)` | UB→Reg load | ✅ 已验证 | `basic_api/impl/reg_compute/kernel_reg_compute_datacopy_intf_impl.h:44`（vld 家族；接口声明见 `LoadAlign`/`Load` 同族 header） | 指针须在 `__ubuf__` 地址空间 |
| `DataCopy<T, dist>(__ubuf__ T* dstAddr, srcReg, mask)` | Reg→UB store | ✅ 已验证 | 同上 `:112` | tail 用 `MaskReg` 控制有效通道 |
| `DataCopy<float, LoadDist::DIST_BRC_B32>(reg, addr + rowIdx)` | **标量→全 lane 广播**（AR 每行分母） | ✅ 已验证 | `LoadDist` 枚举：`basic_api/interface/reg_compute/kernel_reg_compute_utils.h:156-160`；用法同族 grad `l2_normalize_grad_regbase_dx_full_load.h:157` | 广播 load，非同步原语 |
| `DataCopy<T, StoreDist::DIST_PACK_B32>(addr, regB16, mask)` | FP16 打包写回 | ✅ 已验证 | `StoreDist` 同上 utils；用法同族 `regbase_common.h:106` | 与 b32→b16 Cast 配对 |
| `UpdateMask<T>(count)` / `CreateMask<T, MaskPattern::ALL>()` / `MaskReg` | tail 掩码 | ✅ 已验证 | `basic_api/interface/reg_compute/kernel_reg_compute_maskreg_intf.h:37-40`（条件编译含 `__NPU_ARCH__==3510`） | mask 是有效通道控制，不是同步 |
| `__VEC_SCOPE__` | VF 作用域 | ✅ 已验证 | 同族 grad 全量使用（`regbase_dx_full_load.h:123/152`） | RegBase 指南：`asc_vf_call`/`__simd_vf__` 为等价入口形态 |

### 3.2 UB 层 / kernel shell（kernel-side API，outer shell 使用）

| API | 用途 | 验证状态 | SDK 来源（相对 `x86_64-linux/asc/` 或 `ascendc/`） | 关键约束 |
|---|---|---|---|---|
| `ReduceSum<T, Pattern::Reduce::AR/RA, isReuseSource>(dst, src, sharedTmpBuffer, srcShape[], srcInnerPad)` | 批量行归约（AR）/列向归约（RA） | ✅ 已验证 | 显式 tmpBuffer 重载 `include/adv_api/reduce/reduce.h:232-244`；隐式重载（内部 `PopStackBuffer<uint8_t, TPosition::LCM>`）`:259-272`；`Pattern::Reduce::*` 枚举定义于 `impl/adv_api/detail/reduce/reduce_common_util_impl.h:37-51`（PATTERN_RA=1 … PATTERN_ARARARARA=9，支持到 9 维） | 平台分支 `__NPU_ARCH__==2201/3510/5102`；3510 dtype 仅 int32/uint32/**float**/int64/uint64（`reduce_sum_3510_impl.h:112-114` 静态断言，无 half——本算子 FP32 中间计算天然匹配，FP16 必须先升 FP32）；**AR 与 RA 均需 sharedTmpBuffer 且须为 UB LocalTensor**（`reduce_sum_3510_impl.h:106-108` CheckTensorPos）：显式重载由调用方传入（计入 UB 预算：`max(ComputeReduceBufSize(元素数), 4096)`），隐式重载从 LCM 栈弹 TPipe 分配后的剩余 UB（`kernel_pop_stack_buffer.h`，3510 上界 `TMP_UB_OFFSET=248KB`）——**本设计统一走显式重载以便预算受控**；`srcShape` 用对齐后列数（AR 行 stride 需 2VL 对齐，同族 `FLOAT_NUM_2VL=128`）；3510 专用实现 `reduce_sum_3510_impl.h`（内部走 `Reg::ReduceSum`） |
| `ReduceSum<T, isSetMask>(dst, src, sharedTmpBuffer, count)`（Level 2） | AR_SPLIT_D chunk 内一维求和（ar-colsplit.md §4.2 处方） | ✅ 已验证 | 声明 `ascendc/include/basic_api/interface/kernel_operator_vec_reduce_intf.h:182-184`（Level 2 组）；3510 分支 `basic_api/impl/kernel_operator_vec_reduce_intf_impl.h:1408-1443`（counter mode，workLocal 存 `⌈count/VL⌉` 个中间值，`dav_3510/kernel_operator_vec_reduce_impl.h:556-639`） | 3510 支持 half/float（Reg 层另支持 uint32/int32）；`count` 用有效长度（rLength vs rLengthAlign 对照表）；sharedTmpBuffer 须为 UB LocalTensor，预算 `max(ComputeReduceBufSize(count), 4096)`；无行对齐要求（范式推荐逐行场景的原因） |
| `LocalTensor::GetValue / SetValue` | 归约标量回读 / 标量写入（chunk 部分和累加） | ✅ 已验证 | `basic_api/interface/kernel_tensor.h`；同族 `l2_normalize_grad_regbase_dx_split_d.h:119-126` | VF 写 → 标量读须先 `SetFlag/WaitFlag<HardEvent::V_S>` 事件同步；标量写 → VF 读须 `S_V` |
| `SetFlag<HardEvent::V_S/S_V>` / `WaitFlag<HardEvent::V_S/S_V>` | VF↔标量侧事件同步 | ✅ 已验证 | 同族 `l2_normalize_grad_regbase_dx_split_d.h:117-126` | 与 GetValue/SetValue 配对使用，EVENT_ID0 |
| `WholeReduceSum` | 备选整行归约 | ✅ 已验证（备选） | `impl/basic_api/dav_3510/kernel_operator_vec_reduce_impl.h:483/502`（`WholeReduceSumImpl`） | 白名单在册；主选 Pattern 形态（一次调用归约多行，同族验证），WholeReduceSum 为回退 |
| `DataCopyPad(dst, src, DataCopyExtParams, DataCopyPadExtParams)` | GM↔UB（MTE2/MTE3），非 32B 对齐行安全搬运 | ✅ 已验证 | `ascendc/include/basic_api/interface/kernel_operator_data_copy_intf.h`（3510 专属带 `PaddingMode` 模板重载） | `blockLen` 用有效字节数；`rightPadding=true` 补零避免 VEC_ERROR（同族用法 `regbase_dx_full_load.h:194`） |
| `Duplicate(localTensor, value, count)` | 归约 buffer 清零 | ✅ 已验证 | RegBase 白名单 L65；同族 `regbase_dx_full_load.h:108-109` | 保证非 VL 对齐 D 的尾 lane 不污染归约结果 |
| `TPipe` / `TQue<QuePosition::VECIN/VECOUT, 2>` / `TBuf<TPosition::VECCALC>` / `GlobalTensor` / `LocalTensor` | outer shell 管道与缓冲 | ✅ 已验证 | `ascendc/include/basic_api/interface/kernel_tpipe.h` / `kernel_tensor.h`；同族全量使用 | 双缓冲 `InitBuffer(que, 2, size)` |
| `GetBlockIdx()` | kernel 核索引 | ✅ 已验证 | 同族 `regbase_dx_full_load.h:42`；`KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)` 同族入口已用 | 与 tiling `usedCoreNum` 比较做核裁剪 |

### 3.3 Host 层（tiling）

| API | 用途 | 验证状态 | SDK 来源 | 关键约束 |
|---|---|---|---|---|
| `platform_ascendc::PlatformAscendC(platformInfoPtr)` | 平台信息句柄 | ✅ 已验证 | `x86_64-linux/asc/include/utils/tiling/platform/platform_ascendc.h`；同族 tiling.cpp:63 | — |
| `GetCoreNumAiv()` | AIV 核数（动态，禁硬编码） | ✅ 已验证 | 同上 `:115` | 返回 0 视为失败（同族 OP_CHECK_IF） |
| `GetCoreMemSize(CoreMemType::UB, ubSize)` | UB 容量（动态，禁硬编码） | ✅ 已验证 | 同上 `:145` | 248KB 仅为 DAV_3510 典型值，非可硬编码常量 |
| `GetCurNpuArch()` / `GetSocVersion()` | 架构确认（可选） | ✅ 已验证 | 同上 `:152-153` | 失败返回 `DAV_RESV` / `RESERVED_VERSION` |
| `ASCENDC_TPL_ARGS_DECL` / `ASCENDC_TPL_SEL_PARAM` / `GET_TPL_TILING_KEY` | TilingKey 模板维度声明与编码 | ✅ 已验证 | `x86_64-linux/asc/include/utils/tiling/template_argument.h:262/327`；仓内用例 `celu_tiling_key.h`、`bnll_tiling_arch35.cpp:99` | include 路径 `ascendc/host_api/tiling/template_argument.h`；uint 维度值必须在 DECL 列表内 |
| `IMPL_OP_OPTILING(...).Tiling(...).TilingParse<...>(...)` | tiling 注册 | ✅ 已验证 | 同族 `l2_normalize_grad_tiling.cpp:279-281` | — |
| `REGISTER_NONE_TILING` | kernel 入口未注册 struct 模式（双计算流 TilingData struct 不同） | ✅ 已验证 | `asc/impl/basic_api/utils/kernel_utils_macros.h:365/369`（`__CHECK_FEATURE_AT_PRECOMPILE` 分支 / 空 fallback） | 与 `REGISTER_TILING_DEFAULT` / `REGISTER_TILING_FOR_TILINGKEY` 互斥，不可混用 |
| `GET_TILING_DATA_WITH_STRUCT(struct, data, tiling)` | 按流 struct 取 TilingData（memcpy 语义） | ✅ 已验证 | 仓内 arch35 生产 kernel 广泛使用（`optim/sparse_apply_rms_prop/op_kernel/sparse_apply_rms_prop.cpp`、`optim/inplace_apply_momentum/op_kernel/inplace_apply_momentum.cpp` 等），随构建侧 `kernel_tiling/kernel_tiling.h` 提供；UT 侧自定义 memcpy 实现 | 须置于 `if constexpr (partition == ...)` 分支内按流 struct 分别取 |

### 3.4 白名单交叉验证结论

上表全部 API 均通过 `ascendc-regbase-best-practice/references/api/regbase_api_whitelist.md` 交叉核对：

- VF 层 API（§3.1）全部位于 "VF-Function-Safe API (`AscendC::Reg::*`)" 表内（unary/binary/scalar reg compute、Reg load and store、Mask and copy helpers、traits/enums）。
- kernel-side API（§3.2/3.3）全部位于 "普通 RegBase Kernel-Side API" 或 "高阶任务相关 RegBase API"（`adv_api/` Reduce）表内。
- **无白名单外 API**；设计中不出现 `LocalTensor` 直传 VF API、不出现未经 header 验证的臆造 API。

---

## 4. UB 预算依据

### 4.1 硬件事实（动态获取，禁止硬编码）

| 项目 | 值 | 获取方式 |
|---|---|---|
| 每 AIV 可用 UB | DAV_3510 典型 **248 KB** | Host：`PlatformAscendC::GetCoreMemSize(CoreMemType::UB, ubSize)`；仅作容量级参考，设计/代码一律运行时取值。SDK 常量佐证：`TOTAL_UB_SIZE = TMP_UB_OFFSET = 248*1024`（`asc/impl/basic_api/utils/kernel_utils_constants.h:165-175`，`__NPU_ARCH__==3510` 分支；`VECTOR_REG_WIDTH=256` 同源） |
| AIV 核数 | 型号相关（950PR PCIE 典型 28） | Host：`GetCoreNumAiv()`；kernel：`GetBlockIdx()` 与 tiling `usedCoreNum` 比较 |
| VL（fp32 lanes） | `VECTOR_REG_WIDTH / 4`（dav-c310-vec 典型 64） | 编译期 `AscendC::VECTOR_REG_WIDTH`（同族 `GetVRegSize()` 的 `__CCE_AICORE__==310` 条件编译写法），非手写数值 |
| 32B 块对齐 | fp32 8 元素 / fp16 16 元素 | 常量 `FLOAT_NUM_BLOCK`/`HALF_NUM_BLOCK`（同族 common.h） |
| AR 行归约对齐 | 行 stride 需 **2VL**（fp32 128 元素）对齐 | `ReduceSum<Pattern::Reduce::AR>` 约束（同族 `FLOAT_NUM_2VL`；tiling-design patterns.md "rLength vs rLengthAlign 对照表"） |
| repeat 形态上限 | `repeatTime` uint8 ≤ 255 | tiling-fields.md "API 参数限制传导"；超大 tile 先拆分 |

**对齐规则速查**（承接 tiling-design 通用规则）：`DataCopyPad blockLen` 用有效长度；Reduce API `count` 用有效长度；UB 内 rowOffset 与 Buffer 大小用对齐后长度。

### 4.2 分区 A（ELEWISE，axis=[]）Buffer 模型

- 数据流：GM x → UB（inQueueX，DB=2）→ VF（Cast→Mul→Maxs→Sqrt→Div→Cast）→ UB（outQueueY，DB=2）→ GM y。
- **FP16 路径不物化 FP32 中间 buffer**：b16→b32 widening 在 VF 寄存器内完成（`LoadAndCast` 模式），UB 只需 dtype 原生大小。
- UB 占用：`2 × tileBytes(in) + 2 × tileBytes(out)`；tile 按 256B（REPEAT）对齐、多核切分对齐 512 元素（ELEM_ALIGN_FACTOR），tile 上限由 `(ubSize - extraSize) / 4` 动态推导。
- 展平为一维后按 `blockFactor = CeilAlign(CeilDiv(totalNum, coreNum), 对齐单元)` 多核均分（参照 bnll tiling 形态）。

### 4.3 分区 B（归约路径）Buffer 模型（以 AR_FULLLOAD 为例）

参照同族 full-load 结构（本算子输入输出减半、归约 buffer 减半）：

| Buffer | 大小（字节，fp32 口径） | 说明 |
|---|---|---|
| `inQueueX`（DB=2） | `2 × ubFactor × 4` | 输入 tile（fp16 时 ×2 换算为 2B/元素） |
| `outQueueY`（DB=2） | `2 × ubFactor × 4` | 输出 tile |
| `sqBuf`（TBuf） | `ubFactorN × colsAlign2VL × 4` | x² 物化（`Pattern::Reduce::AR` 的 src，行 stride=colsAlign2VL） |
| `tmpSumBuf`（TBuf） | `AlignUp(ubFactorN, VL) × 4` | 归约结果（每行一个分母平方） |
| `tmpBuf`（TBuf） | `max(ComputeReduceBufSize(ubFactorN × colsAlign2VL), 4096)` | `ReduceSum<Pattern::Reduce::AR>` 显式 sharedTmpBuffer（ar-fullload.md §2.1/§2.2 范式口径；须为 UB LocalTensor；本算子可行域内恒取 4KB 下限） |

- `ubFactor = ubFactorN × colsAlign2VL`；**全载阈值**：满足 `ubFactorN ≥ 1` 的最大 D，由 `(ubSize - UB_RESERVED) / (各 buffer 系数和 × 4)` 运行时推导（UB_RESERVED 参照同族 8KB 量级，具体值在 tiling 公式中给出并论证）。
- AR_SPLIT_D：`inQueueX/outQueueY` 缩为分块 tile + 行累加器（每行 1 个 fp32）；Pass1/Pass2 两遍读 x。
- ARA_STRIDED：x tile 为 `[R 行 × colAlign]`（DB=2）+ y tile 同 + 分母向量（colAlign）+ RA tmpBuffer（`Pattern::Reduce::RA` 要求预留，参照 `ComputeReduceBufSize` 公式：`max(按 repeat 折算, 4KB)`）。`rChunkMax` 两步公式（ara-fullload.md §3.1）：先按 UB 推导 `R_ub`（行批全部命名 buffer 不等式），再 `min(R_ub, 255)`（repeatTimes ≤ 255），`max(…, 1)` 兜底。
- MULTI_SEG：复用 ARA/AR 局部 buffer，段间 partial 累加器恒按最内 A0 列向量（`alignedCols × 4B`）分配核算（AR 段行标量为列向量单槽退化形态，与 DESIGN §3.5(5)/§3.9 统一口径）；正确性优先，UB 预算按最保守分支核算。
- EMPTY：不分配计算 buffer。

### 4.4 性能优化基线（分段生成 §4 承接）

1. **核数禁止写死**：Host `GetCoreNumAiv()` → `SetBlockDim(usedCoreNum)`；kernel `GetBlockIdx()` 裁剪；不出现任何 DAV_3510 核数字面量。
2. **内存层次**：GM↔UB 全部经 `DataCopyPad`（MTE2/MTE3），计算全部在 UB/寄存器，无 GM 直接运算。
3. **流水线**：输入/输出队列 `InitBuffer(que, 2, ...)` 双缓冲，CopyIn/Compute/CopyOut 交错；归约 buffer 用 `Duplicate` 预清零保证 tail 正确性。
4. **广播零物化**：分母广播用 `DIST_BRC_B32`（AR）或 repeat `src1RepStride=0`（ARA），不申请广播 buffer。
5. 无性能硬指标（REQUIREMENTS §7）；先满足契约，上板实测后建立基线。

---

## 5. 难度评估

| 项目 | 结论 |
|---|---|
| **推荐级别** | **Level 4（复杂计算流水线）** |
| 开发周期 | 5-8 天 |
| 依据 | ① 归约+广播+逐元素复合链（Norm 类，对标 Softmax/LayerNorm 复杂度）；② 多轴归约 + 非连续归约轴（MULTI_SEG 嵌套展开）；③ 6 个 TilingKey、双 dtype binary 变体；④ 空 axis 逐元素特例与 eps 异常值路径；⑤ 已知 rank 动态 shape；⑥ 空 Tensor/NaN/Inf 行为待设备 probe（见 §6） |
| 减险因素 | 同族 grad 提供 arch35 RegBase 全套工程范式（本仓已验证可编译上板）；核心 API 100% 预验证；tiling-design 提供 AR/ARA/多段标准方法论 |

---

## 6. 风险与待验证项（供 §5 风险评估与测试承接）

| 类别 | 项目 | 状态 | 处置 |
|---|---|---|---|
| 设备行为 probe | 空 Tensor（`[0,4]` 等） | `pending_device_probe`（spec） | EMPTY 分支仅兜底不越界；上板探测后再修订契约，README 不得宣称支持 |
| 设备行为 probe | x 含 NaN/±Inf、eps=NaN/±Inf/≤0 的分类与传播 | `pending_device_probe`（spec 8 个 cases） | 实现走纯浮点指令路径（Maxs/Sqrt/Div 不加拦截）；结果待实测锁定，Golden 域外禁自动生成断言 |
| API 语义 | `ReduceSum<Pattern::Reduce::AR>` 的 2VL 行对齐与 `srcInnerPad` 取值 | 已验证约束存在，具体参数组合随实现 UT 覆盖 | §3 实现方案中写明 `colsAlign2VL` 推导；UT 覆盖非对齐 D |
| 公式顺序 | 本算子 `sqrt(max(sq,eps))` 与同族 grad `max(sqrt(sq),eps)` **相反** | 已识别 | 分段生成严禁照抄 grad 的 Sqrt/Maxs 顺序；以 spec math_semantics 为唯一真值 |
| 精度 | FP16 输入走 FP32 中间计算 | 已锁定（spec numerical_stability） | VF 寄存器 Cast；Golden 用 FP64 canndev 公式 |
| 工程 | 新旧 TilingKey 机制混用风险 | 已规避 | 强制 ASCENDC_TPL 机制（§2.2），禁用 `TILING_KEY_IS` |

---

## 7. 结论摘要（供分段生成直接引用）

- **路线**：DAV_3510 / arch35 / ascend950，**RegBase**（SIMD-Regbase）路线，四层模型（Host tiling → outer shell → UB pipeline → VF 寄存器计算）。
- **模板**：paradigm_groups 两分区——A（axis=[]，Elementwise，ElewiseNorm 模板）/ B（axis≠空，Reduction+Broadcast，AR-FullLoad / AR-SplitD / ARA-Strided / MultiSeg + Empty 兜底）。
- **TilingKey**：6 个（EMPTY/ELEWISE/AR_FULLLOAD/AR_SPLIT_D/ARA_STRIDED/MULTI_SEG）→ **iteration_count = 2（必须穿刺）**；dtype 不进 TilingKey DECL，经 binary.json 双 binary 变体 + 编译期 DTYPE_X 实例化区分。
- **API**：§3 全表已验证（SDK header + RegBase 白名单双源）；无待验证 API。
- **UB**：248KB 级动态获取；32B 块对齐 / 2VL AR 行对齐 / repeat ≤255；FP16→FP32 寄存器内 Cast 不物化；双缓冲 + 广播零物化。
- **难度**：Level 4，5-8 天。
- **数学语义**：`y = x / sqrt(max(sum(x², axis, keepdims), eps))`；axis=[] 时 `s=x²` 不归约；eps 默认 1e-4f 无值域校验；REG_OP 与 canndev `nn_batch_norm_ops.h` 逐 token 一致。
