## 2. 架构设计

本章四视图描述直接承接 `docs/DESIGN_PREP.md` 的路线结论，不重新决策：目标产品 Ascend 950PR / Ascend 950DT（SocVersion `ASCEND950`，NpuArch `DAV_3510`，Device 编译宏 `__NPU_ARCH__=3510`，仓架构目录 `arch35`，目标配置名 `ascend950`）；最终技术路线为 **RegBase（SIMD-Regbase）四层模型**：Host/tiling 层 → kernel outer shell（TPipe/TQue/TBuf）→ UB 层（`CopyIn → Compute → CopyOut`）→ VF 层（`__VEC_SCOPE__` 内 `RegTensor`/`MaskReg` 寄存器计算）。通用 SIMD/MemBase（LocalTensor 高阶 API 为主体）仅作备选说明，不覆盖最终路线；技术路径决策详见 §3.1。

### 2.1 逻辑视图

**接口契约（与 spec.yaml 一致）**：输入仅 1 个 Tensor `x`（dtype_set {float16, float32}，rank 1-8，layout ND，shape 符号 `...x`）；输出仅 1 个 Tensor `y`（`y.shape = x.shape`，`y.dtype = x.dtype`，ND，`aliasing: none`）。属性：`axis`（ListInt，默认 `[]`）、`eps`（Float，默认 `1e-4f`）。dtype 策略 `same_as_first_input`，累加器 dtype 为 float32。

**(1) op_graph —— GE IR 公共契约层**

- 核心文件：`op_graph/l2_normalize_proto.h`
- 职责：提供 `REG_OP(L2Normalize)` 原语，与 canndev 权威基线 `nn_batch_norm_ops.h`（SHA-256 `df00078e...c4b2c4`）逐 token 一致：

```cpp
REG_OP(L2Normalize)
    .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_FLOAT}))
    .ATTR(axis, ListInt, {})
    .ATTR(eps, Float, 1e-4f)
    .OP_END_FACTORY_REG(L2Normalize)
```

- REG_OP 属跨产品公共 IR 契约；具体 Kernel 注册仅面向 `ascend950` 配置。
- **与公共头既有声明的共存**：仓内公共头 `ops-nn/common/inc/op_graph/op_nn_proto_extend.h:1936-1941` 已存在逐 token 相同的 `REG_OP(L2Normalize)` 声明（REQUIREMENTS §1.2/E12 已 flag）。两处共存对齐同族 `l2_normalize_grad` 生产先例——公共头 `op_nn_proto_extend.h` 与 grad 自有 `op_graph/l2_normalize_grad_proto.h` 双处声明，为可编译上板的既有形态；本工程不修改公共头，自有 `l2_normalize_proto.h` 可选采用 grad 的 guard 写法（`OPS_PROTO_DEF_L2NORMALIZE`，对齐 `l2_normalize_grad_proto.h:45-55` 的 `OPS_PROTO_DEF_L2NORMALIZEGRAD` 防重入 guard），两处声明内容保持逐 token 一致。

**(2) op_host —— Host 控制层（注册 / 推导 / tiling）**

- `l2_normalize_def.cpp`：OpDef 定义与算子注册，`AICore().AddConfig("ascend950", ...)`，声明已知 rank 动态 shape 支持。
- `l2_normalize_infershape.cpp`：一进一出推导，`y.shape = x.shape`、`y.dtype = x.dtype`、ND（含 shape range 传播），对齐 canndev `OneInOneOutDynamicInfer`。
- `arch35/l2_normalize_tiling.{h,cpp}`：TilingFunc + TilingParse。处理要点（承接 spec 契约）：
  - 以 `platform_ascendc::PlatformAscendC` 动态获取 AIV 核数（`GetCoreNumAiv()`）与 UB 容量（`GetCoreMemSize(CoreMemType::UB, ...)`），核数/UB 一律运行时获取，禁止硬编码 DAV_3510 典型值；
  - 负轴按 `rank(x)` 转正；越界（∉ `[-rank, rank)`）报 `attribute_value_out_of_range`（GRAPH_FAILED）；
  - 重复轴做等价去重（与 canndev classifier 的 `list(set(axis))` 行为一致，保证等价结果），但不作为对外承诺能力；
  - `eps` 不做任何值域校验（Host 不得新增 `eps > 0` 或有限值拦截）；
  - rank ∉ [1,8] 拒绝（`shape_mismatch`）；dtype 限 FLOAT16/FLOAT32（`dtype_not_supported`）；
  - 合轴（DimensionCollapse）：A/R 标记 → 消除 size=1 冗余维 → 合并相邻同类型轴，得到 A/R 交替序列，据此完成分块并编码模板选择维度（分发机制详见 §3.2）。
- `config/ascend950/l2_normalize_binary.json`：float16/float32 双 binary 变体（`L2Normalize_float16` / `L2Normalize_float32`）。
- Host 侧校验失败按 spec 公开错误码语义返回（`null_input` / `shape_mismatch` / `dtype_not_supported` / `attribute_value_out_of_range`）。

**(3) op_kernel —— 设备计算层（RegBase）**

- `l2_normalize.cpp`：**唯一 kernel 入口**，以模板参数在编译期（`if constexpr`）分发到对应计算模板；分发声明与入口取 TilingData 的方式详见 §3.2 / §3.5。TilingKey 分发一律使用新模板参数机制 `ASCENDC_TPL_ARGS_DECL` / `ASCENDC_TPL_SEL_PARAM`，全文禁用废弃宏 `TILING_KEY_IS` / `BEGIN_TILING_DATA_DEF`。
- `arch35/l2_normalize_tiling_key.h`：`ASCENDC_TPL_ARGS_DECL` / `ASCENDC_TPL_SEL` 模板维度声明。
- `arch35/l2_normalize_tiling_data.h`：TilingData 结构定义。
- `arch35/l2_normalize_regbase_common.h`：公共常量 + `LoadAndCast` / `StoreY`（FP16↔FP32 寄存器 Cast 封装）。
- `arch35/` 下各计算模板：`l2_normalize_regbase_elewise.h`（逐元素）、`..._ar_full_load.h`（AR 全载）、`..._ar_split_d.h`（AR 分载）、`..._ara_strided.h`（ARA 跨步）、`..._multi_seg.h`（多段 R 嵌套展开）、`l2_normalize_empty.h`（空 Tensor 兜底，仅保护不越界、不对外承诺语义）。模板与 TilingKey 的对应关系由 §3.2 单一承接，本节不重复。

**(4) op_api —— ACLNN 适配层（不交付）**

- **ACLNN 接口生成路径**：`ACLNNTYPE=aclnn_exclude` —— 构建系统不生成 aclnn 接口；L2（GE IR，`op_graph/`）与 L0（`op_host/` + `op_kernel/`）均手写交付，**`op_api/` 目录不创建**。
- 依据：三仓与 canndev 均无 `aclnnL2Normalize*` 基线接口，且用户红线明确三仓不存在的新算子不新增 aclnn 适配（REQUIREMENTS §5）；`docs/aclnnL2Normalize.md` 仅作交付件审计、记录"不适用"结论，不代表接口存在、计划新增或可被调用。
- 因此本算子无 ACLNN 接口参数定义（REQUIREMENTS §5.2 明确禁止为满足模板杜撰两段式 aclnn 原型）。

**RegBase 四层模型与逻辑部件的映射**

| RegBase 层 | 本算子落点 | 关键内容 |
|---|---|---|
| ① Host/tiling 层 | `op_host/` | 平台信息动态获取、axis 规范化、合轴、tiling 参数与模板维度编码（`ASCENDC_TPL_SEL_PARAM`） |
| ② Kernel outer shell | `op_kernel/l2_normalize.cpp` | 唯一入口 + 编译期模板参数分发；TPipe/TQue/TBuf 管道与双缓冲编排 |
| ③ UB 层 | `arch35/` 各模板的 `CopyIn → Compute → CopyOut` | `DataCopyPad` GM↔UB（MTE2/MTE3）；`ReduceSum<Pattern::Reduce::AR/RA>` 批量归约（kernel-side 高阶 API）；`Duplicate` 归约 buffer 预清零 |
| ④ VF 层 | `arch35/` 各模板 `__VEC_SCOPE__` 内 | `RegTensor`/`MaskReg` 寄存器计算：`Cast`（FP16↔FP32）、`Mul`、`Maxs`、`Sqrt`、`Div`、`DataCopy<LoadDist::DIST_BRC_B32>` 标量广播、repeat 形态 `src1RepStride=0` 广播 |

> RegBase 并非"只有 VF"：outer shell 的 GM↔UB 搬运（`DataCopyPad`）与批量行归约（`ReduceSum<Pattern::Reduce::AR>`，kernel-side 高阶 API）同属 RegBase 工程的合法组成（DESIGN_PREP §1 选择依据）。

### 2.2 开发视图

算子仓目录结构（工程形态基线，对齐同族 `ops-nn/norm/l2_normalize_grad` 的 arch35 registry-invoke 形态）：

```text
ops-nn/norm/l2_normalize/
├── CMakeLists.txt                       # SUPPORT_COMPUTE_UNIT=ascend950，SUPPORT_TILING_DIR=arch35，ACLNNTYPE=aclnn_exclude
├── README.md                            # 支持面声明（空 Tensor、重复轴在探测/确认前不得写成承诺能力）
├── docs/                                # REQUIREMENTS.md / spec.yaml / DESIGN.md / PLAN.md / aclnnL2Normalize.md（aclnn 不适用审计文档）
├── op_graph/
│   └── l2_normalize_proto.h             # GE IR：REG_OP 与 canndev 权威基线逐 token 一致（x / y / axis{} / eps 1e-4f）
├── op_host/
│   ├── l2_normalize_def.cpp             # OpDef + AICore().AddConfig("ascend950", ...)，动态 shape 支持
│   ├── l2_normalize_infershape.cpp      # 一进一出：shape / shape range / dtype 传播
│   ├── arch35/
│   │   └── l2_normalize_tiling.{h,cpp}  # TilingFunc + TilingParse；PlatformAscendC 动态取核数/UB
│   └── config/ascend950/
│       └── l2_normalize_binary.json     # float16 / float32 双 binary 变体
├── op_kernel/
│   ├── CMakeLists.txt                   # add_kernel_sources(COMPUTE_UNITS ascend950 AUTO_SYNC false OPTIONS "--cce-no-dcache-flush")
│   ├── l2_normalize.cpp                 # kernel 入口（模板参数编译期分发）
│   └── arch35/
│       ├── l2_normalize_tiling_key.h             # ASCENDC_TPL_ARGS_DECL / ASCENDC_TPL_SEL
│       ├── l2_normalize_tiling_data.h            # TilingData 结构
│       ├── l2_normalize_regbase_common.h         # 公共常量 + LoadAndCast/StoreY（FP16↔FP32 寄存器 Cast）
│       ├── l2_normalize_regbase_elewise.h        # 逐元素计算模板（axis=[]）
│       ├── l2_normalize_regbase_ar_full_load.h   # AR 全载模板
│       ├── l2_normalize_regbase_ar_split_d.h     # AR 分载模板
│       ├── l2_normalize_regbase_ara_strided.h    # ARA 跨步模板
│       ├── l2_normalize_regbase_multi_seg.h      # 多段 R 嵌套展开模板
│       └── l2_normalize_empty.h                  # 空 Tensor 兜底
└── tests/
    ├── st/arch35/ttk_kernel_l2_normalize_st.csv
    └── ut/op_host/                      # tiling UT + infershape UT
```

**架构目录说明（按实际目标架构）**：

- 目标架构为 DAV_3510（Ascend 950PR / Ascend 950DT），仓架构目录为 **`arch35`**，是本算子唯一的架构目录；目标配置名 `ascend950`。
- Kernel 计算模板与 tiling 实现按 `op_kernel/arch35/`、`op_host/arch35/` 隔离；算子配置位于 `op_host/config/ascend950/`；`op_graph` 原语与 `op_host` 公共文件（def / infershape）不分架构目录。
- 不新增、不修改 A2/A3（arch22 等）任何代码路径、Kernel 选择与配置；REG_OP 为跨产品公共 IR 契约，Kernel 注册仅面向 `ascend950`。

**op_api 目录说明**：本工程**不创建 `op_api/` 目录**——`ACLNNTYPE=aclnn_exclude` 且无 aclnn 基线接口（见 §2.1(4)），故无手写/自动生成的 op_api 文件划分；aclnn 相关仅保留 `docs/aclnnL2Normalize.md` 审计结论。

### 2.3 运行视图

本节只描述运行期数据流；TilingKey / 模板划分由 §3.2 / §3.4 单一承接，此处不重复。

**端到端数据流**：

```text
GE 构图（REG_OP L2Normalize）
        │ registry invoke（框架按输入 dtype 选择 L2Normalize_float16 / L2Normalize_float32 binary 变体）
        ▼
[Host]  InferShape：y.shape = x.shape（含 shape range 传播）、y.dtype = x.dtype、ND
        TilingFunc：PlatformAscendC 动态取 AIV 核数与 UB 容量
                    → axis 规范化（负轴转正 / 去重 / 越界校验）+ 合轴（A/R 交替序列）
                    → 分块参数 + 模板选择维度编码 → SetTilingKey / SetBlockDim(usedCoreNum)
        │ tiling 数据 / TilingKey / BlockDim
        ▼
[AIV Kernel]（GetBlockIdx() 与 usedCoreNum 比较，裁剪越界核）
        GM x ──DataCopyPad（MTE2）──▶ UB inQueueX（双缓冲）
                    │ DeQue → VF/UB 计算（FP16 输入先 Cast 升 FP32，中间计算全程 FP32）
                    │   ① Mul：sq = x²
                    │   ② ReduceSum：s = Σ sq（axis 为空列表时退化为恒等，s = x²）
                    │   ③ Maxs：m = max(s, eps)   ← eps 为平方和下限，位于 sqrt 内部
                    │   ④ Sqrt：d = sqrt(m)
                    │   ⑤ 分母广播：d（keepdims）→ x.shape（算子内部广播，零物化广播 buffer）
                    │   ⑥ Div：y = x / d
                    │   ⑦ Cast 回 FP16（仅 float16 输出）
                    ▼ EnQue
        GM y ◀─DataCopyPad（MTE3）── UB outQueueY（双缓冲）
```

**运行步骤**：

1. **binary 选择与 Host 推导**：框架依输入 dtype 选择 binary 变体；InferShape 完成一进一出传播（含已知 rank 动态 shape 与 shape range）。
2. **Tiling**：TilingFunc 动态获取平台信息（AIV 核数、UB 容量），完成 axis 规范化与合轴，计算分块参数并编码模板选择维度，`SetBlockDim(usedCoreNum)` 下发。
3. **Kernel 启动与核裁剪**：各 AIV 以 `GetBlockIdx()` 与 `usedCoreNum` 比较，越界核直接返回，不写任何数据。
4. **CopyIn**：`DataCopyPad` 将 GM 中 `x` 的当前 tile 搬入 UB `inQueueX`（MTE2；`blockLen` 用有效字节数，非 32B 对齐行安全搬运）。
5. **Compute**：按上图 ①~⑦ 在 UB / VF 寄存器内完成计算。注意公式顺序为 **先 `max(s, eps)` 后 `sqrt`**（`sqrt(max(Σx², eps))`），与同族 grad 的 `max(sqrt(·), eps)` 相反，以 spec `math_semantics` 为唯一真值，禁止照抄 grad 顺序。
6. **CopyOut**：`DataCopyPad` 将 UB `outQueueY` 中的 `y` tile 写回 GM（MTE3）。
7. **循环推进**：tile 间以双缓冲流水推进，直至本核分得数据处理完毕。

**计算流随 axis 语义分化**（语义层面，非模板划分）：`axis` 为空列表时，步骤②退化为恒等（`s = x²`）、步骤⑤无跨元素广播，整条链为纯逐元素一元复合；`axis` 非空时为归约 + keepdims 分母内部广播（spec `broadcast.internal_broadcast`，`required_when: len(axis) > 0`）+ 逐元素除法。两种形态共用同一 kernel 入口与同一 GM→UB→VF→UB→GM 管道。

**片上资源使用**：

- **UB**：`inQueueX` / `outQueueY`（TQue，双缓冲）+ 归约中间 buffer（平方物化 buffer、归约结果 buffer、归约 API 的 tmpBuffer 等，随归约形态不同，逐项核算见 §3.10）。FP16 输入的 FP32 中间值在 VF 寄存器内完成 `Cast`，**不物化 FP32 中间 UB buffer**（UB 只按 dtype 原生大小申请）。UB 容量运行时获取（DAV_3510 典型 248KB 仅为参考值，禁止硬编码）。
- **L1**：不使用（纯 Vector / RegBase 算子，无 Cube / MatMul 数据流，无 L1 buffer 需求）。
- **workspace**：不使用（归约均在单核内完成，无跨核两阶段合并需求）；若 §3 实现阶段发现必须引入 workspace，将按 REQUIREMENTS §8.2 补充必要性、大小公式与上限分析。

**流水与确定性**：

- CopyIn / Compute / CopyOut 以 `InitBuffer(que, 2, size)` 双缓冲交错执行；归约 buffer 以 `Duplicate` 预清零，保证非对齐尾块不污染归约结果。
- 相同输入、属性、shape、tiling 与运行环境下输出可复现；归约并行拆分保持稳定累加次序（不同合法实现 / tiling 之间不承诺额外 bitwise 一致，但均须通过精度标准，见 REQUIREMENTS §4.8 / §8.3）。

### 2.4 用户视图

**唯一支持的调用方式：GE 图模式（GE IR / registry invoke）**。用户通过 GE 以 `REG_OP(L2Normalize)` 原语构图后，经 registry invoke 调用 `ascend950` 实现（接口契约见 §2.1(1) 代码块）。

**调用语义**：

- 功能：`y = x / sqrt(max(Σ_axis x², eps))`；`axis` 为空列表时不归约（`s = x²`），为逐元素归一化，不是 reduce-all、也不是默认轴 1。
- 输入 `x`：ND、rank 1-8、float16 / float32；不支持 0D 标量与 rank > 8。
- 属性 `axis`：ListInt，默认 `{}`；负轴按 rank 转正，合法范围 `[-rank, rank)`；多轴按集合归约，keepdims 语义由算子内部广播实现，输出 shape 不变。
- 属性 `eps`：Float，默认 `1e-4f`；平方和的逐元素下限、位于 sqrt 内部；无值域校验（`eps ≤ 0` / NaN / ±Inf 按纯浮点 `max → sqrt → div` 路径处理，结果细节待实测锁定）。
- 输出 `y`：shape、dtype、ND format 与 `x` 完全相同；无广播扩形、无 dtype 提升、无别名。
- shape 能力：GE 静态 shape 与已知 rank 动态 shape（含 shape range 传播）支持；GE 动态 rank 不承诺。

**不支持 / 不承诺的调用入口（不得对外宣传）**：

| 入口 | 状态 | 依据 |
|---|---|---|
| ACLNN（`aclnnL2Normalize*`） | 不支持 | 三仓与 canndev 无基线接口；用户红线：三仓不存在的新算子不新增 aclnn 适配 |
| torch_npu 单算子 | 不支持 | 不在需求范围 |
| torch.compile 入图 | 不支持 | 不在需求范围 |
| GE 动态 rank | 不承诺 | 权威契约无该能力标记 |
| 空 Tensor（任一维为 0） | 探测前不承诺 | spec 标记 `pending_device_probe`；上板探测修订契约前 README 不得宣称支持 |
| 重复 axis | 实际兼容但不作公开承诺 | 与 canndev classifier 去重行为保持等价结果，不写入公开支持面 |

**公开错误码**（`public_operator_contract` 范围）：`null_input`、`shape_mismatch`、`dtype_not_supported`、`attribute_value_out_of_range`；`internal_error` 仅属非规范基线探针（`non_normative_baseline_probe_only`），不在公开 operator 契约内。

**部署范围**：实现与 binary 仅面向 `ascend950` 配置（Ascend 950PR / Ascend 950DT）；A2/A3 等非目标产品不新增、不改变任何代码路径与运行行为。
