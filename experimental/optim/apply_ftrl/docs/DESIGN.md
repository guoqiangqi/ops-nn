# ApplyFtrl 详细设计文档（ascend910b 原生 AscendC kernel）

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人(gitId) |
|-----|---------|---------|-------|
| v1.0 | 初始版本（1.3 方案设计）；ascend910b 经典 intrinsic kernel | 2026-06-14 | zhaohujie |
| v1.1 | 3.3 性能优化：多核切分新增自适应 block-dim 下限 `MIN_ELEM_PER_CORE=512`（小/中 shape 降用核数摊薄固定头开销，**纯分核决策、不改数值语义**，大 shape 不触发）。见 §3.3 步骤 5 与 `docs/performance-report.md`「## 性能优化」 | 2026-06-15 | zhaohujie |
| v1.2 | CP5 后 4.2 代码检视 2 项 MED 文档一致性修订（**仅文档/注释对齐，不改数值逻辑/算法/tiling 分核行为**）：**MED-A** workspace —— §3.3 步骤3 / §3.8 / REQUIREMENTS §8.2 明确本 ascend910b registry-invoke UB-only kernel user workspace=0（16MB SYS_WORKSPACE 系 mainline arch35/baseline 假设，不适用本实现），tiling 常量 `WS_SYS_SIZE`→`USER_WORKSPACE_SIZE`（值仍 0U）并加注释；**MED-B** §6/§8 措辞 —— experimental 二进制由 op 自身 CMakeLists `COMPUTE_UNIT ascend910b` 驱动 auto-gen，不修改共享 `ascendc_config.json`（保留 mainline `["ascend950"]` 不动）。 | 2026-06-15 | zhaohujie |

> **真值源约定**：本设计的 dtype 矩阵 / shape 约束 / invariant / boundary / tolerance 全部以
> `docs/spec.yaml`（L0 数学契约，9-stage 全 PASS，1.2.5R 自审 ✅）为准；§9「spec.yaml 一致性映射」
> 逐项给出承接位置。算法语义真值源为 `optim/apply_ftrl/op_kernel/arch35/apply_ftrl_dag.h`（arch35 DAG）
> 与 canndev `apply_ftrl_d.py`（`_pow = exp(index·ln)`）。工程模板真值源为
> `experimental/optim/apply_proximal_adagrad`（registry-invoke 布局 + `ASCENDC_TPL_*` 模板键）。

---

## 1. 概述

### 1.1 基本信息

| 项目 | 内容 |
|-----|------|
| 算子名称 | apply_ftrl（OpType: `ApplyFtrl`） |
| 算子类别 | Elementwise（逐元素独立计算；scalar 输入广播到张量 shape） |
| 支持数据类型 | BFLOAT16 / FLOAT16 / FLOAT（8 输入与输出 dtype 严格一致；内部统一 fp32 计算） |
| **目标芯片** | **Ascend910B**（Atlas A2/A3 训练/推理系列；本机 Ascend 910B3） |
| **目标架构** | **DAV_2201**（`__NPU_ARCH__=2201`，目录简写 arch22；`NpuArch::DAV_2201`） |
| 编程框架 | 手写 AscendC（经典 vector intrinsic，registry-invoke 自带 kernel/tiling） |
| 仓位置 | `experimental/optim/apply_ftrl/`（单 arch，FLAT 布局，对齐 apply_proximal_adagrad） |
| 编程路线 | SIMD/MemBase 经典 intrinsic（**非** arch35 atvoss DAG，**非** RegBase）。路线决策见 §1.4 |

### 1.2 算子功能

根据 FTRL-proximal（Follow-The-Regularized-Leader）方案**原地更新**参数张量 `var`，并同步**原地更新**
梯度平方累加器 `accum` 与校正项 `linear`。功能对标 `tf.raw_ops.ApplyFtrl`，常用于带 L1/L2 正则的
在线学习 / 大规模稀疏特征（推荐、广告 CTR）模型的参数更新。

- 三张量 `var` / `accum` / `linear` 均为 Ref Tensor，算子执行后原地修改。
- `lr` / `l1` / `l2` / `lr_power` 为标量（0-D 或 1 元素 1-D），广播到张量 shape。
- 逐元素独立、无跨元素 / 跨核归约 → 天然确定性（spec `determinism.required=true`，`accumulation_order=none`）。

### 1.3 数学公式

逐元素（右侧 `accum/linear/var` 为更新前值；`var` 的更新使用更新后的 `linear`，记为 `linear_t`）：

```
accum_new = accum + grad * grad
linear_t  = linear + grad - ((accum_new^(-lr_power) - accum^(-lr_power)) / lr) * var
quadratic = accum_new^(-lr_power) / lr + 2 * l2
var       = (sign(linear_t) * l1 - linear_t) / quadratic    if |linear_t| > l1
          = 0                                                if |linear_t| <= l1
accum     = accum_new
linear    = linear_t
```

- `sign(x) ∈ {-1, 0, +1}`（`x>0→+1`，`x<0→-1`，`x=0→0`）。
- 幂运算 `a^(-lr_power)`：采用 canndev `_pow` 同款分解 `exp(-lr_power · ln(a))`（要求底数 `a > 0`，见 §1.4 + §5）。
- 与 arch35 DAG (`apply_ftrl_dag.h`) 的算子链逐结点一一对应（见 §6 数据流）：`OpAccumNew / OpAccNewPower /
  OpAccPower / OpLinearNew / OpAdd2L2(quadratic) / OpSign / OpVarNew`。

### 1.4 路线决策（SIMD/MemBase vs RegBase）

| 判据 | 结论 |
|------|------|
| 目标架构 | DAV_2201（**非** DAV_3510）→ RegBase 不适用 |
| 算子类型 | Elementwise vector 类 |
| 决策 | **SIMD/MemBase 经典 intrinsic 路线**。RegBase 仅为 DAV_3510 的新架构能力分支，本任务目标芯片为 ascend910b，不进入 RegBase 路径。arch35 atvoss DAG（`ElewiseSch`）属 DAV_3510，由 mainline `optim/apply_ftrl` 承载，本任务不改动、不照搬。 |

**Power 实现路线决策**（API 验证后确定，详见 §5/§7）：采用 **`Exp(Muls(Ln(base), -lr_power))` 自分解**作为主路线，
**不**使用高阶 `AscendC::Power` API。理由：
1. 与算法真值源 canndev `_pow = exp(index·ln(data))` 完全一致；A2/A3 上高阶 `Power` 默认 `INTRINSIC` 算法对
   float 内部即 `exp(y·ln(x))`，二者**数值等价**。
2. 自分解仅用基础 intrinsic（`Ln`/`Exp`/`Muls`，A2 上 fp32 均支持），**无高阶 API 的隐式 tmp buffer**，
   UB 预算完全确定（8 路输入 + 多个 fp32 中间量场景下尤为关键，见 §3.8 / §7 风险#3）。
3. 高阶 `Power` 需 `GetPowerMaxMinTmpSize` 预留不透明 tmp 空间，且 `PowerConfig`(DOUBLE_FLOAT_TECH) 仅
   950PR/DT 支持，A2 不可用。故仅作为「已验证替代方案」记录（§3.6 API 映射表）。

---

## 2. 架构设计

### 2.1 逻辑视图

| 模块 | 职责 | 核心文件（FLAT 布局，单 arch ascend910b） |
|------|------|---------|
| **op_host** | 算子定义、Tiling 切分、Shape/Dtype 推导 | `apply_ftrl_def.cpp`、`apply_ftrl_tiling.cpp`、`apply_ftrl_infershape.cpp` |
| **op_kernel** | Kernel 侧 NPU 计算（经典 intrinsic） | `apply_ftrl.cpp`（入口）、`apply_ftrl.h`（实现类）、`apply_ftrl_tiling_data.h`、`apply_ftrl_tiling_key.h` |
| **op_graph** | 图模式 IR 原型（复用 mainline proto 语义） | 复用 `optim/apply_ftrl/op_graph/apply_ftrl_proto.h`（OpType 同名，互斥构建） |
| **op_api**（派生，可选） | 派生 aclnn 两段式封装（非 CANN 已部署） | `aclnn_apply_ftrl.{h,cpp}` + `apply_ftrl.{h,cpp}`（L0），开发阶段落地 |

> **OpType 复用**：本算子复用 mainline 同名 OpType `ApplyFtrl`（proto/def 端口结构一致，见 §8）；
> experimental 与 mainline 通过 `ENABLE_EXPERIMENTAL` **互斥构建**，构建期不冲突。

### 2.2 开发视图

```
experimental/optim/apply_ftrl/
├── CMakeLists.txt                       # 构建配置（COMPUTE_UNIT ascend910b + TILING_DIR）
├── README.md                            # 算子说明（开发阶段补）
├── docs/                                # REQUIREMENTS / spec / SPEC_REVIEW / aclnnApplyFtrl / DESIGN / PLAN
├── op_host/
│   ├── apply_ftrl_def.cpp               # 8 输入 + 1 输出(var)；AddConfig("ascend910b")
│   ├── apply_ftrl_infershape.cpp        # var_out.shape = var.shape；var_out.dtype = var.dtype
│   └── apply_ftrl_tiling.cpp            # 多核切分 + UB 切分 + ASCENDC_TPL_SEL_PARAM
├── op_kernel/
│   ├── apply_ftrl.cpp                   # __global__ 入口（模板实例化分发）
│   ├── apply_ftrl.h                     # ApplyFtrl<T, PAD_TAIL, HAS_L1> 实现类
│   ├── apply_ftrl_tiling_data.h         # struct ApplyFtrlTilingData（标准 C++ struct）
│   └── apply_ftrl_tiling_key.h          # ASCENDC_TPL_ARGS_DECL / ASCENDC_TPL_SEL
├── examples/                            # test_aclnn / test_geir（开发阶段补）
└── tests/                               # ut / st（开发阶段补）
```

> 采用 **FLAT 布局**（文件直接置于 `op_host/` / `op_kernel/`，无 `arch22/` 子目录），对齐单 arch 模板
> `apply_proximal_adagrad`。通用模板中的 `arch22/arch35` 双子目录适用于多 SoC 算子，本任务单 arch 不需要。

### 2.3 运行视图

**数据流（每个 tile）**：

```
GM(var/accum/linear/grad)  --DataCopyPad(MTE2)-->  UB(T)
GM(lr/l1/l2/lr_power)      --DataCopyPad(标量,Init一次)--> UB --(Cast bf16借道)--> fp32 host-like 标量
        │
        ▼  (bf16/fp16: Cast T→fp32；fp32: ReinterpretCast)
UB(fp32) --Vector 计算(accum_new/pow/linear_t/quadratic/sign/gate)--> UB(fp32)
        │
        ▼  (Cast fp32→T，CAST_RINT 下取整)
UB(T) --DataCopyPad(MTE3)--> GM(var_out) / GM(accum 原地) / GM(linear 原地)
```

**执行流程**：

```
aclnnApplyFtrlGetWorkspaceSize()/GE构图
  └─▶ op_host/_tiling.cpp: 取平台(UB/coreNum) + shape/dtype → 多核 blockFactor + ubFactor
                          → ASCENDC_TPL_SEL_PARAM(dtype, PAD_TAIL, HAS_L1)
aclnnApplyFtrl()/GE执行
  └─▶ Device: GET_TILING_DATA → Init(切分本核视图 + 读标量) → Process(loop: CopyIn→Compute→CopyOut)
```

### 2.4 用户视图

| 调用方式 | 说明 |
|---------|------|
| **GE 图模式（静态/动态 shape）** | 真值源 = `apply_ftrl_proto.h`；样例 `optim/apply_ftrl/examples/test_geir_apply_ftrl.cpp` |
| **派生 aclnn 两段式** | 本任务新增、非 CANN 已部署；`aclnnApplyFtrlGetWorkspaceSize` + `aclnnApplyFtrl`（见 aclnnApplyFtrl.md §5.2） |
| TensorFlow（语义兼容） | 对标 `tf.raw_ops.ApplyFtrl` |

---

## 3. 实现方案

### 3.1 模板划分总览（Elementwise 单一 tiling 策略）

> **裁剪说明**：Elementwise 范式 → **保持单一 tiling 策略**（按元素总数多核均分 + UB chunk 循环）。
> 不按 reduction/sort 多策略铺开。TilingKey 分支仅承载 **dtype × 尾块对齐(PAD_TAIL) × L1快路(HAS_L1)**
> 三个模板键（承接 apply_proximal_adagrad 模式），**不**引入多 tiling 算法。

**模板参数定义**（`apply_ftrl_tiling_key.h`，`ASCENDC_TPL_ARGS_DECL`）：

| 参数 | 类型 | 取值范围 | 说明 |
|-----|------|---------|------|
| `D_T_VAR` | DataType | `C_DT_FLOAT16` / `C_DT_BF16` / `C_DT_FLOAT` | 输入/输出 dtype（8 输入同 dtype，取 input0=var） |
| `PAD_TAIL` | UINT(8) | `{0, 1}` | 元素总数是否非 32B 对齐尾块（`totalElements % ubBlockSize != 0`）。kernel 全程用 DataCopyPad（对齐容忍），该键作为 TilingKey 判别位 + 预留对齐快路 |
| `HAS_L1` | UINT(8) | `{0, 1}` | 编译期提示 `l1` 是否可能非 0。`0` ⇒ 静态裁掉 sign+软阈值+L1 gate 分支（fast path）；host 无法在 tiling 期读取 Device GM 标量 `l1`，默认置 `1`，kernel 内做 `l1Scalar_==0` 运行时快路（同 apply_proximal_adagrad） |

**模板划分表**（dtype × PAD_TAIL × HAS_L1 = 3×2×2 = 12 组合）：

| 模板族 | 触发条件 | 模板参数 | 计算路径 |
|-----|---------|---------|---------|
| FP32 通用 | dtype=float | `D_T_VAR=C_DT_FLOAT, PAD_TAIL={0,1}, HAS_L1=1` | ReinterpretCast 直算 + 完整 sign/软阈值 |
| FP16 通用 | dtype=half | `D_T_VAR=C_DT_FLOAT16, PAD_TAIL={0,1}, HAS_L1=1` | 入口 Cast→fp32 直算，末尾 Cast→fp16 |
| BF16 通用 | dtype=bf16 | `D_T_VAR=C_DT_BF16, PAD_TAIL={0,1}, HAS_L1=1` | 入口 Cast→fp32 + 标量借道 Cast，末尾 Cast→bf16 |
| L1 快路 | 任意 dtype，`l1==0`（host hint 或 kernel 运行时探测） | `..., HAS_L1=0` | 静态裁掉 sign+gate，`var = -linear_t / quadratic` |

> **HAS_L1=0 化简推导**：`l1=0` 时 `sign(linear_t)·l1=0` ⇒ `x_res=-linear_t`，gate `|linear_t|>0`；
> 当 `linear_t=0` 时 `var=0`，而 `-0/quadratic=0` 亦为 0，故 **`var = -linear_t/quadratic` 对全元素成立**，
> 可安全裁掉 2 次 Compare + 2 次 Select(sign) + gate Compare/Select + `Muls(sign,l1)`。

### 3.2 TilingData 结构体

**文件**：`op_kernel/apply_ftrl_tiling_data.h`（标准 C++ struct，禁用 `BEGIN_TILING_DATA_DEF`）

```cpp
struct ApplyFtrlTilingData {
    int64_t totalElements = 0;   // var/accum/linear/grad 元素总数（四者 shape 一致）
    int64_t blockFactor   = 0;   // 每核处理元素数（向上对齐到 ubBlockSize，避免跨核踩写）
    int64_t ubFactor      = 0;   // 每次 UB 迭代处理元素数
};
```

### 3.3 Host 侧 Tiling（单策略）

**文件**：`op_host/apply_ftrl_tiling.cpp`（结构对齐 apply_proximal_adagrad_tiling.cpp）

```
1. 平台信息：PlatformAscendC.GetCoreNumAiv() → coreNum；GetCoreMemSize(UB) → ubSize（禁止硬编码核数/UB）
2. shape/dtype 校验：input0=var.shape.GetShapeSize() → totalElements；GetInputDesc(0).GetDataType() → dataType
   - dtype 校验 ∈ {DT_BF16, DT_FLOAT16, DT_FLOAT}，否则 GRAPH_FAILED（对应 spec dtype_not_supported / aclnn 161002）
   - **shape 一致性校验（MED-3）**：accum/linear/grad 的 GetStorageShape() 必须与 var 完全一致（DimNum 与逐维 size 相等），
     否则 GRAPH_FAILED（对应 spec boundary「var/accum/linear/grad shape 不一致 → shape_mismatch」/ aclnn 161002）。校验点见 §8。
3. workspace（MED-A）：本 ascend910b registry-invoke UB-only kernel 无 user workspace（GM scratch）需求 → GetWorkspaceSizes(1)[0] = USER_WORKSPACE_SIZE = 0；系统保留 workspace（若有）由 runtime 自动追加（详见 §3.8）
4. 空 Tensor（totalElements==0）：blockFactor=ubFactor=0；SetBlockDim(1)；选最简 binary(PAD_TAIL=0,HAS_L1=1)；
   kernel Process() 短路（对应 spec boundary「空 Tensor 直通」）
5. 多核切分：blockFactor = CeilAlign(CeilDiv(totalElements, coreNum), ubBlockSize)   // 32B DMA 粒度，相邻核 GM 不重叠
            // v1.1 PERF：自适应 block-dim 下限——blockFactor 抬到 CeilAlign(MIN_ELEM_PER_CORE=512, ubBlockSize)，
            // 仅抬高不降低（小/中 shape 降用核数摊薄固定头开销；大 shape 朴素 blockFactor 已≥下限 → 不触发，仍用满核）。
            // 纯分核决策，不改 FTRL 计算/dtype/三输出原地写回 ABI（不涉及数值变更）。取值经 ascend910b msprof block-dim 扫描确定。
            if (blockFactor < CeilAlign(MIN_ELEM_PER_CORE, ubBlockSize)) blockFactor = CeilAlign(MIN_ELEM_PER_CORE, ubBlockSize)
            usedCoreNum = CeilDiv(totalElements, blockFactor)；SetBlockDim(usedCoreNum)
6. UB 切分（**计算 count 按 256B 对齐**，MED-2）：
            kCmpAlignElem = 256 / sizeof(float) = 64    // Compare/CompareScalar/Select 的 count 须 256B 对齐（内部 fp32）
            usableUb = ubSize - SELECT_TMP_BYTES         // SELECT_TMP_BYTES = 8192，扣除 Select 模式1/2 框架临时区（MED-1）
            ubCapacityElem = FloorAlign(FloorDiv(usableUb / 4, UB_FP32_SLOTS), kCmpAlignElem)
            ubFactor = FloorAlign(min(TILE_ELEM_NUM_TARGET, ubCapacityElem, blockFactor), kCmpAlignElem)
            其中 TILE_ELEM_NUM_TARGET=2048（=32×64，已 256B 对齐），UB_FP32_SLOTS 见 §3.8（与 kernel 侧常量同步，static_assert 校验）
7. TilingKey：dTypeVar=(uint32)dataType；padTail=((totalElements % ubBlockSize)!=0)?1:0；hasL1=1
            ASCENDC_TPL_SEL_PARAM(context, dTypeVar, padTail, hasL1)
```

- `ubBlockSize = GetUbBlockSize(context)`（= 32B / sizeof(T)；fp32→8，bf16/fp16→16 元素）—— DMA 搬运对齐粒度。
- **256B 计算对齐约束（MED-2）**：`Compare`/`CompareScalar`(`Compares`)/`Select` 的 `count` 必须 **256 字节对齐**
  （官方约束「count 个元素所占空间 256 字节对齐，未对齐部分不参与计算，仅完整对齐块有效」—— `Compares.md`/`Compare.md`）。
  内部计算 dtype 恒为 fp32 ⇒ 对齐粒度 = 256B/4 = **64 元素**。故 **`ubFactor` 取 64 的倍数**；kernel 内 sign/gate 路径
  的计算 `count`（尾块向上取整 `alignedNum`）按 64 元素对齐，对应 fp32 scratch buffer 容量按 `ubFactor`(256B 对齐) 预留 ⇒
  Compare/Select 不越读未分配 UB（**修正 apply_proximal_adagrad 仅按 32B 对齐的同源隐患**）。pad lanes `[currentNum, alignedNum)`
  填安全值（accum=1.0、其余 0），见 §3.8。
- **Select 框架临时区（MED-1）**：Select 模式1/2 需框架预留 8KB UB，tiling 在切 UB 前先从 ubSize 扣除 `SELECT_TMP_BYTES=8192`。
- **不写死核数 / UB**：均运行时经 `PlatformAscendC` 获取（承接 REQUIREMENTS §8.2）。

### 3.4 Kernel 入口与模板实例化

**文件**：`op_kernel/apply_ftrl.cpp`（签名严格对齐 REQUIREMENTS §4.2 + mainline arch35 入口）

```cpp
template <typename D_T_VAR, uint32_t PAD_TAIL, uint32_t HAS_L1>
__global__ __aicore__ void apply_ftrl(
    GM_ADDR var, GM_ADDR accum, GM_ADDR linear, GM_ADDR grad,     // 4 张量输入
    GM_ADDR lr, GM_ADDR l1, GM_ADDR l2, GM_ADDR lr_power,         // 4 标量输入
    GM_ADDR var_out,                                              // 1 声明输出（var）
    GM_ADDR workspace, GM_ADDR tiling)                            // workspace + tiling（固定末尾）
{
    REGISTER_TILING_DEFAULT(ApplyFtrlTilingData);
    GET_TILING_DATA_WITH_STRUCT(ApplyFtrlTilingData, tilingData, tiling);
    NsApplyFtrl::ApplyFtrl<D_T_VAR, (PAD_TAIL != 0U), (HAS_L1 != 0U)> op;
    // accum / linear 同时作为输入与原地写回端口（其 GM_ADDR 既读又写）
    op.Init(var, accum, linear, grad, lr, l1, l2, lr_power, var_out, &tilingData);
    op.Process();
}
```

> **三输出原地写回 ABI（关键）**：proto/def 仅声明 1 个输出端口 `var`（→ `var_out`）。`accum` / `linear`
> 经各自的 **input GM 指针原地写回**（与 arch35 DAG 的 `Placeholder::Out1<U>=accum` / `Out2<U>=linear`
> 语义一致，对应 mainline `sch.Init(..., var_out, accum, linear)` 的后两个 in-place ref）。kernel 内
> `accumGm_`/`linearGm_` 既 `DataCopyPad` 读入又 `DataCopyPad` 写回同一 GM 地址。

### 3.5 Kernel 实现类（`ApplyFtrl<T, PAD_TAIL, HAS_L1>`）

**文件**：`op_kernel/apply_ftrl.h`（结构对齐 apply_proximal_adagrad.h；fp32 内算策略对齐 apply_proximal_gradient_descent.h 的 `IS_HALF` 分支）

成员：
- IN 队列（dtype T，depth=2 双缓冲）：`qVar` / `qAccum` / `qLinear` / `qGrad`（4 个）
- OUT 队列（dtype T，depth=2）：`qVarOut` / `qAccumOut` / `qLinearOut`（3 个；accum/linear 的 OUT 写回各自输入 GM）
- fp32 源 TBuf（VECCALC，**仅 bf16/fp16** 分配；fp32 直接 ReinterpretCast IN 队列张量）：`bVarF`/`bAccumF`/`bLinearF`/`bGradF`
- fp32 scratch TBuf（VECCALC，恒分配）：`bAccumNew` / `bPowNew` / `bLinearNew` / `bQuad` / `bTmpA` / `bTmpB`（6 个）
- mask TBuf（uint8）：`bMask`
- 标量 TBuf（各 32B，承载标量借道 + Cast）：`bScalarRaw`（T）+ `bScalarF32`（float）
- GlobalTensor：`varGm_`/`accumGm_`/`linearGm_`/`gradGm_`/`varOutGm_`（accum/linear 复用输入 GM 写回）
- host-like fp32 标量：`lrScalar_`/`l1Scalar_`/`l2Scalar_`/`lrPowerScalar_` + 预计算 `invLr_=1/lr`、`negLrPower_=-lr_power`、`twoL2_=2*l2`

**标量加载（bf16 借道）**：

```
对 lr/l1/l2/lr_power 各 1 元素：
  DataCopyPad(LocalTensor<T> rawUb(32B), Gm, {blockCount=1, blockLen=sizeof(T)}, {false,0,0,0})
  PipeBarrier<PIPE_ALL>()
  if constexpr (is_same<T,float>):  f = rawUb.GetValue(0)
  elif is_same<T,half>:             f = static_cast<float>(rawUb.GetValue(0))   // fp16 scalar cast 合法
  else /* bf16 */:                  Cast(LocalTensor<float> f32Ub, rawUb, CAST_NONE, 8);  // 借道 Vector Cast
                                    PipeBarrier<PIPE_V>(); f = f32Ub.GetValue(0)            // 规避 bisheng "not support bf16 type cast"
```

> bf16 标量**禁止** `static_cast<float>(bf16)`（bisheng scalar 路径不支持），必须经 LocalTensor + Vector
> `Cast` 借道（承接 REQUIREMENTS §8.4；arch35 DAG 对 bf16 的 l1/l2/lr_power 走 `Duplicate` 而非 `CopyIn` 亦印证此差异）。

### 3.6 API 映射方案（每个核心 API 标注检索出处与 910b 支持性）

> 内部计算 dtype 恒为 **fp32**（bf16/fp16 先 Cast 升精度），故下表平台/dtype 列以 **fp32** 为准。
> 出处：检索底座 `retrieval-system/corpus`（语料根 = asc-devkit 官方 API 文档）。

| 计算步骤 | Ascend C API | 参数签名（关键） | 910b(A2/A3) 支持 | 约束 / 出处 |
|---------|-------------|------------------|------------------|------------|
| 张量搬入 | `DataCopyPad<T>` | `(LocalTensor dst, GlobalTensor src, DataCopyExtParams, DataCopyPadExtParams<T>)` | ✅ fp32/fp16/bf16 | 对齐容忍；blockLen=byte。出处 `Memory数据搬运/DataCopyPad(ISASI).md`（产品表含 A2） |
| 张量搬出/原地 | `DataCopyPad<T>` | `(GlobalTensor dst, LocalTensor src, DataCopyExtParams)` | ✅ | 按精确 byte 写，非对齐尾块不踩邻核。同上 |
| 升/降精度 | `Cast` | `(LocalTensor<float> dst, LocalTensor<T> src, RoundMode, n)` | ✅ half↔float / bf16↔float | 升 `CAST_NONE`；降 `CAST_RINT`。出处 `类型转换/Cast.md`（A2 组合表含 half/bf16↔float） |
| accum_new=accum+g² | `Mul` + `Add` | `(dst, src0, src1, n)` | ✅ float | 出处 `基础算术/Mul.md`/`Add.md`（A2: int16/half/int32/float） |
| linear 减项 | `Sub` / `Mul` / `Muls` | `(dst, src0, src1, n)` / `(dst, src, scalar, n)` | ✅ float | 出处 `基础算术/Sub.md`/`Muls.md`（A2: float） |
| linear 加项 | `Add` | `(dst, src0, src1, n)` | ✅ float | 同上 |
| **幂 a^(-lr_power)** | **`Ln`+`Muls`+`Exp`**（主路线，`_pow` 分解） | `Ln(dst,src,n)`；`Muls(dst,src,-lr_power,n)`；`Exp(dst,src,n)` | ✅ half/float | `ln(a)` 要求 `a>0`（pad lanes 填 1.0）。出处 `基础算术/Ln.md`（A2: half/float）、`Exp.md`（A2: half/float） |
| 幂（替代方案） | `AscendC::Power<float>` | `(dst, src0Tensor, src1Scalar, [sharedTmpBuffer], n)` | ✅ half/float/int32（**bf16 不支持**） | A2 默认 `INTRINSIC`=`exp(y·ln(x))`（与主路线等价）；需 `GetPowerMaxMinTmpSize` 预留 tmp，`PowerConfig` 仅 950 支持。**因 UB 预算确定性，未选用**。出处 `高阶API/数学计算/Power接口/Power.md` + `GetPowerMaxMinTmpSize.md` |
| quadratic=pow/lr+2l2 | `Muls`+`Adds` | `Muls(dst,powNew,invLr_,n)`；`Adds(dst,src,twoL2_,n)` | ✅ float | 出处 `基础算术/Adds.md`（A2: float） |
| (pow_new-pow_old)/lr | `Sub`+`Muls` | `Sub(dst,pNew,pOld,n)`；`Muls(dst,src,invLr_,n)` | ✅ float | `/lr` 转 `*invLr_`（避免 Div-by-标量张量；同 gradient_descent `invScale_` 技巧） |
| sign(linear_t) | `CompareScalar`+`Select`+`Sub` | `CompareScalar(maskU8, src, 0.0f, CMPMODE::GT/LT, n)`；`Select(dst,mask,a,b,SELMODE,n)` | ✅ T=float / maskU8 / Select 模式0,1,2 | **count 须 256B 对齐**（MED-2）；Select 模式1/2 需 **8KB 框架 tmp**（MED-1）。出处 `比较与选择/Compares.md`(A2,「count 256B 对齐」)、`Select.md`(A2 模式0/1/2，「模式1/2 预留 8KB」)。与 arch35 DAG `OpSign` 同构 |
| `\|linear_t\|` | `Abs` | `(dst, src, n)` | ✅ float | 出处 `基础算术/Abs.md`（A2: ...float...） |
| gate `\|linear_t\|>l1` | `CompareScalar`+`Select` | `CompareScalar(maskU8, absLin, l1Scalar_, CMPMODE::GT, n)`；`Select(varNew,mask,varTrue,0,...,n)` | ✅ | **count 须 256B 对齐 + 复用同一 8KB Select tmp**（MED-1/2）。与 arch35 DAG `OpAbsCmpL1`/`OpVarNew` 同构 |
| var 真值分支 | `Div` | `(dst, x_res, quadratic, n)` | ✅ float | 出处 `基础算术/Div.md`（A2: half/float） |
| 标量广播（备用） | `Duplicate` | `(dst, scalar, n)` | ✅ half/bf16/float | bf16 标量借道时备用。出处 `数据填充/Duplicate.md`（A2: ...bf16...float） |

> **sign 实现选择（修正非对称表述，MED-1）**：采用 `CompareScalar + Select`，理由是 **与 arch35 DAG `OpSign`
> 真值源同构**，且 gate `|linear_t|>l1 ? varTrue : 0` **本就必须用 Select**（其 8KB 框架 tmp 不可避免）。改用高阶
> `AscendC::Sign`（A2 虽支持）会在该 8KB Select tmp **之上额外**叠加 Sign 自身的框架 tmp，徒增 UB 占用。
> **更正**：先前「Select 无隐式 tmp / Sign 需 tmp 而 Select 不需」的表述与文档不符——Select 模式1/2 同样需预留
> **8KB** UB 临时区（`Select.md` 约束）；该 8KB 已在 §3.3/§3.8 显式计入 UB 预算（一次性预留，sign 与 gate 复用）。

### 3.7 数据流设计（per-tile，buffer 复用映射）

> fp32 计算缓冲复用如下（避免读-后-覆盖冲突；fp32 路径 `bVarF..bGradF` 由 IN 队列张量 ReinterpretCast 替代）。

```
S1  bAccumNew = Mul(bGradF, bGradF);  bAccumNew = Add(bAccumF, bAccumNew)     # accum_new = accum + g²
        └─▶ Cast(qAccumOut, bAccumNew, CAST_RINT) → DataCopyPad 写回 accumGm_  # 原地更新 accum
S2  bTmpA = Ln(bAccumNew);  bTmpA = Muls(bTmpA, negLrPower_);  bPowNew = Exp(bTmpA)  # accum_new^(-lr_power)
S3  bTmpB = Ln(bAccumF);    bTmpB = Muls(bTmpB, negLrPower_);  bTmpB = Exp(bTmpB)    # accum^(-lr_power)
S4  bTmpA = Sub(bPowNew, bTmpB);  bTmpA = Muls(bTmpA, invLr_)                  # (pow_new-pow_old)/lr
S5  bTmpA = Mul(bTmpA, bVarF);                                                 # *var（更新前 var）
    bLinearNew = Sub(bGradF, bTmpA);  bLinearNew = Add(bLinearF, bLinearNew)   # linear_t = linear + grad - (...)·var
        └─▶ Cast(qLinearOut, bLinearNew, CAST_RINT) → DataCopyPad 写回 linearGm_  # 原地更新 linear
S6  bQuad = Muls(bPowNew, invLr_);  bQuad = Adds(bQuad, twoL2_)                # quadratic = pow_new/lr + 2*l2
S7  [HAS_L1=1] mask+ = CompareScalar(bLinearNew,0,GT); mask- = CompareScalar(bLinearNew,0,LT)
              bTmpA = Select(mask+,1,0) - Select(mask-,1,0)        # sign∈{-1,0,1}
              bTmpA = Muls(bTmpA, l1Scalar_);  bTmpA = Sub(bTmpA, bLinearNew)  # sign·l1 - linear_t
    [HAS_L1=0] bTmpA = Muls(bLinearNew, -1.0f)                    # x_res = -linear_t（化简）
S8  bTmpB = Div(bTmpA, bQuad)                                      # var_true = x_res / quadratic
S9  [HAS_L1=1] bTmpA = Abs(bLinearNew); mask = CompareScalar(bTmpA, l1Scalar_, GT)  # |linear_t|>l1
              Select(bVarNew, mask, bTmpB, 0.0f)                  # else 0
    [HAS_L1=0] bVarNew = bTmpB                                     # gate 恒真化简
        └─▶ Cast(qVarOut, bVarNew, CAST_RINT) → DataCopyPad 写回 varOutGm_    # 输出 var
```

- 三输出写回顺序无依赖（逐元素独立），可流水。`accum`/`linear` 写回各自输入 GM，`var` 写回 `var_out`。
- 与 §1.3 公式 / arch35 DAG 逐结点对应：S1=OpAccumNew，S2=OpAccNewPower，S3=OpAccPower，S4/S5=OpLinearNew，S6=OpAdd2L2，S7=OpSign/OpMulL1SubLinear，S8=OpVarSelectTrue，S9=OpVarNew。

### 3.8 内存管理与 UB 容量验证

**尾块 padding —— 两级对齐（NPU 实测修正，507035 根因；承接 apply_proximal_adagrad ISSUE-001 + MED-2 对齐）**：

> **⚠️ NPU 实测修正（穿刺1 `apply_ftrl_fp16_pad_l1` / 穿刺3 `apply_ftrl_fp16_empty` 的 RESULT.md）**：
> 早期设计「CopyIn 时 `DataCopyPad` 直接把尾块补到 256B(=64 fp32 元素)」**在真实 NPU 上必现 507035 向量核异常**。
> 根因：`DataCopyPad` 的 `rightPadding` **只能在单个 32B block 内补齐**（fp16/bf16 ≤15~16 元素、fp32 ≤7 元素，
> 即 rightPadding 字节数 ≤32B），跨多个 32B block 不被硬件支持。CPU 孪生 UT 不复现该崩溃。
> 故**必须把「DMA 对齐」与「计算对齐」两级解耦**：

1. **DMA 级（32B）**：`nDma = CeilAlign(currentNum, 32B/sizeof(T))`（fp16/bf16→16 元素、fp32→8 元素）。
   `DataCopyPad` 尾块**只补到 32B 块**，`rightPad = nDma − currentNum ≤ kDmaBlockElem−1`（硬件可行）：
   `accum` pad **1.0**（避免 `Ln(0)=-Inf`），`grad`/`var`/`linear` pad **0.0**。
2. **计算级（256B）**：`nComp = CeilAlign(currentNum, 64)`（满足 Compare/CompareScalar/Select 的 256B count 约束，MED-2）。
   在 **fp32 计算域**把 `[nDma, nComp)` 缺口用 `Duplicate` 填安全默认值（**accum=1.0**、其余 0.0）：
   - bf16/fp16 路径：先 `Duplicate` 整段 `[0, nComp)` 默认值，再 `Cast` 覆盖 `[0, nDma)` 真实+32B-pad 区（同一 V-pipe 程序序，缺口保留默认）；
   - fp32 路径（`ReinterpretCast`，无 Cast）：真实+32B-pad 已在 `[0, nDma)`，仅 `Duplicate` 填 `[nDma, nComp)` 缺口。

   计算全程用 `n = nComp`（256B 对齐），保证 Compare/Select 不越读、Ln/Div 不产 NaN（缺口 accum=1.0 ⇒ Ln(1)=0）。
3. **回写**：三输出 `DataCopyPad` 仅按 `currentNum * sizeof(T)` 精确 byte 写回**真实元素数**，pad/缺口 lanes **不落 GM**、不越界。
4. **对齐快路**：`currentNum` 已 32B 对齐时 `rightPad=0` 且 `nComp==nDma`（无 Duplicate 缺口填充）—— PAD_TAIL=0 路径零开销。

因 `ubFactor` 本身为 64 倍数，`nDma ≤ nComp ≤ ubFactor`，IN/OUT/源/scratch buffer 容量足够。

> 同族模板 `apply_proximal_adagrad` 仅按 32B 补 pad、Compare/Select count 仅按 32B 对齐，存在同源潜在缺陷（穿刺已识别，迭代二整合时一并对齐）。

**Buffer 列表与大小**（`N = ubFactor`，**256B 对齐**，TILE_ELEM_NUM_TARGET=2048=32×64）：

| Buffer | 数量×深度 | dtype | 单块大小 | 小计 |
|--------|----------|-------|---------|------|
| IN 队列(var/accum/linear/grad) | 4 × 2 | T | N·sizeof(T) | 8·N·sizeof(T) |
| OUT 队列(var/accum/linear) | 3 × 2 | T | N·sizeof(T) | 6·N·sizeof(T) |
| fp32 源(var/accum/linear/grad) | 4 × 1（仅 bf16/fp16） | float | 4N | 16N（fp32 路径=0，ReinterpretCast） |
| fp32 scratch(accumNew/powNew/linearNew/quad/tmpA/tmpB) | 6 × 1 | float | 4N | 24N |
| mask | 1 × 1 | uint8 | ⌈N/8⌉（预留 N，起址 32B 对齐） | ≤N |
| **Select 框架 tmp（MED-1）** | 1（固定） | uint8 | **8192B** | **8 KB（与 N 无关，一次性预留）** |
| 标量(raw+f32) | 2 × 1 | 32B | 32B | 64B（常量，可忽略） |

**UB 容量验证**（DAV_2201：UB 192KB；按模板保守口径向量可用 184KB）：

| 路径 | 每元素字节（×N） | + 固定项 | N=2048 总占用 | ≤ 184KB ? |
|------|-----------------|---------|--------------|-----------|
| **fp32**（最紧） | IN 8·4 + OUT 6·4 + scratch 24 + mask 1 = **81 B** | **+8 KB Select tmp** | 81×2048 + 8192 = 162 + 8 = **170 KB** | ✅（余 14KB） |
| bf16/fp16 | IN 8·2 + OUT 6·2 + src 16 + scratch 24 + mask 1 = **69 B** | **+8 KB Select tmp** | 69×2048 + 8192 = 138 + 8 = **146 KB** | ✅（余 38KB） |

> **同步约束**：host tiling 的 `UB_FP32_SLOTS`（按 fp32 路径每元素 81B / 4B ≈ 21，取保守 24 含 headroom）
> 与 kernel 侧 buffer 布局**必须同步**（kernel 侧 `static_assert` 锁定，承接 apply_proximal_adagrad SUG-002）。
> 实际 `ubFactor` 由 `FloorAlign(min(2048, (ubSize − 8192)/(UB_FP32_SLOTS·4), blockFactor), 64)` 决定
> （**先扣 8KB Select tmp（MED-1），再按 256B=64 元素对齐（MED-2）**），运行时 ubSize 经 `GetCoreMemSize` 取，不硬编码。

**Workspace（MED-A 修订）**：本 ascend910b registry-invoke kernel 全程 UB 内计算，kernel 入口 `GM_ADDR workspace` 形参从未被 `Init`/`Process` 使用 ⇒ **user workspace（GM scratch）= 0**（tiling `GetWorkspaceSizes(1)[0] = USER_WORKSPACE_SIZE = 0U`，常量见 `op_host/apply_ftrl_tiling.cpp`）。原文「系统 16MB `SYS_WORKSPACE=16777216`」系 **mainline arch35/baseline 假设**，**不适用**本 UB-only 实现；系统保留 workspace（若有）由 runtime/框架自动追加，与 user workspace 请求是两个独立概念。

### 3.9 API 验证记录

> 检索底座：`retrieval-system/corpus`（语料根 = asc-devkit 官方 API 文档）。目标平台 = Atlas A2/A3
> (= ascend910b1 = npu_arch 2201 = ASCEND910B，arch-facts.json 确认支持 half/bfloat16_t/float)。
> **内部计算 dtype 恒为 fp32**，下表「dtype」列以 fp32 为准（bf16/fp16 仅在入口/出口 Cast）。

| API | 官方文档（corpus 相对路径） | A2/A3 平台 | fp32 dtype | 验证状态 | 备注 |
|-----|------------------------------|-----------|-----------|---------|------|
| `DataCopyPad` | `Memory数据搬运/DataCopyPad(ISASI).md` | ✅（产品表含 A2） | ✅（按 byte） | ✅ 已验证 | GM↔UB 两签名确认；非对齐尾块按精确 byte 写 |
| `Cast` | `类型转换/Cast.md` | ✅ | ✅ half↔float / bf16↔float | ✅ 已验证 | 升 `CAST_NONE`，降 `CAST_RINT`（A2 组合表确认 float→half/bf16 支持 CAST_RINT） |
| `Add` | `基础算术/Add.md` | ✅ | ✅（A2: int16/half/int32/float） | ✅ 已验证 | |
| `Sub` | `基础算术/Sub.md` | ✅ | ✅ | ✅ 已验证 | |
| `Mul` | `基础算术/Mul.md` | ✅ | ✅ | ✅ 已验证 | |
| `Muls` | `基础算术/Muls.md` | ✅ | ✅（A2: int16/half/int32/float） | ✅ 已验证 | tensor·scalar；承载 `*invLr_`、`*negLrPower_`、`*l1` |
| `Adds` | `基础算术/Adds.md` | ✅ | ✅ | ✅ 已验证 | 承载 `+twoL2_` |
| `Div` | `基础算术/Div.md` | ✅ | ✅（A2: half/float） | ✅ 已验证 | var 真值分支 `x_res/quadratic` |
| `Abs` | `基础算术/Abs.md` | ✅ | ✅（A2 含 float） | ✅ 已验证 | gate `\|linear_t\|` |
| `Ln` | `基础算术/Ln.md` | ✅（A2 不传 config 原型） | ✅（A2: half/float） | ✅ 已验证 | `_pow` 分解；`a>0` 奇点 → pad 1.0 |
| `Exp` | `基础算术/Exp.md` | ✅ | ✅（A2: half/float） | ✅ 已验证 | `_pow` 分解 |
| `CompareScalar`(`Compares`) | `比较与选择/Compares.md` | ✅（A2「保留参数」） | ✅ T=float / mask=uint8 | ✅ 已验证 | sign + gate；CMPMODE GT/LT；**`count` 须 256B 对齐**（`Compares.md`「count 个元素所占空间 256 字节对齐，未对齐部分不参与计算」，MED-2）→ §3.3/§3.8 |
| `Select` | `比较与选择/Select.md` | ✅（A2 模式 0/1/2） | ✅（A2 含 float） | ✅ 已验证 | sign 选择 + gate 选择；**模式1/2 需预留 8KB UB 框架临时区**（`Select.md`「模式1/2 预留 8KB」，MED-1）；selMask 每轮迭代消耗 256/sizeof(T) bit → count 256B 对齐 → 已计入 §3.8 预算 |
| `Duplicate` | `数据填充/Duplicate.md` | ✅ | ✅（A2: half/bf16/float） | ✅ 已验证 | bf16 标量借道 / pad 备用 |
| `Power`（替代） | `高阶API/数学计算/Power接口/Power.md` + `GetPowerMaxMinTmpSize.md` | ✅ | ✅ half/float/int32（**bf16✗**） | ⚠️ 有条件（未选用） | A2 默认 INTRINSIC=`exp(y·ln(x))`（与主路线等价）；需 tmp 预留，`PowerConfig` 仅 950；因 UB 预算确定性未选用 |
| `Sign`（替代） | `高阶API/数学计算/Sign接口/Sign.md` | ✅ | — | ⚠️ 有条件（未选用） | A2 支持但需**额外**框架 tmp（叠加在 gate 不可避免的 8KB Select tmp 之上）；改用 CompareScalar+Select 复用同一 Select tmp，UB 占用更省（MED-1） |

**验证检查清单**：
- [x] 已用通配符/检索列出 API 变体（含基础 API 与高阶 Power/Sign 变体）
- [x] 已确认 API 在目标架构 **DAV_2201 (Atlas A2/A3)** 上可用
- [x] 已确认 API 支持所需 dtype（内部 **fp32**；Cast 覆盖 bf16/fp16↔fp32）
- [x] 已确认参数签名与官方文档一致（DataCopyPad / Cast / Ln / Exp / CompareScalar / Select / Div 签名见 §3.6）
- [x] 已确认对齐/tmp 约束：DataCopyPad 按 byte；**Compare/CompareScalar/Select 的 count 须 256B 对齐（MED-2）**；
      **Select 模式1/2 需 8KB 框架 tmp（MED-1，已计入 §3.8 预算，fp32 最紧 170KB ≤ 184KB）**；Power/Sign 自带 tmp → 未选用
- [x] 幂运算不可直接走 bf16 Power → 已确定替代（内部 fp32 + `Exp(Ln)` 分解）

---

## 4. 性能优化策略

### 4.1 并行策略
- **多核**：元素总数按 `blockFactor` 均分到 `usedCoreNum`（运行时 `GetCoreNumAiv()`，ascend910b 典型 24 核，不写死）；
  `blockFactor` 向上对齐 `ubBlockSize` → 相邻核 GM 写回不重叠（逐元素独立，无跨核同步）。
- **UB chunk**：单核内按 `ubFactor`（≤2048）循环，控制 UB 占用。

### 4.2 流水线设计
- IN/OUT 队列 **depth=2 双缓冲**：MTE2(CopyIn) / V(Compute) / MTE3(CopyOut) 三级流水重叠（IO-bound 算子主要瓶颈为搬运带宽）。
- `/lr` 转 `*invLr_`、`2*l2` 预计算为 host-like fp32 标量（Init 一次），主循环内用 `Muls`/`Adds` 标量算子（省一个张量 Div + Duplicate）。
- `HAS_L1=0` 快路 / `l1Scalar_==0` 运行时快路：跳过 sign+gate（6+ 个 vector op），稀疏正则场景显著减指令。
- **性能目标**（软目标，REQUIREMENTS §7）：力争 ≤ 基线 0.6×；基线优先取 CANN 内建 ApplyFtrl（GE 下发），≥8 组 (shape,dtype) 上报 `custom_avg/baseline_avg`。

---

## 5. 风险评估

### 5.1 API 风险
- **Power/幂奇点（中→已缓解）**：选 `Exp(Muls(Ln(a),-lr_power))` 自分解（已验证 A2 fp32 支持）。`ln(a)` 对
  `a<=0` 产 `-Inf/NaN`：pad lanes 填正值(1.0) 规避；真实数据奇点（`accum_new=0 & lr_power>0`）由调用方规避，
  与 TF 原生一致（对应 spec `extreme_inputs`）。高阶 `Power` 作已验证替代。
- **bf16 标量 cast（中→已缓解）**：bisheng scalar 路径不支持 bf16 cast；标量经 LocalTensor + Vector `Cast` 借道（§3.5）。

### 5.2 精度风险
- bf16/fp16 中间溢出/精度损失 → 全程 fp32 内算，末尾 `CAST_RINT` 回原 dtype（对应 spec `accumulator_dtype=float32`）。
- 容差按 spec `numerical_tolerance.per_dtype`：fp32 rtol/atol 1.22e-4、fp16 9.77e-4、bf16 7.81e-3（社区 MERE/MARE 单标杆）。

### 5.3 资源风险
- UB 预算（低-中→已缓解）：8 路输入 + fp32 中间量 + **8KB Select 框架 tmp（MED-1）**；§3.8 预算 fp32 最紧路径
  **170KB ≤ 184KB**（含 8KB Select tmp），TILE=2048（256B 对齐），host/kernel 常量 static_assert 同步。
- **Compare/Select 256B 对齐（MED-2→已缓解）**：`ubFactor` 取 64 元素(256B)倍数 + 计算 count 按 256B 取整，
  scratch buffer 按 ubFactor 预留 ⇒ sign/gate 路径不越读未分配 UB（修正 apply_proximal_adagrad 同源隐患，详 §3.3/§3.8）。

### 5.4 应对措施
- 幂奇点：pad 正值 + 调用方前置条件（`accum>=0`、`lr!=0`）+ 文档化（与 TF 一致）。
- ABI：三输出原地写回严格对齐 mainline `sch.Init(..., var_out, accum, linear)` + REQUIREMENTS §4.2 签名。

---

## 6. 交付件清单

**必需**：`op_host/`（def + tiling + infershape）、`op_kernel/`（cpp + h + tiling_data.h + tiling_key.h）、`tests/`（ut + st）、`CMakeLists.txt`、`README.md`。

**配套（OpType 复用，复用 mainline）**：`op_graph/apply_ftrl_proto.h`（语义一致，互斥构建）。

**可选（派生）**：`op_api/`（aclnn 两段式封装，非 CANN 已部署）、`examples/`（test_aclnn / test_geir）。

**构建注册同步（MED-B 修订）**（OpType `ApplyFtrl`，开发阶段落地）：`def.cpp` 的 `AddConfig("ascend910b")` +
`ExtendCfgInfo("opFile.value","apply_ftrl")`；`CMakeLists.txt` 的 `COMPUTE_UNIT ascend910b` + 匹配 `TILING_DIR`（1:1）。

> 本 experimental 算子的 ascend910b kernel 二进制由 op **自身** `CMakeLists.txt` 的 `COMPUTE_UNIT ascend910b` 驱动 auto-gen
> （`bash build.sh --experimental --opkernel --soc=ascend910b --ops=apply_ftrl`，缺省 `op_host/config/ascend910b/apply_ftrl_binary.json`
> 自动生成），**不依赖也不修改**共享 `scripts/kernel/binary_config/ascendc_config.json`。该共享文件的 `ApplyFtrl` 条目为
> mainline `["ascend950"]`（arch35），向其追加 ascend910b 可能在 `ENABLE_EXPERIMENTAL=OFF` 的 mainline 构建中误触发为只有
> arch35 kernel 的 mainline 生成 ascend910b 二进制 → **可能破坏 mainline 构建**，故**保持不动**。
> （原 v1.0/v1.1 措辞「三处同步含 `ascendc_config.json`」系误把 mainline 黄金路径要求套到 experimental registry-invoke 路径，已更正。）

---

## 7. 迭代规划

| 迭代 | 目标 | 代码开发 | UT | ST |
|------|------|---------|----|----|
| 迭代一 | 骨架穿刺 | 单 tiling 策略 + 模板键骨架；穿刺 PAD_TAIL/HAS_L1 × fp16 | 核心路径 | L0（基础 shape + fp16） |
| 迭代二 | 整合 | 12 组合全 TilingKey 打通（单 dtype fp16 主验，预埋 fp32/bf16 分支） | Tiling 分支覆盖 | 多 shape（fp16） |
| 迭代三 | 全覆盖 | 全 dtype(fp16/fp32/bf16) + 边界(空Tensor/标量0-D/1-D) + 幂/除零奇点 | 全覆盖 | 全 dtype + 边界 + scalar 广播 |

> 详见 `PLAN.md`。Elementwise 单策略已裁剪：迭代一穿刺聚焦 **TilingKey 分支(PAD_TAIL on/off × HAS_L1 on/off) × 代表 dtype**，规模可控。

---

## 8. OpType 注册说明（复用 ApplyFtrl）

- **OpType 字节一致**：`ApplyFtrl`（PascalCase），与 mainline `optim/apply_ftrl` 完全一致 →
  `OP_ADD(ApplyFtrl)` / `REGISTER_TILING_DATA_CLASS` / `IMPL_OP_OPTILING(ApplyFtrl)` 全部用 `ApplyFtrl`。
  （MED-B：本 experimental 实现**不向**共享 `scripts/kernel/binary_config/ascendc_config.json` 注册——其 `ApplyFtrl` 条目为 mainline `["ascend950"]`，
  保持不动；ascend910b 二进制由 op 自身 `CMakeLists.txt` `COMPUTE_UNIT ascend910b` 驱动 auto-gen，详见 §6 修订。）
- **端口结构对齐 mainline def/proto**：8 输入（var/accum/linear/grad/lr/l1/l2/lr_power，dtype `{DT_BF16, DT_FLOAT16, DT_FLOAT}`，ND）
  + **1 声明输出 `var`**（dtype 同输入）+ 属性 `use_locking`(Bool, false)。`accum`/`linear` 经 input ref 原地写回（§3.4）。
- **互斥构建**：experimental 与 mainline 经 `ENABLE_EXPERIMENTAL` 互斥（`OP_CATEGORY_LIST` vs `experimental/`），
  构建期只编译其一，OpType 同名不冲突。
- **SoC 差异**：mainline 仅 `AddConfig("ascend950")`（arch35 atvoss DAG）；本实验仅 `AddConfig("ascend910b")`（DAV_2201 经典 intrinsic）。
  本任务**不改动** arch35 既有实现。
- **kernel 文件名**：入口 `__global__ apply_ftrl` = `snake_case(ApplyFtrl)`；`opFile.value="apply_ftrl"` 链接到 `op_kernel/apply_ftrl.cpp`。
- **infershape**：`var_out.shape = var.shape`（`IMPL_OP_INFERSHAPE(ApplyFtrl)`）；`InferDataType: var_out.dtype = var.dtype`。
  动态 shape/rank：def 置 `DynamicShapeSupportFlag(true)`/`DynamicRankSupportFlag(true)`/`DynamicCompileStaticFlag(true)`（承接 mainline）。
- **shape 一致性校验点（MED-3）**：var/accum/linear/grad 四张量 shape 必须完全一致，分层校验落点：
  1. **GE/registry-invoke 路径**：infershape (`InferShape4ApplyFtrl`) 取 `GetInputShape(0..3)`，逐一比对
     accum/linear/grad 的 DimNum 与逐维 size 是否等于 var；不一致 → `GRAPH_FAILED`（图编译期拦截，对应
     spec `boundary_conditions`「shape 不一致 → shape_mismatch」）。Tiling (`GetShapeInfo`，§3.3 步骤2) 作二次防御性校验。
  2. **派生 aclnn 第一段** (`aclnnApplyFtrlGetWorkspaceSize`)：CheckParams 阶段校验 var/accum/linear/grad shape 一致，
     不一致返回 `ACLNN_ERR_PARAM_INVALID (161002)`（dtype 不一致 / 标量非 0-D 或 1 元素同此码；见 aclnnApplyFtrl.md 返回值表）。
  3. dtype 一致性同步在上述两处校验（不在 {bf16,fp16,fp32} 或各输入 dtype 不一致 → 同样路径报错）。

---

## 9. spec.yaml 一致性映射

> 严格遵循「输入优先级与字段所有权」：spec-owned 字段以 `spec.yaml` 为唯一真值源，本设计仅承接、不重新解释。

| spec.yaml 字段 | spec 值 | DESIGN 承接位置 | 一致性 |
|---------------|---------|----------------|--------|
| `op.category` / `op.paradigms` | elementwise / `[Elementwise]` | §1.1 算子类别；§3.1 单一 tiling 策略 | ✅ |
| `op.platform_constraints.supported_chips` | `[Ascend910B]` | §1.1 目标芯片 Ascend910B / DAV_2201；§3.3 dtype 校验 | ✅ |
| `inputs`（8 个 + dtype_set） | var/accum/linear/grad/lr/l1/l2/lr_power，每个 `[bfloat16,float16,float32]` | §3.4 入口签名（8 输入，顺序一致）；§3.6 dtype | ✅ |
| `attributes.use_locking` | bool, default false | §8 端口结构（属性 use_locking，仅 false） | ✅ |
| `outputs`（var/accum/linear，aliasing inplace_with） | 3 输出，原地 | §3.4 三输出原地写回 ABI（var→var_out，accum/linear→input ref） | ✅ |
| `outputs[].shape_rule` | `var/accum/linear.shape = grad.shape` | §3.3 tiling（四张量 shape 一致）；§8 infershape `var_out.shape=var.shape` | ✅ |
| `outputs[].dtype_rule` | `*.dtype = grad.dtype` | §8 InferDataType `var_out.dtype=var.dtype`；§3.1 8 输入同 dtype | ✅ |
| `shape_constraints.global_constraints` | rank≤8；四张量 shape 等；lr/l1/l2/lr_power 标量广播 | §1.2；§3.3；§3.5 标量加载（1 元素） | ✅ |
| `shape_constraints.notes`（值域前置） | `accum>=0`、`lr!=0`；`a>0` 幂底数 | §5.1 风险/缓解；§3.8 pad 1.0；调用方保证（算子内不校验） | ✅ |
| `dtype_policy.supported_combinations` | 3 行（全 bf16 / 全 fp16 / 全 fp32），8 入 = 输出同 dtype | §1.1 支持类型；§3.1 dtype 模板键；§3.6 Cast | ✅ |
| `dtype_policy.accumulator_dtype` | float32 | §3.5/§3.7 全程 fp32 内算；§5.2 | ✅ |
| `broadcast.kind` | numpy（仅 scalar 广播） | §1.2 标量广播；§3.5 标量按 1 元素读取后 Muls/Adds 广播 | ✅ |
| `math_semantics.formula` | FTRL 逐元素公式 | §1.3 数学公式；§3.7 数据流 S1–S9（逐结点对应 arch35 DAG） | ✅ |
| `math_semantics.invariants.accum_out_nonneg` | accum 输出 ≥ 0 | §3.7 S1 `accum_new=accum+g²`（前置 accum≥0 ⇒ 非负） | ✅ |
| `numerical_tolerance.per_dtype` | fp16 9.77e-4 / bf16 7.81e-3 / fp32 1.22e-4 | §5.2 精度风险（直接引用，未重定义） | ✅ |
| `boundary_conditions`（5 条） | 0-D 标量 / 1-D 标量 / 空Tensor直通 / shape不一致报错 / dtype不一致报错 | §3.3（空Tensor 短路、dtype 校验、**shape 一致性校验 MED-3**）；§3.5（标量 0-D/1-D 均按 1 元素读）；§8（shape_mismatch/dtype 校验点：infershape+tiling+aclnn 161002）；§7/PLAN 边界用例 | ✅ |
| `extreme_inputs`（3 条） | NaN grad 传播 / accum_new=0&lr_power>0 产 NaN / lr=0 产 NaN | §5.1（幂/除零奇点，调用方规避，与 TF 一致）；§3.8 pad 仅护 UB 内非落盘 lanes | ✅ |
| `determinism` | required=true, accumulation_order=none, bitwise_reproducible=true | §1.2 逐元素独立无归约 → 天然确定性；§4.1 多核无跨核依赖 | ✅ |

**冲突检查**：REQUIREMENTS 与 spec-owned 字段**无冲突**。
- spec `outputs` 为 3（var/accum/linear），proto/def 声明 1 端口 `var` —— 经 1.2.5R 自审确认为**等价表达**（accum/linear
  经 input ref 原地写回），本设计 §3.4 如实承接，非重新解释。
- spec `op.platform_constraints.supported_chips=[Ascend910B]` 是 REQUIREMENTS §2「仅新增 ascend910b」的正确收敛子集
  （Atlas A2/A3 即 ascend910b 家族），arch35/ascend950 不在本任务范围。
- DAV 宏 / workspace / 性能基线 / 接口绑定为 v1 schema 暂缓字段，由 REQUIREMENTS + 本 DESIGN 承载，未写回 spec 顶层（符合字段所有权）。
