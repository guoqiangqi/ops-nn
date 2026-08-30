# lp_norm_update 设计文档

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人（gitId） |
| --- | --- | --- | --- |
| v1.0 | 基于完整旧链兼容的 `spec.yaml` 生成初始方案设计 | 2026-08-29 | raoliang_sac |

## 1. 概述

### 1.1 基本信息

| 项目 | 内容 |
| --- | --- |
| 算子名称 | `lp_norm_update`（GEIR：`LpNormUpdate`） |
| 算子类别 | Elementwise |
| 范式 | Elementwise、DynamicShape、NumericalStable |
| 条件范式路由 | 无 |
| 支持数据类型 | `float16 -> float16`、`float32 -> float32`、`bfloat16 -> bfloat16` |
| 目标芯片 | Ascend950PR、Ascend950DT |
| 目标架构 | DAV_3510 / arch35 |
| 编程框架 | AscendC |
| 生命周期 | deprecated；用于补齐旧 `LpNormReduce -> LpNormUpdate` 链 |

架构来源标签：`[RegBase-native]`表示来自DAV_3510/arch35真实实现或平台API，`[compat]`表示只用于恢复旧ABI/历史语义的证据，`[general]`表示与架构无关的通用约束。“旧图兼容”仅指GEIR ABI和数学语义兼容，不表示复用旧架构实现。

### 1.2 算子功能

`LpNormUpdate` 是旧 Lp 范数拆分链的后半段：对 Reduce 中间量逐元素执行与整数 `p` 对应的根运算，再以有效 `epsilon` 做下限钳位。输入输出 shape 和 dtype 完全相同，无广播。该兼容实现只提供 GE 图通路，不新增同名 aclnn。

### 1.3 数学公式

令 \(b=\max(x,0)\)。对 FP16，\(0<\epsilon\le10^{-7}\) 时令 \(\epsilon_{eff}=10^{-7}\)，\(\epsilon=0\) 保持 0；对 FP32/BF16，\(\epsilon_{eff}=\epsilon\)。根步骤为：

\[
r=\begin{cases}
x, & p\in\{0,1,2147483647,-2147483648\} \\
\sqrt{b}, & p=2 \\
b^{1/p}, & p\ge3,\ p\ne2147483647.
\end{cases}
\qquad y=\max(r,\epsilon_{eff}).
\]

除`INT32_MIN`负无穷哨兵外，有限负`p`非法；`INT32_MAX`是正无穷哨兵，`2147483648`及更大的非负int64仍走有限阶通用根路径。`epsilon < 0`非法。

### 1.4 spec.yaml 一致性映射

| spec 字段 | 设计承接位置 | 状态 | 说明 |
| --- | --- | --- | --- |
| `op.paradigm_groups` | §1.1、§3.1 | 已承接 | spec 未声明组合组；按单输入 elementwise 实现 |
| `reduction` | §1.2 | 已承接 | 本算子无 reduction 字段，不做归约 |
| `dtype_policy.supported_combinations` | §1.1、§3.2、§3.5 | 已承接 | 三种输入输出同 dtype，根计算统一 FP32 |
| `outputs[].shape_rule` / `broadcast` | §2.3、§3.4、§3.5 | 已承接 | `y.shape=x.shape`，无广播 |
| `math_semantics.formula` / `reference_oracle` | §1.3、§3.5、§5.2 | 已承接 | 三个模板与公式一致；golden 由 torch 基础算子拼接 |
| `boundary_conditions` / `extreme_inputs` | §3.4、§3.5、§5.4 | 已承接 | 覆盖标量、空 Tensor、p/epsilon 边界和低精度极值 |
| `numerical_tolerance.per_dtype` | §5.2 | 已承接 | 按三种 dtype 的 mixed tolerance 验收 |
| `determinism` | §4.1、§5.2 | 已承接 | 纯 elementwise，每个输出只依赖对应输入 |

## 2. 架构设计

### 2.1 逻辑视图

| 层次 | 职责 | 核心文件 |
| --- | --- | --- |
| `op_api` | 不交付；需求明确为 GEIR-only，`ACLNNTYPE=aclnn_exclude`，不新增 aclnn L2/L0 | — |
| `op_graph` | 注册旧 `LpNormUpdate` IR，并推导输出 dtype | `op_graph/lp_norm_update_proto.h`、`op_graph/lp_norm_update_graph_infer.cpp` |
| `op_host` | 注册三种 dtype，推导同 shape；按 int64 校验属性、计算 `epsilon_eff`/`1/p`、切核切 UB 和 Power 临时区 | `op_host/lp_norm_update_def.cpp`、`op_host/lp_norm_update_infershape.cpp`、`op_host/arch35/lp_norm_update_tiling_arch35.cpp` |
| `op_kernel` | TPipe/TQue 单输入 elementwise kernel，按 identity/sqrt/power 三模板计算 | `op_kernel/lp_norm_update.cpp`、`op_kernel/arch35/lp_norm_update.h` |

接口严格为一个输入 `x`、一个输出 `y`，属性依次为 `p:Int`、`epsilon:Float`。构建使用 `aclnn_exclude`；历史目录中若存在 aclnn 名称的测试资产，应迁移为 GEIR/TTK 验证，不形成公开 aclnn 承诺。

### 2.2 开发视图

```text
norm/lp_norm_update/
├── CMakeLists.txt
├── README.md
├── docs/
│   ├── REQUIREMENTS.md
│   ├── spec.yaml
│   ├── DESIGN.md
│   ├── PLAN.md
│   └── TEST.md
├── op_graph/
│   ├── lp_norm_update_proto.h
│   └── lp_norm_update_graph_infer.cpp
├── op_host/
│   ├── lp_norm_update_def.cpp
│   ├── lp_norm_update_infershape.cpp
│   └── arch35/lp_norm_update_tiling_arch35.cpp
├── op_kernel/
│   ├── lp_norm_update.cpp
│   └── arch35/
│       ├── lp_norm_update.h
│       ├── lp_norm_update_tiling_data.h
│       └── lp_norm_update_tiling_key.h
└── tests/
    ├── ut/op_host/
    └── ttk/
```

### 2.3 运行视图

1. GE 创建 `LpNormUpdate`，Host 直接复制输入 shape 并透传 dtype。
2. Tiling 读取逻辑 rank、元素数、dtype、`p:int64` 和 `epsilon`，完成合法性校验，选择 identity/sqrt/power 模板并计算核间、UB 切分。
3. 每个 AIV core 按连续区间从 GM `x` 搬入 UB；FP16/BF16 Cast 到 FP32。
4. identity 执行 `max(x, epsilon_eff)`；sqrt/power 先把输入下限钳到 0，再执行根运算和 epsilon 钳位。
5. 结果 Cast 回输入 dtype并写入同位置 GM `y`。空 Tensor 选择无 Power 临时区的安全空路径，Kernel 不执行计算。

### 2.4 用户视图

用户只能通过 GE 图模式创建旧 `LpNormUpdate` 节点，并通常将其连接在旧 `LpNormReduce` 后。新图应迁移到 `LpNormUpdateV2`；本设计不承诺也不创建 `aclnnLpNormUpdate`。

## 3. 实现方案

### 3.1 技术路径决策

`[RegBase-native]`采用MemBase elementwise路径：TPipe/TQue管理GM↔UB搬运，FP16/BF16统一升FP32，使用Ascend C `Maxs`、`Sqrt`和高精度`Power`。纯逐元素运算不需要ReduceSch、L1或SIMT；三个编译期TilingKey消除运行期数学分支。`[compat]` Host的`p`分支按`int64_t`精确判断，只有通用根路径把`1/p`表示为FP32标量。

### 3.2 模板划分总览

| 模板 ID | 触发条件 | dtype 覆盖 | shape/layout 覆盖 | 存在原因 |
| --- | --- | --- | --- | --- |
| 0 / `IDENTITY` | `p` 为 0、1、INT32_MAX 或 INT32_MIN；空 Tensor也强制选此安全模板 | FP16/FP32/BF16 | rank 0~8、ND、动态 shape | 无根运算且无 Power 临时区 |
| 1 / `SQRT` | `p == 2` 且非空 | FP16/FP32/BF16 | 同上 | `Sqrt` 比通用 Power 更准更快 |
| 2 / `POWER` | 其他有限 `p >= 3` 且非空 | FP16/FP32/BF16 | 同上 | 执行 `x^(1/p)` |

有限负 `p` 和负 `epsilon` 在 Host 阶段拒绝，不生成模板实例。

### 3.3 TilingData 结构体

```cpp
struct LpNormUpdateTilingData {
    int64_t totalNum;
    int64_t blockFactor;
    int64_t ubFactor;
    float epsEff;
    float invP;
    uint32_t powerTmpBufferSize;
};
```

`totalNum/blockFactor/ubFactor` 控制核间和 UB 循环；`epsEff` 是 dtype 规则处理后的下限；`invP` 只供 POWER 使用；`powerTmpBufferSize` 来自官方 Power tiling API。`p` 不需要下发，因为精确分支已经由 TilingKey 固化。

### 3.4 Host 侧 Tiling 方案

1. 校验输入输出storage shape逐维完全相同、均为ND、逻辑rank 0~8，dtype为FLOAT16、FLOAT或BFLOAT16。标量物理化为一个元素，空Tensor保留元素数0；逐维计算元素数并检查负维和int64乘积溢出。
2. 通过 `GetInt` 或 `GetAttrPointer<int64_t>` 读取完整 `p`。精确识别 `INT32_MAX/MIN`；除 `INT32_MIN` 外任何负值均返回属性值错误。`p=0` 保留历史 identity 路径。
3. 校验 `epsilon >= 0`。FP16 按 `epsilon==0 ? 0 : max(epsilon,1e-7)` 计算；FP32/BF16 原值使用。
4. 非空时按 §3.2 选模板。POWER 计算 `invP=1.0f/static_cast<float>(p)`，其数值误差按输出 dtype 容差验收；模板判断本身不得经过 float。调用 `GetPowerTmpBufferFactorSize` 获取每元素和固定临时区。
5. 空 Tensor 在完成所有属性校验后强制选择 IDENTITY，写入 `totalNum=0`、`blockFactor=0` 和一个满足 256B 对齐的非零 `ubFactor`，避免初始化零字节 UB 或 Power 临时区。
6. 非空核间按至少16KB输入工作量估算使用核数，每核连续元素数按dtype向上对齐到256B；若尾核小于主核一半，则减少核数并重新切分。UB tile同样按256B对齐，从平台`ubSize`扣除8KB headroom和Power fixed tmp后求最大值。
7. `ASCENDC_TPL_SEL_PARAM` 下发 TilingKey；workspace 为 0，不新增 GM workspace。

### 3.5 Kernel 侧计算方案

每个 core 的 `Init` 绑定连续 GM 区间，按 `ubFactor` 初始化单 buffer 输入/输出队列及所需 TBuf。`Process` 对 tile 循环执行 `CopyIn -> Compute -> CopyOut`，尾 tile 使用真实 `currentNum` 和 `DataCopyPad`。

- FP16/BF16：`Cast<T,float>(CAST_NONE) -> 模板计算 -> Cast<float,T>(CAST_ROUND)`。
- FP32：直接在 FP32 LocalTensor 上计算。
- IDENTITY：`Maxs(y, x, epsEff)`；注意不预先把负输入钳到 0，严格承接公式中的 `r=x`。
- SQRT：`Maxs(tmp, x, 0) -> Sqrt(tmp) -> Maxs(y,tmp,epsEff)`。
- POWER：`Maxs(tmp,x,0) -> Power(y,tmp,invP,sharedTmp) -> Maxs(y,y,epsEff)`；Power 输入输出不别名。
- rank-0 作为一个元素执行；空 Tensor 的 `blockLength_` 为 0，`Process` 立即返回；无广播。

### 3.6 API 映射

| 计算步骤 | Ascend C API | 参数签名 | 平台验证 | dtype 支持 | 约束说明 | 替代方案 |
| --- | --- | --- | --- | --- | --- | --- |
| GM↔UB 搬运 | `DataCopyPad` | `DataCopyPad(local, global, DataCopyExtParams, pad)` / 反向重载 | 官方最佳实践和仓内实现已核对；CANN 9.2.0 Ascend 950 三 dtype 整编通过 | 三种 dtype | 非对齐尾块必须使用 Pad 路径 | 对齐 case `DataCopy`，本实现统一不选 |
| 低精度转换 | `Cast` | `Cast<float,T>(...,CAST_NONE,count)`；`Cast<T,float>(...,CAST_ROUND,count)` | 官方精度转换文档已核对；CANN 9.2.0 Ascend 950 三 dtype 整编通过 | FP16/BF16 | 低转高无损，高转低明确舍入 | 低精度直接根运算（不选） |
| 下限钳位 | `Maxs` | `Maxs(dst,src,scalar,count)` | API 白名单与仓内实现已核对；CANN 9.2.0 Ascend 950 三 dtype 整编通过 | FP32 | 标量 helper，避免 Duplicate + Max | `Duplicate + Max`（额外 buffer） |
| 平方根 | `Sqrt` | `Sqrt(dst,src,count)` | CANN API 与现有 kernel 已核对；CANN 9.2.0 Ascend 950 三 dtype 整编通过 | FP32 | 先夹紧非负；允许就地 | `Power(0.5)`（不选） |
| 通用根 | `Power<float,false,config>` | `(dst,src,invP,sharedTmp,count)` | `adv_api/math/power.h`/`power_tiling.h` 已核对；CANN 9.2.0 Ascend 950 三 dtype 整编通过 | FP32 | dst/src 不别名；临时区由 Host API 计算 | Log/Exp 组合（精度和复杂度更高） |
| 队列同步 | `TQue::EnQue/DeQue/FreeTensor` | 标准单 buffer pipeline | 官方 buffer 最佳实践已核对 | 三种 dtype | depth=1，`InitBuffer(...,1,...)` | 手工 event（不需要） |

### 3.7 API 验证记录

| API 名称 | 官方文档路径或来源 | 通配符搜索结果 | 验证状态 | 备注 |
| --- | --- | --- | --- | --- |
| `DataCopyPad` | `[RegBase-native]` Ascend C API最佳实践`api-datacopy.md`；仓内arch35 kernels | 当前源码多处命中 | 已验证 | 覆盖任意尾字节数 |
| `Cast` | Ascend C API 最佳实践 `api-precision.md` | FP16/BF16↔FP32 参考均命中 | 已验证 | BF16 模板参数需整编关闭 |
| `Maxs` / `Sqrt` | CANN basic API；现有 `lp_norm_update_v2`/本算子路径 | 签名命中 | 源码与 CANN 9.2.0 Ascend 950 整编均已验证 | 计算 dtype 为 FP32 |
| `Power` / `GetPowerTmpBufferFactorSize` | CANN `adv_api/math/power.h`、`power_tiling.h` | Host/Kernel 配对调用命中 | 源码与 CANN 9.2.0 Ascend 950 整编均已验证 | 使用 DOUBLE_FLOAT_TECH |
| `TQue` / `TBuf` | Ascend C buffer 最佳实践 | 单 buffer 标准范式命中 | 已验证 | 无显式 event |

### 3.8 数据流设计

```text
GM x
  -> DataCopyPad -> UB x<T>
  -> (FP16/BF16) Cast to FP32
  -> IDENTITY: Maxs(eps)
     SQRT: Maxs(0) -> Sqrt -> Maxs(eps)
     POWER: Maxs(0) -> Power(sharedTmp) -> Maxs(eps)
  -> (FP16/BF16) Cast back
  -> DataCopyPad -> GM y
```

### 3.9 内存管理

- GM：输入 `x`、输出 `y`；workspace 为 0。
- UB 队列：单 buffer `inputQueueX` 和 `outputQueueY`。
- 低精度路径：IDENTITY使用输入转换、输出两个FP32 TBuf；SQRT/POWER额外使用根运算临时TBuf。
- FP32：IDENTITY 无额外普通 TBuf；SQRT/POWER 使用一个 FP32 TBuf。
- POWER：额外 `sharedTmpBuf`，大小由 tiling API 返回。
- L1：不使用。同步由 EnQue/DeQue 表达。

每元素基础预算：低精度IDENTITY为`2*T(2B)+2*FP32(4B)=12B`，低精度SQRT/POWER为16B；FP32 IDENTITY为8B，FP32 SQRT/POWER为12B。POWER再加`liveNodeCount*4B`每元素和`extraBuffer`固定字节；总预算预留8KB headroom。tile对齐粒度为`256/sizeof(T)`个元素。

### 3.10 UB 容量验证

| 平台 | 可用 UB | Buffer 总和公式 | 验证结论 |
| --- | --- | --- | --- |
| DAV_3510 / Ascend950PR、Ascend950DT | 248 KB（运行时以平台查询值为准） | `tile*baseBytesPerElem + tile*powerLiveNodes*4 + powerExtra + 8KB <= ubSize` | Host 反解 `ubFactor` 并要求大于 0；三 dtype/三模板最终以整编和最大 tile TTK 验证 |

## 4. 性能优化

### 4.1 并行策略

输入按连续元素切给AIV core，每核factor按dtype对齐到256B，并在出现极小尾核时减少核数重新均衡；UB tile对齐256B。三个TilingKey均为纯elementwise，无跨核依赖。

### 4.2 流水线设计

采用单 buffer 的 `CopyIn -> Compute -> CopyOut` 队列流水，避免 Power 较大临时区与 double buffer 叠加导致 tile 过小。EnQue/DeQue 提供阶段同步，不引入显式 flag。低精度只在 tile 内升 FP32并回写，不物化 GM 临时张量。

### 4.3 性能目标与基线

以 release binary 的 NPU 设备耗时和 A100 编译模式设备耗时为正式基线，按 `fold(G/N, 1.444)` 统计，验收门槛为平均值不低于 1.2、最小值不低于 0.1。200 条正式性能用例覆盖 identity、sqrt、power、三种 dtype、尾块和多核，folded G/N 平均值为 5.472、中位数为 5.732、最小值为 0.993、最大值为 15.726，全部通过。100 条 GEIR 静态/动态通路用例的 folded G/N 平均值为 3.773、最小值为 0.780，通路性能门槛通过。

## 5. 风险评估

### 5.1 API 风险

- BF16 Cast/queue/binary 实例必须随 OpDef 一起生成并整编验证。
- Power 的 Host 临时区公式和 Kernel config 必须成对，且 src/dst 不能别名。
- 空 Tensor 若保留 POWER TilingKey 或零字节 InitBuffer 会造成无意义资源初始化，必须强制安全 IDENTITY 空路径。
- 属性读取若继续使用 `int` 或先转 float，会混淆 sentinel 与相邻有限大整数。

### 5.2 精度风险

- 根计算统一 FP32；FP16/BF16 只在输入和输出边界 Cast。
- 一般阶的 `1/p` 以 FP32 表示，按 spec 明确的输出容差验收；分支判断和合法性校验始终使用 int64 原值。
- FP16 的极小非零 epsilon 提升到 `1e-7`，0 必须保持 0；BF16 不得误套 FP16 规则。
- mixed tolerance、matched ratio 0.99：FP16 `rtol=atol=1.953125e-3`；FP32 `rtol=9.765625e-4, atol=1.52587890625e-5`；BF16 `rtol=atol=1.5625e-2`。
- 纯 elementwise 无归约顺序差异，要求 bitwise reproducible；最终低精度舍入由固定 Cast 模式决定。

### 5.3 性能风险

FP16/BF16每tile多两次Cast；IDENTITY使用两个FP32 buffer，SQRT/POWER使用三个，POWER还使用shared tmp，可能降低`ubFactor`。小Tensor受launch开销主导；空Tensor应避免Power初始化；rank只影响Host，不影响逐元素kernel。

### 5.4 应对措施

1. 对三 dtype × 三 TilingKey 整编，并检查 BF16 二进制是否生成。
2. 覆盖 `p=0/1/2/3/INT32_MAX/INT32_MIN/2147483648/INT64_MAX` 和有限负值。
3. 覆盖 epsilon 为 0、`1e-12`、`1e-7`、大于 `1e-7`、负值，分别验证 FP16 与 BF16。
4. 覆盖 rank-0、空 Tensor、rank=8、尾块、单核/多核和大 shape。
5. 用 torch `clamp_min/sqrt/pow/maximum` 组合 golden 验证三 dtype，再运行完整旧链用例。

## 6. 交付件清单

- `op_api/`：不交付，GEIR-only，`aclnn_exclude`。
- `op_host/`：OpDef、infer shape/dtype、arch35 tiling。
- `op_kernel/`：三模板 kernel、TilingData/TilingKey。
- `op_graph/`：旧 IR 原型与 dtype 推导。
- `tests/ut/`：infer shape、属性、tiling、空 Tensor 和 dtype 分支 UT。
- `tests/ttk/`：FP16/FP32/BF16 的功能、边界、精度、泛化及完整链用例。
- `CMakeLists.txt`、`README.md`。
- `docs/REQUIREMENTS.md`、`docs/spec.yaml`、`docs/DESIGN.md`、`docs/PLAN.md`、`docs/TEST.md`。

## 7. 迭代规划

| 迭代 | 目标 | 代码开发 | UT 开发 | ST 用例 |
| --- | --- | --- | --- | --- |
| 迭代一 | 完整旧链后半段全功能复核 | int64 属性分支、p=0、有限负拒绝、BF16、空 Tensor安全路径 | Host/Tiling/Kernel 分支全覆盖 | L0+L1：三 dtype、三模板、epsilon/rank/empty 边界及 Reduce→Update 链 |

验收按“规格、实现、验证、交付”四道闸执行：spec/design 校验通过；三 dtype × 三模板整编通过；UT/TTK/完整旧链通过；最后完成 CI、代码终检和转测材料。任一环节失败均在本迭代内修正，不缩减已经确认的兼容规格。

迭代完成标志：`docs/TEST.md` 中记录可复现的命令、环境、用例数和结果，且需求、spec、设计、代码、测试五方语义一致。

## 8. Design Contract

> 以下约束是本次兼容开发的强制边界。

| 约束类别 | DESIGN.md 来源 | 强制约束 |
| --- | --- | --- |
| Programming Model | §3.1 | MemBase TPipe/TQue，identity/sqrt/power 三个编译期模板 |
| Compute Chain | §3.5、§3.6 | 根运算后统一 epsilon 钳位；p=0/1/±∞ identity |
| API Constraints | §3.6、§3.7 | Host 分支按 int64；Power src/dst 不别名；非对齐搬运用 DataCopyPad |
| Precision Strategy | §4.2、§5.2 | FP16/BF16 升 FP32；BF16 不应用 FP16 epsilon floor |
| Memory Strategy | §3.9、§3.10 | 单 buffer；Power tmp 由配套 tiling API 精确计算；空路径不初始化 Power tmp |
