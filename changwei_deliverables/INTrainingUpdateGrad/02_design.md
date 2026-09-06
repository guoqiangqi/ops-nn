# INTrainingUpdateGrad arch35 设计文档

> 交付件 02 —— 仅 A5(arch35 / Ascend950 / DAV_3510 / regbase)。承接
> `01_requirement.md`(支持面基线)与 `00_spec.md`(实现级调研)。A2(canndev TBE-DSL)只作数学真值,不改任何 A2 代码/仓文件。
> 结论先行:**新写 arch35-only 单算子**,GE-only 无 aclnn,原型与 A2 完全一致(4 输入 / 2 输出 / 无属性,eps=1e-6 常量),**只发布 NDC1HWC0 fp16/fp32 两个 config**(对齐 A2 已发布二进制)。

---

## 1. 范式与模板选型

- 范式:**regbase**(AscendC Reg/VF microAPI + `__VEC_SCOPE__`)。
  - 选它的理由:A2 是 **TBE-DSL(auto-schedule)**,无手写 C 内核可 line-port(见 00_spec §0),arch35 从零重写;本算子是纯**空间归约**(reduce over spatial,fp32 累加),归约表达用 Reg VF 最直接;SIMT/membase 均不适用(无 gather/scatter/不规则控制流)。
- 参照模板(三处,各取一部分,**均不照抄 A2 arch22/TIK**):
  1. **结构骨架** = `norm/instance_norm/`(同族、GE-only `aclnn_exclude`、对空间维 per-(N,C) 归约、已完整 arch35 化)。复用:`TilingBaseClass` 派生的多 TilingKey 分发骨架、`GetShapeAttrsInfo` 里 format→(a1,a0,r) 的维度归并、`ReduceEmpty` 空归约模板、`*_apt.cpp` 的 `TILING_KEY_IS` 分发范式(本算子改用现代入口命名,见 §7)、`CalculateRstd` 的 Newton-Raphson `rsqrt` 微内核。
     - **差异**:instance_norm 是**前向**(自己算 mean/variance,含 y 输出、welford 变体、bf16、5 种 format);本算子是**反向第一阶段**,mean/variance 是**输入**(不算),**无 y、无 welford、无 bf16**,只有两个求和输出,format 只有 NDC1HWC0。故裁掉 welford/AR-innermost/多 format 分支,只保留"ARA 式(kept 内层 + reduce 中层)+ reduce_empty"。
  2. **归约表达** = `norm/group_norm_grad/op_kernel/arch35/group_norm_grad_common.h::VFComputeDbetaDs`,它算的就是 `dbeta=ΣreduceSum(dy)`、`dgamma=ΣreduceSum(dy·x̂)`,与 `res_beta/res_gamma` **逐字对应**(fp32 累加、`MulDstAdd` 融合乘加、末尾 `ReduceSum`)。只取此表达,**不取** group_norm_grad 的两阶段/workspace/对 N 归约机制(本算子不对 N 归约)。
  3. **arch35-only 交付结构 + 现代命名约定** = `loss/mse_loss_grad/`:入口 `op_kernel/<op>.cpp`(非 `_apt`)+ `op_kernel/CMakeLists.txt` 用 `add_kernel_sources(COMPUTE_UNITS ascend950)`、tiling 落 `op_host/arch35/`、def 用**单 `AddConfig("ascend950")` 且不写 `opFile.value`**、`op_host/CMakeLists.txt` 用 `add_modules_sources(... ACLNNTYPE aclnn_exclude TILING_DIR arch35 DISABLE_IN_OPP TRUE)`。
- 声明:**不照抄 A2**。A2 DSL 仅提供 §2 数学语义;A2 在独立仓 canndev,无共享单内核需保护,红线 `arch35-must-not-touch-a2-functionality` 在此不触发(00_spec §6)。

---

## 2. 算法到 arch35 的映射(方案总述)

### 2.1 数学语义(golden,eps=1e-6 常量)

```
x_norm    = (x - mean) * rstd,  rstd = rsqrt(variance + 1e-6)   # mean/variance 沿空间广播
res_gamma = Σ_spatial( dy · x_norm )    # keepdims,空间维->1
res_beta  = Σ_spatial( dy )             # keepdims,空间维->1
```

`dy/x` 若 fp16 先 cast fp32,**中间与累加全程 fp32**,输出 fp32。**不对 N 归约**(那是下游 `INTrainingUpdateGradGammaBeta`)。

### 2.2 NDC1HWC0 6D 布局与归约轴

存储 6D:`(N, D, C1, H, W, C0)`,C0=16(fp16→32B/行,fp32→64B/行,**每个 C0 行天然 32B 对齐**)。行主序偏移:

```
off(n,d,c1,h,w,c0) = ((((n*D + d)*C1 + c1)*H + h)*W + w)*C0 + c0
```

- **归约轴 = [1,3,4]**(D,H,W);**保留轴 = 0,2,5**(N,C1,C0)。
- 输出 `res_gamma/res_beta` 形状 `(N,1,C1,1,1,C0)`,空间维=1 → 存储塌缩为 **N·C1·C0 连续**,`(n,c1,c0)` 偏移 `= (n*C1 + c1)*C0 + c0`。
- `variance/mean` 同 layout、空间维=1 → 同样 **N·C1·C0 连续**,每个输出通道组 `(n,c1)` 携带一条 **C0=16 的 mean/variance 向量**。

**归约类别 = ARA**(A=kept 外层 `N×C1`,R=reduce 中层 `D×H×W`,A=kept 内层 `C0`),等价于 instance_norm 的 **NHWC/NDHWC** 路径(那里 a0=C 为最内 kept、r=空间在中间)。差异见 §2.4 的 D 错位。

### 2.3 核间切分:按 N×C1 通道组

- **切分单元 = 一个输出通道组 `(n, c1)`**(共 `N·C1` 个,每个产出一条 C0=16 的 `res_gamma`、一条 C0=16 的 `res_beta`)。
- 均分到 AIV:`perCoreGroups = ceil(N·C1 / blockDim)`,`usedCoreNum = ceil(N·C1 / perCoreGroups)`(同 instance_norm 的 `numN*cOuter` 均分)。每组只被一个核处理 → **天然确定性**,无跨核规约、无 atomic。
- 一个核内可一次装载 `cInner` 个通道组(UB 反推,见 §4)以摊薄固定开销。

### 2.4 单通道组的归约:D 错位 + C0 内层折叠

对固定 `(n, c1)`,要归约的 `D×H×W` 元素在内存中**不连续**:同一 `c1` 的 D 个切片被 C1 隔开。

- 固定 `(n, d, c1)`:`(H·W, C0)` 是一段**连续** `H·W·C0` 元素(= `H·W` 行 × `C0` 列)。
- 不同 d 之间跨距 `= C1·H·W·C0`。

搬运方案(二选一,推荐 A):
- **A. 带 stride 的 DataCopyPad 一次聚合**:`blockCount=D`、`blockLen=H·W·C0`(元素)、`srcStride=(C1-1)·H·W·C0`,把该 `c1` 的 D 个切片聚到 UB 连续区,得到 `(D·H·W, C0)` 规则块;因 C0 行天然 32B 对齐,`blockLen` 恒为 32B 整数倍,无需 rightPadding。
- **B. 外层 d 循环**:逐 d 搬 `(H·W, C0)` 块并累加进 C0 累加器(UB 更省,大 D 时用)。

**归约计算(kept C0 折叠)**:目标是"保留 C0=16 列、对所有行求和"。为提高 VL 利用率(VL_FP32=64,而 C0=16),按 **VL 宽整载 + 寄存器内 C0 折叠**:
- 对连续的 `(rows, C0)` 块按 VL=64 元素整载(fp32 一次 4 行、fp16 unpack 后一次 4 行),用 `Add`(fp32)把每个 VL 内的 `VL/C0` 个 16 段折叠到一条 16 宽累加寄存器(`MaskMergeMode::MERGING` 累加,参照 `VFComputeDbetaDs`);行数尾段用 `UpdateMask` 收口。
- 两条累加寄存器:`accBeta[16] += dy`;`accGamma[16] += dy · x_norm`,其中 `x_norm = (x - mean)·rstd`(mean、rstd 为该组的 16 宽常量向量,逐元素广播)。**逐元素归一化后再乘 dy 再累加**(不用 `rstd·(Σdy·x − mean·Σdy)` 的因式化形式,避免大和相减的抵消误差,精度对齐 DSL golden)。
- rstd 由 `variance`(输入,16 宽)在组入口算一次:`rstd = rsqrt(variance + 1e-6)`,Newton-Raphson,直接复用 instance_norm `CalculateRstd`(含 `var==+inf→rstd=0`、`var==0→rstd=+inf` 的 IEEE 守卫)。
- 组结束:`accGamma`、`accBeta` 各 16 元素 `DataCopyPad` 写回 `res_gamma/res_beta` 的 `(n,c1)` 段(连续 16 元素)。

> 关键难点 = **D 错位聚合**(方案 A/B)与 **C0=16 的 VL 折叠**;其余是标准 fp32 归约。相较 instance_norm ARA,多了"D 跨 C1 的 strided 聚合",少了"welford/求 mean/求 variance"。

---

## 3. 调度结构与 TilingKey

入口 `op_kernel/in_training_update_grad.cpp` 按 TilingKey 分发(模板参数 `DTYPE_DY` 由 config 二进制决定 fp16/fp32,不进 key):

| TilingKey | 模板类 / 文件 | 适用条件 |
|---|---|---|
| 50000 | `InTrainingUpdateGradReduceEmpty` / `arch35/in_training_update_grad_reduce_empty.h` | 空归约:`R = D·H·W == 0`(dy/x 某空间维为 0);两输出仍写(§6.x) |
| 100000 | `InTrainingUpdateGradFullLoad` / `arch35/in_training_update_grad_full_load.h` | 常规:单通道组的空间 `R·C0` 可整载 UB(方案 A) |
| 200000 | `InTrainingUpdateGradStream` / `arch35/in_training_update_grad_stream.h` | 大空间:`R·C0` 超 UB,分块流式累加(方案 B,C0 累加器常驻) |

- 选择判据(host `IsCapable()`,按优先级从高到低):
  - `ReduceEmpty`:`R==0`(优先级最高常量,如 5000)。
  - `FullLoad`:`cInner≥1` 且 `R ≤ R_MAX`(整载可行);优先级次高。
  - `Stream`:兜底,`FullLoad` 不满足时。
- **dtype×mode 视角**:mode 由 key 选(3 种),dtype 由 `DTYPE_DY` 模板选(2 种);二者叉乘 = 每个 (mode,dtype) 编译为独立 kernel 分支。config 只发 fp16/fp32,故实际二进制覆盖 3×2。这与 instance_norm 一致(其 key 也只编码 mode,dtype 走 `DTYPE_X`)。
- key 取值沿用 instance_norm 的"万位分档"(50000/100000/200000),便于与既有 UT 框架对齐。

---

## 4. Tiling 设计

- host tiling 放 **`op_host/arch35/in_training_update_grad_tiling_arch35.{h,cpp}`**;`CMakeLists.txt` 设 `SUPPORT_TILING_DIR = "arch35"`。
- **维度获取**(`GetShapeAttrsInfo`):storage format 必须 `FORMAT_NDC1HWC0` 且 `rank==6`,否则报错(不做 NC1HWC0/NCHW 兜底,对齐 §6)。从 6D storage shape 取 `N,D,C1,H,W,C0`(C0 读 dim5,不硬编码 16),`R = D*H*W`,`groupNum = N*C1`。校验:`dy/x` 同 dtype∈{fp16,fp32};`variance/mean/res_gamma/res_beta` = fp32;`variance/mean` 形状 = 两输出 = `(N,1,C1,1,1,C0)`(空间维=1)。无属性(eps 常量 1e-6 写进 TilingData)。
- **核间**:`perCoreGroups = ceil(groupNum / blockDim)`;`usedCoreNum = ceil(groupNum / perCoreGroups)`;`SetBlockDim(usedCoreNum)`。
- **核内 / UB 反推**(FullLoad):一个通道组常驻 buffer =
  - `dy` 块:`R*C0*sizeof(T_DY)`(整载,double-buffer);
  - `x` 块:`R*C0*sizeof(T_DY)`(整载,double-buffer);
  - `mean/variance`:各 `C0*4`;`rstd`:`C0*4`;`accGamma/accBeta`:各 `C0*4`(fp32,VECCALC 常驻)。
  - 反推每核一次可并载的通道组数 `cInner = min(groupNum, (ubSize - reserve) / (2*R*C0*sizeof(T_DY)*doubleBuf + 常量));cInner<1` → 落 `Stream`。
- **Stream**:按 `streamTileRows`(`H·W` 或其整除子块 × C0 对齐)分块;`accGamma/accBeta`(C0=16 fp32)常驻跨块累加;`streamTileRows` 反推自 UB(仅需容纳一块 dy+x + 累加器)。
- **TilingData 字段**(`op_kernel/arch35/in_training_update_grad_tiling_data.h`,按 mode 各一结构):
  - 公共:`numN, numC1, numD, numHW(=H*W), numC0, reduceR(=D*H*W), groupNum, usedCoreNum, perCoreGroups, epsilon`。
  - FullLoad 追加:`cInner`(每核每次并载组数)、`dStride(=C1*H*W*C0)`、`blockLenElem(=H*W*C0)`。
  - Stream 追加:`streamTileRows`、`streamLoops`、`streamTailRows`。
  - ReduceEmpty 追加(仿 instance_norm):`perCoreElements/lastCoreElements/perCoreLoops/perCorePerLoopElements/...`(对 `N·C1·C0` 输出元素做核间+核内切分)。
- `GetWorkspaceSize`:仅系统 `GetLibApiWorkSpaceSize()`(无自管 workspace;不对 N 归约,不需 group_norm_grad 式二阶段 workspace)。

---

## 5. Kernel 实现要点 / 改造点

数据流(FullLoad,单通道组):`CopyIn dy,x(strided 聚合 D)` → `DeQue` → 组入口 `CalculateRstd(variance)` → `__VEC_SCOPE__` 内 VL 整载折叠算 `accBeta/accGamma` → `EnQue` 两 16 宽输出 → `CopyOut`。

- **D 错位聚合**:`DataCopyExtParams{blockCount=D, blockLen=H*W*C0*sizeof(T), srcStride=(C1-1)*H*W*C0*... , dstStride=0}` 一次把该 c1 的 D 切片聚为 `(R,C0)` 连续块(方案 A)。因 `C0*sizeof(T)`∈{32B,64B},`blockLen` 恒 32B 对齐 → **rightPadding 恒为 0**,规避 norm 家族 `DataCopyPad` 非 32B 对齐真机 **VEC_ERROR**(01 §6.5b、common-issues A1)。Stream 尾块若行数不足,`rightPadding` 亦须按 **block(32B)** 而非 VL 对齐。
- **VF/寄存器**:所有矢量段 `__VEC_SCOPE__` 包裹(regbase 硬约束,否则后端 split 错,memory `ascendc-regbase-vf-gotchas`);fp16 输入用 `DataCopy<half, LoadDist::DIST_UNPACK_B16>` + `Cast` 升 fp32(复用 group_norm_grad `LoadOneTensorForDtypeT`)。
- **C0 折叠累加**:VL 内 `VL/C0` 段用 `Add(fp32, MERGING)` 折叠到 16 宽累加寄存器;`accGamma` 用 `MulDstAdd(x_norm, dy, accGamma)`,`accBeta` 用 `Add(accBeta, dy)`;末尾对 16 宽做 `ReduceSum`?——**否**,这里 C0 是 kept 轴不能横向 ReduceSum,折叠是"跨行纵向 Add"(与 instance_norm AR 的横向 `ReduceSum` 相反,勿混用)。
- **rstd**:`rsqrt(variance+1e-6)`,Newton-Raphson 复用 instance_norm `CalculateRstd`;`variance` 是输入(可能 0/inf),守卫 `var==0→rstd=inf`、`var==+inf→rstd=0`,与 IEEE `rsqrt` 一致。
- **归一化次序**:逐元素 `x_sub=x-mean(bcast)` → `x_norm=x_sub*rstd(bcast)` → `dy*x_norm` 累加,严格对齐 DSL `x_sub/x_norm/scale_mul/tuple_sum` 链,保证 golden 一致(勿用因式化 `rstd·(Σdy·x-mean·Σdy)`)。
- **地址偏移**:核起点 `startGroup = blockIdx*perCoreGroups`;组 `g`→`(n=g/C1, c1=g%C1)`;dy/x GM 基址 `= ((n*D)*C1 + c1)*H*W*C0`;输出/mean/var 基址 `= g*C0`。
- **同步**:走 `TQue` 自动 `SetFlag/WaitFlag`;C0 折叠内如需 UB 读后写,插 `LocalMemBar<VEC_STORE,VEC_LOAD>()`(参照 instance_norm 二分累加)。
- **入口**:`extern "C" __global__ __aicore__ void in_training_update_grad(GM_ADDR dy, GM_ADDR x, GM_ADDR variance, GM_ADDR mean, GM_ADDR res_gamma, GM_ADDR res_beta, GM_ADDR workspace, GM_ADDR tiling)`,`KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)` + `REGISTER_TILING_DEFAULT(...)` + `TILING_KEY_IS(...)`,模板 `<DTYPE_DY>`(fp16/fp32)。

---

## 6. 支持范围(对齐 A2)

| 项 | 支持面 |
|---|---|
| 输入 | `dy, x`(REQUIRED,fp16 或 fp32,两者同 dtype);`variance, mean`(REQUIRED,恒 fp32) |
| 输出 | `res_gamma, res_beta`(REQUIRED,恒 fp32) |
| 属性 | **无**。eps = 编译期常量 `1e-6` |
| dtype | `dy/x`∈{fp16,fp32} 且同型;`variance/mean/res_gamma/res_beta`=fp32;**无 bf16**(遵 A2,不抄 instance_norm 前向的 bf16) |
| format | **仅 NDC1HWC0(6D)**(对齐 A2 已发布二进制;不做 NC1HWC0/NCHW 特例) |
| rank/shape | 6D;`variance/mean`/两输出空间维(D,H,W)=1,形状 = `variance`(infershape passthrough) |
| 动态性 | `DynamicShapeSupportFlag/DynamicRankSupportFlag/DynamicCompileStaticFlag = true`;二进制 shape=`[-2]`(unknown-rank) |
| 通路 | **仅 GE 图**(`aclnn_exclude`);tf/onnx/caffe/torch/aclnn 全无(01 §3.3) |
| 产品 | 仅 `ascend950`;canndev 的 910/910b/910_93/310p 二进制不动 |

### 6.x DFX / 边界与异常输入支持声明

| 项 | 声明 |
|---|---|
| 确定性 | **确定**。每个 `(n,c1)` 组由单核独占,组内 fp32 折叠次序固定,无跨核规约/atomic → 逐位可复现(不随核数变) |
| 空 tensor | `R=D·H·W==0`(空归约)→ 独立 `TILINGKEY=50000`;**两输出均写 = 0.0**(sum 空集恒等元),**注意与 instance_norm `ReduceEmpty` 写 NaN 不同**(那是 mean/var 空集无定义;本算子是 SUM,应为 0)。见 §8 存疑(c) |
| inf/nan | 无特殊处理,按 IEEE 传播:dy/x 的 inf/nan 经乘加/折叠传到输出;`rstd` 对 `variance` 做 `var==0→inf`、`var==+inf→0` 守卫(与 rsqrt 一致) |
| 非连续 / -1-2 动态 shape | GE 喂入 NDC1HWC0 连续 storage,无非连续;`-2`(unknown-rank)为编译占位,tiling 用运行期 concrete 6D shape,不涉及 |

---

## 7. 交付物(arch35,现代约定,非 `_apt`)

落位 `/workspace/zl_tmp/ops-nn/norm/in_training_update_grad/`:

```
in_training_update_grad/
├── CMakeLists.txt                       # glob 子目录(仿 instance_norm 顶层)
├── op_graph/
│   ├── CMakeLists.txt
│   └── in_training_update_grad_proto.h  # REG_OP(4 in/2 out/无 attr,拷自 A2 built-in)
├── op_host/
│   ├── CMakeLists.txt                   # add_modules_sources OPTYPE in_training_update_grad
│   │                                    #   ACLNNTYPE aclnn_exclude TILING_DIR arch35 DISABLE_IN_OPP TRUE DEPENDENCIES norm_common
│   ├── in_training_update_grad_def.cpp  # op 级原型 + 单 AddConfig("ascend950")(不写 opFile.value)
│   ├── in_training_update_grad_infershape.cpp   # 两输出拷 variance(input#2)shape;InferDataType 恒 fp32
│   ├── arch35/
│   │   ├── in_training_update_grad_tiling_arch35.h
│   │   └── in_training_update_grad_tiling_arch35.cpp   # base+FullLoad+Stream+ReduceEmpty 四类,REGISTER_OPS_TILING_TEMPLATE
│   └── config/ascend950/in_training_update_grad_binary.json   # 2 config:NDC1HWC0 (fp16,fp16,fp32,fp32→fp32,fp32) 与 (fp32×6)
├── op_kernel/
│   ├── CMakeLists.txt                   # add_kernel_sources(COMPUTE_UNITS ascend950 AUTO_SYNC false OPTIONS "--cce-no-dcache-flush")
│   ├── in_training_update_grad.cpp      # extern "C" 入口 + TILING_KEY_IS 分发,模板 DTYPE_DY
│   └── arch35/
│       ├── in_training_update_grad_tiling_data.h
│       ├── in_training_update_grad_common.h        # Load/Store/Cast/CalculateRstd 复用
│       ├── in_training_update_grad_full_load.h     # key 100000
│       ├── in_training_update_grad_stream.h        # key 200000
│       └── in_training_update_grad_reduce_empty.h  # key 50000
├── examples/test_geir_in_training_update_grad.cpp  # GE 图构造验证(唯一通路)
└── tests/
    ├── CMakeLists.txt
    └── ut/
        ├── op_host/  (test_*_tiling.{cpp,h} + test_*_infershape.cpp)
        └── op_kernel/(test_*_apt.cpp + *_tiling_def.h)
```

- **通路**:GE(proto + `IMPL_OP_INFERSHAPE` + geir example);**无 op_api、无 aclnn 文档、无 tf/onnx/caffe plugin**。
- 归约 helper 依赖 `../../norm_common/reduce_common_regbase.h`(→ `DEPENDENCIES norm_common`)。
- 交付件本目录:`04_golden`(torch 真值)+ 泛化/精度/性能 xlsx(转测 06 算子信息表、07 自验证报告表另出)。

---

## 8. 风险与已解决

- **精度——强相消空间归约采用 Kahan 补偿求和(补偿跨块持久化)**:`res_gamma=Σ(dy·x_norm)`、`res_beta=Σ dy` 为强相消归约(Σ|项|/|结果| ~ 1e4-1e5),朴素 fp32 顺序累加误差 ~eps·N 不足以对齐竞品;设计采用 Kahan 补偿求和(`y=term-c; t=sum+y; c=(t-sum)-y; sum=t`),误差 ~eps 与 N 无关。**补偿量 `c` 随累加器一起跨 chunk/跨调用持久化**(Stream 把大归约切成多 chunk,补偿不持久化即退回朴素精度),见 `in_training_update_grad_common.h::AccumulateGroupC0`(cGammaUb/cBetaUb)。→ **达标**(与 A100 竞品同档,落 fp32 输入舍入地板)。
- **inf/nan 溢出语义对齐 A2(nan-guard)**:溢出时累加器取 inf(与 A2 朴素 reduce_sum 一致);为防 Kahan 补偿 `(t-sum)-y=inf-inf=nan` 污染后续 sum,设计加 nan-guard(`Compare<EQ>(c,c)`+`Select` 把非有限补偿置 0),使溢出输出保持 inf。对有限输入无影响。
- **D 错位 strided 搬运**:方案 A 一次聚合是本算子相对 instance_norm 的**新增点**,无现成 arch35 参照直接覆盖 NDC1HWC0 6D 的 C0-inner 归约 → 首验重点(见 §9)。`blockCount=D` 若 D 极大可能超 `DataCopyExtParams` blockCount 上限(uint16,65535),需在 tiling 校验、超限落 Stream 的外层 d 循环。→ **设计已留 Stream 兜底,待真机确认阈值**。
- **对齐/VEC_ERROR**:C0=16 使 C0 行天然 32B 对齐,FullLoad 无 rightPadding;Stream 尾块按 32B 对齐 rightPadding。→ **规避已知坑**。
- **VL 利用率**:C0=16 < VL_FP32=64,靠"VL 整载 + 段折叠"提到接近满载;若实测 vec_ratio 偏低,后续 perf 阶段再优化(多组并行折叠)。→ **功能不阻塞,留 perf**。
- **内存**:无自管 workspace(不对 N 归约),仅系统 workspace。→ **无 2GB/越界类风险**。

## 9. 测试与精度验证建议

- **精度判据(per-dtype,CANN 混合判据 isclose)**:fp32 atol=1e-5/rtol=1e-4;fp16 atol=1e-4/rtol=1e-3;含 **atol 地板** + percent 统计容差。**泛化 ttk 用 `--compare close`(isclose)**,不用默认 `stat_rel_err`——后者纯相对(mare)、无 atol 地板,对含小值域元素(过零点)的归约输出不适用(小值域官方界:fp32 2⁻¹⁴≈6.1e-5、fp16 2⁻¹¹≈4.9e-4)。
- **Golden(双腿,竞品来源)**:功能腿 = 竞品 fp32(torch/GPU pairwise);新精度腿 = fp64 高精度真值(`tests/assets/golden.py` 走 fp64)。公式:`x_norm=(x-mean)*rsqrt(var+1e-6)`;`res_gamma=Σ_{D,H,W}(dy*x_norm)`、`res_beta=Σ_{D,H,W} dy`,保留 N 轴,NDC1HWC0 6D 按轴 [1,3,4] 归约。
- **新精度三方(5.2)**:NPU(部署 binary)/ fp64 golden / A100 GPU pairwise-fp32,ratio=mare(npu)/mare(gpu)≤10 或 mare_npu≤地板;GPU 浮点输出 cast 到 NPU 输出 dtype;聚焦归约重(大 M)+ 双 dtype。
- **覆盖(dtype × mode × shape 交叉)**:
  - dtype:{fp16,fp32};mode:{FullLoad 100000, Stream 200000, ReduceEmpty 50000}。
  - shape:小 R(单 VL 内)/ 跨 VL / 大 R(触发 Stream);大 D(触发 blockCount 兜底);C1>1 多通道组;N·C1 < 核数 / >> 核数(核间均分头尾核);C0=16 对齐边界。
- **DFX 怎么测**:
  - 空归约:D 或 H 或 W = 0 → 两输出全 0(确认 §6.x/§8(c) 口径,必要时比对 A2 DSL degenerate 行为)。
  - inf/nan:dy/x 含 inf/nan → 传播;variance=0 → rstd=inf;variance=+inf → rstd=0。
  - 确定性:同输入多核数(1 核 vs 满核)逐位一致。
- **踩坑沉淀 / 纪律**:
  - 走**部署 binary**(`--binary=release`)验泛化,JIT 只调试(memory `ttk-binary-mode-for-generalization`)。
  - 每次下结论前**时间戳+diff 证明被测=当前源码**(memory `always-verify-latest-artifact`)。
  - GE-only → 只走 `test_geir` 通路,无 aclnn 腿(`ascendc-3pathway-realmachine-verification`)。
  - 别为迎合红测试翻烧饼:先锚 torch/A2 DSL 真值钉死(memory `dont-fix-code-to-match-wrong-test`)。
