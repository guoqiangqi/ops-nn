# InstanceNormGrad arch35 设计文档

<!--
九节固定骨架。§6 只写支持面+行为契约,实现细节归 §2-5。
主参照:ops-nn norm/group_norm_grad(数学同宗:instance norm == group norm num_groups=C,CPerG=1)。
结构现代约定参照:ops-nn loss/mse_loss_grad(add_kernel_sources、无 _apt、单 AddConfig("ascend950"))。
决策见 01_requirement / 00_spec,已锁定,本文不推翻。
-->

## 1. 范式与模板选型

- **范式:regbase(regbase VF / MicroAPI + reduce_common_regbase.h)**。归约+逐元素为主、无 gather/压缩/分支 select,数学与 `group_norm_grad` 同宗,直接复用其 regbase 骨架最省;不选 SIMT(无标量密集分支),不选纯 membase(要用 VF 折叠归约与 fp32 累加)。
- **参照模板(算法/内核/tiling):`/workspace/zl_tmp/ops-nn/norm/group_norm_grad/`**
  - 复用:`op_host/group_norm_grad_tiling_arch35.{h,cpp}` 的 8 步 `TilingBaseClass`(GetShapeAttrsInfo / GetPlatformInfo / IsCapable / DoOpTiling / DoLibApiTiling / GetTilingKey / GetWorkspaceSize / PostTiling);full-load vs recompute 的 UB 容量分模式;`op_kernel/arch35/*_common.h` 的 T/U 双类型 cast 搬运帮手(`LoadOneTensorForDtypeT`/`StoreOneTensorForDtypeT`/`VFCastT2Float`)、`__VEC_SCOPE__` VF idiom、fp32 累加;`norm_common/reduce_common_regbase.h` 归约;空张量独立 tiling+kernel(`*_empty_*`,tilingKey 500);host 结构化报错 `OP_LOGE_FOR_INVALID_*`;workspace + stage2 的 dgamma/dbeta 跨 N 归约路径。
  - **差异(不能盲抄,见 §2/§5):**
    1. **布局转置(最大差异)**:group_norm_grad 是通道优先 `(N,C,*)`,每通道空间连续、`ReduceSum`+二分折叠把连续 HxW 归约成标量;InstanceNormGrad 是 **NDHWC 通道最后**,归约轴 = 中间空间 `R={D,H,W}`(A2 `reduce_axis=[1,2,3]`),C 是最内连续轴。→ 内核几何**转置**为「沿 C 矢量化、沿 M=DHW 归约(列向累加)」,归约器是长度 C 的 fp32 向量,不做 intra-vector ReduceSum 折叠。
    2. **输入是原始 variance,非预算 rstd**:A2 顺序 `(dy, x, variance, mean, gamma)`,index2 是原始方差;kernel 内部按固定 `eps=1e-6` 算 `rstd=(variance+eps)^-0.5`(group_norm_grad 顺序 `(dy,mean,rstd,x,gamma)` 直接吃 rstd)。→ Init 形参顺序改为 A2 顺序,并新增 eps+Rsqrt 步(§5)。
    3. **无 num_groups**:G≡C、CPerG≡1(隐式,非属性),group_norm 的组内通道折叠(binaryCG)与 c_full_load 模式退化消失(§3)。
    4. **无 bf16**:dtype 仅 fp16/fp32,删去 group_norm_grad arch35 的 BF16_BF16/BF16_FLOAT 两组 tilingKey。
    5. **无任何属性**:无 `data_format`、无 `*_is_require` 开关;三输出恒产出,tiling 不读 attr(G 由 C 推,is_require 恒 true)。
- **结构现代约定参照:`/workspace/zl_tmp/ops-nn/loss/mse_loss_grad/`** —— 入口 `op_kernel/instance_norm_grad.cpp`(非 `_apt`)、`op_kernel/CMakeLists.txt` 用 `add_kernel_sources(COMPUTE_UNITS ascend950 ...)`、tiling 落 `op_host/arch35/`、def 仅 `AddConfig("ascend950")`。
- **声明:不照抄 A2 arch22/TBE-DSL。** A2 `instance_norm_grad.py` 是 TBE-DSL auto-schedule(`tbe.vmul/vsub/reduce_sum/... → auto_schedule → build`),无手写 C/AscendC kernel 可移植;arch35 是照 DSL 公式 + group_norm_grad 结构做的**全新 regbase 重写**,A2 仅用于提取语义(公式/dtype/format/eps)。

## 2. 算法到 arch35 的映射(方案总述)

### 2.1 逻辑视图与归约几何

物理 `[N,D,H,W,C]` 视为逻辑 `[N, M, C]`(`M=D*H*W`),C 内最连续。所有归约「keep C」:

- 每 instance `n` 的每通道 `c` 标量(reduce 沿 M,keep C):`rstd[n,c]`、`mean[n,c]`(输入)、`pd_var[n,c]`、`pd_mean[n,c]` —— 对固定 n 是长度 C 的向量。
- `pd_gamma[c]`、`pd_beta[c]`:reduce 沿 **N + M**,keep C(A2 `param_axis=[0,1,2,3]`)。
- `pd_x[n,m,c]`:与 x 同形 `[N,M,C]`。

关键:**沿 C(最内连续)矢量化,沿 M 用长度 C 的 fp32 向量累加器循环折叠**;这与 group_norm_grad「把连续空间行 ReduceSum 成标量」相反(转置)。因此 InstanceNormGrad 主归约**不用 intra-vector ReduceSum / 二分折叠**,而用「跨 M 行的 C 向量 `Add`」累加(类似 group_norm_grad dbeta 的 `Add` 累加,但整段归约都是这种列向累加)。

### 2.2 单 instance n 的计算流(逐 c 向量,broadcast over M)

```
载入 variance[n,:], mean[n,:], gamma[:]          # 长度 C 的向量
rstd[n,:] = Rsqrt(variance[n,:] + 1e-6)          # 见 §5,可 NR 精化
# --- pass 归约(沿 M 累加,4 个 C 向量累加器,fp32) ---
for m in 0..M-1:  载入 x[n,m,:], dy[n,m,:]        # 每行 C 连续
  xhat   = (x - mean) * rstd
  pd_xl  = dy * gamma
  acc_pdvar  += (-0.5) * pd_xl * (x - mean) * (var+eps)^-1.5   # → pd_var[n,:]
  acc_pdmean += (-1.0) * pd_xl * rstd                          # → pd_mean[n,:]
  acc_dgamma += dy * xhat                                      # → 本 n 对 pd_gamma 的贡献
  acc_dbeta  += dy                                             # → 本 n 对 pd_beta  的贡献
# --- pass 出 pd_x(沿 M,广播 pd_var/pd_mean/rstd/gamma) ---
for m in 0..M-1:  (full_load 用驻留 UB;recompute 重载 x/dy)
  pd_x[n,m,:] = pd_xl*rstd + pd_var*(2/m)*(x-mean) + pd_mean*(1/m)
```

pd_var/pd_mean 也可等价化简为 group_norm_grad 的 `C2/C3` 标量形式,但此处它们是 **C 向量**(每通道一个),故 `Muls` 换成向量 `Mul`。归一化等价形式(交叉校验用):`pd_x = gamma*rstd*(dy − mean_M(dy) − xhat*mean_M(dy*xhat))`。

### 2.3 核间切分与 pd_gamma/pd_beta 跨 N 归约

- **核间切分(BlockTiling):主轴 = N**(每核领一组不相交 instance n,处理其全部 C)。M 归约与 pd_x 完全核内本地。当 `N < coreNum`(少 instance,占核不足)时,**再沿 C 二维切**(N×C 网格),把同一 n 的通道子段派给空闲核 —— 逐通道归约互相独立,C 切**不引入额外跨核归约**。(可选:空间 M 切的 small-N 性能模式,类比 group_norm_grad `small_ng`,首版可 defer。)
- **pd_gamma/pd_beta 跨 N 归约 —— 选定 workspace + stage2 确定性两段式(对齐 group_norm_grad):**
  - stage1:每核把本 n(或本 n×C 段)的部分和 `acc_dgamma[C]`/`acc_dbeta[C]` 写入 **usrWorkspace**,布局 `[reduceNCnt, C]`(reduceNCnt = N 或按 SPLIT 折半),两输出各一份(`WORKSPACE_COPIES=2`)。
  - `SyncAll()` 全核同步。
  - stage2:沿 workspace 的 N/partition 轴归约成 `[C]`,写 dgamma/dbeta 输出;归约顺序 tiling 固定 → **确定性**。写前有 clear 步把 workspace 目标区清零(`clrBlockSize/clrBlockNum`)。
  - **备选(已评估,首版不选):`SetAtomicAdd` 各核直接原子累加到 `[C]` 输出** —— 省 workspace+stage2+clear+SyncAll,更简;但 fp 原子加的求和顺序随核调度变化 → 破坏确定性(DFX 确定性声明),且并发热点在 C 窄时冲突重。仅当「明确不要求确定性且 C 较大」时作为性能回退。
  - **备选(拒绝):strided-gather 单通道** —— 用 `DataCopyPad srcStride=(C-1)*elem` 把单通道的 M 个跨步元素聚成连续再走 group_norm 标量归约。MTE 效率极差(M 次 1 元素跨步搬运),否决。

## 3. 调度结构与 TilingKey

入口 `op_kernel/instance_norm_grad.cpp` 按 TilingKey `TILING_KEY_IS(...)` 分发(dtype × 模式,含空张量)。TilingKey = 模式基址 + dtype 偏移;沿用 group_norm_grad 编号约定(去 bf16、去 c_full_load)以降低 REGISTER_TILING_DATA_CLASS 与拷贝摩擦。

dtype 偏移:`FLOAT=1`、`HALF=2`。内核为单模板参数 `T`,八个张量(dy/x/variance/mean/gamma/pd_x/pd_gamma/pd_beta)统一按 `T` 读写,故要求它们 dtype 全部相同——这与 A2 一致(A2 的 TBE 从 x 取出唯一 `dtype` 变量建全部 placeholder,不存在混合 dtype 状态)。host 侧 `InputCheck` 逐张量校验,不一致即报错;编号沿用 group_norm_grad 约定的 1/2 两值,该算子的 T≠U 混合模式(如 `HALF_FLOAT`)本算子不涉及。

| TilingKey | 模板类 / 文件 | 适用条件 |
|---|---|---|
| 101 | `InstanceNormGradFullLoad<float,float>` / `arch35/instance_norm_grad_full_load.h` | 单 instance `[M,Ctile]` fp32 可全驻留 UB |
| 102 | `InstanceNormGradFullLoad<half,half>` | 同上,x/dy/dx 与 params 均 fp16 |
| 301 | `InstanceNormGradReCompute<float,float>` / `arch35/instance_norm_grad_recompute.h` | `[M,Ctile]` 溢出 UB,M 分块两遍(先累加 C 归约向量,再重载算 pd_x) |
| 302 | `InstanceNormGradReCompute<half,half>` | 同上 fp16/fp16 |
| 500 | `EmptyDgamma<DTYPE_DY,2>` / `arch35/instance_norm_grad_empty_load.h` | 空张量(某轴含 0);仅把 dgamma/dbeta 置 0 输出 |

- **模式基址:FULL_LOAD=100、RECOMPUTE=300、EMPTY=500**(预留 400=SMALL_N 性能模式,首版不落)。
- **判据(见 §4):** `fullLoadCap = canUseUB / (CeilAlign(M*Ctile)*bytes*UB_COPIES)`;`>0` 取 FULL_LOAD,否则 RECOMPUTE。
- **删 200(c_full_load):** group_norm_grad 的 mode1 是「组不全驻留但单通道 HxW 驻留」的中间态;CPerG≡1 时组即通道,mode0/mode1 容量判据合一 → 无需 200 系列,溢出统一落 RECOMPUTE。
- **空张量分发:** host tiling 前置判断某轴为 0 → 走 EmptyTiling 出 key 500(与 group_norm_grad `TilingGroupNormGrad` 内 if/else 一致,但**无 arch22 分支**,arch35-only)。
- **无混合 HALF_FLOAT:** 八个张量 dtype 必须一致(§3 首段),故不设 group_norm_grad 那样的 x04 系列混合 key;tilingKey 全集就是 101/102/301/302/500 五个。

## 4. Tiling 设计

- **host tiling 落 `op_host/arch35/instance_norm_grad_tiling_arch35.{h,cpp}` + 空张量 `..._empty_tiling_arch35.{h,cpp}`**;`IMPL_OP_OPTILING(InstanceNormGrad).Tiling(...).TilingParse<InstanceNormGradCompileInfo>(...)` 入口内先判空张量再选 RegBase(arch35-only,无 arch22 分支)。
- **GetShapeAttrsInfo:** 从 dy 取 `N=dim0`、`C=dim(last)`、`M=∏(dim1..dim_{last-1})`(5D 即 D*H*W;rank 2 时 M=1),并校验 `rank >= 2`;**不读 attr**;校验 `shape(dy)==shape(x)==shape(pd_x)`、`variance/mean` 元素数 `= N*C`、`gamma` 元素数 `= C`(按元素数校验,不限具体 rank)、dtype ∈ {fp16,fp32}(结构化 `OP_LOGE_FOR_INVALID_{DTYPE,SHAPE,VALUE}_*`)。
- **核间(BlockTiling):** 主按 N 均摊到 `coreNum`;`N<coreNum` 时按 C 追加二维切,`blockDim = max(stage1CoreUsed, clrBlockNum, stage2CoreUsed)`。
- **UB(processSize 反推):** `canUseUB = (ubSize − reserveSpace) / DOUBLE_BUFFER`。
  - 常驻 `reserveSpace`:C 长向量 buf —— `variance/mean/gamma/rstd` + 4 个 fp32 归约累加器(pd_var/pd_mean/acc_dgamma/acc_dbeta)≈ `CeilAlign(Ctile)*4B*7`,fp16 参数再加 cast 临时。
  - 流动 buf:`x`、`dy`、`pd_x` 各一份(T 类型,double buffer)→ `UB_COPIES` 取 3。
  - **full-load 判据:** `fullLoadCap = canUseUB / (CeilAlign(M*Ctile)*tBytes*3)`;`≥1` → FULL_LOAD(整 `[M,Ctile]` 驻留,pass1 累加、pass2 就地出 pd_x,不重载)。
  - **recompute 判据:** `fullLoadCap==0` → RECOMPUTE,把 M 切成 `mUbTile`(`= FloorAlign(canUseUB/(tBytes*3), block)` 反推),pass1 流式累加 C 归约向量,pass2 重载 x/dy 分块算 pd_x。**full-row load 必须显式 UB 容量校验**(norm 家族教训:大 M 溢出 UB → 拒绝落 full_load,转 recompute)。
- **TilingData 字段(关键):** `N, C, M(HxW), coreNum, blockDim`;`fullLoadCap / mUbTile / mUbIterNum / mUbTailNum`(模式容量与 M 分块);`cTile / cTileNum`(C 二维切,小 N 时);`workSpaceSize, reduceNCnt, clrBlockSize, clrBlockNum, clrTailBlockSize`(跨 N 归约 workspace 与清零);`stage1CoreUsed, stage2CoreUsed, stage2Mode`(两段式)。可按 group_norm_grad 拆 `BaseParams / ReduceParams / Kernel2Params` 子结构;每 tilingKey `REGISTER_TILING_DATA_CLASS(InstanceNormGrad_101, ...)` 等。
- **eps 硬编码:** `1e-6` 不进 TilingData(kernel 常量),不暴露为 attr。
- **GetWorkspaceSize:** `usrWorkspace = WORKSPACE_COPIES(2) * reduceNCnt * C * 4B + sysWorkspaceSize`(dgamma/dbeta 部分和)。

## 5. Kernel 实现要点 / 改造点

数据流:`GM→(DataCopyPad)UB→VF(fp32 累加)→UB→(DataCopyPad)GM`;跨 N 归约经 usrWorkspace + `SyncAll()` + stage2。相对 **group_norm_grad** 逐条改造:

1. **归约几何转置(核心改造):** 删掉「连续空间行 `ReduceSum` + 二分折叠成标量」;主归约改为**长度 C 的 fp32 向量累加器沿 M 行 `Add` 折叠**(`__VEC_SCOPE__` 内 `RegTensor<float> accPdVar/accPdMean/accDgamma/accDbeta`,循环 M、每次载入一行 `[Ctile]`、`Mul/MulAddDst/Add` 入累加器)。矢量化维 = C(最内连续),`UpdateMask<float>` 按 Ctile 出尾 mask。
2. **Init 形参与顺序:** `Init(dy, x, variance, mean, gamma, pd_x, pd_gamma, pd_beta, workspace, tiling, pipe)` —— 接 A2 顺序(variance 在 x 之后),GM 绑定相应改名。
3. **新增 eps+rstd:** 载 `variance[n,:]` 后 `Adds(+1e-6)` → `Rsqrt` 得 `rstd[n,:]`(C 向量);norm 家族约定可 Newton-Raphson 一步精化 `r = r*(1.5 − 0.5*var*r*r)` 提精度。group_norm_grad 无此步(直接吃 rstd)。
4. **广播语义:** `mean/variance/rstd/gamma/pd_var/pd_mean` 是 C 向量,沿 M **同索引广播**(每行同一 c 用同一标量分量)—— 与 group_norm_grad 沿连续空间广播「单标量」不同,这里是「C 向量按元素对齐每行」。
5. **T/U cast 复用:** `LoadOneTensorForDtypeT<T>`(fp16→fp32 UNPACK cast)、`StoreOneTensorForDtypeT<T>`(fp32→fp16 PACK cast RINT)、`VFCastT2Float/VFCastFloat2T` 直接复用;fp16 全程 fp32 计算、进出 cast。
6. **DataCopyPad 32B 对齐(家族红线):** C 尾非 32B 整除时 `DataCopyPad.rightPadding` 必须按 **32B(block)对齐**,非 VL 对齐,否则真机 VEC_ERROR(deep_norm 实测坑)。逐行 `[M,C]` 搬运:blockCount=M-tile、blockLen=Ctile*elem、srcStride/dstStride 处理 C 切子段(若 Ctile<C 需跨通道 stride)。
7. **跨 N 归约 stage2:** stage1 写 workspace 部分和;`SyncAll()`;stage2 沿 N 折叠(`reduceNCnt` 小走直加,大走二分),写 dgamma/dbeta。clear 步先清 workspace 目标区。**确定性**由固定折叠顺序保证。
8. **reduce helper 约定:** 若复用 `reduce_common_regbase.h` 的 `ReduceSum`,传原始 `numCol` 作 reduceNum(内建尾 mask);`binaryAddBuf ≥ 2*VL_FP32`。本算子主归约是列向 `Add`,ReduceSum 仅可能用于 stage2 或 C 向量内进一步归约(一般不需要)。
9. **VF 纪律:** 所有 MicroAPI VF 段 `__VEC_SCOPE__` 包裹(否则后端 split 错);本算子无 mask/select(不涉及 `CompareScalar<T,CMPMODE::GT>` 的 mode 模板坑)。
10. **同步:** stage 内 `SetFlag/WaitFlag`(S_V/V_S/MTE)配对同 group_norm_grad;stage 间 `SyncAll()`。
11. **空张量 kernel:** 复用 `EmptyDgamma` 结构,仅把 `pd_gamma/pd_beta` `Duplicate(0)` 输出(pd_x 空);tilingKey 500。
12. **🔴 不动 A2:** arch35 是独立 regbase config(ascend950),A2 InstanceNormGrad 在 canndev(TBE-DSL)另仓,本移植不触碰;A5 过 ≠ A2 过。

## 6. 支持范围(对齐 A2)

- **dtype:** 仅 fp16、fp32;**无 bf16**(严格对齐 A2 `_check_params` check_list=`("float16","float32")`)。
- **format:** **NDHWC + ND** 并列(01 §5)。NDHWC 是 A2 的声明面必须保住;ND 覆盖上游以通用布局
  下发的场景。两者数据排布一致,共用同一份内核实现,差异只在注册面——见下「双 format 的三层配置」。
- **rank:** **≥ 2**。轴推导是通用的:首维为 N、末维为 C、中间各维乘积为 M;`rank == 2` 时 M = 1(空积)。
  归约轴 = 中间维,keep `(N, C)`。A2 因把轴写死在 NDHWC 上而仅支持 5D,A5 不受此限。
- **shape:** `shape(dy)==shape(x)==shape(pd_x)`;`variance/mean` 元素数 = `N*C`;`gamma` 元素数 = `C`;
  `pd_gamma/pd_beta` 同 gamma。校验按元素数而非具体 rank,故 `[N,1,1,1,C]` 与 `[N,C]` 同样成立。
- **attr:** 无。`epsilon` 硬编码 `1e-6` 不暴露;无 `data_format`、无 `*_is_require`;三输出恒产出。
- **通路:** GE 图 + tf(REG_OP + infershape + tf_plugin);**不新增** aclnn/onnx/caffe/torch(对齐 01 §3.3)。
- **产品:** 仅 `ascend950`(arch35);A2 的 910b/910_93 在 canndev,不在本 ops-nn def 内。

### 6.1 双 format 的三层配置

format 支持面由三层各自独立的配置共同决定,三层必须同时列出同一组合,漏任何一层的效果都是
「声明支持、运行时匹配不到」:

| 层 | 文件 | 承载什么 |
|---|---|---|
| 声明 | `op_host/instance_norm_grad_def.cpp` | `DataType`/`Format` 两列并列展开成 4 组合(ND、NDHWC 各配 fp32/fp16) |
| 编译 | `op_host/config/ascend950/instance_norm_grad_binary.json` | `op_list` 4 条,每 (dtype, format) 组合一条、各带独立 `bin_filename` |
| 匹配 | 出包生成的 `kernel/config/ascend950/binary_info_config.json` | 运行期按 simplifiedKey 选二进制(format 码:ND=2、NDHWC=27) |

二进制因此有 4 个:`InstanceNormGrad_{,ndhwc_}fp{32,16}_01`。内核代码完全相同——format 只影响
注册与匹配,不影响计算,故不为此拆分实现。

### 6.2 空张量分派判据

判据取 **`x` 的元素数是否为 0**(不附加 gamma 非空之类的条件):任一维为 0 都由空 tiling 承接,
出 tilingKey 500。这里包含两种形态:

- **空间维或 N 为 0**(`N/D/H/W` 含 0、C > 0):`pd_x` 为空,`pd_gamma / pd_beta` 按 C 置零输出。
- **C 轴为 0**:此时 `gamma` 与两个梯度输出同样为空,没有任何元素需要写回,tiling 直接把
  `usedCoreNumDG_` 置 0,所有核在 `Init` 即返回——否则 `colsPerUB_ = 0` 会走到
  `InitBuffer(0)` / `Duplicate(count=0)` / `DataCopyPad(blockLen=0)` 这些零长度非法操作。

判据若附加「gamma 非空」,C = 0 会掉进主 tiling,并在 `BlockTiling()` 的
`cTileNum_ = min(⌈coreNum/N⌉, C_)` 得 0 后触发 `CeilDiv(C_, 0)` 整数除零。

### 6.x DFX / 边界与异常输入支持声明

| 项 | 声明 |
|---|---|
| 确定性 | **确定性输出。** pd_x 核内本地无跨核累加;pd_gamma/pd_beta 跨 N 归约走 workspace+stage2 固定折叠顺序(非原子加),多核输出稳定可复现。 |
| 空 tensor | 某轴含 0 → 独立 tilingKey **500**:pd_gamma/pd_beta 置 0 输出,pd_x 为空;不进主 kernel。C 轴为 0 时三个输出皆空、不启用任何核(§6.2)。 |
| inf/nan | 不特判,按 IEEE fp 直算(与 A2 TBE-DSL 一致):`variance+1e-6` 后 `Rsqrt`、乘加沿 M 累加,inf/nan 自然传播。 |
| 非连续 / -1/-2 动态 shape | 动态 shape 支持(`DynamicShapeSupportFlag/DynamicRankSupportFlag`,tiling 运行期取 N/C/M);非连续 tensor 不支持(A2 亦按连续 NDHWC 处理)。 |

## 7. 交付物(arch35)

目标目录 `/workspace/zl_tmp/ops-nn/norm/instance_norm_grad/`(镜像 group_norm_grad 子树、用现代约定):

- **入口/内核:** `op_kernel/instance_norm_grad.cpp`(`TILING_KEY_IS` 分发,非 `_apt`)+ `op_kernel/arch35/`:`instance_norm_grad_base.h`、`_common.h`、`_full_load.h`、`_recompute.h`、`_empty_load.h`;`op_kernel/CMakeLists.txt` = `add_kernel_sources(COMPUTE_UNITS ascend950 AUTO_SYNC false OPTIONS "--cce-no-dcache-flush")`。
- **def:** `op_host/instance_norm_grad_def.cpp` —— op 级 `Input(dy/x/variance/mean/gamma)` + `Output(pd_x/pd_gamma/pd_beta)`,`DataType`/`Format` 并列 4 组合(ND、NDHWC × fp32、fp16,§6.1),**无 attr**,**仅** `AddConfig("ascend950", regbaseCfg)`(现代约定不设 `opFile.value _apt`;`DynamicCompileStaticFlag/DynamicRankSupportFlag/DynamicShapeSupportFlag`)。
- **tiling:** `op_host/arch35/instance_norm_grad_tiling_arch35.{h,cpp}` + `..._empty_tiling_arch35.{h,cpp}` + `tiling.h`(TilingData 定义 + 每 tilingKey `REGISTER_TILING_DATA_CLASS` + `CompileInfo`)。
- **infershape/proto:** `op_host/instance_norm_grad_infershape.cpp`(`IMPL_OP_INFERSHAPE`:pd_x 同 x,pd_gamma/pd_beta 同 gamma;恒 SUCCESS,无校验分支,对齐 A2 `nn_norm_ops.cc:2533`)+ `op_graph/instance_norm_grad_proto.h`(REG_OP,5in/3out 无 attr)。
- **通路:** GE(proto+infershape+geir example)+ tf(tf_plugin,如需 st 覆盖);无 aclnn/op_api、无 onnx/caffe。
- **config:** `op_host/config/ascend950/instance_norm_grad_binary.json`(`op_list` 4 条,对应 4 个二进制,§6.1)。
- **CMake:** `op_host/CMakeLists.txt` `add_modules_sources(... OPTYPE instance_norm_grad ... DEPENDENCIES norm_common)`;`op_graph`、`tests` 子 CMake。
- **tests:** `tests/ut/op_host/arch35/`(tiling ut)、`tests/ut/op_host/`(infershape ut)、`tests/ut/op_kernel/`、`tests/st/arch35/ttk_kernel_instance_norm_grad_st.csv`、`docs/`。
- **交付件(本目录):** golden(torch)+ 泛化/精度/性能 xlsx。

## 8. 风险与已解决

- **【精度·已定口径】** fp16 全程 fp32 累加、进出 cast;`rstd` 走 `Rsqrt`(+可选 NR 一步)。判据 fp16 双千分一 / fp32 双万分一(§9)。golden 用给定 variance/mean 按 §2 公式算,**不从前向重推 variance**(00_spec §2);**新精度腿走 fp64**(避免 fp32 归约误差自污染判定)。
- **【精度·pd_gamma/pd_beta 归约用 Kahan 补偿求和】** `pd_gamma=Σ(dy·xhat)`、`pd_beta=Σ(dy)` 为强相消归约,朴素 fp32 顺序累加误差 ~eps·M;设计用 Kahan 补偿求和(误差 ~eps 与 M 无关),**补偿量随累加器跨 M-tile 持久化**(recompute 路径按 M-tile 多次调用 Pass1Accumulate,补偿不持久化即退回朴素精度)。见 `instance_norm_grad_common.h::Pass1Accumulate`(cDgammaUb/cDbetaUb)。pdVar/pdMean 为 pd_x 中间量、除以 M 后贡献,朴素累加已达标(三方 pd_x ratio≤10)。
- **【跨 task 参数同步·结构正确性】** LoadTaskParams 载 mean/rstd/gamma 到常驻 UB 前须 `SyncVToMte2()`,否则大 N 多 task/核下参数缓冲被下一 task 的 MTE2 抢先覆盖(诊断签名:pd_beta 仅依赖 dy 恒对、pd_gamma/pd_x 依赖参数则错)。
- **【inf/nan 对齐 A2·nan-guard】** 溢出时累加器取 inf(同 A2);Kahan 补偿 `(t-sum)-y=inf-inf=nan` 会污染后续 sum,故加 nan-guard(补偿非有限置 0)使溢出输出保持 inf。对有限输入无影响。
- **【布局转置·最大风险】** NDHWC 列向归约(沿 C 矢量化、沿 M 累加)与 group_norm_grad 转置,复用其内核需重写归约主体而非套壳;C 尾 mask、DataCopyPad 32B 右填充、C 向量广播是易错点。→ 单元先钉「小 M 小 C」列向归约正确性,再泛化。
- **【跨 N 归约·已选方案】** workspace+stage2 确定性两段式(非原子加),规避 fp 原子加非确定性;代价是 workspace + clear + SyncAll。已评估原子加/strided-gather 备选并否决(§2.3)。
- **【UB 容量·已定判据】** full_load 大 M 必过显式容量校验,溢出转 recompute(family 教训:漏检 → 真机越界/VEC_ERROR)。C 极大时 recompute 需同时保证 C 归约累加器(常驻)不挤爆 reserveSpace → 必要时 C 二维切。
- **【混合 dtype·存疑】** HALF_FLOAT(104/304)是否为 A2 真实组合待核(§3 末);group_norm_grad 有此实例故先保留,若 A2 只跑全 fp16/全 fp32 则收敛为 2 key。守卫「fp32-x 必须 fp32-params」沿用。
- **【def 单 config·已定并纠偏】** 决策锁定 def **仅** `AddConfig("ascend950")`(对齐 mse_loss_grad,arch35-only);00_spec §6「alongside 910b/910_93」措辞不适用于本新建 ops-nn def —— InstanceNormGrad 的 A2 在 canndev(TBE-DSL)另仓,新 ops-nn def 无 910b/910_93 可留。以 01 §4 与本决策为准。

## 9. 测试与精度验证建议

- **精度判据(per-dtype,CANN 混合判据 isclose):** fp16 双千分之一 / fp32 双万分之一 + atol 地板 + percent(无 bf16)。**泛化 ttk 用 `--compare close`(isclose)**,不用默认 stat_rel_err——后者纯相对 mare 对含小值域元素(pd_x 梯度过零点)的输出假阳性。
- **golden(双腿):** 功能腿竞品 fp32;**新精度腿 fp64**(`tests/assets/golden.py` 走 fp64),按 §2 公式(`eps=1e-6`)从 `dy,x,variance,mean,gamma` 算三输出。
- **新精度三方:** NPU/fp64/A100 GPU + ratio≤10;GPU 浮点输出 **cast 到 NPU 输出 dtype**(f16 输入时 pd_x/pd_gamma/pd_beta 皆 fp16,否则 ratio 假爆)。
- **覆盖:dtype × shape × tilingKey 交叉。**
  - dtype:fp32/fp32、fp16/fp16、(fp16/fp32 若保留)。
  - tilingKey:full_load(101/102/104)、recompute(301/302/304,构造大 M 逼溢出)、empty(500,含 N/D/H/W/C 某轴=0)。
  - shape:小 M 小 C、大 M(逼 recompute)、大 C(逼 C 二维切)、小 N(逼 small-N 占核不足路径)、C 非 32B 整除(逼 DataCopyPad 尾对齐)、M=1、N=1(无跨 N 归约退化)。
- **DFX 怎么测:** 空张量各轴=0 出码/置零;inf/nan 传播口径与 A2/竞品对齐;-1/-2 动态 shape;异常 dtype/shape 走结构化返回码(非崩)。
- **确定性验证:** 同输入多核多次跑 pd_gamma/pd_beta bit 级一致(workspace+stage2 路径)。
- **踩坑沉淀:** 走部署 binary(`--binary=release`)验泛化,非 JIT;先钉「被测=当前源码」(时间戳+diff);DataCopyPad 右填充按 32B、VF 段 `__VEC_SCOPE__`、UB 布局一致性优先排查(family 高频坑)。
