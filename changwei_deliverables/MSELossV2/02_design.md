# MSELossV2 开发设计文档（A5 / arch35 / Ascend950）

> 转测交付件 02。承接 01 需求。只做 A5。参照模板:`activation/hard_swish_grad_v2`(双代 elementwise)+ `loss/poisson_nll_loss`(sum/mean 跨核归约)。

## 1. 范式与模板选型

- **范式:regbase（高层 AscendC 向量 API）**。MSELossV2 是 elementwise(`(x−y)²`)+ 可选整体归约,无按行/不规则/gather 结构。arch35 后端会把高层 `Sub/Mul/Cast/ReduceSum` 自动 lower 成 regbase 指令,**不需手写 `__VEC_SCOPE__`/`RegTensor`/`CompareScalar` 裸 VF**(那套是 group_norm_silu_quant / cross_entropy_loss 按行归约才需要,此处徒增崩因)。
- **模板选型:双代移植**(保留 A2 910b/910_93/310p + 新增 A5 ascend950)。
  - 结构/CMake/def/tiling 骨架 **复用 `activation/hard_swish_grad_v2`**(同为双代 elementwise:双段 `add_kernel_sources`、`SUPPORT_TILING_DIR` soc 路由、`ASCENDC_TPL_SEL_PARAM(dtype, buffer_mode)`、`ubFactor=FloorDiv(ubSize/typeSize, bufferNum)`)。
  - **差异**:hard_swish 无归约;MSELoss 的 `sum/mean` 跨核归约 + workspace + `SetScheduleMode(1)` **复用 `loss/poisson_nll_loss`** 的两阶段 fp32 归约(每核 partial→独立 32B workspace 槽→`SyncAll`→block0 定序累加→写标量)。
  - **不照抄 A2 arch22**:A2 是 TIK 风格全局变量 tiling + `_none/_sum/_mean.h` 三头文件按 tilingKey 分派;A5 用模板类 + 运行时 reduction 字段,一套模板覆盖三 reduction。

## 2. 算法到 arch35 的映射（方案总述）

规则 elementwise + 整体归约,映射直白:
1. **切核**:张量展平 1D 总长 `totalNum`;`blockFactor = CeilAlign(CeilDiv(totalNum, coreNum), ubBlockSize)` 每核连续一段;`usedCoreNum = CeilDiv(totalNum, blockFactor)`。
2. **UB 切分**:每核内按 `ubFactor` 元素分 tile 流水(CopyIn→Compute→CopyOut/Reduce);`epochs>1`(即 `totalNum>1024`)开 double buffer。
3. **计算**:每 tile `Sub(diff, x, t)` → `Mul(diff, diff, diff)` 得 `(x−t)²`(fp16/bf16 先 Cast 到 fp32)。
4. **归约**:
   - `none`:`(x−t)²` 直接 Cast/拷回原 dtype,`DataCopyPad` 写出(同 input 排布)。
   - `sum/mean`:每 tile `ReduceSum` 累加到本核 fp32 `partial` → 各核 partial 写 `workspace[blockIdx*8]`(独立 32B 块防跨核写竞争)→ `SyncAll()` → block0 读回 `usedCoreNum` 个 partial 定序标量累加 → mean 时 `× (1/N)` → 写单个标量输出。

## 3. 调度结构与 TilingKey

**入口分发表**(`op_kernel/arch35/mse_loss_v2.cpp` 模板入口,按 TilingKey 实例化):

| TilingKey 维 | 取值 | 说明 |
|---|---|---|
| `D_T_X`(dtype) | C_DT_FLOAT / C_DT_FLOAT16 / C_DT_BF16 | 输入 dtype |
| `BUFFER_MODE` | 0(单缓冲) / 1(双缓冲) | `totalNum>1024` 选 1 |

- **reduction 不进 TilingKey**,作为运行时字段(`MSELossV2Arch35TilingData.reduction`,0=none/1=sum/2=mean)在 kernel `Process()` 内分派 → 一套 `(dtype, buffer_mode)` 模板覆盖三 reduction,共 3×2=6 个模板实例。
- 判据:dtype 由输入决定;buffer_mode 由 `totalNum>1024`(`MIN_SPLIT_THRESHOLD`)决定。
- `sum/mean` 额外 `context->SetScheduleMode(1)`(batch 模式,`SyncAll` 要求各核 co-resident)。

## 4. Tiling 设计

**TilingData(plain struct `MSELossV2Arch35TilingData`,host/kernel 共享)**:

| 字段 | 含义 |
|---|---|
| `totalNum` | 元素总数(1D 展平) |
| `blockFactor` | 每核元素数 |
| `ubFactor` | 每 UB tile 元素数 |
| `meanCof` | `1/totalNum`(mean 用) |
| `reduction` | 运行时 0/1/2 |

**三级切分**:
- 核间:`blockFactor = CeilAlign(CeilDiv(totalNum, coreNum), ubBlockSize)`,`SetBlockDim(usedCoreNum)`。
- UB:`ubFactor = FloorAlign(FloorDiv(ubSize / COMPUTE_TYPE_SIZE(4), bufferNum), alignUnit)`,`alignUnit = max(ubBlockSize, 256/4)`。
- 迭代:kernel 内 `loopCount = CeilDiv(blockLength, ubFactor)`,尾块由 `DataCopyPad` 自动处理(非对齐尾块无需手工 pad)。

**★bufferNum 反推（marndq/NonZeroWithValue 血泪:少算一路 buffer → ubFactor 过大 → 越界 VEC_ERROR）**:逐个数清 kernel 常驻 buffer × 份数(以 fp32 元素=4B 为单位,TQue 记 `BUFFER_NUM`,TBuf 记 1):

| buffer | 类型 | fp32 单缓冲(SB) | fp32 双缓冲(DB) | fp16/bf16 SB | fp16/bf16 DB |
|---|---|---|---|---|---|
| inQueueX_ | T_IN×BN | 1 | 2 | 0.5 | 1 |
| inQueueT_ | T_IN×BN | 1 | 2 | 0.5 | 1 |
| outQueueY_ | T_IN×BN | 1 | 2 | 0.5 | 1 |
| lossBuf_ | fp32 | 1 | 1 | 1 | 1 |
| reduceBuf_ | fp32 | 1 | 1 | 1 | 1 |
| castXBuf_ | fp32(仅 cast) | — | — | 1 | 1 |
| castTBuf_ | fp32(仅 cast) | — | — | 1 | 1 |
| **小计(最坏)** | | **5** | **8** | **5.5** | **7** |

- 取 **`BUFFER_NUM_SB=7` / `BUFFER_NUM_DB=10`**(在最坏 6/8 上留 ~25% 余量,吸收固定 `partialBuf_`(512 fp32=2KB)+ 对齐;**宁大勿小防越界**)。
- `partialBuf_`(reduction phase-2 读回全核 partial)固定 `64×8=512` fp32,**与 ubFactor 解耦**,不随 shape/核数溢出。

**workspace**:
- `none`:0。
- `sum/mean`:`usedCoreNum × 8 × sizeof(float) + SYS_WORKSPACE_SIZE(16MB)`(每核一个 32B 对齐 partial 槽)。

**空 tensor**:`totalIdx==0` → `GRAPH_FAILED`(对齐 A2 + poisson)。

## 5. Kernel 实现要点 / 改造点

数据流:`CopyIn(DataCopyPad)` → `ComputeSquaredDiff` → (none: Cast/拷 + CopyOut) / (reduce: LocalReduceSum 累加)。

**相对参照算子的改造点**:
- 相对 `hard_swish_grad_v2`:去掉 HardSwish' 的 Compares/Select/mask 逻辑(MSELoss 只 `Sub`+`Mul`,无需 256B Compare 对齐、无 maskBuf);新增 reduction 分支(`Process()` 按 `reduction_` 走 `ProcessNone`/`ProcessReduce`)。
- 相对 `poisson_nll_loss`:去掉 Exp/Ln/Stirling/Compare 与 workBuf2/3/cmpBuf;`ComputeLoss` 简化为 `ComputeSquaredDiff`(Sub+Mul);其余两阶段归约/同步/staging 逐字对齐。

**关键 idiom / 红线**:
- fp16/bf16 一律 Cast 到 fp32 做平方差与累加(golden torch 在 fp32 累加),输出 `CAST_RINT`(round-to-nearest-even,对齐 A2 非 200 分支与 torch)。
- `ReduceSum(red, src, red, count)` 后 `GetValue(0)` 前插 `SetFlag/WaitFlag<HardEvent::V_S>`(防读旧值)。
- 跨核 partial:`SetValue`→`SetFlag/WaitFlag<S_MTE3>`→`DataCopyPad(wsGm[blockIdx*8], stage)`;`SyncAll()`;block0 `DataCopyPad` 回读→`<MTE2_S>`→标量累加。
- 标量写回:cast 分支 `<S_V>` 后 `Cast(y, scalarF, CAST_RINT, 1)`;非 cast `SetValue`→`<S_MTE3>`→`DataCopyPad`。
- 空 guard:`Process` 入口 `blockLength_<=0` 兜底返回。
- `DataCopyPad` 一维搬运用 `{false,0,0,0}`,尾块自动处理,不手工补 pad。

## 6. 支持范围（对齐 A2）

dtype/shape/attr/reduction/通路全对齐 01 §3(910b 全 dtype 面,含 bf16)。9 组(reduction×dtype)语义:none 11/12/13、sum 21/22/23、mean 31/32/33 —— 注:A2 tilingKey 按 dtype×reduction 编 9 个;A5 tilingKey 按 (dtype, buffer_mode) 编 6 个 + reduction 运行时字段,**对外语义等价**(同样覆盖 9 组 reduction×dtype)。

### 6.x DFX / 边界与异常输入支持声明

| 项 | 声明 |
|---|---|
| **确定性** | ✅ 确定。sum/mean 两阶段确定性归约(无 atomic add,block0 固定核序标量累加),bitwise 可复现。默认确定性实现。 |
| **空 tensor** | ❌ 不支持(任一维为 0 → tiling `GRAPH_FAILED`);对齐 A2。**无「可空轴」**(非归约轴亦不可空)。空张量由 aclnn L2 短路(none 原样/mean NAN/sum 0),不进 kernel。 |
| **inf/nan** | 无特判,`Sub/Mul/ReduceSum` 自然传播(inf-inf=nan、nan 参与→nan),与 torch/A2 golden 对齐(验证时用 torch golden 校验,非假设)。 |
| **非连续** | def `AutoContiguous()`,非连续输入在框架层转连续后下发,kernel 只见连续 ND。 |
| **-1/-2 动态 shape** | def `DynamicShapeSupportFlag(true)`/`DynamicRankSupportFlag(true)`;infershape 传播 -1/-2;tiling 在运行期拿实 shape。 |

## 7. 交付物（arch35）

**新增文件**(A5,现代命名非 `_apt`):
- `op_kernel/arch35/mse_loss_v2.cpp`(模板入口 + UT `#ifdef DTYPE_X` 双入口)、`mse_loss_v2.h`(regbase 内核类)、`mse_loss_v2_tiling_data.h`(plain struct)、`mse_loss_v2_tiling_key.h`(ASCENDC_TPL)。
- `op_kernel/CMakeLists.txt`(新建,双段 `add_kernel_sources`:A2 socs→根 .cpp、ascend950→arch35/.cpp)。
- `op_host/arch35/mse_loss_v2_tiling_arch35.cpp` + `.h`(CompileInfo `{coreNum, ubSize}`)。
- `op_host/config/ascend950/mse_loss_v2_binary.json`(fp16/fp32/bf16 × reduction=mean 代表 bin)。

**修改文件(仅增 A5,不改 A2 功能)**:
- `op_host/mse_loss_v2_def.cpp`:追加 `AddConfig("ascend950", config950)`(+ `ExtendCfgInfo("opFile.value","mse_loss_v2")`),A2 三段 config 逐字不动。
- `op_host/CMakeLists.txt`:加 `COMPUTE_UNIT/TILING_DIR` soc 路由(A2 socs→arch22、ascend950→arch35),保留 `DEPENDENCIES mse_loss`/`ACLNNTYPE aclnn_exclude`。
- `loss/mse_loss/op_api/mse_loss.cpp`:socVersion 门禁追加 `ascend950` 分支(仅影响 950 dispatch,A2 逐字不变)——供 aclnn/torch/GE 通路在 950 路由到本算子。

**移动文件(内容不变)**:
- `op_host/mse_loss_v2_tiling.cpp` → `op_host/arch22/mse_loss_v2_tiling.cpp`(git rename,防顶层 `*_tiling*.cpp` 双 glob 符号冲突);`mse_loss_v2_tiling.h` 留 op_host 根。

**通路**:GE(def 生成,无独立 proto);aclnn 复用 `loss/mse_loss`(无本算子 op_api);tf/onnx 不涉及。
**UT/ST/docs**:tiling UT 拆 `tests/ut/op_host/{arch22,arch35}/`;op_kernel UT 留根(A5 内核功能用 TTK `--binary=release` 验);README/aclnn doc 复用 `loss/mse_loss`(MSELossV2 无独立对外接口,不新增公共文档条目;op_api_list 的 `aclnnMseLoss` 条目已在且描述正确)。

## 8. 风险与已解决

| 风险 | 结论 |
|---|---|
| bufferNum 少算 → UB 越界 VEC_ERROR(marndq 坑) | 逐个数清 buffer(§4 表),取 SB=7/DB=10 留余量;待真机 full_load/big_mask 复核 |
| A2 污染(开发机是 950,A2 污染验不到) | def/CMake/tiling 仅增不改 A2;A2 tiling 整体挪 arch22 内容不变;终检用 `check_a2_untouched.sh` + git diff 自证;并补 A2(910b)出包比对(计划) |
| CMakeLists 加 `DISABLE_IN_OPP` 会否改坏 A2 打包 | **不盲加**——先上最小改动(仅 COMPUTE_UNIT/TILING_DIR)出包,build 当 oracle;若 build 要求再对齐 deep_norm 并验 A2 产物不变 |
| aclnn 门禁扩展 950 | 仅追加 950 分支,不改 910b/93/310p;通路验证确认 |
| fp16/bf16 精度(mean 除大 N) | 全程 fp32 中间累加,输出 CAST_RINT;三方精度按 rtol=atol=5e-3 验 |

## 9. 测试与精度验证建议

- **判据(per-dtype)**:golden = torch `F.mse_loss`(bf16 走 fp32 中间);`np.allclose(rtol=atol=5e-3)`(对齐 A2 data_compare)。int8 无涉及。
- **通路(先于泛化,R7)**:aclnn/GE 端到端跑通(950 门禁扩展后),再泛化。
- **泛化维度(堵"用例不够")**:reduction×dtype 全 9 组 × {1D/多维(2D-8D)/非对齐尾块(fp32 N=1000、fp16 N=1023)/单核小 shape/多核满载/`totalNum>1024` double-buffer/默认 reduction(不传→mean)},每组真机 PASS。
- **新精度(三方)**:NPU(arch35 dump)/ CPU-fp64 golden / GPU-A100 torch,聚焦少量正常 + 低精度 bf16 + inf/nan range + -1/-2 动态 shape。
- **性能**:对标 GPU-A100 eager,折算 G/N(NPU 融合 vs GPU 未融合)。
- **DFX**:空 tensor 拒绝(GRAPH_FAILED 不崩)、dtype/shape 不一致拒绝、reduction 非法拒绝、inf/nan 传播与 torch 一致。
- **踩坑沉淀**:VF 不手写(高层 API 足够);bufferNum 数清;ReduceSum 后 V_S 同步;跨核 partial 独立 32B 槽 + SetScheduleMode(1)。
