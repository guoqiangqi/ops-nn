# 04 接口与 host 接线实现过程

接线模板：`ops-nn/matmul/quant_matmul_activation_quant/`（QMMAQ）。全部为新文件，无 ops-tensor 改动。

## 1. 接口设计（def / proto / aclnn 三处一致）

```
aclnnGroupedMatmulSituQuantGetWorkspaceSize(
    x, weight, deqScale, perTokenScale, groupList,          // 5 输入
    beta=4.0, linearBeta=25.0, activateLeft=true, groupListType=1,
    y, yScale,                                               // 2 输出
    workspaceSize*, executor*)
aclnnGroupedMatmulSituQuant(workspace, workspaceSize, executor, stream)
```

- **weight 契约**：aclTensor dtype=INT4、format=FRACTAL_NZ、shape=逻辑 3D (E,K,N)；GM 数据为
  legacy C0=64 KN-NZ int4 布局（= torch int32 5D (E,⌈N/64⌉,⌈K/16⌉,16,8) 载体重解释，零字节搬移）。
  infershape/tiling 都按 OriginShape 3D 解析；kernel 的 `ConvertNzTile` 按 (E,⌈N/64⌉,⌈K/16⌉,16,64)
  int4 语义读——同一字节流两种视图。
- **deqScale 契约**：uint64 = `(0x4000ULL<<32) | fp32_bits`（bit46 选 M1 模式；对齐 ops 仓
  `aclnnTransQuantParam` 与 ops-tensor UT `FIXPIPE_SCALE_ONE`）。shape (E,1,N)，KGroupCount=1。
- **无 bias**（13 号文档结论：MSD 框架上游以 weightAssistMatrix 折算）。
- infershape：`y=[totalM, N/2]`（N 必须偶数）、`yScale=[totalM]`；dtype 固定 INT8/FLOAT；
  支持未知 rank（`SetDim(0, -2)` 快速路径，QMMAQ 同款）。

## 2. def.cpp（`op_host/grouped_matmul_situ_quant_def.cpp`）

照抄 QMMAQ 的 `class OpDef + OP_ADD` 新式注册（不是老 `REG_OP`）：

- 5 输入 2 输出，dtype/format 单组合（INT4 只配 FRACTAL_NZ）；
- 4 属性：beta(Float,4.0)/linear_beta(Float,25.0)/activate_left(Bool,true)/group_list_type(Int,1)；
- `OpAICoreConfig config950` 六 flag 照抄 + `AddConfig("ascend950")`（gen_ops_info 的
  `check_op_supported` 会 grep 该字符串，缺失则 950 编译被跳过）；
- `ExtendCfgInfo("aclnnSupport.value", "support_aclnn")` 声明支持 aclnn 直调。

## 3. infershape.cpp

`IMPL_OP_INFERSHAPE(GroupedMatmulSituQuant).InferShape(fn).InferDataType(fn)`，注册于
`namespace Ops::NN::MatMul`（QMMAQ 同款）。函数内做 K 一致性、N 偶数校验。

## 4. tiling（`op_host/op_tiling/grouped_matmul_situ_quant_tiling.{h,cpp}`）

**不注册策略类**（QMMAQ 走 `REGISTER_TILING_TEMPLATE_WITH_ARCH` 是因为多策略路由；本算子单一实现，
函数式即可，K3 同款）。三个组成部分：

### 4.1 TilingParse（编译期 → CompileInfo）

```cpp
struct GmsqCompileInfo { aicNum, aivNum, ubSize, npuArch, socVersion[64]; };
TilingPrepareForGroupedMatmulSituQuant:
    platform_ascendc::PlatformAscendC p(platformInfoPtr);
    aicNum = p.GetCoreNumAic(); aivNum = p.GetCoreNumAiv(); ubSize = p.GetCoreMemSize(UB); ...
```

### 4.2 TilingFunc（运行期）

流程与来源：

| 步骤 | 来源 | 本算子取值（业务 shape） |
| --- | --- | --- |
| shape/dtype/attr 校验 | 自写（K3 `CheckInputShapesBF16` 的精神 + S8S4 的 shape 校验项） | x 2D、w 3D、scale numel=E·N、pts numel=M、gl numel=E、N 偶数、groupListType∈{0,1}、β≠0 |
| 段2 UB 校验 | K3 `CheckInputShapesBF16` 公式改造（tmpBuf 2H→4H） | `2H·2+2H·4+4H·4+H+32+1024 ≤ UB` |
| tile 常量 | S8S4 `SetBasicBlock` | baseM=baseN=256（min+CeilAlign16）、baseK=128、kAL1=kBL1=min(256,⌈K/256⌉·256)=256 |
| quantMode/quantGroupSize | 本算子核心修正（01 §2.2） | PERCHANNEL(0x2)、quantGroupSize=K=3584 |
| workspace 三段 | S8S4 `DoLibApiTiling` 的切分式（全 512B 对齐） | expanded=⌈K/16⌉·⌈N/32⌉·E=294MB；tile=aicNum·⌈256·256·2,512⌉；gmmOut=⌈M·N·2,512⌉=252MB |
| dsq 字段 | K3 tiling | rowLen=M、inputWidth=N、outputWidth=N/2、usedCoreNum=min(M,aivNum)、β/βl/activateLeft |
| BlockDim/ScheduleMode | swiglu_v2 `PostTiling` | `SetBlockDim(aicNum)` + `SetScheduleMode(1)`（kernel 内两次 SyncAll 要求全核常驻） |
| workspace 总量 | S8S4 `GetWorkspaceSize` | `workspaces[0] = 16MB 系统区 + userWorkspaceSize`（kernel 侧 `GetUserWorkspace()` 再减 16MB） |
| 落盘 | wqbmmv2 `PostTiling` 三步 | `SetDataSize(sizeof)` + `memcpy_s` 进 `GetRawTilingData()` |

### 4.3 注册

```cpp
IMPL_OP_OPTILING(GroupedMatmulSituQuant)
    .Tiling(GroupedMatmulSituQuantTilingFunc)
    .TilingParse<GmsqCompileInfo>(TilingPrepareForGroupedMatmulSituQuant);
```
（在 `namespace optiling` 内，QMMAQ 同款。）

**tiling key**：不用模板机制（单一 dtype/布局组合，无需 `ASCENDC_TPL_ARGS_DECL` 多 binary 枚举），
`GetTilingKey` 走默认 0；kernel 侧也不用 `TILING_KEY_IS` 分支（对比：K3 用 40000 是因为它单文件多
dtype 宏分段；QMMAQ 用模板 key 因为多 layout 组合）。这是有意简化——V2 若加 ND weight/转置组合，
再补 `*_tiling_key.h`（QMMAQ `quant_matmul_activation_quant_tiling_key.h` 的 4 参 DECL 是现成样例）。

## 5. op_api 两层

### 5.1 l0op 层（`op_api/grouped_matmul_situ_quant.{h,cpp}`）

QMMAQ 三件套照抄：

```cpp
OP_TYPE_REGISTER(GroupedMatmulSituQuant);
auto yOut = executor->AllocTensor({totalM, N/2}, ge::DT_INT8, FORMAT_ND);
auto yScaleOut = executor->AllocTensor({totalM}, ge::DT_FLOAT, FORMAT_ND);
INFER_SHAPE(GroupedMatmulSituQuant, OP_INPUT(x, weight, deqScale, perTokenScale, groupList),
            OP_OUTPUT(yOut, yScaleOut), OP_ATTR(beta, linearBeta, activateLeft, groupListType));
ADD_TO_LAUNCHER_LIST_AICORE(GroupedMatmulSituQuant, OP_INPUT(...), OP_OUTPUT(...), OP_ATTR(...));
```

注意：本算子**不做** `SetTensorToNDFormat/CovertDataContiguous` 之类输入预处理（weight 必须保持
FRACTAL_NZ 字节流原样；QMMAQ 有 ND 化预处理是因为它消费 fp8/fp4 ND）。输出 ViewCopy 到用户
y/yScale（框架自动处理非连续输出）。

### 5.2 aclnn 层（`op_api/aclnn_grouped_matmul_situ_quant.{h,cpp}`）

QMMAQ 两段式骨架照抄：`L2_DFX_PHASE_1/2` → CheckNotNull/CheckDtypeAndShape（本算子自己的一组
dtype/shape 校验，含 N 偶数）→ 空tensor 拒绝 → `CREATE_EXECUTOR()` → Common（l0op + 两个 ViewCopy）
→ `*workspaceSize = uniqueExecutor->GetWorkspaceSize()` → `ReleaseTo(executor)`；
执行段 `CommonOpExecutorRun`。workspace 大小完全由 tiling 上报（16MB + 550MB user），
aclnn 层不自算。

## 6. CMakeLists.txt（全仓唯一需要"登记"的文件）

```cmake
add_all_modules_sources(ACLNNTYPE aclnn_exclude)   # 自动收 op_api/op_host/op_graph/tests
add_kernel_sources(KERNEL_SRC arch35/grouped_matmul_situ_quant.cpp
                   COMPUTE_UNITS ascend950 AUTO_SYNC false)
```

- 顶层发现机制全自动（`add_category_subdirectory` glob matmul/ 子目录），无需改任何全局文件；
- **不需要** ini/json（ops-info 由 `gen_aclnn_with_opdef` 从 def.cpp 生成；binary json 由
  `ascendc_bin_param_build.py` 自动产出）；
- **不需要** tests CMake（`add_all_ut_sources` 自动收 `tests/ut/op_host/*.cpp`）；
- Blaze 头零配置（`common_copy` 把 `ops-tensor/include/blaze` 拷进 `tbe/ascendc/common/blaze`）。

## 7. tiling UT（`tests/ut/op_host/test_grouped_matmul_situ_quant_tiling.cpp`）

QMMAQ 的 `TilingContextFaker` 模式精简版（无 csv，两个用例）：

1. `businessShapeTiling`：业务全量 shape（21504/3584/6144/14）过 TilingParse+TilingFunc，断言
   base=256/256/128、quantGroupSize=3584、quantMode=0x2、usedCoreNum=64、workspace 三段精确值
   （294MB/4MB/252MB + 16MB 系统区）——把 04 §4.2 的计算式固化为回归；
2. `oddWeightNRejected`：N=33 拒绝（GRAPH_FAILED）。

平台信息用 QMMAQ 同款 `kAscend950CompileInfo` JSON（UB 245760/L1 512K/L0C 256K/32 cube+64 vector）。
