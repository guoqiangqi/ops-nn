# MuonBmmScaleAdd 算子实施计划

## 1. 文档目的

本文档基于 [01_operator_overview.md](./01_operator_overview.md) 给出 `MuonBmmScaleAdd` V1 的工程实施计划，覆盖：

- aclnn 两段式接口与参数校验；
- OpDef、图原型、InferShape 和 Level-0 launcher；
- Host tiling data、tiling key、任务切分和 ASW；
- `KERNEL_TYPE_MIX_AIC_1_2` 下的 AIC CubeCompute、AIV VecCompute/VF 与同步；
- M/N/K tail、物理 padding、buffer 和 workspace；
- Host UT、Tiling UT、Kernel UT/ST、精度和性能验收。

本文档用于定义跨模块实施顺序和总体验收，不承载各模块的全部代码细节，也不代表其中所有硬件接口已经验证。第 3 章列出的 Phase 0 项是主实现启动前的阻塞门禁；门禁验证结果应回填对应详细设计，再开始模块编码。

详细设计与补充参考文档拆分如下：

| 文档 | 负责范围 | 不负责范围 |
| --- | --- | --- |
| [03_tiling_implementation.md](./03_tiling_implementation.md) | Host Tiling、TilingData、mTile、task/ASW、key | aclnn 控制流、Kernel 指令、同步实现 |
| [04_aclnn_implementation.md](./04_aclnn_implementation.md) | aclnn、Level-0、参数校验、executor/workspace | Tiling 算法、Kernel 和同步 |
| [05_kernel_implementation.md](./05_kernel_implementation.md) | Kernel entry、Controller/Block、BasicBlock、CubeCompute、VecCompute/VF、tail | aclnn、Host Tiling、裸 CrossCore 同步 |
| [06_kernel_sync_implementation.md](./06_kernel_sync_implementation.md) | Kernel CrossCore 及其可见性同步协议 | MMAD、VF 数学、GM offset、aclnn |
| [07_asw_algorithm_reference.md](./07_asw_algorithm_reference.md) | `dual_level_quant_batch_matmul` ASW Host/Kernel 协同算法与源码校验 | Muon V1 实现契约、ASW 直接引入 |
| [08_asw_algorithm_implementation.md](./08_asw_algorithm_implementation.md) | 基于 BatchMatMulV3 的 Muon ASW Host/Kernel 实现契约 | Cube/Vec 指令和裸同步实现 |

约束优先级为：`01_operator_overview.md` > `08_asw_algorithm_implementation.md` 的调度契约 > 对应模块详细设计 > 本实施计划。`07_asw_algorithm_reference.md` 只是量化源码分析，不改写 V1 契约。模块间只通过明确的数据结构或语义接口连接，禁止在多个文档重复定义同一实现细节。

实现命名统一为：

- 算子名：`MuonBmmScaleAdd`
- API 名：`aclnnMuonBmmScaleAddGetWorkspaceSize`、`aclnnMuonBmmScaleAdd`
- 目录：`optim/muon_bmm_scale_add`

实现文件统一使用 `muon_bmm_scale_add_` 前缀。产品配置名和 kernel 类型以 Phase 0 验证结论为准。

## 2. V1 范围与总体架构

### 2.1 固定功能语义

```text
x1:   [Batch, M, K], BF16, ND
x2:   [Batch, K, N], BF16, ND
bias: [Batch, M, N], BF16, ND
y:    [Batch, M, N], BF16, ND

acc = bmm_fp32_acc(x1, x2)

if beta == nullptr:
  y = cast_bf16(alpha * fp32(bias) + acc)
else:
  y = cast_bf16(alpha * fp32(bias) + beta * acc)
```

`alpha` 是必选的 `float` 值参数；`beta` 是可选 FP32 `aclScalar`，所有 batch 共用同一组系数。

### 2.2 V1 非目标能力

V1 不支持：

- 任何 transpose 语义；V1 固定 `transA=false`、`transB=false`，不注册 transpose 属性；
- batch broadcast 或 bias broadcast；
- rank 不等于 3；
- 空维度；
- FP16、FP32 tensor 或量化 dtype；
- NZ 等非 ND 格式；
- 将显式 stride 下沉到 Kernel；aclnn 对 x1/x2/bias 无条件调用 Contiguous；
- y 与任一输入共享或重叠存储；
- alpha/beta tensor、per-token/per-group scale；
- 小 N 专用 tile；
- alpha/beta 数值为 0 或 1 的额外 kernel 特化。

### 2.3 唯一实施路线

实现独立、自包含的 `MuonBmmScaleAdd` 算子：

1. aclnn 层直接接收必选的 `float alpha`，并将可选的 `aclScalar beta` 转换为内部 `float/bool` 属性；
2. aclnn 接受连续或非连续的 x1/x2/bias，判空后不检查连续性，直接对三者分别调用 `l0op::Contiguous`；
3. 内部 Op 仅接收连续 ND `x1/x2/bias -> y`，y 必须连续；
4. Host tiling 生成专用 tile、Batch-aware ASW task 和 epilogue 信息；
5. 专用 MIX AIC 1:2 kernel 完成 BatchMatMul 和 fused epilogue；
6. Kernel/Tiling 自有 workspace 为 0，公开 aclnn `workspaceSize` 按 executor 的 Contiguous 中间张量实际需求返回。

不使用 `BatchMatMul + Mul + Mul + Add` 作为正式执行图，也不直接调用可能占用 CrossCore flag 的 Matmul 高阶 API。现有算子只作为框架、算法和测试范式参考。

## 3. Phase 0：实现前阻塞门禁

### 3.1 产品、kernel 类型和资源口径

在目标构建环境和板卡上确认：

1. `Ascend950`、`Ascend910_95` 在本仓构建系统中的 compute unit、SoC version 和 NPU arch 映射；
2. 两个目标产品是否支持 `KERNEL_TYPE_MIX_AIC_1_2`；
3. MIX 1:2 启动时 block dim 与 AIC/AIV 数量的关系；
4. CrossCore 同步模式、AIV0/AIV1 flag 地址空间和计数限制；
5. Fixpipe 是否能把一个 L0C tile 按两个独立逻辑 M 窗口输出到两个 AIV 本地空间；
6. 实际资源是否满足：
   - L1 不小于 512 KB；
   - L0A/L0B 各不小于 64 KB；
   - L0C 不小于 256 KB；
   - 每个 AIV 可用于本方案的本地空间不小于 256 KB。

Host tiling 必须通过 `platform_ascendc::PlatformAscendC` 读取真实资源。资源不足时返回 tiling 失败，不允许静默改成另一套 tile，否则会破坏 overview 已确定的 V1 性能模型。

### 3.2 float/aclScalar 到 kernel 的传递链

用最小算子验证以下固定链路：

```text
float alpha -> OP_ATTR(alpha) -----------------------+
                                                     +-> TilingContext attrs
const aclScalar *beta                                |
  -> nullptr: betaValue=1.0f ------------------------+
  -> 非空: betaValue=beta->ToFloat() -> OP_ATTR(beta)
  -> MuonBmmScaleAddTilingData.alpha/beta + tilingKey
  -> kernel
```

分别验证 `alpha` 值参数和非空 `beta` aclScalar，至少包括：正常有限值、`-0.0f`、NaN、`+Inf`、`-Inf`。V1 不额外拒绝这些 FP32 值，应保持框架和设备侧的 FP32 传递语义。

`beta == nullptr` 时 aclnn 固定下发：

```text
betaValue = 1.0f
key = NO_BETA
```

`beta != nullptr` 时下发其 FP32 值。由于不再传递来源信息，显式 beta=1 与 nullptr 一样选择 NO_BETA；其他值选择 HAS_BETA。

### 3.3 MIX AIC 1:2 同步微型验证

主 kernel 前先实现单独的同步微型用例，验证：

- AIC 与两个 AIV 的 logical core 映射；
- AIC→AIV0/AIV1 的 `ACC_READY`；
- AIV0/AIV1→AIC 的 `ACC_CONSUMED`；
- AIV1 flag offset（若目标平台确认为 `+16`）；
- 同一 logical core 连续处理多个 task 时 Set/Wait 配平；
- 每 core 超过 15 个 task 的场景不发生 flag credit 累积；
- 最后一轮 end drain；
- AIV 分片为空时仍能完成同步且不死锁。

未经验证前，本文不把具体 flag ID、`+16` 或 mode 编号视为最终 API。验证后将常量集中定义在 `muon_bmm_scale_add_sync.h`，业务代码不得散落裸 flag ID。

### 3.4 `mTile=150` 的 Fixpipe 与物理 padding

使用微型 kernel 验证：

```text
M = 300
mTile = 150
AIV0 logical rows = [0, 75)
AIV1 logical rows = [75, 150)
```

Cube/Fixpipe 若要求物理 M 对齐，必须对两个逻辑 AIV 分片分别计算物理尺寸和源窗口，不能把整个补齐后的物理 M 简单二分。验证内容包括：

- 两个 Fixpipe 源窗口的 L0C offset；
- 两个目标 AIV 的寻址方式；
- 目标 `accChunk` 均从 offset 0 开始；
- `nValid < 256` 时的物理行 stride；
- M tail 只覆盖 AIV0、同时覆盖 AIV0/AIV1 两类情况。

如果当前接口不能表达两个独立逻辑窗口，应先修订整体设计，不能在 AIV 侧用错位数据补救。

### 3.5 Contiguous 与存储重叠 API

确认 aclTensor 可用的：

- view shape、storage shape、view/storage format；
- data pointer、view offset、storage 范围；
- 共享 storage 判断。

固定方案为：

- 公开 aclnn 的 x1/x2/bias 可以连续，也可以是非连续 ND view；必选指针判空并创建 executor 后，aclnn 不检查连续性，固定调用三次 `l0op::Contiguous`；
- y 必须连续，不生成临时输出或 `ViewCopy`；
- 内部 Op/Tiling/Kernel 仅处理连续 ND，不带 stride 字段；
- 用户 y 与 x1/x2/bias 的重叠检查始终使用原始用户 view，不使用 Contiguous 返回的 tensor；
- 非连续 view 的 overlap 使用经验证的 storage 范围 API，地址、元素数、字节数和区间端点计算均检查溢出。

## 4. 计划目录与文件

```text
optim/muon_bmm_scale_add/
├── CMakeLists.txt
├── README.md
├── designFile/
│   ├── 01_operator_overview.md
│   ├── 02_implementation_plan.md
│   ├── 03_tiling_implementation.md
│   ├── 04_aclnn_implementation.md
│   ├── 05_kernel_implementation.md
│   ├── 06_kernel_sync_implementation.md
│   └── 07_asw_algorithm_reference.md
├── docs/
│   └── aclnnMuonBmmScaleAdd.md
├── examples/
│   └── arch35/
│       └── test_aclnn_muon_bmm_scale_add.cpp
├── op_graph/
│   ├── CMakeLists.txt
│   └── muon_bmm_scale_add_proto.h
├── op_host/
│   ├── CMakeLists.txt
│   ├── muon_bmm_scale_add_def.cpp
│   ├── muon_bmm_scale_add_infershape.cpp
│   ├── op_api/
│   │   ├── muon_bmm_scale_add.h
│   │   ├── muon_bmm_scale_add.cpp
│   │   ├── aclnn_muon_bmm_scale_add.h
│   │   └── aclnn_muon_bmm_scale_add.cpp
│   ├── op_tiling/
│   │   └── arch35/
│   │       ├── muon_bmm_scale_add_tiling.h
│   │       └── muon_bmm_scale_add_tiling.cpp
│   └── config/
│       └── <Phase 0 确认的产品目录>/
│           └── muon_bmm_scale_add_binary.json
├── op_kernel/
│   ├── CMakeLists.txt
│   ├── muon_bmm_scale_add.cpp
│   └── arch35/
│       ├── muon_bmm_scale_add_tiling_data.h
│       ├── muon_bmm_scale_add_tiling_key.h
│       ├── muon_bmm_scale_add_block.h
│       ├── muon_bmm_scale_add_basic_block_controller.h
│       ├── muon_bmm_scale_add_basic_block.h
│       ├── muon_bmm_scale_add_cube_compute.h
│       ├── muon_bmm_scale_add_cube_compute_tools.h
│       ├── muon_bmm_scale_add_vec_compute.h
│       ├── muon_bmm_scale_add_vf.h
│       └── muon_bmm_scale_add_sync.h
└── tests/
    ├── CMakeLists.txt
    ├── assets/
    │   └── golden.py
    ├── ut/
    │   ├── CMakeLists.txt
    │   ├── op_host/
    │   │   ├── CMakeLists.txt
    │   │   ├── test_aclnn_muon_bmm_scale_add.cpp
    │   │   ├── test_muon_bmm_scale_add_infershape.cpp
    │   │   └── test_muon_bmm_scale_add_tiling.cpp
    │   └── op_kernel/
    │       ├── CMakeLists.txt
    │       ├── muon_bmm_scale_add_tiling_def.h
    │       └── arch35/test_muon_bmm_scale_add.cpp
    └── st/
        └── aclnnMuonBmmScaleAdd/
            ├── atk_aclnnMuonBmmScaleAdd.json
            └── executor_aclnnMuonBmmScaleAdd.py
```

产品配置目录不得在 Phase 0 前同时假定 `ascend950` 和 `ascend910_95` 都是有效 compute unit；按仓库真实映射创建。

## 5. 构建、OpDef 与图原型

### 5.1 CMake 接入

- 顶层 `CMakeLists.txt` 沿用同级算子的子目录组织方式；`optim/CMakeLists.txt` 已自动发现子算子时不额外修改。
- `op_host/CMakeLists.txt` 使用 `add_modules_sources(... OPTYPE muon_bmm_scale_add ...)`。
- `op_graph/CMakeLists.txt` 使用 `add_graph_plugin_sources()`。
- `op_kernel/CMakeLists.txt` 使用 `add_kernel_sources`：
  - compute units 只写 Phase 0 已确认的产品；
  - `AUTO_SYNC false`，同步由 MuonBmmScaleAdd kernel 显式管理；
  - `--cce-no-dcache-flush`、`ENABLE_CV_COMM_VIA_SSBUF` 等选项仅在微型验证证明需要后加入，不能机械复制 FusedMatMul。

### 5.2 内部 Op 原型

`muon_bmm_scale_add_proto.h` 注册：

```text
Input x1:   required, BF16, ND
Input x2:   required, BF16, ND
Input bias: required, BF16, ND
Output y:   required, BF16, ND
Attr alpha: required float
Attr beta:  required float
```

不注册 transpose、broadcast、quant、cube math type、可选 bias 或其他 dtype。x1/x2 均按非转置语义解释，等价于固定 `transA=false`、`transB=false`。

### 5.3 OpDef

`muon_bmm_scale_add_def.cpp` 仅配置一组 BF16/ND 输入输出组合，并为 Phase 0 确认的平台添加 AICore config。动态 shape 可开启，但 rank 和维度关系仍由 aclnn、InferShape、tiling 三层限制。

### 5.4 InferShape

`muon_bmm_scale_add_infershape.cpp`：

1. 校验 context、必选输入输出描述和 alpha/beta 属性；
2. x1/x2/bias 均严格为 3D；
3. 已知维度满足：
   - x1=`[B,M,K]`；
   - x2=`[B,K,N]`；
   - bias=`[B,M,N]`；
4. 已知维度必须大于 0；
5. 输出设置为 `[B,M,N]`；
6. 不执行 broadcast 或 transpose 推导。

动态 shape 的未知维度处理遵循框架规范；未知 rank 不放宽为通用 BMM。

## 6. aclnn 与 Level-0 设计摘要

代码级控制流、校验 helper、错误码和 UT 见 [04_aclnn_implementation.md](./04_aclnn_implementation.md)。本节只保留跨模块契约。

- 公开签名严格使用 overview 定义的两段式接口；
- aclnn 负责完整参数、存储策略和重叠校验；
- aclnn 对 x1/x2/bias 无条件各调用一次 `l0op::Contiguous`，不使用 `IsContiguous()` 分支；
- `beta==nullptr` 下沉为 beta=1.0f，非空 beta 下沉实际 FP32 值；不传递 `has_beta`；
- Level-0 只加入一个 `MuonBmmScaleAdd` 节点并直接输出到用户 y；
- aclnn 固定发起三次 Contiguous 调用，实际节点和中间 tensor 由 `l0op::Contiguous`/executor 决定；不创建 Cast、ViewCopy、broadcast 或其他 fallback 子图；
- 第一段返回 executor/workspace，第二段只调用 `CommonOpExecutorRun`。

## 7. Host Tiling 设计摘要

完整 Host Tiling 设计见 [03_tiling_implementation.md](./03_tiling_implementation.md)。本计划只约束：

- 从平台读取真实 AIC/AIV 和 L1/L0/AIV 本地资源；
- 固定 `nTile=256`、`kL1Tile=128`、`kL0Tile=64`，只动态选择 mTile；
- task 只切 Batch/M/N，每个 task 完整计算 K；
- 使用 overview 的 M 方向均衡算法和 BatchMatMulV3 风格 ASW；
- TilingData 采用 8 字节对齐且 Host/Kernel 布局一致；
- Tiling 所见 x1/x2/bias 已由 aclnn 连续化，不下发 view stride；
- 仅定义 NO_BETA/HAS_BETA 两个 key；
- 资源不足、字段溢出或平台能力不满足时明确失败。

## 8. Kernel 总体结构摘要

Kernel entry、Controller/Block、BasicBlock、CubeCompute、VecCompute/VF、buffer 和 tail 的代码级设计见 [05_kernel_implementation.md](./05_kernel_implementation.md)。同步文件只通过语义接口接入 BasicBlock。

### 8.1 文件职责

- `muon_bmm_scale_add.cpp`：kernel entry、tiling 读取、两个 key 的模板分发；
- `muon_bmm_scale_add_basic_block_controller.h`：logical core 初始化、ASW round/valid 调度和 BasicBlock 驱动；
- `muon_bmm_scale_add_block.h`：task/ASW 坐标、tail、GM offset 和调度状态；
- `muon_bmm_scale_add_basic_block.h`：单 task 生命周期、AIC/AIV 分支以及 Cube/Vec/Sync 编排；
- `muon_bmm_scale_add_cube_compute.h`：AIC GM/L1/L0 数据通路和核内 event；
- `muon_bmm_scale_add_cube_compute_tools.h`：无状态 Cube 参数和指令 helper；
- `muon_bmm_scale_add_vec_compute.h`：AIV GM/UB 数据通路、VF 调用、写回和核内 event；
- `muon_bmm_scale_add_vf.h`：`HAS_BETA` 编译期融合数学；
- `muon_bmm_scale_add_sync.h`：CrossCore flag、ready/consumed 可见性和语义 wrapper。

### 8.2 Logical core 与 task 解码

MIX block/sub-block 映射由 Phase 0 验证并封装为统一 logical core helper。AIC、AIV0、AIV1 使用同一 ASW round/valid/task 序列；Controller 管理 round，task 解码、ASW、offset 和 tail 计算只在 Block 中实现。

## 9. AIC CubeCompute 设计

- K 维在 AIC 内完成 FP32 累加；
- L1 按 128 分块，L0A/L0B 按 64 双缓冲；
- K tail 明确补 0，M/N 无效区不写回；
- Fixpipe 按 AIV0/AIV1 两个逻辑 M 窗口分别输出；
- accChunk 覆盖前和输出后的握手只调用同步抽象。

## 10. AIV VecCompute/VF

- 两个 AIV 按逻辑 M 轴平分一个输出 tile；
- 单 AIV 固定使用 accChunk 128 KiB、biasChunk 64 KiB、outChunk 64 KiB；
- bias 可在 acc ready 前搬入，VF 消费 acc 后生成 BF16 outChunk；
- NO_BETA/HAS_BETA 使用两个编译期 VF，no-beta 不加载 beta；
- 空分片不搬运、不计算、不写回，但仍参与同步。

## 11. 同步状态机摘要

完整状态机、flag 所有权、pipe 可见性、空分片和压力测试见 [06_kernel_sync_implementation.md](./06_kernel_sync_implementation.md)。本节只保留 ready/consumed 的跨模块语义。

| 事件 | 方向 | Producer | Consumer | 作用 |
| --- | --- | --- | --- | --- |
| `ACC_READY` | AIC→AIV | Fixpipe | VF | 当前 task 的 acc 分片可读 |
| `ACC_CONSUMED` | AIV→AIC | VF | Fixpipe/AIC | acc 分片已消费，可覆盖 |

协议采用无初始 credit、逐 task ready/consumed 和最后 task end drain。每个 logical core 有 T 个 task 时，两个 AIV 各自的 ready Set/Wait 和 consumed Set/Wait 均为 T；tail 和空分片不能改变同步次数。

## 12. Tail、物理 padding 与连续地址

- 每层明确区分逻辑有效尺寸和物理对齐尺寸；
- GM 只访问有效矩形，K padding 为 0，M/N 无效区不写回；
- 两个 AIV 的逻辑 M 窗口独立计算物理 Fixpipe 参数；
- Kernel 只使用连续 ND 偏移，非连续 x1/x2/bias 由 aclnn Contiguous 节点在入队前规整；
- Kernel UT 使用 guard/canary 检查 M/N/K 联合 tail。

## 13. Workspace 策略

Kernel/Tiling 自有 workspace 为 0；aclnn 固定调用三次 `l0op::Contiguous`，公开 workspace 按 executor 实际图返回。不得根据输入连续性推断节点数、中间 tensor 或 workspace。

不做 Cast/ViewCopy，不调用外部 Matmul executor；K 维仍在 L0C 内完成累加，epilogue 使用 AIV 本地空间。第一段接口必须使用 `uniqueExecutor->GetWorkspaceSize()`，不得硬编码为 0。

## 14. 复用边界

### 14.1 直接复用的框架模式

1. `matmul/batch_mat_mul_v3/op_host/op_api/aclnn_baddbmm.cpp`
   - 两段式 executor 生命周期；
   - `CHECK_RET`、`OP_CHECK_*`、DFX 和 `CommonOpExecutorRun` 组织。
2. `matmul/batch_mat_mul_v3/op_host/op_tiling/batch_mat_mul_v3_tiling.cpp`
   - `PlatformAscendC` 资源解析；
   - tiling 注册和 parse 结构。
3. `matmul/fused_mat_mul/op_host/fused_mat_mul_def.cpp`
   - BF16/ND OpDef 与平台配置写法。
4. `matmul/fused_mat_mul/op_kernel/fused_mat_mul.cpp`
   - fused key 的编译期 epilogue dispatch 思路。
5. 现有 tiling UT
   - 校验 tiling key、block dim、raw tiling data、workspace。

### 14.2 只参考、不直接复用

1. `matmul/common/cmct/epilogue/fusion/fusion_add.h`
   - 参考 BF16→FP32 和 epilogue 管线；
   - 不直接实例化，因其不支持 MuonBmmScaleAdd 的 alpha/beta 语义和固定本地布局。
2. CMCT tail scheduler
   - 参考合法尾块坐标；
   - MuonBmmScaleAdd 仍使用 overview 固定的 mTile 均衡算法。
3. BatchMatMulV3 ASW
   - 复用 Batch 外层展开、动态窗口长度、M 窗口内优先和 N 蛇形坐标；
   - 不复用其通用 Matmul API、broadcast、split-K、workspace 或 bias 语义。
4. MIX kernel 同步实现
   - 参考 logical core 和 ready/consumed 生命周期；
   - 不直接实例化可能带不同 buffer/flag 假设的 kernel 类。

### 14.3 明确禁止机械复制

- Baddbmm 的 broadcast、empty tensor、fallback、Cast、ViewCopy 和 inplace；
- FusedMatMul 的通用 add/mul/x3 broadcast；
- Quant MatMul 的 scale tensor、group scale、反量化和量化 tiling key；
- 任何会与自定义 CrossCore flag 冲突的高阶 Matmul API。

## 15. 测试计划

### 15.1 aclnn UT

合法 case：

- beta=nullptr；
- beta=0/1/-1/random；
- alpha=0/1/-1/random；
- alpha/beta 特殊 FP32 值；
- Batch=1/2/8/32；
- x1/x2/bias 连续性的 8 种组合，非连续组合与全连续数值一致；
- 所有连续性组合均发起三次 Contiguous 调用，workspace 与 executor 实际需求一致。

异常 case：

- x1/x2/bias/y/workspaceSize/executor 各自为空；alpha 是值参数，不设计空指针用例；
- 非空 beta 的 aclScalar dtype 非 FP32（alpha 由函数签名固定为 float，无 dtype 异常分支）；
- 任一 tensor 非 BF16；
- rank=2/4；
- 任一维度为 0；
- batch/K/bias/y shape 不匹配；
- 非 ND；
- y 非连续；
- y 与 x1/x2/bias 完全重叠或部分重叠；
- 相邻但不重叠地址不得误报；
- 尺寸/字节偏移溢出。

### 15.2 InferShape UT

- 正确输出 `[B,M,N]`；
- rank、batch、K、bias 关系错误；
- 0 维度；
- 动态 shape 的已知/未知边界；
- attrs 数量和类型。

### 15.3 Tiling UT

- `M=300 -> 150+150`；
- M 边界：1/2、31/32/33、63/64/65、127/128/129、255/256/257、299/300/301、511/512/513；
- task 数、active core 和轮转覆盖；
- ASW Batch/M/N 坐标双射和尾轮 invalid core 过滤；
- NO_BETA/HAS_BETA key；
- beta 空指针与 beta 数值 1 的 key 差异；
- 固定 n/k tile 和 buffer 数；
- Tiling/Kernel 自有 workspace=0；
- 资源不足和算术溢出明确失败。

### 15.4 Kernel UT/ST shape 矩阵

- M/N/K：1、2、8、15/16/17、31/32/33、63/64/65、127/128/129、255/256/257；
- N/K：511/512/513；
- M：149/150/151、299/300/301；
- Batch：1/2/8/32；
- M/N/K 联合 tail；
- AIV1 空分片；
- M tail 只落一个 AIV 和同时落两个 AIV；
- taskNum 小于、等于、大于 core 数；
- taskNum 不能整除 core 数；
- 单 logical core 超过 15 个 task；
- 多 stream、连续重复压力测试和超时检测；
- 输入含正数、负数、0、较大 BF16 值、NaN/Inf。

Golden：

```python
acc = torch.bmm(x1.float(), x2.float())
if beta is None:
    ref = alpha * bias.float() + acc
else:
    ref = alpha * bias.float() + beta * acc
ref = ref.to(torch.bfloat16)
```

初始阈值：`atol=2e-2, rtol=2e-2`；NaN/Inf 使用单独传播规则。阈值只能依据目标平台误差分布调整，不能为单个异常 case 任意放宽。

### 15.5 编译产物验收

- 两个 tiling key 均生成 kernel；
- no-beta kernel 不包含 beta load/multiply；
- has-beta kernel 包含 acc 缩放；
- VF hot loop 不包含运行时模式条件跳转。

### 15.6 同步验收

Debug 版本统计每个 task 的 ready/consumed 次数，与 [06_kernel_sync_implementation.md](./06_kernel_sync_implementation.md) 第 8 章配平表一致；发布版本移除统计。所有空分片、tail、多 task 和重复执行 case 不得死锁或超时。

## 16. 性能验收

对比：

```text
MuonBmmScaleAdd
vs.
BatchMatMul + Mul(alpha,bias) + Mul(beta,acc) + Add
```

no-beta 场景对比：

```text
MuonBmmScaleAdd no-beta
vs.
BatchMatMul + Mul(alpha,bias) + Add
```

采集：

- aclnn 端到端延迟；
- kernel 时间；
- GM 读写量；
- AIC/AIV 利用率；
- task 铺核率；
- no-beta/has-beta epilogue 时间；
- `M=300` 的 150+150 负载均衡情况。

V1 验收要求：

- Kernel/Tiling 自有 workspace=0，aclnn workspace 与三次 Contiguous 调用后的 executor 实际需求一致；
- x1/x2/bias 的所有连续性组合数值正确，aclnn 不执行连续性检查；
- no-beta 无 beta 乘法；
- 无越界、无同步超时；
- BF16 精度满足确认后的阈值；
- 相比拆分路径减少中间结果 GM 读写；
- 性能不达标时优先优化搬运、Fixpipe 和 VF，不临时增加 broadcast、小 N、多 dtype 或大量新 key。

## 17. 实施顺序与阶段出口

### Phase A：门禁验证

输出：产品/资源记录、float alpha/aclScalar beta 属性链路样例、同步微型用例、Fixpipe 150/75 分片结论、`l0op::Contiguous` 和 storage-overlap API 结论。

出口：第 3 章全部有明确验证结果；失败项已回修设计。

### Phase B：框架骨架

输出：CMake、OpDef、proto、InferShape、Level-0、aclnn、最小 Host UT。

出口：注册可发现；参数校验通过；executor 可生成。

### Phase C：Host tiling

输出：CompileInfo、TilingData、两个 key、mTile/ASW/task 算法和 Tiling UT。

出口：所有 golden tiling、资源失败和 Tiling 自有 workspace=0 检查通过。

### Phase D：Kernel 基础功能

输出：Controller/Block、BasicBlock、AIC CubeCompute/Tools、AIV VecCompute/VF、同步、tail；先小 shape，再完整矩阵。

出口：功能、精度、越界和死锁检查通过。

### Phase E：集成和性能

输出：aclnn ST、构建产物检查、性能基线和调优记录。

出口：满足第 15、16 章全部验收条件。

## 18. 风险清单

| 风险 | 处理 |
| --- | --- |
| 产品名/arch35 映射与预期不一致 | Phase 0 后再创建 product config 和 compute units |
| 实际 L0C/AIV local 小于设计值 | Tiling 失败并回修设计，不静默降 tile |
| MIX 1:2 或 CrossCore 模式不支持 | 同步微型 kernel 先行 |
| AIV1 flag 映射错误 | 验证后集中封装，禁止裸 ID |
| Set/Wait 不配平导致死锁 | 无初始 credit、逐 task 消费、结束 drain、空分片同步 |
| `mTile=150` 物理对齐导致分片错位 | 两个逻辑窗口分别 Fixpipe，先做微型验证 |
| K tail dummy 污染结果 | 目标物理区先清零，显式零填充 |
| 256 KB 本地空间无额外 FP32 bias 区 | BF16→FP32 在 VF 寄存器/小块内完成 |
| 非连续输入被 Kernel 按连续误读 | aclnn 对 x1/x2/bias 无条件执行 Contiguous，Level-0 只传返回 tensor |
| Contiguous workspace 未返回 | 公开 workspace 始终使用 `uniqueExecutor->GetWorkspaceSize()` |
| 部分重叠 view 漏检 | 按 Phase 0 确认的 storage 范围 API 和存储策略判断 |
| no-beta 被编译成运行时分支 | 独立 key/模板并检查 IR/反汇编 |
| 大 shape 地址或 task 乘积溢出 | aclnn 和 tiling 双层 checked arithmetic |

## 19. 后续 V2 方向

仅在 V1 验收后评估：

- transpose；
- batch/bias broadcast；
- Kernel 显式 stride 支持（V1 由 aclnn 无条件调用 Contiguous 规整输入）；
- 小 N 专用 tile；
- 更多 dtype；
- alpha/beta 数值特化；
- 更多产品或 kernel 类型。

这些能力不得提前混入 V1 的接口、tiling key 或 kernel 分支。
