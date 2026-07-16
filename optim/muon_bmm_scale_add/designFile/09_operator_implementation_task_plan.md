# MuonBmmScaleAdd 算子实现 Task 计划

## 1. 文档定位

本文是从当前设计状态开始，实现并交付 `MuonBmmScaleAdd` 算子的执行台账。它回答以下问题：

- 下一步具体做什么；
- 每个 task 依赖什么；
- 需要生成哪些代码、测试和验证记录；
- 什么证据可以将 task 标记为完成；
- 哪些问题未闭环前禁止继续实现。

本文不重新定义算子语义，也不替代详细设计。设计依据的优先级如下：

1. [01_operator_overview.md](./01_operator_overview.md) 是 V1 功能和接口的主要基准，禁止在实现过程中自行修改；若发现其内容存在问题或实现证据要求改变其结论，必须先征求用户意见。
2. [02_implementation_plan.md](./02_implementation_plan.md) 定义总体实施路线和计划目录。
3. [03_tiling_implementation.md](./03_tiling_implementation.md) 定义 Host Tiling、TilingData 和 key。
4. [04_aclnn_implementation.md](./04_aclnn_implementation.md) 定义 aclnn 与 Level-0。
5. [05_kernel_implementation.md](./05_kernel_implementation.md) 定义 Kernel 分层、buffer、Cube 和 Vec。
6. [06_kernel_sync_implementation.md](./06_kernel_sync_implementation.md) 定义 AIC/AIV CrossCore 同步。
7. [08_asw_algorithm_implementation.md](./08_asw_algorithm_implementation.md) 定义本算子实际采用的 ASW；[07_asw_algorithm_reference.md](./07_asw_algorithm_reference.md) 只用于理解参考算子，不是实现契约。

当前状态：`IMPLEMENTATION_IN_PROGRESS / BOARD_VALIDATION_PENDING`。Graph、Host Tiling、aclnn/Level-0、Kernel 分层和基础测试/构建骨架已经创建；CANN 编译和板端同步、资源、精度验证尚未完成。用户已确认当前代码阶段按每 AIV 256 KiB 本地空间设计，后续上板时必须重新核对物理容量。

## 2. V1 不可偏离的基线

| 项目 | 固定结论 |
| --- | --- |
| 数学语义 | `y = alpha * bias + beta * batch_matmul(x1, x2)`；`beta==nullptr` 时数学值为 1，但走 no-beta 编译期路径 |
| Shape | x1=`[Batch,M,K]`，x2=`[Batch,K,N]`，bias/y=`[Batch,M,N]` |
| Dtype | x1/x2/bias/y 均为 BF16；MMAD 和 epilogue 使用 FP32；最终 cast BF16 |
| Format | 连续 ND；`transA=false`、`transB=false` |
| Broadcast | V1 不支持 Batch 或 bias broadcast |
| In-place | y 不允许与 x1/x2/bias 完全或部分重叠 |
| Contiguous | aclnn 判空并创建 executor 后，无条件对 x1/x2/bias 各调用一次 `l0op::Contiguous`，不调用 `IsContiguous()` |
| 输出 | y 必须连续，不创建临时输出或 `ViewCopy` |
| Scalar | alpha 是必选 `float`；beta 是可空、非空时必须为 FP32 的 `aclScalar` |
| Tile | nTile=256，kL1Tile=128，kL0Tile=64；mTile 为 2..256 的偶数候选 |
| 调度 | Batch 外层、M window 内优先、N 蛇形；尾轮先判断 `taskId < taskNum` |
| 目标资源 | 目标板预期 32 个 AIC；运行时 core 数必须来自平台，禁止硬编码 32 |
| Kernel 类型 | 目标为 `KERNEL_TYPE_MIX_AIC_1_2`，一个 logical core 对应 1 AIC + 2 AIV |
| Key | 仅 `NO_BETA`、`HAS_BETA` 两个 key |
| Workspace | Tiling/Kernel 自有 workspace=0；公开 aclnn workspace 取三次 Contiguous 后 executor 的实际需求 |
| 命名 | 所有新增文件、类型和符号统一使用 `muon_bmm_scale_add`，禁止 `moun_*` |

实现若需要增加 transpose、broadcast、小 N tile、其他 dtype、split-K、额外 key 或 fallback 图，必须作为 V2 变更单独评审，不能混入本计划。

## 3. 状态和维护规则

Task 状态只允许使用：

| 状态 | 含义 |
| --- | --- |
| `TODO` | 尚未开始 |
| `DOING` | 正在执行，必须在执行记录中写明负责人和当前证据 |
| `BLOCKED` | 依赖、平台能力或设计决策未闭环，必须登记阻塞原因 |
| `DONE` | 代码、测试和完成证据均已提交，且所在 Gate 满足出口条件 |

维护规则：

1. Task 完成时同时更新状态、证据路径和执行记录，不能只修改状态文字。
2. Phase 0 结论必须来自最小样例、编译结果或板端数据，不能仅凭相似算子源码推断。
3. 参考算子的文件布局和控制层可以复用；裸 flag ID、sync mode、buffer 假设、transpose/NZ 参数和 workspace 早退逻辑不能机械复制。
4. 任一实现结论与 `01_operator_overview.md` 冲突时停止相关 task，记录问题并征求用户意见。
5. 用户已有或同时产生的无关修改不得回退。

## 4. Gate 与依赖关系

```text
G0 Phase 0 平台与 API 门禁
  -> G1 工程骨架与构建接线
       -> G2 aclnn / Level-0 --------+
       -> G3 Host Tiling / ASW      |
            -> G4 Kernel 控制层     |
                 -> G5 Cube/Vec/Sync|
G2 + G3 + G5 -> G6 Kernel 与 aclnn 集成
                 -> G7 完整验证
                      -> G8 性能与交付
```

| Gate | 出口条件 |
| --- | --- |
| G0 | 产品、资源、MIX 1:2、CrossCore、Cube/Fixpipe、AIV local、Contiguous/overlap API 均有可审计证据 |
| G1 | 目录、CMake、产品配置骨架和最小占位源文件可被构建系统发现并编译 |
| G2 | Proto、OpDef、InferShape、aclnn/Level-0 和最小 Host UT 通过；executor、workspace、连续化和 overlap 契约闭合 |
| G3 | Tiling/ASW UT 通过；Host/Kernel ABI、key、blockDim 和坐标双射闭合 |
| G4 | Entry、LogicalCore、Controller、Block、BasicBlock 接口和 CPU 模型通过 |
| G5 | Cube、Vec/VF、核内 event、CrossCore 同步、tail 和 End drain 通过组件测试 |
| G6 | 两个 key 的 Kernel、直接 Op 和 aclnn 端到端小规模用例可运行 |
| G7 | 强制测试矩阵、压力、越界、同步、IR、静态检查、多 SoC CI 和 coverage 全部通过 |
| G8 | 性能基线、回归阈值、包、示例、文档和风险清单全部收口 |

## 5. 计划产物

| 模块 | 主要产物 |
| --- | --- |
| 根目录 | `CMakeLists.txt`、`README.md` |
| Graph | `op_graph/CMakeLists.txt`、`muon_bmm_scale_add_proto.h` |
| Host | `op_host/CMakeLists.txt`、OpDef、InferShape、产品 binary JSON |
| aclnn/Level-0 | `muon_bmm_scale_add.{h,cpp}`、`aclnn_muon_bmm_scale_add.{h,cpp}` |
| Tiling | `op_host/op_tiling/arch35/muon_bmm_scale_add_tiling.{h,cpp}` |
| Kernel ABI | `muon_bmm_scale_add_tiling_data.h`、`muon_bmm_scale_add_tiling_key.h` |
| Kernel 控制层 | entry、BasicBlockController、Block、BasicBlock |
| Kernel 计算层 | CubeCompute、CubeComputeTools、VecCompute、VF、Sync |
| 测试 | golden、Host UT、Kernel UT、同步微型 Kernel、ST、性能脚本与报告 |
| 交付 | aclnn 文档、arch35 示例、安装包验证记录、最终测试与性能报告 |

正式文件中只有 `muon_bmm_scale_add_tiling_data.h` 是生产 ABI；测试目录可以使用 `muon_bmm_scale_add_tiling_def.h` 作为 UT adapter，但不得让两者成为两套独立定义。

## 6. 详细 Task

### 6.1 P0：实现前阻塞门禁

目标：在写正式实现前证明平台和 API 能支撑设计。P0 产物统一放入后续创建的 `designFile/phase0/`，至少包含源码、命令、环境版本、原始输出和结论。

| 状态 | ID | Task | 前置 | 完成证据 |
| --- | --- | --- | --- | --- |
| BLOCKED | P0-01 | 确认 Ascend950/Ascend910_95 的构建名、SoC、NPU arch、compute unit、binary config 目录和打包命令 | 无 | 产品能力矩阵；目标 `--soc` 可完成最小 opgraph/ophost/opapi/opkernel/package 构建 |
| BLOCKED | P0-02 | 读取真实 AIC/AIV 数量和 L1/L0A/L0B/L0C/AIV local 资源 | P0-01 | 记录实际 32 AIC/64 AIV 或真实值；确认 512/64/64/256 KiB 和每 AIV 256 KiB 是否成立；资源不足时形成设计阻塞 |
| BLOCKED | P0-03 | 验证 `KERNEL_TYPE_MIX_AIC_1_2`、blockDim 语义、AIC/AIV 编译宏、block/sub-block index 和 task ratio | P0-01 | 最小 MIX Kernel 输出 AIC/AIV0/AIV1 到同一 logicalCoreId 的映射表 |
| TODO | P0-04 | 验证 alpha/beta/hasBeta 从 aclnn 到 Attr、TilingData 和 Kernel 的传递链 | P0-01 | 覆盖有限值、-0、NaN、+Inf、-Inf；nullptr 为 `1.0,false,NO_BETA`，任意非空 beta 为 `true,HAS_BETA` |
| TODO | P0-05 | 验证对连续和非连续 tensor 无条件调用 `l0op::Contiguous`、三次调用的 executor/workspace 和用户 y 直出能力 | P0-01 | 连续/非连续最小样例、三次调用记录、Level-0 单节点直出 y 结果 |
| TODO | P0-06 | 确认原始 view 的 storage identity、offset、范围和部分重叠检测 API | P0-05 | 完全重叠、部分重叠、相邻不重叠和地址溢出样例；若 API 不足，形成需用户批准的保守策略 |
| TODO | P0-07 | 验证 BF16 ND/ND 的 GM->L1、L1->L0A/B、MMAD FP32 累加 API 和 M/N/K 物理对齐 | P0-02 | M/N/K 单独与联合 tail；K=1/63/64/65/127/128/129；padding 为 0 且 GM 无越界 |
| TODO | P0-08 | 验证 `mTile=150` 时 L0C 到 AIV0/AIV1 的两个独立 Fixpipe 窗口 | P0-02,P0-07 | `[0,75)`、`[75,150)`，两个 accChunk 均从 offset 0 开始；覆盖 N tail、AIV1 空分片和两类 M tail |
| BLOCKED | P0-09 | 实现 AIC/AIV CrossCore 同步微型 Kernel，确认四通道 mode/flag/pipe/AIV1 offset/credit 语义 | P0-02,P0-03 | T=0/1/2/15/16/17/31/32、不同延迟、空分片、连续 launch、多 stream；`Set=Wait=T`、outstanding<=1、End 无残留 |
| TODO | P0-10 | 建立 AIC 核内 event ledger：单份 L1 A/B 复用、L0A/L0B ping-pong 的 Init/Run/End | P0-07 | 明确 MTE2->MTE1、MTE1->MTE2、MTE1_M、M_MTE1 的 event ID、所有者和配平表；K tail 不丢 token |
| TODO | P0-11 | 验证单 L0C 和 AIV 三段单 buffer 的完整生命周期 | P0-02,P0-08,P0-09,P0-10 | 最终 MMAD->Fixpipe->下一 task 覆盖的机制；bias MTE2/V 和 out V/MTE3 的初始 token、空分片、End drain；BF16 cast/NaN/Inf/-0 行为 |
| TODO | P0-12 | 汇总 P0 结论并关闭文档契约未决项 | P0-01..P0-11 | 决定 L1 检查口径、AIV local 物理名称、dynamic shape 未知维行为、Task GM base 字段、ST 框架和性能测量口径；若需改 01，先征求用户意见 |

G0 检查：

- [ ] 不把 `ascend950` 与 `ascend910_95` 名称映射当作已知事实。
- [ ] 不把设计中的 256 KiB AIV local 直接等同 UB；相似环境中可能只有 245760 bytes。
- [ ] 不在 P0-09 前固化 `+16`、sync mode 或 flag ID。
- [ ] 不用参考算子的三 L0C/unitFlag 证明本算子的单 L0C 正确。
- [ ] 不在 P0-10 前只实现 L0 ping-pong 而遗漏单份 L1 A/B 的覆盖保护。

### 6.2 P1：工程骨架与构建接线

| 状态 | ID | Task | 前置 | 完成证据 |
| --- | --- | --- | --- | --- |
| TODO | P1-01 | 按第 5 章创建目录和空骨架，不复制无关算子能力 | P0-01,P0-12 | `rg --files optim/muon_bmm_scale_add` 与计划目录一致 |
| TODO | P1-02 | 接入根、op_graph、op_host、op_kernel、tests CMake | P1-01 | 配置阶段能发现全部源文件；`optim/CMakeLists.txt` 自动发现时不做重复修改 |
| TODO | P1-03 | 创建 P0 确认产品的 binary JSON 和 Kernel compute unit 配置 | P0-01,P1-02 | 配置目录、OpDef 产品名、kernel 产物产品名一致 |
| TODO | P1-04 | 统一 copyright、include guard、namespace、snake_case 文件名和 CamelCase 类型名 | P1-01 | 仓内格式/许可证检查通过；`rg -n 'moun_' optim/muon_bmm_scale_add --glob '!**/designFile/**'` 为 0 |
| TODO | P1-05 | 创建 Host/Kernel/测试最小可编译占位入口 | P1-02 | opgraph/ophost/opapi/opkernel 各自 smoke build 通过，不返回伪成功结果 |
| TODO | P1-06 | 固化本算子的构建、UT、ST、打包命令到 README 或执行记录 | P1-05 | 新环境按记录可重复完成相同构建；命令使用 P0 确认的 `--soc` |

### 6.3 P2：Proto、OpDef、InferShape、aclnn 与 Level-0

| 状态 | ID | Task | 前置 | 完成证据 |
| --- | --- | --- | --- | --- |
| TODO | P2-01 | 实现内部 Op Proto：x1/x2/bias/y 和 required attrs alpha/beta/has_beta | P1-02,P0-04 | 只有 BF16/ND 和三个 attr；不存在 trans、broadcast、quant 或其他 dtype |
| TODO | P2-02 | 实现 OpDef 和平台 AICore config | P1-03,P2-01 | 注册可发现；ops-info/binary config 只有唯一 dtype/format 组合 |
| TODO | P2-03 | 实现 InferShape 的 rank、正维、B/K/bias 关系和动态维策略 | P0-12,P2-01 | 合法输出 `[B,M,N]`；rank2/4、0 维、已知维冲突失败；未知维 UT 固定行为 |
| TODO | P2-04 | 实现 Level-0 声明、`OP_TYPE_REGISTER`、InferShape 和单节点 launcher | P2-01..P2-03 | 只加入一个 MuonBmmScaleAdd 节点，输入为三个 Contiguous 结果，输出直接使用用户 y |
| TODO | P2-05 | 实现公开 aclnn 头文件和两段式精确签名 | P1-05 | alpha 为值参数、beta 唯一可空业务参数；导出符号和文档一致 |
| TODO | P2-06 | 实现第一段的空指针、三次无条件 Contiguous、shape/dtype/format/y 连续校验 | P0-05,P2-05 | 不调用 `IsContiguous()`；三次调用逐一判空；beta 非空必须精确 FP32 |
| TODO | P2-07 | 实现原始 view overlap、checked arithmetic 和 alpha/beta 下沉 | P0-04,P0-06,P2-06 | overlap 不使用 Contiguous 结果；相邻地址不误报；beta nullptr 与非空 1 选择不同 key |
| TODO | P2-08 | 实现 executor/workspace 返回和第二段 `CommonOpExecutorRun` | P2-04,P2-06,P2-07 | 第一段成功后用 `GetWorkspaceSize()`/`ReleaseTo`；失败不返回半初始化 executor；第二段只执行 executor |
| TODO | P2-09 | 实现 aclnn/Level-0 的 DFX、错误码和关键失败日志 | P2-04..P2-08 | 错误能区分空指针、shape/dtype/format、overlap、scalar 和 launcher/executor 失败；日志不改变控制流 |
| TODO | P2-10 | 建立最小 aclnn、Level-0 和 InferShape UT | P2-01..P2-09 | 合法静态 shape、beta 两路径、三次 Contiguous、基础失败路径和 executor 生命周期通过；完整矩阵留在 P8 |

G2 检查：

- [ ] 不拼接 BatchMatMul/Mul/Add fallback 图。
- [ ] 不创建 Cast、ViewCopy、broadcast 或 device scalar。
- [ ] 不因节点 workspace=0 将公开 aclnn workspace 硬编码为 0。
- [ ] x1/x2/bias 的连续性 8 种组合都执行三次 Contiguous。

### 6.4 P3：Host Tiling、TilingData 和 ASW

| 状态 | ID | Task | 前置 | 完成证据 |
| --- | --- | --- | --- | --- |
| TODO | P3-01 | 定义唯一的 TilingData ABI、CompileInfo 和两个 tiling key | P0-02,P0-04,P0-12 | 结构 8 字节对齐；Host/Kernel `sizeof/offsetof/raw bytes` 一致；仅 NO_BETA/HAS_BETA |
| TODO | P3-02 | 实现 TilingParse，读取真实 AIC/AIV 和 L1/L0/AIV local 能力 | P0-01,P0-02,P3-01 | 平台/资源不足明确失败，不静默更换 tile 或返回占位成功 |
| TODO | P3-03 | 实现直接图路径的 context、BF16/ND/rank3/shape/attr 二次校验 | P2-01,P3-01 | 不读取 trans attr、不接受 broadcast、不下发 stride；attr 索引固定且必选 |
| TODO | P3-04 | 实现所有元素数、task、offset、字节数和窄化的 checked arithmetic | P3-03 | 溢出在运算前被拒绝；Kernel 不接收截断的 32 位地址或 task 字段 |
| TODO | P3-05 | 实现偶数 mTile 候选搜索和固定 n/k/buffer 参数 | P3-02,P3-04 | 给定 `targetMBlockNum=2` 时 `M=300 -> 150+150`；边界候选稳定且资源不超限 |
| TODO | P3-06 | 实现 taskNum、activeCoreNum、roundNum 和 blockDim | P3-04,P3-05 | `active=min(platformCoreNum,taskNum)`；32 只作为平台输入；task 小于/等于/大于 core 均正确 |
| TODO | P3-07 | 实现 BatchMatMulV3 风格 ASW window、M window 和 N 蛇形 | P3-06 | window 基于平台 coreNum；32 AIC 时为 4；Batch 外层；无 unsigned 下溢 |
| TODO | P3-08 | 实现 key/workspace/raw tiling 提交和 Tiling 注册 | P3-01..P3-07 | `blockDim=activeCoreNum`，key 只看 hasBeta，节点 workspace[0]=0，raw capacity 提交前检查 |
| TODO | P3-09 | 建立 Host/Kernel 共享坐标模型和开发期 Tiling UT | P3-08 | 穷举 B、m/n block、core 证明双射；`taskNum=52,coreNum=32` 尾轮 12 个 invalid 在解码/同步前过滤 |
| TODO | P3-10 | 实现 Tiling 成功摘要和分类错误日志 | P3-02..P3-08 | 成功日志包含 B/M/N/K、core/task/round、tile/block/window、key/workspace；错误区分参数、资源、溢出和提交失败 |

G3 检查：

- [ ] x1/x2/bias/y offset 使用连续 ND、双非转置公式和 `uint64_t`。
- [ ] bias offset 与 y 相同，不能复制参考 BMM 仅按 N 偏移的 bias。
- [ ] ASW 不做尾块二次展开，不带 SWAT 或量化 tail-split 字段。
- [ ] AIC、AIV0、AIV1 对同一 logical core 得到完全相同的 round/valid/task 序列。

### 6.5 P4：Kernel Entry、控制层、Block 和 ASW 解码

| 状态 | ID | Task | 前置 | 完成证据 |
| --- | --- | --- | --- | --- |
| TODO | P4-01 | 实现 Kernel Entry 和 NO_BETA/HAS_BETA 模板分发 | P1-03,P3-01 | 两个 key 都生成产物；Entry 只读取 tiling、初始化平台/MIX 和构造 Controller |
| TODO | P4-02 | 验证零节点 workspace 下 Entry 仍执行，不复制 `workspace==nullptr` 早退 | P0-12,P4-01 | 直接 Op 的 null workspace 小 shape 可运行，或有 ABI 证据要求其他行为 |
| TODO | P4-03 | 实现唯一 `LogicalCoreInfo` helper | P0-03 | AIC/AIV0/AIV1 归一到同 logicalCoreId，并正确给出 aivIndex |
| TODO | P4-04 | 定义 Task/TileShape，包含 Batch/M/N/K、valid/physical、x1/x2/bias/y GM base | P0-12,P3-01 | 05 与 08 的字段契约统一；后续层不重复推导 ASW 或 GM base |
| TODO | P4-05 | 实现 Block 的 task valid、ASW 坐标、tail 和 checked GM offset | P3-07,P4-04 | 先 valid 后解码；case3、52/32、5012x5012 和多 Batch 与 Host 模型一致 |
| TODO | P4-06 | 实现 BasicBlockController 的 round 循环和 localTaskIndex | P4-03,P4-05 | invalid round 不进入 BasicBlock/Sync；三个角色 localTaskIndex 一致 |
| TODO | P4-07 | 定义 BasicBlock/Cube/Vec/Sync 接口和所有权，暂不填硬件细节 | P4-06 | Entry->Controller->Block/BasicBlock->Cube/Vec 分层可编译，无反向依赖 |
| TODO | P4-08 | 完成 Controller/Block CPU 模型 UT | P4-05,P4-06 | task 小/等/大于 core、不可整除、window 1/2/4、蛇形、所有坐标一次覆盖 |

### 6.6 P5：AIC CubeCompute、L1/L0 和 Fixpipe

| 状态 | ID | Task | 前置 | 完成证据 |
| --- | --- | --- | --- | --- |
| TODO | P5-01 | 按 P0 结果声明 L1 A/B、L0A/L0B ping-pong 和单 L0C 地址布局 | P0-02,P0-10,P0-11 | 编译期容量断言和地址范围通过；不把 AIV local 当作普通 UB 猜测 |
| TODO | P5-02 | 实现 CubeComputeTools 的无状态 Load/MMAD/Fixpipe 参数和 helper | P0-07,P0-08 | helper 不持有 GM、task、ASW、event 或 Sync 状态 |
| TODO | P5-03 | 实现 GM->L1 的 ND 搬运、有效矩形和零 padding | P0-07,P5-01,P5-02 | M/N/K tail 不越界，K padding 全为 0，x2 不复制 NZ/transB=true 参数 |
| TODO | P5-04 | 实现单份 L1 A/B 的 MTE2/MTE1 复用协议 | P0-10,P5-03 | Init/Run/End 配平；最后一次 MTE1 读取前下一 kL1 block 不能覆盖 L1 |
| TODO | P5-05 | 实现 L1->L0A/L0B 成对 ping-pong | P0-10,P5-02 | `wait free[s] -> load A/B -> ready -> MMAD -> set free[s]`；两个 stage 独立 free ID |
| TODO | P5-06 | 实现 FP32 L0C 的完整 K 累加 | P5-03..P5-05 | 只有首个 K stage 初始化 L0C，其余全部累加；kL1 边界不能误重置 |
| TODO | P5-07 | 实现单 L0C 的 MMAD/Fixpipe/下一 task 覆盖协议 | P0-11,P5-06 | 使用经验证的 HardEvent/unitFlag/API 语义，不能复用 L0AB free event |
| TODO | P5-08 | 实现 AIV0/AIV1 两个逻辑 Fixpipe 窗口 | P0-08,P5-07 | mTile=150、mTile=2、N tail、AIV1 空分片和两类 M tail 地址正确 |
| TODO | P5-09 | 实现 CubeCompute End drain 和 Cube/Tools UT | P5-01..P5-08 | L1、L0A/B、L0C 所有 token 配平；K=1/63/64/65/127/128/129/255/256/257 通过 canary |

### 6.7 P6：AIV VecCompute、VF 和 CrossCore Sync

| 状态 | ID | Task | 前置 | 完成证据 |
| --- | --- | --- | --- | --- |
| TODO | P6-01 | 实现 `muon_bmm_scale_add_sync.h` 的语义接口和物理映射 | P0-09,P4-07 | 只有 Sync 文件包含裸 CrossCore API、mode、flag ID 和 AIV1 offset |
| TODO | P6-02 | 实现无初始 acc credit 的 AIC/AIV ready-consumed 状态机 | P6-01 | 每个有效 task 各一次；首 task writable 为 no-op；最后 task consumed 由 End drain |
| TODO | P6-03 | 声明每 AIV 的 acc/bias/out 三段本地布局 | P0-02,P0-11 | `[0,128)` KiB FP32 acc、`[128,192)` BF16 bias、`[192,256)` BF16 out 的物理资源真实可用 |
| TODO | P6-04 | 实现 VecCompute 的 MTE2 bias、VF、MTE3 y 和单 buffer event ledger | P0-11,P6-03 | MTE2->V、V->MTE2、V->MTE3、MTE3->V 初始 token、full/empty/full 和 End drain 全配平 |
| TODO | P6-05 | 实现 `template<bool HAS_BETA>` 纯 VF | P0-11,P6-04 | FP32 `alpha*bias+acc` 或 `alpha*bias+beta*acc`，最终 BF16；VF 不访问 GM、不持有 event/Sync |
| TODO | P6-06 | 实现 AIV0/AIV1 rowStart/rowValid、N tail mask 和空分片 no-op | P4-04,P6-04,P6-05 | 两个 AIV 行区间无重叠/遗漏；空分片不搬运/计算/写回但 CrossCore 次数不变 |
| TODO | P6-07 | 完成 BasicBlock 的 AIC/AIV 单 task 编排和 End 顺序 | P5-09,P6-01..P6-06 | AIC 在覆盖 accChunk 前等上一 consumed；AIV 在 VF 最后一次读 acc 后发布 consumed，不等待 MTE3 |
| TODO | P6-08 | 完成 Sync/Vec/VF/BasicBlock 组件测试 | P6-07 | T=0/1/2/15/16/17/31/32、空分片、不同延迟、NaN/Inf/-0、tail、guard/canary 全通过 |

### 6.8 P7：构建、注册与首次集成

| 状态 | ID | Task | 前置 | 完成证据 |
| --- | --- | --- | --- | --- |
| TODO | P7-01 | 完成 Kernel CMake、`AUTO_SYNC false`、binary JSON 和两个 key 产物接入 | P1-03,P4-01,P5-09,P6-08 | 仅加入 P0 验证过的编译选项；目标产品 Kernel 全量编译成功 |
| TODO | P7-02 | 检查 Host/Kernel Tiling ABI、symbol、key 和 package 注册 | P3-01,P7-01 | raw data 字节一致，两个 key 都可发现，包内包含 proto/opdef/tiling/kernel/aclnn header/symbol |
| TODO | P7-03 | 跑通直接内部 Op 的连续 ND 最小 shape | P2-04,P3-08,P7-02 | Batch=1、对齐小 shape、beta 两 key 均数值正确 |
| TODO | P7-04 | 跑通 aclnn 端到端最小 shape 和三次 Contiguous | P2-08,P7-03 | 连续输入与至少一个非连续输入结果正确，workspace/executor 生命周期正确 |
| TODO | P7-05 | 跑通 M/N/K 单 tail、联合 tail 和 AIV1 空分片 | P7-03,P7-04 | 无非法访存、无 padding 污染、无同步超时 |
| TODO | P7-06 | 跑通 32 AIC 多轮 ASW 和 `taskNum=52` 尾轮 | P3-09,P7-05 | 无坐标重复/遗漏；invalid 位置不进入 Sync；AIC/AIV task 序列一致 |
| TODO | P7-07 | 检查编译产物中的 no-beta 特化 | P7-01,P7-04 | no-beta 无 beta load/multiply，VF hot loop 无 hasBeta 条件跳转；has-beta 保留 acc 缩放 |

### 6.9 P8：完整验证与质量门禁

| 状态 | ID | Task | 前置 | 完成证据 |
| --- | --- | --- | --- | --- |
| TODO | P8-01 | 完成 aclnn/Level-0 UT | P2-10 | 8 种连续性、所有空指针、dtype/rank/shape/format、y 非连续、overlap、溢出和失败生命周期通过 |
| TODO | P8-02 | 完成 InferShape UT | P2-03 | 静态/动态已知维、未知维、rank、0 维和属性错误通过 |
| TODO | P8-03 | 完成 Tiling/ASW UT | P3-09 | core 1/8/16/20/24/32、mTile 边界、资源失败、key、workspace0、ABI、坐标穷举通过 |
| TODO | P8-04 | 完成 Controller/Block 和 Kernel 分层 UT | P4-08 | 任务、offset、tail、层间所有权和 inactive core 退出顺序通过 |
| TODO | P8-05 | 完成 Cube/Vec/VF UT | P5-09,P6-08 | 搬运参数、padding、L0 ping-pong、L0C、Fixpipe、mask、cast、特殊系数和 canary 通过 |
| TODO | P8-06 | 完成同步状态机、微型 Kernel、负向注入和真实 Kernel 压力测试 | P0-09,P6-08,P7-06 | `Set=Wait=T`、outstanding<=1；T>15、连续 launch、多 stream、空分片零死锁/timeout/残留 |
| TODO | P8-07 | 实现 `tests/assets/golden.py` 和 BF16 比较器，并用板端校准集冻结阈值 | P6-05,P7-04 | FP32 torch.bmm + FP32 epilogue 后 cast BF16；以 `atol=rtol=2e-2` 为初始值形成校准报告并冻结比较标准 |
| TODO | P8-08 | 明确并验证 ST 入口 | P0-12,P7-04,P8-07 | 在编写完整 ST 前决定旧 `atk_*.json/executor_*.py`、新 `ttk_kernel_*.csv` 或双轨交付；不能用只跑 kernel 的 CI 代替 aclnn/e2e 验收 |
| TODO | P8-09 | 完成板端 aclnn ST 强制矩阵 | P7-04..P7-07,P8-07,P8-08 | 使用已冻结阈值，精度、tail、Batch、ASW、连续性和大 shape 全通过 |
| TODO | P8-10 | 完成 Debug、mssanitizer/OOM、静态检查、precommit、codecheck 和许可证检查 | P8-01..P8-09 | 零非法访问、零未处理告警；无法在本环境执行的检查有明确外部证据负责人 |
| TODO | P8-11 | 验证仓库 Kernel CI 的多 SoC 和 `--cov` 行为 | P0-01,P7-01,P8-03..P8-06 | 对 CI 枚举的 ascend910b/ascend310p/ascend950 明确支持或显式跳过；支持平台测试真实执行并生成有效 coverage，禁止静默空跑 |

### 6.10 P9：性能、文档和交付

| 状态 | ID | Task | 前置 | 完成证据 |
| --- | --- | --- | --- | --- |
| TODO | P9-01 | 汇总全量板端误差并形成最终精度报告 | P8-07,P8-09 | 完整矩阵满足 P8-07 已冻结标准；若标准需要改变，必须重新评审并重跑 P8-09，不能为单个 case 放宽 |
| TODO | P9-02 | 建立 fused 与拆分路径的端到端和 Kernel 性能基线 | P8-09 | 固定 shape、warmup、迭代数、统计方法和抖动阈值；记录 GM 读写、AIC/AIV 利用率和耗时 |
| TODO | P9-03 | 对比 ASW 与线性 task 顺序 | P7-06,P9-02 | case3、M/N=5012、Batch 多块场景中 ASW 不低于线性，并记录 L2/访存证据 |
| TODO | P9-04 | 在 V1 边界内调优搬运、Fixpipe、VF 和 task 均衡 | P9-02,P9-03 | 不增加 broadcast/dtype/key；每项优化有前后数据和正确性回归 |
| TODO | P9-05 | 固化性能回归阈值和基准集 | P9-04 | CI/板端可自动判定回退；no-beta 和 has-beta 分开统计 |
| TODO | P9-06 | 完成 README、aclnn 文档和 arch35 example | P8-09 | 公开签名、限制、workspace、非连续输入行为和可运行示例与实现一致 |
| TODO | P9-07 | 完成 package 安装、导出符号和示例运行验证 | P1-06,P9-06 | 干净环境安装后能编译并运行示例，包内文件完整 |
| TODO | P9-08 | 执行最终设计追踪、风险关闭和交付评审 | P9-01..P9-07 | 01-09 文档、代码、测试、二进制和报告可双向追踪；所有阻塞级风险关闭或明确阻断发布 |

## 7. 强制测试矩阵

不要求执行完整笛卡尔积。采用“每个单轴边界全覆盖 + pairwise 组合 + 强制联合 tail/同步/ASW 回归集”，大 shape 和压力用例放板端 ST。

| 维度 | 强制覆盖 |
| --- | --- |
| Batch | 1、2、8、32 |
| M/N/K 基础边界 | 1、2、15/16/17、31/32/33、63/64/65、127/128/129、255/256/257、511/512/513 |
| M 均衡特例 | 149/150/151、299/300/301、5012 |
| 调度 | taskNum < 32、=32、>32、52/32 尾轮、单 logical core T>15 |
| Host coreNum | 1、8、16、20、24、32 |
| ASW | mBlockNum 小于/等于/大于 window；nBlockNum=1/多块；正反 N 蛇形；多 Batch |
| Tail | M/N/K 单独 tail、三者联合 tail、AIV1 空分片、M tail 只落 AIV0/同时落两个 AIV |
| alpha | 0、1、-1、random、-0、NaN、+Inf、-Inf |
| beta | nullptr，以及非空 0、1、-1、random、-0、NaN、+Inf、-Inf |
| 连续性 | x1/x2/bias 的 8 种连续/非连续组合；y 非连续必须失败 |
| 重叠 | y 与每个输入完全/部分重叠失败；相邻不重叠成功 |
| 数据 | 全零、正负随机、抵消、大 BF16 有限值、NaN/Inf |
| 异常 | 空指针、rank2/4、0/非法维、shape/K/Batch 不匹配、非 BF16、非 ND、算术溢出、资源不足 |

关键固定回归：

1. `M=300` 且目标 M block 数为 2 时得到 150+150。
2. `taskNum=52, coreNum=32` 时第二轮只有 20 个有效位置，另外 12 个在 BasicBlock/Sync 前退出。
3. M/N=5012、32 AIC 的 ASW 多轮映射无重叠、无遗漏。
4. K=1/63/64/65/127/128/129 的零 padding 和 L0 event 配平。
5. full -> AIV1 empty -> full 的 task 序列不破坏 local event 或 CrossCore token。
6. no-beta 二进制无 beta load/multiply，非空 beta=1 仍走 has-beta key。

## 8. 建议验证命令

以下命令中的 `<confirmed_soc>` 必须由 P0-01 替换，未确认前不能把 `ascend910_95` 或 `ascend950` 写死到正式配置：

```bash
bash build.sh -u --opapi --ops=muon_bmm_scale_add --soc=<confirmed_soc>
bash build.sh -u --ophost --ops=muon_bmm_scale_add --soc=<confirmed_soc>
bash build.sh -u --opkernel --ops=muon_bmm_scale_add --soc=<confirmed_soc>
bash build.sh --pkg --ops=muon_bmm_scale_add --soc=<confirmed_soc>
```

上述单 SoC 命令只用于直接验收，不能替代 P8-11 的仓库多 SoC Kernel CI 和 coverage 检查。

每次阶段验收至少保留：

- 完整命令、退出码和日志；
- 编译器/CANN/固件/板卡版本；
- 测试用例清单和失败重跑结果；
- P0 微型 Kernel 源码与原始输出；
- no-beta IR/反汇编证据；
- sanitizer、guard/canary 和同步统计；
- 性能原始数据、统计脚本和环境频率设置。

## 9. 风险与决策登记

| ID | 状态 | 风险/决策 | 处理 task |
| --- | --- | --- | --- |
| R-01 | OPEN | `build.sh` 的 compute unit 名称可能没有 `ascend910_95` | P0-01 |
| R-02 | OPEN | 目标平台 AIV 可见本地空间可能小于 256 KiB，三段布局无余量 | P0-02,P0-11 |
| R-03 | OPEN | 03 文档中的实际 L1 allocation 检查与 512 KiB 平台预算口径需要统一 | P0-12,P3-02 |
| R-04 | OPEN | MIX logical core、AIV1 offset、CrossCore mode/credit 未验证 | P0-03,P0-09 |
| R-05 | OPEN | 单份 L1 A/B 覆盖保护尚未在原设计中完整列出 | P0-10,P5-04 |
| R-06 | OPEN | 单 L0C 的 MMAD/Fixpipe 双向时序不能从参考三缓冲实现直接推出 | P0-11,P5-07 |
| R-07 | OPEN | Vec 单 buffer 的 MTE2/V/MTE3 初始 token、空分片和 End drain 尚待实测 | P0-11,P6-04 |
| R-08 | OPEN | 05 Task struct 与 08 的 GM base 所有权尚需统一 | P0-12,P4-04 |
| R-09 | OPEN | dynamic shape 未知 rank/dim 的 InferShape 行为尚需冻结 | P0-12,P2-03 |
| R-10 | OPEN | 旧 ATK ST 与新 TTK/CI 路径不一致，通用 CI 可能只实际执行 kernel ST | P0-12,P8-08 |
| R-11 | OPEN | 初始 BF16 精度阈值和 NaN/Inf/rounding 需要板端数据确认 | P0-11,P8-07,P9-01 |
| R-12 | OPEN | no-beta 和 ASW 性能不能只由源码审查证明 | P7-07,P9-02,P9-03 |
| R-13 | OPEN | 仓库 Kernel CI 会枚举多个 SoC 并启用 coverage，单一目标 SoC 构建不能代表 CI 通过 | P0-01,P8-11 |

## 10. 执行记录模板

每完成或阻塞一个 task，追加一行：

| 日期 | Task ID | 状态变化 | 代码/文档 | 验证命令与结果 | 阻塞或后续 |
| --- | --- | --- | --- | --- | --- |
| YYYY-MM-DD | P0-01 | TODO -> DOING | 路径或提交 | 命令、退出码、日志路径 | 无或具体问题 |
| 2026-07-16 | P1/P2/P3/P4/P5/P6 | TODO -> DOING | Graph、OpDef、InferShape、aclnn/Level-0、ASW Tiling、Controller/Block/BasicBlock/Cube/Vec/VF/Sync 已创建 | `git diff --check` 通过；CANN build 暂未执行（环境缺少 `dos2unix`，且用户明确暂不要求编译） | 保留板端验证阻塞；继续补 UT、静态 ABI/ASW 校验和后续上板测试 |
| 2026-07-16 | P0-01/P0-02/P0-03/P0-09 | DOING -> BLOCKED | `designFile/phase0/01_environment_and_assumptions.md` | 已确认构建入口使用 `ascend950`、代码按用户确认的 AIV 256 KiB 假设编写；真实板端 core/local/sync 映射未取得 | 按用户要求先继续完成源码；上板前必须补齐 MIX/CrossCore、物理容量和 event ledger 证据 |
| 2026-07-16 | P3/P5/P6 | DOING -> DOING | 修正 Tiling compile-info 读取、required attr 门禁、资源门禁；补齐单 L0C acc 覆盖前 consumed 等待和最后 task drain；AIV 使用显式 DataCopyPad stride/padding helper | `clang-format`、JSON/`py_compile`、无尾随空白、ASW 穷举双射通过；源码中裸 CrossCore 仍仅位于 Sync | CANN 编译、K/M/N tail padding 物理语义、Fixpipe dual-destination 和 flag 映射继续留待板端验证 |
| 2026-07-16 | P4-01/P7-01 | DOING -> DOING | 删除 CPU kernel 兼容分支和 tiling key 条件屏蔽，Kernel 入口只保留生产态 MIX AIC 1:2 模板路径 | 正式源码无 CPU 条件宏；入口仍保留 NO_BETA/HAS_BETA 两个编译期特化 | Kernel UT/板端编译需在无 CPU wrapper 前提下重新验证 |

## 11. 最终 Definition of Done

- [ ] V1 公开接口、功能语义和限制与 `01_operator_overview.md` 完全一致。
- [ ] 产品、资源和所有同步常量都有 P0 实验证据。
- [ ] x1/x2/bias 三次无条件 Contiguous、原始 view overlap 和 executor workspace 契约通过。
- [ ] Host/Kernel TilingData ABI、ASW、key、blockDim 和 offset 完全一致。
- [ ] Entry、Controller、Block、BasicBlock、Cube、Vec/VF、Sync 分层符合 05/06 文档。
- [ ] L1、L0A/L0B、单 L0C、AIV acc/bias/out 的 Init/Run/End 生命周期全部配平。
- [ ] M/N/K tail、AIV 空分片、尾轮 invalid 和 T>15 无越界、无污染、无死锁。
- [ ] no-beta 编译产物无 beta load/multiply，has-beta 数值正确。
- [ ] Host UT、Kernel UT、同步微型 Kernel、板端 ST、压力、sanitizer 和静态检查全部通过。
- [ ] 仓库多 SoC Kernel CI 对支持平台真实执行，unsupported 平台显式处理，coverage 报告有效。
- [ ] BF16 精度阈值由板端数据冻结，不为单个异常 case 放宽。
- [ ] fused 路径减少中间 GM 读写，ASW 不低于线性调度，并建立性能回归阈值。
- [ ] package、导出符号、API 文档、README 和 example 在干净环境可验证。
- [ ] `rg -n 'moun_' optim/muon_bmm_scale_add --glob '!**/designFile/**'` 无错误命名。
- [ ] 风险表全部 CLOSED，或存在经用户确认的发布阻断结论。
