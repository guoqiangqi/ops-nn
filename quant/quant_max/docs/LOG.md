# QuantMax 算子开发日志

## 基本信息

| 项目 | 内容 |
|------|------|
| 算子名称 | QuantMax |
| 算子目录 | ops/quant_max/ |
| 创建日期 | 2026-04-02 |
| 目标芯片 | Ascend 950 (DAV_3510, arch35) |

## 当前开发状态

| 项目 | 内容 |
|------|------|
| 当前阶段 | 已完成 |
| 当前步骤 | 4.3 开发总结 |
| 状态 | 已完成 |

## 用户原始需求

### 功能描述

基于 AscendC 框架开发 QuantMax 算子，计算输入张量 x 的量化值，并输出 x 绝对值的最大值（per tensor 量化）。

### 输入输出规格

| 参数 | 方向 | 维度 | 数据类型 | 说明 |
|------|------|------|----------|------|
| x | 输入 | 1-8维 tensor | DT_FLOAT, DT_BF16, DT_FLOAT16 | 待量化的输入张量 |
| scale | 输入 | 1维 tensor | DT_FLOAT | 量化缩放因子 |
| amax | 输出 | 1维 tensor | DT_FLOAT, DT_BF16, DT_FLOAT16（与输入x一致） | x 绝对值的最大值 |
| y | 输出 | 量化后的tensor | DT_FLOAT8_E5M2, DT_FLOAT8_E4M3, HIFLOAT8 | x 量化后的值 |

### 属性参数

| 属性 | 数据类型 | 说明 |
|------|----------|------|
| round_mode | string | cast 支持的 fp32 转 DT_FLOAT8_E5M2 / DT_FLOAT8_E4M3 / HIFLOAT8 的 round_mode |
| dst_type | int | 输出数据类型：0=HIFLOAT8, 1=DT_FLOAT8_E5M2, 2=DT_FLOAT8_E4M3 |

### 开发要求

1. 开发目标芯片：Ascend 950（DAV_3510, arch35 架构）
2. 包含完整的算子实现、单元测试用例、性能优化注解
3. 算子目录创建在 ops/quant_max/
4. 支持的调用方式：ACLNN 调用、torch_npu 单算子、torch.compile 入图、GE 图模式-静态 shape、GE 图模式-动态 shape
5. 性能要求：内存带宽利用率目标 > 90%
6. 精度要求：二进制一致
7. 当前没有 950 环境，用 cann-simulator 运行 real 验收

## 环境检查结果

### NPU 设备信息

| 项目 | 内容 |
|------|------|
| NPU 编号 | 6 |
| 芯片型号 | 910B3 |
| 健康状态 | OK |
| 功率 | 86.6W |
| 温度 | 34C |
| HBM 使用 | 3434 / 65536 MB |
| AICore 使用率 | 0% |
| 运行进程 | 无 |
| Bus-Id | 0000:0A:00.0 |
| npu-smi 版本 | 25.5.0 |

### CANN 环境配置

| 项目 | 内容 |
|------|------|
| CANN 版本 | 9.0.0 |
| ASCEND_HOME_PATH | /home/developer/Ascend82/cann-9.0.0 |
| ASCEND_OPP_PATH | /home/developer/Ascend82/cann-9.0.0/opp |
| 编译器 (ccec) | clang version 15.0.5 (aarch64-unknown-linux-gnu) |
| Python 版本 | 3.11.4 |
| msprof | 可用 |
| cannsim | 可用 |
| 自定义算子包 | 未安装（仅运行自定义算子时需要） |
| 日志目录 | 存在，26 个日志文件 |

### 环境检查总结

- CANN Toolkit 环境正常（ASCEND_HOME_PATH 配置正确）
- CANN Ops 环境正常（ASCEND_OPP_PATH 配置正确）
- 编译工具链完整（ccec 编译器可用）
- 性能分析工具就绪（msprof、cannsim 均可用）
- NPU 设备可用（910B3，状态 OK）
- 注意：当前物理设备为 910B3，目标芯片为 Ascend 950 (arch35)，将使用 cann-simulator 进行验收

## 开发记录

### 2026-04-02 - 阶段一：需求与设计

#### 1.1 开发准备
- 创建算子目录 ops/quant_max/docs/
- 执行环境检查，确认 CANN 9.0.0 环境就绪
- NPU 设备 910B3 可用，cannsim 可用于 Ascend 950 模拟验证
- 创建开发日志

#### 1.2 需求分析
- 生成需求分析文档 REQUIREMENTS.md（v1.0）
- 生成 aclnnAPI 接口文档 aclnnQuantMax.md
- 确认算子规格：3 种输入 dtype × 3 种 FP8 输出类型 = 9 种组合
- 确认精度要求为二进制一致，性能目标内存带宽利用率 > 90%

#### 1.3 方案设计（与 1.4 并行）
- 生成详细设计文档 DESIGN.md（v1.0）
- 设计 9 个 TilingKey（3 dtype × 3 dstType），模板参数化实现
- 设计多核切分 + UB 切分方案，单缓冲流水线（v1.0 初版）
- 设计 SyncAll 跨核 amax 合并机制（v1.0 初版）

#### 1.4 测试设计（与 1.3 并行）
- 生成测试设计文档 TEST.md
- 生成测试用例表：L0 门槛用例 37 条、L1 功能用例 500 条
- 提取 26 个测试因子，定义 12 条约束关系

#### 1.5 迭代执行计划
- 生成 PLAN.md，规划三轮迭代穿刺列表

### 2026-04-02 - 架构变更（三项）

> 在设计审批后、开发前，基于用户反馈和技术评估进行了三项架构变更。

**变更 1：扩展调用方式（2 种 → 5 种）**
- 新增支持：torch.compile 入图、GE 图模式-静态 shape、GE 图模式-动态 shape
- 新增交付件：`op_graph/quant_max_proto.h`（GE 图模式算子原型注册）
- 影响范围：REQUIREMENTS.md 调用方式表、DESIGN.md 逻辑视图/开发视图/用户视图/交付件清单

**变更 2：跨核 amax 合并机制（SyncAll → AtomicCas）**
- 用 AtomicCas 票据计数器替代 SyncAll() 全核同步
- 机制：每个核完成后对 workspace 中的 uint32_t 票据计数器执行原子递增，最后一个完成的核（oldTicket == coreNum - 1）负责 reduce
- Workspace 布局变更：coreNum x 4B → (coreNum + 1) x 4B（新增 1 个 uint32_t 票据计数器）
- 优势：避免全核屏障等待，先完成的核可提前退出
- 影响范围：DESIGN.md 运行视图/数据流设计/API映射/流水线设计/内存管理

**变更 3：双缓冲流水线（单缓冲 → 双缓冲）**
- 使用 TQue VECIN/VECOUT 队列，固定 BUFFER_NUM=2
- CopyIn/Compute/CopyOut 三级流水并行
- 每元素 UB 占用变更：
  - FP32 模式：9B → 14B（双缓冲 2x4 输入 + 2x1 输出 + 4 中间）
  - FP16/BF16 模式：7B → 10B（双缓冲 2x2 输入 + 2x1 输出 + 4 中间）
- 影响范围：DESIGN.md 内存管理/流水线设计/UB方程

### 2026-04-02 - 阶段二：迭代一（骨架搭建）

#### A1-Main：单 TilingKey 骨架开发
- 实现 fp16 + HIFLOAT8(dstType=0) 完整计算路径
- 创建 op_host（def/infershape/tiling）、op_kernel（入口/Kernel类/TilingData/TilingKey）
- 创建 op_api（L0 API + L2 API）、op_graph（proto.h）
- 创建构建配置（CMakeLists.txt、build.sh）
- 编译通过，Kernel 二进制生成成功

#### A1-P：穿刺验证（fp16 × 3 种 FP8 类型）
- 穿刺 1：fp16 → FP8_E5M2，shape=[512, 256]，cannsim 验证通过
- 穿刺 2：fp16 → FP8_E4M3，shape=[64, 32, 16]，cannsim 验证通过
- 穿刺结果确认 Cast API 对三种 FP8 目标类型均正常工作

#### B：L0 标准用例开发
- 开发 ST 测试工程（test_aclnn_quant_max.cpp）
- 实现 CPU Golden、精度比对框架、L0 测试用例
- Mock 编译 + CPU Golden 自测通过

#### A2：核心路径 UT
- 实现 op_host UT：Tiling 核心路径测试、InferShape 基本测试
- UT 测试全部通过

#### 汇合验证 + 测试工程师验收
- 修复 Kernel 流水线同步 bug（PipeBarrier 位置修正）
- cannsim 仿真验证通过，精度二进制一致
- 迭代一验收通过

### 2026-04-02 - 阶段二：迭代二（策略整合）

#### A1-Main：多 TilingKey 整合
- 整合迭代一穿刺结果，实现 fp16 + 3 种 FP8 类型（dstType=0/1/2）
- 使用模板参数 DST_TYPE 区分三种 FP8 输出路径
- 编译通过

#### A1-P：穿刺验证（fp32 和 bf16 输入类型）
- 穿刺 1：fp32 + HIFLOAT8，shape=[2048]，cannsim 验证通过
- 穿刺 2：bf16 + FP8_E5M2，shape=[256, 128]，cannsim 验证通过
- 确认 fp32 无需提精度路径、bf16 提精度路径均正确

#### B：多 shape 用例开发
- 新增多 shape 用例（含多维、边界 shape）
- Mock 编译 + CPU Golden 自测通过

#### A2：Tiling 分支 UT
- 新增 Tiling 分支覆盖测试（多 dtype × 多 dstType 组合）
- UT 测试全部通过

#### 汇合验证 + 测试工程师验收
- cannsim 仿真验证通过，ST 通过率 100%
- 迭代二验收通过

### 2026-04-02 - 阶段二：迭代三（全量覆盖）

#### A1-Main：全功能实现
- 整合迭代二穿刺结果，实现全 dtype（fp32/fp16/bf16）× 全 dstType（0/1/2）= 9 种组合
- 使用 `if constexpr` 在 Kernel 中区分是否需要 Cast 提精度
- 处理边界条件：totalLength < coreNum、非 32B 对齐、单元素 shape
- 编译通过

#### B：全量 ST 用例开发
- 全 dtype + 边界 + 多维 shape 用例
- Mock 编译 + CPU Golden 自测通过（全量）

#### A2：全覆盖 UT
- op_host UT 全覆盖（含边界条件、异常参数）
- 无回归，UT 测试全部通过

#### 汇合验证 + 测试工程师验收
- cannsim 仿真验证通过，ST 通过率 100%
- 迭代三验收通过

### 2026-04-02 - 阶段三：精度验收

- 使用完整 ST 测试用例执行最终精度验收
- 全部用例精度二进制一致，验收通过
- 用户确认跳过性能验收（待真实 Ascend950 硬件环境就绪后再评估）

### 2026-04-02 - 阶段四：上库

#### 4.1 文档与示例
- 生成算子 README.md（编译部署、参数说明、约束说明、调用说明）
- 生成 aclnn 调用示例 examples/test_aclnn_quant_max.cpp
- 生成 GE IR 图模式调用示例 examples/test_geir_quant_max.cpp
- 生成构建配置 examples/CMakeLists.txt、CMakeLists_geir.txt、run.sh

#### 4.2 代码检视
- 发现 5 个问题：2 CRITICAL + 2 MEDIUM + 1 LOW
  - ISSUE-001（CRITICAL）：loopCount uint32_t 截断风险 → 改为 uint64_t
  - ISSUE-002（CRITICAL）：Tiling 中 dstType 值域未校验 → 新增 {0,1,2} 范围校验
  - ISSUE-003（MEDIUM）：DESIGN.md scalarBuf 32B 与代码 256B 不一致 → 同步更新文档
  - ISSUE-004（MEDIUM）：Kernel Init 乘法溢出依赖隐式约束 → 增加安全注释
  - ISSUE-005（LOW）：op_graph proto 缺少 dtype 联动注释 → 增加说明注释
- 全部问题已修复并验证

#### 4.3 开发总结
- 更新开发日志（本文档）
- 补充 aclnnAPI 接口文档调用示例

## 关键交付物清单

| 类别 | 文件 | 说明 |
|------|------|------|
| **设计文档** | `docs/REQUIREMENTS.md` | 需求分析文档（v1.1） |
| | `docs/DESIGN.md` | 详细设计文档（v1.1） |
| | `docs/TEST.md` | 测试设计文档 |
| | `docs/PLAN.md` | 迭代执行计划 |
| | `docs/aclnnQuantMax.md` | aclnnAPI 接口文档 |
| | `docs/LOG.md` | 开发日志（本文档） |
| | `docs/review-report.md` | 代码检视报告 |
| **Host 侧代码** | `op_host/quant_max_def.cpp` | 算子定义（9 组 dtype 组合） |
| | `op_host/quant_max_infershape.cpp` | Shape 推导 |
| | `op_host/arch35/quant_max_tiling.cpp` | arch35 Tiling 实现 |
| **Kernel 侧代码** | `op_kernel/quant_max_arch35.cpp` | Kernel 入口 |
| | `op_kernel/arch35/quant_max.h` | Kernel 类定义（双缓冲 + AtomicCas） |
| | `op_kernel/arch35/quant_max_tiling_data.h` | TilingData 结构体 |
| | `op_kernel/arch35/quant_max_tiling_key.h` | TilingKey 定义（9 个模板组合） |
| **API 层代码** | `op_api/aclnn_quant_max.h` | L2 API 头文件 |
| | `op_api/aclnn_quant_max.cpp` | L2 API 实现 |
| | `op_api/quant_max.h` | L0 API 头文件 |
| | `op_api/quant_max.cpp` | L0 API 实现 |
| **图模式适配** | `op_graph/quant_max_proto.h` | GE 图模式算子原型注册 |
| **构建配置** | `CMakeLists.txt` | 算子构建配置 |
| | `build.sh` | 构建脚本 |
| **调用示例** | `examples/test_aclnn_quant_max.cpp` | aclnn 调用示例 |
| | `examples/test_geir_quant_max.cpp` | GE IR 图模式调用示例 |
| | `examples/CMakeLists.txt` | aclnn 示例构建配置 |
| | `examples/CMakeLists_geir.txt` | GE IR 示例构建配置 |
| | `examples/run.sh` | 示例执行脚本 |
| **单元测试** | `tests/ut/op_host/test_quant_max_tiling.cpp` | Tiling UT |
| | `tests/ut/op_host/test_quant_max_infershape.cpp` | InferShape UT |
| **系统测试** | `tests/st/test_aclnn_quant_max.cpp` | ST 测试代码 |
| | `tests/st/testcases/l0_test_cases.csv` | L0 门槛用例（37 条） |
| | `tests/st/testcases/l1_test_cases.csv` | L1 功能用例（500 条） |
| **说明文档** | `README.md` | 算子 README |

## 关键决策和经验教训

### 关键技术决策

| 决策 | 选项 | 最终选择 | 理由 |
|------|------|---------|------|
| 跨核 amax 合并 | SyncAll 全核同步 vs AtomicCas 票据机制 | AtomicCas 票据机制 | 避免全核屏障等待，先完成的核可提前退出，提升整体效率 |
| 流水线模式 | 单缓冲 vs 双缓冲 | 双缓冲（BUFFER_NUM=2） | CopyIn/Compute/CopyOut 三级流水并行，提升计算与搬运的重叠度 |
| 调用方式范围 | 仅 ACLNN vs 全调用方式 | 5 种调用方式全覆盖 | 满足不同用户场景需求（ACLNN、torch_npu、torch.compile、GE 图模式静态/动态） |
| 精度路径 | 原始 dtype 直接量化 vs 统一提精度到 FP32 | FP32 统一计算 | 确保二进制一致性，fp16/bf16 先 Cast 到 fp32 再量化 |
| Tiling 模板参数 | 运行时分支 vs 编译期模板 | 编译期模板参数（D_T_X + DST_TYPE） | 避免运行时分支开销，9 个 TilingKey 编译期全展开 |

### 经验教训

1. **cannsim 仿真稳定性**：cannsim 在长时间运行或大 shape 用例时偶尔出现超时，需设置合理的超时阈值并支持重试。对于精度验收场景，建议分批次执行用例，避免单次运行用例过多导致 cannsim 进程异常。

2. **Workspace 对齐讨论**：workspace 布局为 `(coreNum + 1) * 4B`，其中 coreNum 个 float（每核局部 amax）+ 1 个 uint32_t（票据计数器）。在 AtomicCas 操作中，票据计数器地址需确保 4B 对齐，当前布局天然满足。若后续有更大 workspace 需求（如多输出 reduce），需注意对齐约束。

3. **atvoss 框架评估**：QuantMax 算子同时包含 Elementwise（量化）和 Reduction（amax）两种计算模式，属于融合算子。评估了 atvoss 框架（DAGSch 调度器），但 atvoss 更适合单一模式的标准算子（纯 Elementwise 或纯 Reduce），对于融合算子的自定义流水线需求支持有限。最终选择手写 Kernel 实现，以获得更精细的流水线控制和 Buffer 复用能力。

4. **代码检视发现的溢出风险**：检视阶段发现 loopCount 使用 uint32_t 存在极端场景下的截断风险，以及 Tiling 中 dstType 未做值域校验。这两个 CRITICAL 问题提示：(1) 涉及 uint64_t → uint32_t 的赋值必须有显式范围校验；(2) Tiling 函数可被图模式直接调用，外部输入校验不能依赖 op_api 层。

5. **设计文档与代码同步**：开发迭代过程中 scalarBuf 大小从设计文档的 32B 调整为实际代码的 256B，但未及时同步文档。代码检视阶段发现此不一致，提示设计文档应在每次架构变更后立即同步更新。

6. **迭代式穿刺验证的价值**：三轮迭代中的穿刺验证（A1-P）有效降低了后续整合的风险。迭代一穿刺确认了 Cast API 对三种 FP8 类型的支持，迭代二穿刺确认了 fp32 和 bf16 路径，使得迭代三的全量整合顺利完成，无需大规模返工。
