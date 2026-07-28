---
name: ascendc-doc-gen
description: |
  生成华为 CANN AscendC API 参考文档。当用户提到以下场景时必须使用此技能：
  - 生成 AscendC API 文档、生成 ascendc 文档
  - 分析 AscendC 头文件中的芯片/产品支持情况
  - 提取 AscendC API 信息（参数、约束、函数原型）
  - 用户提供 C++ 头文件路径，要求生成该 API 的完整参考文档
  - 用户提到 AscendC、ascendc、CANN AscendC 相关文档任务
  按外部编排流水线执行：外部预处理 → 4 阶段 LLM 流水线（chipdiff → extract → generate → review）→ 外部最终合成。
  skill 只负责需要模型处理的阶段，不运行预处理脚本，不执行最终拼接脚本。
version: 1.0.0
metadata:
  author: tzh
  category: doc-generation
---

# AscendC 文档生成技能

## 概述

生成华为 CANN AscendC API 参考文档。

### 适用场景

- 生成 AscendC API 参考文档
- 分析 AscendC 头文件中的芯片/产品支持情况
- 提取 AscendC API 信息（函数原型、参数、约束）
- 从 C++ 头文件生成完整 API 参考手册

### 核心方法

按照外部编排流水线生成文档。外部脚本负责确定性预处理和最终拼接；skill 只执行需要模型判断的 4 阶段 LLM 流水线。

### 执行步骤

1. **前置知识加载**（技能启动后第一步，仅执行一次）— 读取 `references/terminology_dict.yml` 和 `references/ascend_950_npu_architecture.md`。将术语释义和昇腾950架构领域知识内化为背景知识。后续撰写功能说明、参数描述、约束说明时，凡涉及字典中收录的术语，须与字典释义一致；凡涉及昇腾950的 AI Core、AIC/AIV、Cube Core、Vector Core、Local Memory、TPosition/Buffer、NDDMA、Cube-Vector 通路、L2 Cache、Cache Hint、CMO、数据类型和精度格式等架构概念，须与架构参考文件一致。架构参考文件只作为领域背景和表述约束，不得作为 API 产品支持、函数原型、参数约束或数据类型支持的代码证据。此步骤只在技能启动时执行一次；各阶段 task 文件可说明使用边界，但无需重复加载该参考文件
2. **确认外部预处理已完成** — skill 不检测 API、不运行预处理脚本。外部程序必须已生成 `./outputs/{API名}/0_prototype.md`、`0_cross_dir.md`、`0_call_example.md`、`0_preprocess_manifest.json`
3. **确定路径变量** — 确定技能根目录、代码库根目录、目标 API 名和输出目录 `./outputs/{API名}/`
4. **按阶段执行** — 依次执行 4 个 LLM 阶段，每个阶段：
   1. 读取对应 `tasks/*.md` 获取详细规则
   2. 读取所需 `references/` 文件（按需加载，不预先全部读入）
   3. 读取上游 `./outputs/{API名}/` 产出文件
   4. 写入本阶段产出到 `./outputs/{API名}/`
5. **外部最终合成** — skill 到 `4_review.md` 为止。外部程序读取 `4_review.md` 和 `0_call_example.md`，若脚本提取到有效调用示例则替换 `4_review.md` 中的模型生成调用示例；若脚本未提取到调用示例则保留模型生成调用示例，并写入最终 `{API名}_YYYYMMDDHHmm.md`

**核心原则**：先搜索，后推理；从代码提取，禁止臆测；记录证据来源；通过文件传递阶段产出；skill 不执行外部预处理和最终拼接。

---

## 输入文件说明

### AscendC 头文件结构

用户提供的输入是 C++ 头文件，通常包含：

**API 定义文件**（主文件）：
- `__aicore__ inline` 函数声明（含模板参数）
- Doxygen 风格注释（`\brief`、`\param`、`\tparam`、`\note`）
- `#if defined(__NPU_ARCH__) && (...)` 条件编译守卫
- `ASCEND_IS_AIC` 检查
- `#pragma begin_pipe(V)` 管线声明

**关联代码目录**（按提取价值排列）：

| 目录 | 作用 | 提取价值 |
|------|------|---------|
| `include/{api_type}/**/*.h` | API 接口头文件 | 基础语义、输入输出方向、模板默认值、显式约束、数据类型 |
| `include/{api_type}/**/*_utils.h`、`*_common.h` | 工具/公共头文件 | 结构体字段默认值、字段含义、字段公式、公共枚举定义 |
| `include/{api_type}/**/*_tiling.h` + `impl/{api_type}/tiling/**/*.cpp` | Tiling 参数定义和校验 | 数值参数单位、范围、合法组合、tiling 枚举定义 |
| `impl/{api_type}/detail/api_check/kernel_check/**` | Kernel 侧校验函数 | 单个参数和参数间硬约束、地址复用约束 |
| `impl/{api_type}/detail/**` | 实现代码 | 仅用于补证，不作为主来源 |
| `examples/` | 调用示例 | 调用示例代码（adv_api/basic_api→01, c_api→02, simt_api→03） |

**输入来源**：
- 用户直接提供头文件路径或 API 目录路径
- 头文件可能位于 `include/adv_api/`、`include/basic_api/`、`include/c_api/`、`include/simt_api/` 等目录
- 支撑文件可能位于 `impl/{api_type}/detail/`、`impl/{api_type}/tiling/` 等目录
- 目录中 `{api_type}` 为 API 所属类别（如 `adv_api`、`basic_api`、`c_api`、`simt_api` 等）

**注意**：
- **跳过不读取的文件类型**：所有 `.md` 文件、所有 `tests/` 目录下的文件
- 同一类 API 下（如 `reduce/`），主 API 头文件和关联的 `*_utils.h`、`*_tiling.h` 需一并读取
- 如果 API 调用了基础 API，还需从基础 API 的 check 代码中提取约束

### API 检测与选择

**检测方法**：

目录中存在两类需要生成文档的 API，识别规则不同：

**类型 A：Kernel API（设备侧，`__aicore__`）**
1. 扫描 `*.h` 文件（排除 `*_tiling.h`、`*_intf.h`）
2. 查找 `__aicore__ inline void/bool/auto XXX(` 模式
3. 查找 `template <...> __aicore__ inline void XXX(` 模式
4. 提取函数名（大驼峰形式），同名重载算作同一 API

**类型 B：Tiling API（Host 侧，供调用者计算 tiling 参数用）**
1. 扫描 `*_tiling.h` 文件（排除 `*_tiling_intf.h`，这类是废弃的透传头文件）
2. 查找有独立 Doxygen `\brief` 注释块的函数声明（格式为 `/*! \brief ... */ void/bool XXX(`）
3. 提取函数名（大驼峰形式）

两类 API 均需列入选择列表，各自独立生成文档。

**多 API 选择**：

接口检测和选择由外部预处理程序完成。skill 阶段只接收已经确定的目标 API 名和输出目录。

**若只检测到一个 API**：外部预处理程序直接使用该 API 继续执行。

**若检测到多个 API**，根据用户意图决定：

- **用户指定了具体 API 名称**（如"生成 Mean 的文档"）：外部预处理程序直接使用该 API，跳过选择
- **用户要求生成该文件/目录下所有接口**（如"生成这个文件的所有接口文档"）：父 agent 只负责检测/拆分 API 列表、串行调度、等待结果和最终汇总。**每个 API 必须启动一个独立 worker subagent 执行完整流水线**，即使整体按串行方式执行，也不得在父 agent 上连续处理多个 API。每个 subagent 只处理一个 API，完成后再启动下一个 API 的 subagent，各自产出写入独立的 `./outputs/{API名}/` 目录；全部完成后由父 agent 汇总列出每个 API 的生成结果。
- **批量执行上下文隔离要求**：批量生成时，父 agent 不展开各 API 的详细源码分析和阶段产物内容，只记录 API 名、subagent 状态、`4_review.md` 路径和失败原因；具体 `0_* 预处理产物 -> chipdiff -> extract -> generate -> review` LLM 流水线必须在对应 subagent 内完成，以避免父上下文随接口数量增长而膨胀。最终 `{API名}_YYYYMMDDHHmm.md` 由外部最终合成脚本生成；若脚本调用示例可用则替换模型调用示例，否则保留模型调用示例。
- **subagent 不可用时的降级**：如果当前运行环境不支持 subagent，必须先告知用户无法按隔离要求批量执行，并请求用户确认是否退化为普通串行执行；不得静默退化。
- **用户未明确指定**：外部预处理程序列出所有检测到的 API，让用户选择（可多选）：
  ```
  检测到以下 API，请选择要生成的 API（可多选，如 1,3；输入 0 生成全部）：
  0. 全部生成
  1. Mean
  2. ReduceSum
  3. GetMeanMaxMinTmpSize
  ```

---

### Skill 工作目录

```
skill/
├── SKILL.md                      # 本技能文件
├── tasks/                       # 各阶段任务描述
│   ├── chipdiff.md               # 阶段1：芯片差异分析
│   ├── extract.md                # 阶段2：信息提取
│   ├── generate.md               # 阶段3：文档生成
│   └── review.md                 # 阶段4：一致性校验
├── scripts/                         # 底层提取脚本（由 tools/ 外部入口调用）
│   ├── extract-prototype.js        # 函数原型预生成脚本
│   ├── extract-cross-dir.js        # 跨目录引用追踪脚本
│   ├── extract-call-example.js     # 调用示例预生成脚本
│   └── lib/
│       └── ascendc-cross-dir-tracker.js  # 跨目录引用追踪共享模块
├── tools/                           # 外部编排入口，skill 内不得运行
│   ├── ascendc-preprocess.mjs       # 预处理：生成 0_* 产物
│   └── ascendc-finalize.mjs         # 后处理：拼接调用示例并生成最终文档
├── references/                    # 静态参考数据（各任务需要时主动读取）
│   ├── chip_mapping.md             # 芯片→产品映射表（含 __NPU_ARCH__ 映射）
│   ├── ascend_950_npu_architecture.md  # 昇腾950架构领域知识，技能启动时读取
│   ├── cross_dir_tracking.md       # 跨目录引用追踪历史说明（保留参考，不参与常规执行）
│   ├── common_terminology.yml      # 完整术语规范
│   └── terminology_dict.yml        # 术语字典

outputs/                  # 阶段产出目录（放在用户工作空间下）
    └── {API名}/
        ├── 0_prototype.md
        ├── 0_cross_dir.md
        ├── 0_call_example.md
        ├── 0_preprocess_manifest.json
        ├── 1_chipdiff.md
        ├── 2_extract.md
        ├── 3_generate.md
        ├── 4_review.md
        └── {API名}_YYYYMMDDHHmm.md              # 外部最终合成产物
```

---

## 4 阶段流水线

### 阶段间数据流

```
chipdiff ──→ extract ──→ generate ──→ review
```

### 跨阶段公共规则

**【强制】任务描述读取**（所有阶段）：执行每个阶段前，**必须先读取**对应的 `tasks/*.md` 文件，获取该阶段的完整规则、输出格式和校验清单。输出**必须严格遵循**任务描述文件中定义的结构和格式，**禁止自创章节编号、自创表格格式、自创文档结构**。若输出格式与任务描述文件不一致，该阶段视为失败。

**芯片标识替换**（所有阶段）：输出中严禁使用代码层面芯片标识（如 `__NPU_ARCH__` 数值等），必须替换为 `references/chip_mapping.md` 中固定 6 个对外产品型号。最终文档和阶段结论不得新增产品型号，也不得把 AI Core / Vector Core 或具体处理器型号拆成产品支持表行。

**术语规范**（所有阶段）：术语使用必须符合 `references/common_terminology.yml` 和 `references/terminology_dict.yml` 规范。

**昇腾950架构前置知识**（所有阶段）：`references/ascend_950_npu_architecture.md` 在技能启动时读取，用于统一昇腾950相关架构概念和最终文档表述。该文件不得作为产品支持、函数原型、参数约束、数据类型支持或 API 行为的证据；这些事实必须来自源码、外部预处理产物、`1_chipdiff.md` 或 `2_extract.md`。

**严禁输出思考过程**（所有阶段）：输出必须是纯净的文档正文或结构化报告，禁止出现：
- 分析推理过程（如"根据代码中的宏定义判断..."）
- 自我纠正或注解（如"注意：此处..."）
- 判断依据说明（如"由于函数体内含 `if ASCEND_IS_AIC` 判断，表明..."）
- 推测性描述（如"若存在"、"需确认是否支持"）
- 章节间的过渡/总结性段落

**外部预处理产物优先**：skill 启动 LLM 阶段前必须检查外部预处理产物是否存在。必需文件包括 `0_prototype.md`、`0_cross_dir.md`、`0_call_example.md`、`0_preprocess_manifest.json`。若缺失，说明外部预处理未完成，必须停止阶段执行并报告缺失文件；不得在 skill 内临时运行脚本补产物。

**跨目录引用追踪预处理**：AscendC 头文件代码通过 `#include` 大量引用外部共享模块（公共结构体、工具宏、tiling 参数、check 代码等），这些外部文件中可能包含关键的数据类型约束、结构体定义、芯片差异分支和校验逻辑。**不追踪外部引用将导致分析结果严重缺失。**

- **【强制】进入 chipdiff → extract → generate → review 阶段前，外部预处理必须已生成 `./outputs/{API名}/0_cross_dir.md`**
- **【强制】后续各阶段只读取 `./outputs/{API名}/0_cross_dir.md`，按其中的"必读文件"和"代码分析清单"纳入分析范围，不在阶段内重复运行脚本**
- **【强制】追踪到的外部文件必须与 API 目录内文件同等对待，纳入该阶段的完整分析**
- `references/cross_dir_tracking.md` 保留为历史说明和人工参考；常规执行不读取该文件，跨目录追踪以脚本生成的 `0_cross_dir.md` 为准

**代码分析清单**（阶段 1、2）：报告末尾附 `## 代码分析清单` 章节，记录所有分析过的文件及分析原因（包括跨目录追踪到的外部文件）。文件路径必须使用**绝对路径**，方便后续追踪定位。

**最终文档路径清理**（阶段 3、4）：`3_generate.md`、`4_review.md` 和最终 `{API名}_YYYYMMDDHHmm.md` 面向外部用户，禁止输出本地路径、代码仓路径、头文件/实现文件位置或证据来源说明。阶段 1、2 可保留绝对路径和代码证据；阶段 3、4 必须只保留面向用户的技术结论，不得出现"接口位于头文件xxx.h"、`D:\...`、`include/...`、`impl/...`、`来源：xxx.h`、`代码分析清单` 等内容。

**TPosition 与 Buffer 表述**（阶段 3、4）：最终文档必须区分 Tensor 类型、TPosition 逻辑位置和物理存储/内存空间。`LocalTensor`/`GlobalTensor` 是 Tensor 类型，`TPosition` 是逻辑位置，`L1 Buffer`、`L0A Buffer`、`L0B Buffer`、`L0C Buffer`、`Global Memory` 是物理存储或内存空间。参数说明优先采用人工文档句式，如"类型为LocalTensor，支持的TPosition为A2/B2"；功能说明和数据流描述优先使用逻辑位置，如"从A1/B1到A2/B2的加载"。物理 Buffer 只在映射解释、地址对齐或硬件数据通路说明中出现。禁止写成 `L0ABuffer`、`LocalTensor（L1 Buffer）`、`GlobalTensor（Global Memory）`、`L0A Buffer（A2）`、`L1 Buffer（A1/B1）` 等混淆层级的表达。

### 各阶段任务

#### 阶段 1：chipdiff（芯片差异分析）

从头文件及关联代码中分析该 API 在不同芯片/产品上的全部差异，按六个维度（产品支持、数据类型、函数原型、参数约束、计算逻辑、功能特性）产出自然语言报告。本阶段完全独立，不依赖上游输出。每个维度必须给出明确结论、代码证据和详细描述。

- **【强制】先读取 `tasks/chipdiff.md`**，按其中定义的 3 条分析规则和输出格式生成报告
- **读取**：`./outputs/{API名}/0_cross_dir.md`、`references/chip_mapping.md`
- **【强制】若 `./outputs/{API名}/0_cross_dir.md` 缺失，说明跨目录预处理未完成，必须停止本阶段**
- **探索**：启动多个子任务并行探索 `include/`、`impl/` 对应子目录及追踪到的外部文件
- **输出**：`./outputs/{API名}/1_chipdiff.md`

---

#### 阶段 2：extract（信息提取）

从 C++ 头文件中提取全面的结构化信息，输出包含七大章节的报告：API 名称、功能说明与使用约束、函数原型、参数列表、返回值、约束信息、调用示例来源。参数列表和约束信息是报告核心。枚举类参数必须追踪并提取完整 `enum`/`enum class` 定义，同时单独记录当前接口支持取值。头文件缺少参数注释时，必须沿 wrapper、Impl、Cal、check 函数和底层 intrinsic 调用补齐所有签名参数的语义、单位、范围和约束；基础 API 还必须读取 `impl/basic_api/kernel_operator_*_base_impl.h` 和 `impl/basic_api/dav_*/kernel_operator_*_impl.h` 中的架构实现与参数校验。用于控制行为的参数不能只记录取值范围，必须结合实现、校验代码和特性示例补全每个取值的行为、使用方式和配合关系。多参数组合约束必须先识别每个实际函数原型的完整参数集合，再把联合约束绑定到对应参数集合和产品组；约束涉及几个参数，输出就必须保留几个参数列，不得降维成少数参数组合再用文字补充其余参数。不得用"标准组合"、"特殊类型组合"或"支持与某原型相同组合"概括。预留、内部使用或对外无需设置的参数/结构体成员必须标注用户配置要求；用户传入但沿调用链追踪到底层实际未使用、且不影响计算/校验/分支/临时空间/布局的参数，可作为预留参数强证据。最终文档保留说明但不得写成普通可配置参数。计算公式必须解释全部符号和索引范围，不得留下未定义的 `i`、`j` 等辅助变量。产品支持情况从 chipdiff 阶段产出中获取。

- **【强制】先读取 `tasks/extract.md`**，按其中定义的提取规则和输出格式生成报告
- **读取**：`./outputs/{API名}/1_chipdiff.md`、`./outputs/{API名}/0_cross_dir.md`、`references/chip_mapping.md`
- **【强制】若 `./outputs/{API名}/0_cross_dir.md` 缺失，说明跨目录预处理未完成，必须停止本阶段**
- **探索**：完整读取用户提供的所有头文件和支撑文件及追踪到的外部文件，不可遗漏
- **输出**：`./outputs/{API名}/2_extract.md`

---

#### 阶段 3：generate（文档生成）

汇总 chipdiff 和 extract 阶段产出生成完整 API 参考文档。文档章节固定为：`# API名` → `## 产品支持情况`（HTML 表格）→ `## 功能说明`（含使用约束）→ `## 函数原型` → `## 参数说明`（HTML 表格）→ `## 返回值说明` → `## 约束说明` → `## 调用示例`。产品名加 `<term>` 标记。多参数组合使用或参数之间的约束写入 `## 约束说明`，不放入参数说明章节；生成时必须按实际函数原型参数集合分别呈现，任何仅在某个原型中出现的输入参数都只是该参数集合中的普通列，不得作为特殊分类口径。调用示例由模型基于函数原型和 `2_extract.md` 生成；外部最终合成脚本若从 `0_call_example.md` 读取到脚本提取的有效示例，则替换模型生成的调用示例章节。

- **【强制】先读取 `tasks/generate.md`**，按其中定义的章节顺序、HTML 表格规范生成文档
- **读取**：`./outputs/{API名}/1_chipdiff.md`、`./outputs/{API名}/2_extract.md`、`./outputs/{API名}/0_prototype.md`、`references/chip_mapping.md`（`terminology_dict.yml` 已在步骤1加载，无需重读）
- **输出**：`./outputs/{API名}/3_generate.md`
- 生成 `## 调用示例` 章节。调用示例必须基于函数原型和 `2_extract.md` 中的调用示例来源、输出参数初始化需求构造，并标注"【示例为基于函数原型构造】"
- 当阶段产出信息不足时，可主动探索 `include/`、`impl/` 对应目录补充分析。**补充分析时只能读取 `./outputs/{API名}/0_cross_dir.md`；若缺失，说明跨目录预处理未完成，停止补充分析并保留"【待开发补齐】"，不得在 generate 阶段运行脚本或跳过追踪自行补写结论**
- 不确定信息标记口径：缺少可读取证据、实现隐藏、脚本未覆盖、跨目录追踪不完整，或需要后续补抽取/补规则才能确认的文档必需信息，标注"【待开发补齐】"；代码证据冲突、不同产品/路径行为不一致且无法从公开代码判断最终口径，或涉及接口 owner 语义裁定的内容，标注"【需开发确认】"。

---

#### 阶段 4：review（一致性校验）

对 `3_generate.md` 进行一致性校验和修正，**输出修正后的文档底稿**。不是校验报告、不是 diff——是修正了不一致处的完整文档底稿。只修正不新增，保留原章节顺序、标题层级。review 阶段保留并校验模型生成的调用示例，不运行脚本、不写最终 `{API名}_YYYYMMDDHHmm.md`。

- **【强制】先读取 `tasks/review.md`**，按其中定义的 7 条校验规则逐条检查并修正
- **读取**：`1_chipdiff.md`、`2_extract.md`、`3_generate.md`、`0_prototype.md`、`references/common_terminology.yml`
- **输出**：`./outputs/{API名}/4_review.md`

---

## 代码信息提取指引

以下是从头文件代码中提取各章节所需信息的方法：

### 芯片架构编号 → 产品型号映射

代码中 `__NPU_ARCH__` 宏的值对应产品型号，完整映射见 `references/chip_mapping.md`。

---

## 调用示例

调用示例采用模型生成与脚本替换结合的方式处理，skill 内不得运行调用示例提取脚本。

外部预处理从 `examples/` 目录递归查找 `.asc` 文件，优先提取包含目标 API 调用的 `Compute()` 函数体内容，写入 `./outputs/{API名}/0_call_example.md`。

```bash
node tools/ascendc-preprocess.mjs <AscendC API文件或目录> <代码库根目录> --interface <API名>
```

**API类型与示例目录映射**：
- `adv_api`/`basic_api` → `examples/01_simd_cpp_api/`
- `c_api` → `examples/02_simd_c_api/`
- `simt_api` → `examples/03_simt_api/`

**调用示例章节的处理方式**：

1. **外部预处理**：LLM 阶段开始前，外部程序生成 `0_call_example.md`
2. **模型生成**：generate/review 阶段生成并校验 `## 调用示例` 章节，作为脚本未提取到示例时的 fallback
3. **外部最终合成**：review 完成后，外部程序读取 `4_review.md` 和 `0_call_example.md`。若 `0_call_example.md` 包含脚本提取的有效代码块，则替换 `4_review.md` 中的 `## 调用示例` 章节；若 `0_call_example.md` 是 `【待开发补齐】` 等缺失提示，则保留模型生成的调用示例。脚本示例替换格式：
   ````markdown
   ## 调用示例

   {脚本输出内容}

   结果示例如下：

   ```text
   输入数据(...): [...]
   输出数据(...): [...]
   ```
   ````
   **【强制】** 标题必须补上，禁止直接放代码块；每个代码示例必须配套结果示例，展示输入数据和输出数据，且结果示例必须放在 `text` 代码块中。若无法从示例或代码证据确认具体数值，使用结构化输入/输出说明并标注"【待开发补齐】"，不得省略结果示例
4. **脚本提取失败**（未找到示例目录/文件、未找到 Compute 函数）：外部预处理在 `0_call_example.md` 中写入 `【待开发补齐】` 提示；外部最终合成保留 `4_review.md` 中的模型生成调用示例
5. **构造示例的输出初始化要求**：构造调用示例时，必须依据 `2_extract.md` 中的"输出参数初始化需求"或实现代码证据判断输出参数是否需要调用前清零。只有代码明确读取输出参数旧值参与累加、原地更新、AtomicAdd 或注释明确要求预清零时，才允许生成清零操作；实现覆盖写入输出参数时禁止清零；缺少可读取证据时标注"【待开发补齐】"，证据冲突或需接口 owner 裁定时标注"【需开发确认】"，不得自行加入清零
6. **构造示例的资源释放要求**：构造调用示例中凡分配了 `LocalTensor`，包括 `sharedTmpBuffer`，必须配套释放或说明由框架管理
7. **注意事项**：
   - 调用示例章节是文档最后一个章节，位于约束说明章节之后

---

## 附加资源

### 参考数据
- **`references/chip_mapping.md`** — 芯片标识→对外产品型号映射表，包含 `__NPU_ARCH__` 值映射和 chip_mapping 规则
- **`references/ascend_950_npu_architecture.md`** — 昇腾950 NPU 架构前置知识，技能启动时读取；仅作为领域背景和表述约束，不作为代码证据
- **`references/cross_dir_tracking.md`** — 跨目录引用追踪历史说明，保留作人工参考；常规流程不读取该文件，使用外部预处理生成的 `0_cross_dir.md`
- **`references/common_terminology.yml`** — 完整术语规范，review 阶段逐字扫描文档按规范替换不规范用语
- **`references/terminology_dict.yml`** — 术语字典，确保术语使用正确

### 任务描述
- **`tasks/chipdiff.md`** — 阶段1详细任务描述：3条分析规则（`__NPU_ARCH__` 条件编译、编译期架构宏与平台检测、条件编译数据类型差异）、六维度报告格式、固定 6 个产品型号
- **`tasks/extract.md`** — 阶段2详细任务描述：API 名称提取、函数原型提取、参数逐维度提取（4类代码来源 + 芯片差异信息提取方法）、使用约束8项必查、约束信息提取（4级优先级）、调用示例提取
- **`tasks/generate.md`** — 阶段3详细任务描述：完整文档章节结构、HTML 产品支持表格模板（固定 6 产品完整HTML）、HTML 参数说明表模板、使用约束8类呈现格式、函数原型4种格式示例、芯片差异写作规范、调用示例规范
- **`tasks/review.md`** — 阶段4详细任务描述：7条一致性校验规则（产品支持、函数原型、参数完整性、数据类型、约束、术语、芯片标识）、强制保护规则、修正原则

### 脚本工具
- **`scripts/extract-cross-dir.js`** — 跨目录引用追踪底层脚本，接受 AscendC API 文件或目录、代码库根目录和可选 `--output`，生成 `0_cross_dir.md`
- **`scripts/extract-call-example.js`** — 调用示例预生成底层脚本，接受代码库根目录、API 名和可选 API 类型，从 `.asc` 文件提取 `Compute()` 函数内容
- **`tools/ascendc-preprocess.mjs`** — 外部预处理入口，生成 `0_prototype.md`、`0_cross_dir.md`、`0_call_example.md` 和 `0_preprocess_manifest.json`
- **`tools/ascendc-finalize.mjs`** — 外部最终合成入口，读取 `4_review.md` 和 `0_call_example.md`；脚本调用示例有效时替换模型调用示例，否则保留模型调用示例，生成最终 `{API名}_YYYYMMDDHHmm.md`
