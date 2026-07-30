# AscendC 信息提取任务

## 任务目标

从 AscendC C++ 头文件及关联代码中提取全面的结构化信息，输出包含八大章节的报告：API 名称、产品支持情况、功能说明（含使用约束）、函数原型、参数列表（含结构体定义）、返回值、约束信息、调用示例来源（仅定位文件路径，不提取 Compute 函数内容）。
所有内容必须从代码中提取，禁止臆测。无法确认的内容按原因区分标注：
- `【待开发补齐】`：当前阶段缺少可读取证据、实现隐藏、脚本未覆盖、跨目录追踪不完整，或需要后续补抽取/补规则才能确认的文档必需信息。
- `【需开发确认】`：代码证据互相冲突、不同产品/路径行为不一致且无法从公开代码判断最终口径，或涉及接口 owner 语义裁定的内容。

## 输入输出约定

### 输入

**上游产出**：
- 读取位置：`./outputs/{API名}/1_chipdiff.md` — 芯片差异分析报告

**芯片→产品映射表**：
- 读取位置：`references/chip_mapping.md`

**昇腾950架构前置知识**：
- 技能启动时已读取 `references/ascend_950_npu_architecture.md`。本阶段可用其规范解释 AI Core、AIC/AIV、Cube Core、Vector Core、Local Memory、TPosition/Buffer、NDDMA、Cube-Vector 通路、L2 Cache、Cache Hint、CMO、数据类型和精度格式等架构概念。
- 该文件不得替代源码证据；参数语义、约束、数据类型支持、输出初始化需求和 API 行为仍必须从代码、预处理产物和 `1_chipdiff.md` 提取。

**代码上下文**：
- **【强制·首先读取】跨目录引用追踪产物**：`0_cross_dir.md` 必须已由 skill 前置预处理生成。本阶段只读取 `./outputs/{API名}/0_cross_dir.md`，不得在阶段内重复运行脚本。按报告中的"必读文件"、"产品支持证据线索"、"代码分析清单"和"验证清单"读取追踪到的外部头文件、对应实现文件和 api_check/kernel_check 文件；这些文件与 API 目录内文件同等分析。若 `0_cross_dir.md` 缺失或明显不完整，标记跨目录预处理未完成并停止本阶段，不得跳过追踪继续生成。
- **启动多个子任务并行探索**：将 `include/` 对应 API 子目录、`impl/` 对应子目录、`examples/` 及追踪到的外部文件的分析任务分配给不同子任务同时执行，提高探索效率
- 主动探索代码目录结构，在 `include/` 对应 API 子目录（如 `adv_api/`、`basic_api/`、`c_api/`、`simt_api/` 等）、`impl/` 对应子目录（含 `detail/`、`tiling/`、`api_check/` 等）中搜索相关代码模式
- 用户提供的 C++ 头文件（API 定义文件 + 关联支撑文件）
- 头文件中包含函数声明、模板参数、Doxygen 注释、条件编译宏等

### 代码目录结构与作用

AscendC API 的代码分布在多个目录中，各目录的作用和提取价值不同：

| 目录 | 作用 | 提取价值 |
|------|------|---------|
| `include/{api_type}/**/*.h` | API 接口头文件（函数声明、Doxygen 注释） | 基础语义、输入输出方向、模板默认值、显式约束、数据类型 |
| `include/{api_type}/**/*_utils.h`、`*_common.h` | 工具/公共头文件（结构体、字段定义） | 结构体字段默认值、字段含义、字段公式 |
| `include/{api_type}/**/*_tiling.h` + `impl/{api_type}/tiling/**/*.cpp` | Tiling 参数定义和校验 | 数值参数的单位、范围、合法组合、warning |
| `impl/{api_type}/detail/api_check/kernel_check/**` | Kernel 侧校验函数 | 单个参数和参数间的硬约束 |
| `impl/{api_type}/detail/**` | 实现代码 | 仅用于补证，不作为主来源 |
| `examples/` | 调用示例 | 调用示例代码 |

**注意**：
- 同一类 API 下，主 API 头文件和关联的 `*_utils.h`、`*_tiling.h` 需一并读取
- `impl/{api_type}/detail/` 只适合补证，不适合当主来源
- **跳过不读取**：所有 `.md` 文件、所有 `tests/` 目录下的文件
- 目录中 `{api_type}` 为 API 所属类别（如 `adv_api`、`basic_api`、`c_api`、`simt_api` 等）

### 输出

**产出文件**：
- 写入位置：`./outputs/{API名}/2_extract.md`

## 提取规则

### 1. API 名称提取

从代码中提取大驼峰形式的函数名，在整个文档中使用。

**提取方法**：
- 查找 `__aicore__ inline void/bool/auto XXX(` 模式
- 查找 `template <...> __aicore__ inline void XXX(` 模式
- 提取函数名部分（大驼峰形式）
- 同名函数的不同重载算作同一个 API

### 2. 产品支持情况（引用 chipdiff 产出）

产品支持情况已在 chipdiff 阶段完成分析，本阶段直接引用 `1_chipdiff.md` 中的结论。

**输出格式**：

```
## 产品支持情况

（引用自 1_chipdiff.md，包含固定 6 个产品型号的支持状态。最终文档产品支持情况不拆分 AI Core/Vector Core；执行单元差异仅作为约束或差异描述）
```

### 3. 功能说明提取

从代码中提取功能说明所需的结构化信息，供 generate 阶段组织为最终文档。

**功能描述**（从代码提取）：
- 从 `\brief` 注释中提取功能描述原文
- 补充说明三点（如 `\brief` 未涵盖，从实现代码和参数注释推断）：API的功能（作用、目的）、使用后的效果、如何使用
- 记录 API 调用了哪些基础 API（用于推导公式和约束）
- `__inout_pipe__(...)`、`#pragma begin_pipe(...)` 等编译限定符/管线标记不得写入功能描述，不得翻译成"Vector管线"、"Vector流水线"、"MTE管线"等自然语言术语；如确需记录，只能在"函数原型"中原样保留，或在"约束信息"中写为"接口原型包含 `__inout_pipe__(V)`"这类原文事实

**功能场景识别**（从代码提取）：
- 识别不同的功能场景：通过 `#if defined(__NPU_ARCH__)` 条件编译、函数重载、模板特化等代码模式
- 每个场景记录：适用条件、功能差异、涉及的芯片/产品范围

**计算公式**（所有 API 均须提取）：
- **每个 API 必须提取计算公式**，用数学表达式描述核心计算逻辑
- 对于调用基础 API 的 API：从基础 API 的功能拼凑推导公式
- 对于直接实现的 API：从 `\brief` 注释和函数实现逻辑推导公式
- 逻辑运算类 API：用逻辑符号表示（如 $\land$ 表示逻辑与、$\lor$ 表示逻辑或、$\neg$ 表示逻辑非）
- 归约类 API：用省略号或求和/求积符号表示逐元素操作（如 $x_0 \land x_1 \land \dots \land x_{n-1}$）
- 比较类 API：用不等式或条件表达式表示
- 数据搬运/格式转换类 API：用赋值或映射关系表示（如 $dst[i] = src[i]$）
- 公式变量名与函数原型中的变量名保持一致
- 公式后附加完整变量映射说明（如"其中，$src$ 为输入 Tensor，$\land$ 为逻辑与运算"）
- **公式符号闭包**：公式中出现的每一个符号都必须解释，包括函数参数、模板参数、结构体字段、临时辅助变量、下标变量、集合/范围变量、单位换算变量。禁止出现未解释的 `i`、`j`、`k`、`n`、`m`、`r`、`c` 等下标或循环变量
- **下标范围必须写明**：公式包含下标或循环索引时，必须给出每个索引的取值范围及其语义。例如块搬运/广播类公式中，`i` 应说明为块索引，取值范围 `0 <= i < blockCount`；`j` 应说明为块内 DataBlock 索引或元素索引，取值范围 `0 <= j < blockLen`
- **公式涉及的控制参数必须齐全**：影响计算范围、地址偏移、步长、重复次数、mask、axis、shape、block/gap/stride 的参数必须出现在公式或公式变量说明中。若某个函数参数不影响数学结果但影响执行范围或地址布局，也必须在公式变量说明中说明其作用

**图示需求**（如适用）：
- 如 API 涉及数据排布、分块计算、地址映射等复杂逻辑，记录需要图示辅助说明的关键点

**输出格式**：

```
## 功能说明

### 功能描述
（API 做什么、使用后的效果、如何使用）

### 功能场景（如有多个）
#### 场景 1：xxx
...

### 计算公式
（必选项，所有 API 均须给出数学表达式描述核心计算逻辑，包括逻辑运算、归约、比较、搬运类 API）
```

### 4. 函数原型提取

**提取规则**：
- 从头文件中提取所有 `template <...> __aicore__ inline ...` 函数声明
- 保持与头文件中定义严格一致：函数名、参数名（含模板参数）、参数类型、返回值类型、函数限定符
- 原型数量与头文件中严格保持一致，禁止遗漏
- 识别不同版本的原型：
  - 含 `sharedTmpBuffer` 参数 → "用户传入临时空间"版本
  - 不含 `sharedTmpBuffer` 但函数体调用 `PopStackBuffer` → "框架申请临时空间"版本
  - 含 `calCount`/`count` 参数 → "部分参与计算"版本
  - 不含 `calCount`/`count` → "全部参与计算"版本
- **多个原型支持的硬件型号不一致时，必须分别标注每个原型支持的产品型号**
- **记录接口所在的头文件路径**

**输出格式**：

````
## 函数原型

- 头文件：xxx.h

### 原型 1：用户传入临时空间 + 部分参与计算
- 芯片支持：...
- 声明：
  ```cpp
  template <typename T, bool isReuseSource = false>
  __aicore__ inline void Xxx(...)
  ```

### 原型 2：...
````

### 5. 参数信息提取

#### 参数取值的 4 类代码来源（按优先级）

参数取值和约束信息从以下 4 类代码中提取，优先级从高到低：

**来源 1：API 接口头文件** — `include/{api_type}/**/*.h`
- 提取内容：基础语义、输入输出方向、模板默认值、少量显式约束、枚举类型定义
- 来源：`\param` 注释、`\tparam` 注释、函数原型定义、`enum`/`enum class` 定义

**来源 2：工具/公共头文件** — `include/{api_type}/**/*_utils.h`、`*_common.h`
- 提取内容：结构体字段默认值、字段含义、字段公式、公共枚举类型定义
- 来源：结构体定义、`enum`/`enum class` 定义、内联函数、常量定义

**来源 3：Tiling 参数定义和校验** — `include/{api_type}/**/*_tiling.h` + `impl/{api_type}/tiling/**/*.cpp`
- 提取内容：数值参数的单位、范围、合法组合、warning、tiling API 使用的枚举类型定义
- 来源：tiling 参数结构体定义、`enum`/`enum class` 定义、tiling 校验代码中的 assert/warning/条件判断

**来源 4：Kernel 侧校验函数** — `impl/{api_type}/detail/api_check/kernel_check/**`
- 提取内容：单个参数和参数间的硬约束
- 来源：check 函数中的条件判断、assert、错误提示

**基础 API 架构实现文件（强制补充来源）** — `impl/basic_api/dav_*/kernel_operator_*_impl.h`、`impl/basic_api/kernel_operator_*_base_impl.h`
- 对基础 API，若 `0_cross_dir.md` 中包含 `impl/basic_api/kernel_operator_*_base_impl.h` 或 `impl/basic_api/dav_*/kernel_operator_*_impl.h`，必须读取这些文件；若调用链指向基础 API 实现但 `0_cross_dir.md` 未列出，标注跨目录追踪不完整，不得跳过架构实现文件直接给出结论
- 提取内容：按产品/架构分支的参数校验、数据类型组合、底层 intrinsic 实参、结构体字段是否实际使用
- 重点模式：`#if defined(__NPU_ARCH__)`、`ASCEND_IS_AIC`、`SupportType<Tuple<...>>`、`ASCENDC_DEBUG_ASSERT`、`ASCENDC_ASSERT`、底层 intrinsic 调用、`XxxImpl(...)`、`XxxCal(...)`
- 当架构实现文件中存在明确校验时，以该校验为当前产品组的强证据；找不到明确校验时，才允许结合底层调用参数传递关系分析；若仍缺少可读取证据，在 `2_extract.md` 标注"【待开发补齐】"，不得泛化为"【需开发确认】"

**如果 API 调用了基础 API，还需要从基础 API 的 check 代码中提取约束。**

#### 芯片差异信息提取方法

参数取值和约束在不同产品间可能存在差异。提取时必须识别并记录这些差异。

**差异信息来源（按优先级）**：

**来源 A：`1_chipdiff.md` 报告**
- 读取"二、数据类型差异"章节，获取不同产品支持的数据类型集合差异
- 读取"四、参数约束差异"章节，获取不同产品的对齐要求、shape 限制、取值范围差异
- 读取"六、功能特性差异"章节，获取特定模板参数取值仅在特定产品有效的信息
- 直接引用报告中的结论和代码证据，无需重复分析

**来源 B：代码中直接提取**
- `#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == xxx)` 条件编译块内的数据类型特化逻辑
- 基础 API 架构实现文件中按产品分支出现的 `SupportType<Tuple<...>>`、`ASCENDC_DEBUG_ASSERT`、`ASCENDC_ASSERT`、底层 intrinsic 调用参数组合
- `\note support data type:` 注释中按芯片分段列出的数据类型
- `kernel_check` 代码中芯片条件分支内的校验逻辑差异
- `tiling` 校验代码中不同芯片的参数范围差异
- 使用 `references/chip_mapping.md` 将 `__NPU_ARCH__` 值转换为产品名称

**输出规则**：
- 参数取值在所有产品间无差异时，正常列出，不按产品拆分
- 参数取值区分产品时，按产品组分别列出（描述相同的产品合并），格式示例：
  ```
  - 支持的数据类型：
    - <term>产品A</term>、<term>产品B</term>：支持xxx
    - <term>产品C</term>：支持xxx
  ```
- 差异描述必须引用 `1_chipdiff.md` 中的具体章节作为来源

#### 逐参数提取维度

每个参数必须提取以下维度（如适用）：

1. **参数名**：与函数原型严格一致，不加粗
2. **输入/输出方向**：从 `[in]`/`[out]` 标记提取
3. **功能和场景**：从 `\param [in]/[out]` 注释中提取；复杂参数的使用场景从 `impl/{api_type}/detail/` 目录下的代码中分析
4. **数据类型**：
   - 从 `\note support data type:` 注释中提取，按位宽从小到大排列
   - **同一文件内不同 API 支持的数据类型可能不同，必须逐 API 提取，不可混用**
   - 原型中固定确定的数据类型不用单独说明
   - 数据类型存在多种情况的按规范名称列出，禁止使用 u8、s8 等不规范缩写
   - 接口支持的数据类型只和位宽有关时，用位宽表达：b8、b16、b32、b64
   - **按"芯片差异信息提取方法"提取不同产品的数据类型差异**
5. **TPosition 约束**：对 LocalTensor/GlobalTensor 类型参数，提取支持的 TPosition
6. **参数取值**：
   - 数值类参数：单位（数字和国际单位之间无空格，如"32字节"）、取值范围、默认值（从来源 1-3 提取）
   - 数据结构类参数：**完整结构体定义**（含各成员的类型、默认值、取值范围）、各成员介绍（从来源 2 提取）
   - 结构体定义过长时，给出所在头文件路径
   - 枚举类参数：当参数类型为 `enum`/`enum class`，或参数说明引用某个枚举类型时，必须追踪并提取该枚举类型的**完整定义**，包括枚举名、底层类型和全部枚举值；同时单独提取"当前接口支持取值"，二者不得混淆。完整枚举定义可以包含当前接口暂不支持的枚举值，当前支持取值必须来自注释、校验代码、tiling 约束或实现分支
   - 有特殊含义的取值不使用"魔鬼数字"，需解释取值含义
   - 对用于控制行为的参数或结构体成员，若代码只给出取值范围或注释为 "flag"、"mode"、"control"、"enable" 这类泛化描述，必须继续检索实现调用、校验代码、同名特性示例、README 和调用样例，提取每个取值的具体行为、典型配置方式、与其他 API/参数的配合关系和不适用场景
   - 对预留、内部使用或对外无需设置的参数/结构体成员，必须识别并记录"用户配置要求"。识别信号包括但不限于：名称或注释含 `reserved`、`reserve`、`rsv`、`resv`、`unused`、`pad`、`padding`、`internal`、`default/internal config`，字段仅参与位域填充/保留位，只有默认值且无 setter/构造参数入口，或实现中由接口内部覆盖设置
   - **预留参数调用链判定**：若参数由用户传入或作为模板参数暴露，但沿 wrapper、Impl/Cal、kernel_check/host_check、底层 intrinsic/最终计算函数追踪后，实际不参与计算、不参与分支选择、不参与校验约束、不影响临时空间/地址/shape/数据类型组合/输出布局，且没有用户必须配置的注释或样例，则可作为预留参数强证据。代码中出现 `(void)param`、`not effective`、`unused`、`reserved`、`not enabled currently` 等可作为强证据
   - **预留参数反向约束**：参数参与分支、模板特化、校验、地址计算、shape计算、临时空间计算、数据类型组合判断、输出布局或底层 intrinsic 实参时，不能判定为预留参数。不得仅凭有默认值、名称像 `config`/`reserve`、或结构体字段存在默认初始化就判定为预留参数
   - **场景差异处理**：同名参数在不同产品、算法模式、重载或代码路径中使用情况不同，必须按场景分别记录；若某些路径未使用、另一些路径使用，不得给出全局预留结论，需标注差异或"【需开发确认】"
   - 对上述参数/成员在 `2_extract.md` 中明确标注：`需要用户设置`、`用户无需设置，保持默认值`、`预留字段，保持默认值`、`接口内部使用，用户无需设置`、`【待开发补齐】` 或 `【需开发确认】`。保留代码证据，但不得仅因结构体中存在字段就推断为用户必须设置
   - **按"芯片差异信息提取方法"提取不同产品的参数取值差异**
   - 如单位在不同场景/数据类型下不同，需解释为什么是该单位以及不同数据类型下的换算关系
7. **参数配置方法**：复杂或有特殊要求的配置需提供说明
8. **参数间配合关系**：参数需要和其他参数或 API 配合使用时，描述配合关系
9. **约束条件**：单个参数的约束就近填写
10. **特殊值的处理**：特殊输入值的行为

**用户配置要求识别**：
- 函数签名中的参数必须保留；结构体成员也可保留，但每个参数/成员必须区分是否需要用户配置
- 对构造函数参数、setter 方法、调用样例中显式赋值的字段，优先判断为用户可配置字段；仍需结合注释和约束说明是否必须设置
- 对预留位、填充字段、内部编码字段、兼容旧名称字段、仅由实现内部赋值的字段，标注为预留/内部/无需设置，不把它们写成普通功能参数
- 对用户传入但底层未实际使用的参数，必须记录调用链证据。例如：外层接口接收该参数，但最终计算函数不接收或不消费该参数；实现中显式 `(void)param`；host/tiling 代码提示该参数 `not effective`。只有完成调用链追踪后才能标注为预留参数
- 如果参数只在 check 函数中作为模板参数出现，但 check 函数为空实现或未消费该参数，且最终计算不使用该参数，可记录为预留参数证据；如果 check 函数用该参数做约束校验，则不能判为预留
- 如果证据冲突，例如字段名称像预留字段但样例显式设置，必须在 `2_extract.md` 记录冲突并标注"【需开发确认】"

**无注释参数补全**：
- 当接口声明缺少 Doxygen `\param` 注释，或注释未覆盖全部函数参数时，禁止省略未注释参数；必须沿调用链继续追踪 wrapper、Impl、Cal、check 函数、参数结构体和底层 intrinsic 调用来补齐每个参数的语义、单位、范围和约束
- 重点追踪模式：`Xxx(...) -> XxxImpl(...) -> XxxCal(...) -> intrinsic(...)`、`CheckFuncXxx(...)` 构造的 `check::*ApiParams` 字段、`ASCENDC_CHECK_VALUE_RANGE`、`ASCENDC_ASSERT`、`SupportType`、`CheckTensorPos`、`CheckTensorAlign`
- 对于数据搬运、广播、矩阵搬运类接口，`blockCount`、`blockLen`、`srcGap`、`dstGap`、`srcStride`、`dstStride`、`repeatTimes`、`mask` 等控制参数必须逐项说明，不得因为头文件无注释而只写输入/输出 Tensor
- 如果语义只能从底层 intrinsic 名称和参数传递关系推断，必须在 `2_extract.md` 标注为推断结论并保留代码证据；如果仍缺少可读取证据，标注"【待开发补齐】"；如果证据冲突或需要接口 owner 裁定，标注"【需开发确认】"，但参数行仍必须存在

**模板参数提取**：
- 从 `\tparam [in]` 注释中提取描述、默认值、取值范围

**数据类型排列顺序**（固定，按位宽从小到大）：
bool、int4b_t、int8_t、uint8_t、fp4x2_e2m1_t、fp4x2_e1m2_t、hifloat8_t、fp8_e8m0_t、fp8_e5m2_t、fp8_e4m3fn_t、int16_t、uint16_t、half、bfloat16_t、int32_t、uint32_t、float、complex32、half2、bhalf2、int64_t、uint64_t、double、complex64

**数据类型判断方法**：
- C++ 模板重载：通过 `template <typename T>` 的实例化判断
- C 枚举：通过枚举值判断
- 模板特化：通过 `if constexpr (IsSameType<T, int4b_t>::value)` 等判断
- `enable_if` 约束：通过 `Std::enable_if<Std::is_same<PrimT<T>, U>::value>` 判断

**多参数组合约束提取**：
- 当数据类型、TPosition、shape、取值或功能行为由多个参数共同决定时，必须作为"多参数组合约束"记录到 `## 约束信息`，不要拆散到单个参数后丢失组合关系
- 先从 `## 函数原型` 建立"实际参数集合清单"：每个重载/模板原型都记录完整参数名、模板参数到实参的映射、参数结构体类型，以及该原型适用产品组。后续所有跨参数约束都必须挂到其中一个或多个参数集合上
- 组合约束按实际函数原型的参与参数集合提取。约束涉及 N 个参数，输出就必须保留 N 个参数维度；不得只记录其中 N-1 个参数的组合，再用"某参数存在时也支持/不支持"等文字补充
- 当某个参数只存在于部分重载或部分原型中时，它不是特殊分类依据，只是对应参数集合中的普通参与参数。输出时必须为包含该参数的参数集合单独记录完整组合；不能把该原型压缩为另一个参数集合的附加说明
- 遇到 `SupportType<Tuple<...>>`、`static_assert`、`ASCENDC_DEBUG_ASSERT`、`ASCENDC_ASSERT`、check 函数、底层 intrinsic 分发或模板特化同时涉及多个参数时，必须逐项展开每个 Tuple/条件对应的实际参数名和值，不得只记录单参数类型集合
- 特殊数据类型、特殊格式、特殊功能分支必须列出每一个明确组合；禁止在提取报告中概括为"标准组合"、"特殊类型组合"、"支持与某原型相同组合"、"额外支持"或"同上"
- 不同产品组、不同函数原型、不同参数结构体或不同代码路径的组合关系不一致时，必须分别记录；路径无法覆盖时标注"【待开发补齐】"，证据冲突或需要接口 owner 裁定时标注"【需开发确认】"，不得用并集合并成一个全局结论
- 推荐输出结构如下（参数名、列数、产品组以实际接口为准）：
  ```md
  - 多参数组合约束：<约束名称>
    - 适用产品：...
    - 适用参数集合：paramA / paramB / paramC
    - 证据：<文件路径 + 函数/宏/条件>
    - 组合：
      | paramA type | paramB type | paramC type | 备注 |
      | ... | ... | ... | ... |

  - 多参数组合约束：<约束名称>
    - 适用产品：...
    - 适用参数集合：paramA / paramB / paramC / paramD
    - 证据：<文件路径 + 函数/宏/条件>
    - 组合：
      | paramA type | paramB type | paramC type | paramD type | 备注 |
      | ... | ... | ... | ... | ... |
  ```

**输出格式**：

````
## 参数列表

### 模板参数

#### T
- 描述：操作数的数据类型
- 默认值：...
- 支持类型：
  - <term>产品A</term>、<term>产品B</term>：float、half
  - <term>产品C</term>：float、half、bfloat16_t
- 来源：`\note support data type:` in xxx.h；`1_chipdiff.md` 二、数据类型差异
### 接口参数

#### dstTensor
- 方向：输出
- 类型：xxx
- TPosition：xxx
- 描述：目的操作数
- 支持的数据类型：...
- 约束：...
- 来源：...

#### srcTensor
- 方向：输入
- 类型：LocalTensor<T>
- TPosition：...
- 描述：源操作数
- 支持的数据类型：...
- 约束：...
- 来源：...

#### pattern
- 方向：输入
- 类型：ReducePattern
- 描述：用于指定归约轴
- 枚举定义：
  ```cpp
  enum class ReducePattern : uint32_t {
      AR = 0,
      RA = 1,
      R,
      ARA,
  };
  ```
- 当前接口支持取值：AscendC::ReducePattern::AR、AscendC::ReducePattern::RA
- 来源：xxx_tiling.h；tiling 校验代码

#### {结构体参数名}
- 方向：输入
- 类型：{结构体名}
- 描述：...
- 结构体定义：
  ```cpp
  struct XxxParams {
      uint16_t field1 = 0;   // 字段1说明
      uint32_t field2 = 0;   // 字段2说明
  };
  ```
- 各成员说明：
  - field1：...（功能、单位、取值范围）
  - field2：...（不同场景下单位可能不同时需说明）
- 来源：xxx_utils.h
````

### 6. 返回值提取

- 与函数原型中的返回值类型严格一致
- `void` → "无"
- 非 void → 列出返回值单位和每个具体取值的含义说明

### 7. 约束信息提取

#### 约束来源 4 级优先级

**第一优先级：Kernel 侧校验函数** — `impl/{api_type}/detail/api_check/kernel_check/**`
- 最适合拿"必须满足"的硬约束
- 能拿到：
  - srcShape 各轴 > 0
  - `srcTensor.GetSize()` 下界约束
  - `dstTensor.GetSize()` 下界约束
  - TPosition 约束
  - `TensorReuseVerifyingParameters(...)` 地址复用/重叠约束
- **注意**：可能会有错/遗漏，需与其他来源交叉验证

**第二优先级：Tiling / Host 侧校验** — `impl/{api_type}/tiling/**/*.cpp`
- 能拿到：
  - 参数取值范围约束
  - 参数组合合法性
  - 某些参数"不生效"的 warning
  - tmp size 相关限制
- **【约束归属边界】** tiling 文件中往往同时包含目标 API 的 tiling 逻辑，以及 `GetXxxTmpSize`、`GetXxxTmpBufferFactorSize` 等辅助接口的实现。识别方法：头文件中有独立 `\brief` 注释的函数是独立文档 API。这类独立 API 在 `.cpp` 中的参数校验代码（`assert`/`CHECK`/条件判断）属于**该辅助接口自身的约束**，禁止归入目标 API 的约束说明。在目标 API 文档中，只需在相关参数描述里写明"需调用 `GetXxx` 接口获取所需空间大小"即可，不引入 `GetXxx` 本身的参数约束

**第三优先级：接口头文件注释和条件编译** — `include/{api_type}/**/*.h`
- 能拿到：
  - `support data type`
  - shape 维度匹配要求
  - 对齐要求
  - `ASCEND_IS_AIC`
  - `#pragma begin_pipe(V)`、`__inout_pipe__(V)` 等原始编译限定符/管线标记（只能作为代码事实记录，不得自行翻译为中文执行管线术语）
  - `__NPU_ARCH__`

**第四优先级：实现代码** — `impl/{api_type}/detail/**`
- 只适合补证，不适合当主来源
- 用来确认：
  - 某些约束是否真影响行为
  - 某些临时空间/公式约束是否来自真实实现

**通用兜底规则：TPosition / 物理存储单元通用地址对齐**
- 当具体 API 的 kernel_check、接口注释、tiling 校验和实现代码均未给出操作数起始地址对齐要求，但参数类型或约束中能确认 `TPosition` / 物理存储单元时，按以下通用规则推导操作数起始地址对齐要求
- 该规则只用于操作数起始地址，不用于推导数据长度、stride、blockLen、shape 等其他对齐或整除约束
- 具体 API 的显式说明或代码校验优先于通用兜底规则；二者冲突时以具体 API 约束为准，并在 `2_extract.md` 中记录冲突和采用结论
- 通用对齐表：
  - `Global Memory`：无对齐要求
  - `Unified Buffer`：32Byte对齐
  - `L1 Buffer`：32Byte对齐
  - `L0A Buffer` / `L0B Buffer`：512Byte对齐
  - `L0C Buffer`：64Byte对齐
  - `BiasTable Buffer`：64Byte对齐
  - `Fixpipe Buffer`：64Byte对齐
- 常见 TPosition 映射：
  - `GM` / `GlobalTensor`：对应 Global Memory
  - `VECIN` / `VECCALC` / `VECOUT`：对应 Unified Buffer
  - `A1` / `B1` / `TSCM`：对应 L1 Buffer
  - `A2`：对应 L0A Buffer
  - `B2`：对应 L0B Buffer
  - `CO1`：对应 L0C Buffer
  - `C2`：对应 BiasTable Buffer
  - `C2PIPE2GM`：对应 Fixpipe Buffer

#### 约束考虑维度（带 ★ 为必查）

- ★ **源操作数与目的操作数地址复用约束**
  - 通过 kernel_check 代码中 `TensorReuseVerifyingParameters` 的调用传参判断
  - 查看传参：`VA_ARGS_TO_MAKE_TUPLE(dstTensor, srcTensor, sharedTmpBuffer)` 中的参数表示这些参数之间不能地址复用
  - `TensorReuseVerifyingParameters` 内部调用 `MultipleTensorReuseLoopCheck` 逐对检查参数地址重叠
  - 未出现在 `VA_ARGS_TO_MAKE_TUPLE` 中的参数不受此约束
- ★ **操作数地址对齐要求**
  - 优先从 kernel_check 中的 `CheckTensorAlign`、断言、错误提示等对齐校验提取
  - 其次从 `\param` / `\note` 注释中的对齐要求提取（如 `padded to 32B aligned up`）
  - 再从 tiling 校验或实现代码中对齐相关的计算逻辑推断
  - 上述来源均无明确结论时，若参数的 `TPosition` / 物理存储单元可确认，则按"通用兜底规则：TPosition / 物理存储单元通用地址对齐"推导
  - 若参数支持多个 `TPosition`，分别列出每个 `TPosition` 对应的对齐要求；多个 `TPosition` 对齐值相同时可合并描述
  - 在 `2_extract.md` 中区分结论来源类型：`具体 API 约束`、`通用规则推导`、`无法确认`
  - 通用规则推导需写清推导链，例如：`srcTensor：TPosition 为 A2，对应 L0A Buffer，按通用地址对齐规则，起始地址需512Byte对齐。`
  - 缺少 `TPosition` / 存储单元信息且无显式对齐证据时，标注"【待开发补齐】"，不得臆测对齐要求；只有对齐证据冲突时才标注"【需开发确认】"
- **多个参数组合使用或参数之间的约束**
  - 从 kernel_check 中多个参数同时参与校验的条件判断提取
  - 从 tiling 校验中参数组合合法性检查提取
  - 从基础 API 架构实现文件中的 `SupportType<Tuple<...>>`、`ASCENDC_DEBUG_ASSERT`、底层 intrinsic 分发提取数据类型组合、参数取值组合和功能模式组合
  - 输出时按产品组和实际函数原型参与参数集合记录，保留参数名与组合值，禁止只写"标准组合"、"同某原型组合"、"特殊类型组合"等概括结论
- **参数名与函数原型保持一致**
- **在参数配置方面，和通用的API参数介绍相比有没有额外需要注意的地方**
  - 通用参数（如 dstTensor、srcTensor 等）在大部分 API 中的含义一致，但当前 API 可能有特殊要求
  - 数据类型的判断方法：
    - C++ 模板重载：通过 `template <typename T>` 的实例化判断
    - C 枚举：通过枚举值判断
    - 模板特化：通过 `if constexpr (IsSameType<T, xxx>::value)` 判断不同类型的特殊处理
    - `enable_if` 约束：通过 `Std::enable_if<Std::is_same<PrimT<T>, U>::value>` 判断类型匹配关系
  - 结构体参数中各成员在不同场景下的含义差异
- **在API使用、参数配置、计算结果排布方面开发者容易理解错误、易混淆的地方**
- **调用后是否需要恢复环境**
  - 需分析寄存器相关的代码，如 `set_mask_count()` / `set_mask_norm()` / `set_vector_mask()` 的成对调用
  - 数据相关：查看函数是否修改了全局状态（如 mask 寄存器、向量寄存器）
- **代码限定符与管线标记**
  - `__inout_pipe__(V)`、`__inout_pipe__(MTE2)`、`__inout_pipe__(MTE3)`、`__inout_pipe__(S)`、`__inout_pipe__(FIX)`、`#pragma begin_pipe(V)` 等只能按代码原文记录
  - 禁止将上述标记自行翻译或扩写为"Vector管线"、"Vector流水线"、"Vector Core管线"、"Vector Core流水线"、"MTE管线"、"MTE流水线"、"Scalar管线"、"Fixpipe管线"等术语
  - 若术语表未给出某个代码标记的规范中文名，禁止创造中文译名；保留代码标记原文并说明"接口原型包含..."即可
  - 这类代码标记不应进入功能描述；只有当它构成用户可见的使用约束时，才在"约束信息"中原样记录
- **API 对特殊数据类型（如 int4b_t）的支持差异**
- **API接口支持的开发方式有无约束**（Kernel 直调开发方式和工程化开发方式是否都支持）
- **其他从代码中提取到的、开发者使用时需要了解的约束**

（注意，接口的约束要全面，保证资料内容完备性）

#### 输出参数初始化需求（构造调用示例前置证据）

对所有输出参数（如 `dstTensor`、`dst`、`yLocal`、`outTensor`）必须额外分析实现代码，判断调用前是否需要用户初始化或清零，并在"约束信息"中记录明确结论和来源：

- **不需要初始化/清零**：实现代码对输出参数执行覆盖写入，例如 `DataCopy(dst, ...)`、`Cast(dst, ...)`、`Adds(dst, src, 0, ...)`、`BlockReduce*`/`WholeReduce*`直接写入输出、`Reg::StoreAlign(dstAddr, ...)`、`Reg::StoreUnAlign(... dstAddr ...)` 等，且未读取输出参数原值参与计算。
- **需要初始化/清零**：实现代码读取输出参数原值参与累加、归约或原地更新，例如 `Add(dst, dst, ...)`、`Muls(dst, dst, ...)`、`RepeatReduceSum` 累加模式、`AtomicAdd`、对 Global Memory 输出地址做累加写回，或代码/示例/注释明确要求先清零。
- **无法确认**：未能从实现代码确认输出参数是否覆盖写入或依赖旧值时，缺少可读取证据标注"【待开发补齐】"，证据冲突或需接口 owner 裁定时标注"【需开发确认】"，禁止在调用示例中自行加入清零操作。

记录格式：

```
### 输出参数初始化需求

- dstTensor：不需要调用前清零。来源：xxx_impl.h:xx `Cast(dstTensor, ...)` 覆盖写入；未发现读取 dstTensor 原值参与计算。
```

### 8. 调用示例提取

#### 定位规则

所有调用示例位于 `examples/` 目录下，根据 API 所属类别确定子目录：

| API 所在目录 | 示例所在目录 |
|-------------|-------------|
| `include/adv_api/**` | `examples/01_simd_cpp_api/` |
| `include/basic_api/**` | `examples/01_simd_cpp_api/` |
| `include/c_api/**` | `examples/02_simd_c_api/` |
| `include/simt_api/**` | `examples/03_simt_api/` |

在对应子目录下按 API 名称（全小写）递归搜索目录名和 `.asc` 文件，找到包含目标 API 调用的示例文件。

#### 提取规则

1. **定位示例文件**：在 `examples/` 对应子目录中按 API 名称递归搜索，优先选择目录名或文件名与 API 名称精确匹配的 `.asc` 文件；若无精确匹配，再选择文件内容包含目标 API 调用（如 `AscendC::API名`、`API名<`、`API名(`）的 `.asc` 文件
2. **提取 Compute 函数内容**：`.asc` 文件中 `Compute()` 函数体包含了目标 API 的实际调用，提取函数体内容
3. **记录示例文件路径**

#### 输出格式

````
## 调用示例来源

- 示例文件：{绝对路径}/xxx.asc
- Compute 函数内容：
  ```cpp
  // Compute() 函数体原文
  ```
- 如未找到示例文件，标注"【未找到对应调用示例】"
````

## 输出结构总览

```markdown
# {API名} 信息提取报告

## API 名称
...

## 产品支持情况
（引用自 1_chipdiff.md）

## 功能说明
### 功能描述
### 功能场景（如有多个）
### 计算公式

## 函数原型
（按类型分组，每个原型含芯片支持信息和头文件路径）

## 参数列表
### 模板参数
### 接口参数
（每个参数含：方向、类型、TPosition、描述、数据类型、取值、约束、来源）
（结构体参数含完整结构体定义和各成员说明）

## 返回值
...

## 约束信息
（按 4 级优先级排列，标注来源）

## 调用示例来源
（examples/ 目录中的示例文件路径）

## 代码分析清单
（列出所有分析过的文件及分析原因，使用绝对路径）
```
