# AscendC 文档生成任务

## 任务目标

汇总 chipdiff 和 extract 阶段产出，生成完整的 AscendC API 参考文档。文档章节固定，使用 HTML 表格呈现参数说明和产品支持情况。

**核心要求**：
1. **API 名称**：使用 extract 报告中的 API 名称（大驼峰形式），在整个文档中保持一致
2. **信息来源**：所有内容必须从阶段产出报告（`1_chipdiff.md`、`2_extract.md`）中获取，禁止臆测。本任务描述中的示例仅说明格式，不要照搬
3. **前后自洽**：参数说明中的变量描述必须与功能说明中的计算公式严格对应；功能说明、参数说明、约束说明之间不能出现前后矛盾
4. **严禁输出思考过程**：输出必须是纯净的文档正文，严格按模板章节结构输出。禁止出现以下内容：
   - 分析推理过程（如"根据代码中的宏定义判断..."、"结合芯片映射关系..."）
   - 自我纠正或注解（如"注意：此处..."、"正确示例为..."）
   - 判断依据说明（如"由于函数体内含xxx判断，表明..."）
   - 推测性描述（如"若存在"、"需确认是否支持"）
   - 章节间的过渡/总结性段落
   只输出面向最终读者的技术文档内容，不输出任何中间思考、分析或推导文字

## 输入输出约定

### 输入

- `./outputs/{API名}/1_chipdiff.md` — 芯片差异分析报告
- `./outputs/{API名}/2_extract.md` — 信息提取报告（主要信息来源）
- `./outputs/{API名}/0_prototype.md` — 外部预处理提取的函数原型，作为函数原型章节的优先来源
- `./outputs/{API名}/0_call_example.md` — 外部预处理调用示例结果；generate 阶段仍需生成模型 fallback 示例，最终合成时脚本有效示例会替换该章节
- `references/chip_mapping.md` — 芯片→产品映射表
- `references/common_terminology.yml` — 术语规范
- `references/ascend_950_npu_architecture.md` — 昇腾950架构前置知识；技能启动时已读取，用于术语和架构表述约束，不作为 API 事实来源

当阶段产出信息不足时，可主动探索 `include/`、`impl/` 对应目录补充分析。**补充分析时只能读取外部预处理生成的 `./outputs/{API名}/0_cross_dir.md`，不得在 generate 阶段运行 `scripts/extract-cross-dir.js`。若 `0_cross_dir.md` 缺失或明显不完整，停止补充分析并标注"【待开发补齐】"，不得跳过跨目录追踪自行补写结论。**

不确定信息标记口径：
- `【待开发补齐】`：缺少可读取证据、实现隐藏、脚本未覆盖、跨目录追踪不完整，或需要后续补抽取/补规则才能确认的文档必需信息。
- `【需开发确认】`：代码证据冲突、不同产品/路径行为不一致且无法从公开代码判断最终口径，或涉及接口 owner 语义裁定的内容。

### 输出

- `./outputs/{API名}/3_generate.md`

---

## 文档章节结构（固定顺序）

按以下章节顺序输出，章节标题不带任何数字编号（不要写"一、""二、"等）：

1. 首先输出一级标题 `# API名称`（使用 extract 报告中的 API 名称）
2. 然后依次输出以下二级章节：`## 产品支持情况`、`## 功能说明`、`## 函数原型`、`## 参数说明`、`## 返回值说明`、`## 约束说明`、`## 调用示例`

---

## 产品支持情况

使用以下 HTML 表格模板，按固定顺序列出所有产品，支持打√，不支持打×。

**填写规则：**
- 以 `1_chipdiff.md` 中的产品支持结论为唯一依据
- 不同函数原型支持的硬件型号不一致时，在函数原型部分明确写明
- 产品型号顺序按新产品到老产品排列

**完整 HTML 表格模板**（固定 6 个产品行）：

<table>
<thead align="left">
<tr id="row_support">
  <th class="cellrowborder" valign="top" width="57.99999999999999%" id="mcps1.1.3.1.1">
    <p id="p_product"><a name="p_product"></a><a name="p_product"></a><span id="ph_product_title"><a name="ph_product_title"></a><a name="ph_product_title"></a>产品</span></p>
  </th>
  <th class="cellrowborder" align="center" valign="top" width="42%" id="mcps1.1.3.1.2">
    <p id="p_support_status"><a name="p_support_status"></a><a name="p_support_status"></a>是否支持</p>
  </th>
</tr>
</thead>
<tbody>
<tr id="row_ascend910">
  <td class="cellrowborder" valign="top" width="57.99999999999999%" headers="mcps1.1.3.1.1 ">
    <p id="p_ascend910"><a name="p_ascend910"></a><a name="p_ascend910"></a><span id="ph_ascend910"><a name="ph_ascend910"></a><a name="ph_ascend910"></a><term id="term_ascend_950">Ascend 950PR/Ascend 950DT</term></span></p>
  </td>
  <td class="cellrowborder" align="center" valign="top" width="42%" headers="mcps1.1.3.1.2 ">
    <p id="p_support_ascend910"><a name="p_support_ascend910"></a><a name="p_support_ascend910"></a>√或×</p>
  </td>
</tr>
<tr id="row_atlas_a3">
  <td class="cellrowborder" valign="top" width="57.99999999999999%" headers="mcps1.1.3.1.1 ">
    <p id="p_atlas_a3"><a name="p_atlas_a3"></a><a name="p_atlas_a3"></a><span id="ph_atlas_a3"><a name="ph_atlas_a3"></a><a name="ph_atlas_a3"></a><term id="term_atlas_a3_training">Atlas A3 训练系列产品</term>/<term id="term_atlas_a3_inference">Atlas A3 推理系列产品</term></span></p>
  </td>
  <td class="cellrowborder" align="center" valign="top" width="42%" headers="mcps1.1.3.1.2 ">
    <p id="p_support_atlas_a3"><a name="p_support_atlas_a3"></a><a name="p_support_atlas_a3"></a>√或×</p>
  </td>
</tr>
<tr id="row_atlas_a2">
  <td class="cellrowborder" valign="top" width="57.99999999999999%" headers="mcps1.1.3.1.1 ">
    <p id="p_atlas_a2"><a name="p_atlas_a2"></a><a name="p_atlas_a2"></a><span id="ph_atlas_a2"><a name="ph_atlas_a2"></a><a name="ph_atlas_a2"></a><term id="term_atlas_a2_training">Atlas A2 训练系列产品</term>/<term id="term_atlas_a2_inference">Atlas A2 推理系列产品</term></span></p>
  </td>
  <td class="cellrowborder" align="center" valign="top" width="42%" headers="mcps1.1.3.1.2 ">
    <p id="p_support_atlas_a2"><a name="p_support_atlas_a2"></a><a name="p_support_atlas_a2"></a>√或×</p>
  </td>
</tr>
<tr id="row_atlas_200i_500">
  <td class="cellrowborder" valign="top" width="57.99999999999999%" headers="mcps1.1.3.1.1 ">
    <p id="p_atlas_200i_500"><a name="p_atlas_200i_500"></a><a name="p_atlas_200i_500"></a><span id="ph_atlas_200i_500"><a name="ph_atlas_200i_500"></a><a name="ph_atlas_200i_500"></a><term id="term_atlas_200i_500">Atlas 200I/500 A2 推理产品</term></span></p>
  </td>
  <td class="cellrowborder" align="center" valign="top" width="42%" headers="mcps1.1.3.1.2 ">
    <p id="p_support_atlas_200i_500"><a name="p_support_atlas_200i_500"></a><a name="p_support_atlas_200i_500"></a>√或×</p>
  </td>
</tr>
<tr id="row_atlas_inference">
  <td class="cellrowborder" valign="top" width="57.99999999999999%" headers="mcps1.1.3.1.1 ">
    <p id="p_atlas_inference"><a name="p_atlas_inference"></a><a name="p_atlas_inference"></a><span id="ph_atlas_inference"><a name="ph_atlas_inference"></a><a name="ph_atlas_inference"></a><term id="term_atlas_inference">Atlas 推理系列产品</term></span></p>
  </td>
  <td class="cellrowborder" align="center" valign="top" width="42%" headers="mcps1.1.3.1.2 ">
    <p id="p_support_atlas_inference"><a name="p_support_atlas_inference"></a><a name="p_support_atlas_inference"></a>√或×</p>
  </td>
</tr>
<tr id="row_atlas_training">
  <td class="cellrowborder" valign="top" width="57.99999999999999%" headers="mcps1.1.3.1.1 ">
    <p id="p_atlas_training"><a name="p_atlas_training"></a><a name="p_atlas_training"></a><span id="ph_atlas_training"><a name="ph_atlas_training"></a><a name="ph_atlas_training"></a><term id="term_atlas_training">Atlas 训练系列产品</term></span></p>
  </td>
  <td class="cellrowborder" align="center" valign="top" width="42%" headers="mcps1.1.3.1.2 ">
    <p id="p_support_atlas_training"><a name="p_support_atlas_training"></a><a name="p_support_atlas_training"></a>√或×</p>
  </td>
</tr>
</tbody>
</table>

---

## 功能说明

> 说明：本任务描述中的"示例"仅用于说明结构与写法，不是事实来源。生成时禁止复用示例里的 API 名称、参数名、数值、产品名与场景，必须以阶段产出报告为唯一依据。

### 输出格式模板

功能说明的输出结构如下（每个部分的具体写作要求见后文）：

```
## 功能说明

{功能描述段落}

计算公式如下：
$$
{公式}
$$

其中，{变量映射说明}。
```

**多功能场景时**，在 `## 功能说明` 下按场景分段说明：

```
## 功能说明

- **{场景名称}**：{功能描述段落}

计算公式如下：
$$
{公式}
$$

其中，{变量映射说明}。

- **{场景名称}**：{功能描述段落}
...
```
### 各部分写作要求

#### 功能描述
- 以 `2_extract.md` 中"功能描述"章节的内容为基础，组织为面向读者的文档语言
- 明确说明三点：**API的功能（作用、目的）是什么？使用后用户体验的变化？如何使用？**
- 简洁精炼，用一两句话直接说明API做什么，不要添加与API功能无直接关系的背景描述
- 采用规格说明式语言，每句话都传递关键技术信息，不要有解释性铺垫或过渡段落
- **参数名引用时必须给出含义**：功能描述正文中若引用参数名称（包括：函数模板参数如 `T`、`accType`；结构体字段如 `outter`、`inner`、`n`；函数参数名），**必须在首次引用时同步说明其含义**（例如："输入数据类型`T`"、"行数`outter`"、"列数`inner`"），不可裸用参数名而不解释其语义
- **代码限定符不进功能描述**：`__inout_pipe__(...)`、`#pragma begin_pipe(...)` 等编译限定符/管线标记不得写入功能描述，也不得转写为"Vector管线"、"Vector流水线"、"MTE管线"等自然语言执行管线描述；即使 `2_extract.md` 的功能描述中包含这类表述，生成时也必须删除

#### 计算公式
- **必选项**，所有 API 均须包含，包括逻辑运算类、归约类、比较类、数据搬运类 API
- 从 `2_extract.md` 中"计算公式"章节获取
- 公式变量名与函数原型中的变量名保持一致，数学表达式复用数学符号保证简洁
- 公式后必须附加完整变量映射说明，覆盖公式中的全部符号
- **公式符号不能悬空**：公式中出现的所有函数参数、模板参数、结构体字段、下标变量、辅助变量、集合/范围变量和单位换算变量都必须在"其中，..."说明中解释。禁止出现未解释的 `i`、`j`、`k`、`n`、`m`、`r`、`c` 等符号
- **下标范围必须呈现**：公式使用索引时，必须写明索引语义和取值范围。例如块搬运/广播类公式必须说明 `i` 为块索引，`0 <= i < blockCount`；`j` 为块内索引，`0 <= j < blockLen`
- **控制参数必须进入公式说明**：`blockCount`、`blockLen`、`srcGap`、`dstGap`、`srcStride`、`dstStride`、`repeatTimes`、`mask`、`axis`、`shape` 等影响范围、地址偏移或布局的参数，必须出现在公式或公式说明中；如果该参数不直接改变数值计算，也要说明其控制的范围/布局含义
- 如 `2_extract.md` 中标注了需要图示辅助说明的关键点，需在功能说明中增加图示说明
- **公式必须使用块级格式**，`$$` 必须单独占一行，公式内容在中间行。禁止将 `$$` 和公式写在同一行
- 多场景功能说明使用无序列表时，属于某个场景的"计算公式如下："、`$$` 公式块和"其中，..."变量说明必须缩进到同一个列表项内（通常为两个空格），不得顶格写成脱离该场景的独立段落

### 通用规则

**场景拆分**：
- 不同芯片版本支持的API功能不同时，在 `## 功能说明` 下按场景分段说明，不新增 `### 场景N`、`#### 场景N` 或以变体名命名的 Markdown 子标题
- 同一芯片版本支持的API功能不同时，使用短段落或无序列表分点说明；场景名称使用加粗短语（如 `- **{场景名称}**：...`），不使用标题层级
- 场景编号只在确有必要区分流程时出现在正文中，不作为标题层级

**禁止事项**：
- 不体现API内部实现原理，强调"做什么"而非"怎么做"
- 不介绍迭代的并行度PAR，公式中避免出现PAR
- 可选输入不在功能说明中体现，在参数说明中说明即可
- 参数配置逻辑放在参数说明中，不在此体现
- shape描述用英文括号，如 \(64, 64\)
- 同一章节内相同的概念名称、参数名、单位保持一致
- **禁止在功能说明中出现"使用约束"子章节或约束列表**，所有约束统一放在 `## 约束说明` 章节
- 禁止把代码中的 `V`、`MTE2`、`MTE3`、`S`、`FIX` 等限定符自行展开或翻译为未在术语表中定义的中文术语；需要保留时只写代码原文，例如"`__inout_pipe__(V)`"

---

## 函数原型

### 结构组织要求
- 一个 API 有多个函数原型时，按参数中结构体的不同拆分呈现
- 后续内容中要区分不同原型的，与函数原型中的介绍顺序保持相同

### 内容要求
- **一致性**：函数原型优先使用 `0_prototype.md` 的代码块；若 `0_prototype.md` 与 `2_extract.md` 不一致，以 `0_prototype.md` 为函数签名文本来源，并在原型差异说明或参数说明中保留 `2_extract.md` 已确认的语义信息。函数名、参数名（含模板参数）、参数类型、返回值类型、函数限定符、原型数量必须一致
- 使用 C++ 代码块呈现，不带末尾分号
- 多个原型时，用列表分别呈现。函数原型代码块之后，必须添加一段文字，详细解释多个原型之间的区别、各自的使用方式和适用场景。例如：含 sharedTmpBuffer 参数的原型由用户手动管理临时空间（灵活性高、内存利用率高），不含该参数的原型由框架自动申请临时空间（使用简单但需预留空间）。同时应说明临时空间大小的获取方式（如关联的 GetXxxTmpSize 接口）
- 若多个原型仅由 `LocalTensor`/`GlobalTensor` 参数类型区分数据来源或目的位置，列表项标签和差异说明不得使用 `Local→Local`、`GM→Local`、`Global→Local`、`Local->Local` 等把 Tensor 类型直接拼成搬运方向的写法；应写为"`src`为LocalTensor的重载"、"`src`为GlobalTensor的重载"，并在适用场景中优先使用可确认的 TPosition 数据通路（如"A1->A2、B1->B2数据通路的搬运"、"GM->A1、GM->B1数据通路的搬运"）
- 不输出接口所在头文件、代码文件路径或证据来源说明；函数原型章节只展示原型本身、重载差异、使用方式和适用场景
- 多个原型支持的硬件型号不一致时，在对应原型代码块后用一句话写明**不支持该原型的产品**（反向表述），格式为：`<term>产品X</term>、<term>产品Y</term>不支持此原型。`；禁止正向罗列全部支持产品——顶部产品支持情况表已承载该信息，此处只写差异例外
- 硬件型号限定若已体现在原型的列表项标签中（如"BitMode不带偏置矩阵（仅<term>Ascend 950PR/Ascend 950DT</term>）"），其后的描述文字**不得重复**产品名，直接描述该原型与其他原型的功能差异即可

**格式示例（仅示意结构，函数签名必须以报告为准）：**

- 通过 sharedTmpBuffer 入参传入临时空间
  - 源操作数 Tensor 全部/部分参与计算
    ```cpp
    template <typename T, bool isReuseSource = false>
    __aicore__ inline void TargetApi(const LocalTensor<T>& dstTensor, const LocalTensor<T>& srcTensor, const LocalTensor<uint8_t>& sharedTmpBuffer, const uint32_t calCount)
    ```
  - 源操作数 Tensor 全部参与计算
    ```cpp
    template <typename T, bool isReuseSource = false>
    __aicore__ inline void TargetApi(const LocalTensor<T>& dstTensor, const LocalTensor<T>& srcTensor, const LocalTensor<uint8_t>& sharedTmpBuffer)
    ```
- 接口框架申请临时空间
  - 源操作数 Tensor 全部/部分参与计算
    ```cpp
    template <typename T, bool isReuseSource = false>
    __aicore__ inline void TargetApi(const LocalTensor<T>& dstTensor, const LocalTensor<T>& srcTensor, const uint32_t calCount)
    ```
  - 源操作数 Tensor 全部参与计算
    ```cpp
    template <typename T, bool isReuseSource = false>
    __aicore__ inline void TargetApi(const LocalTensor<T>& dstTensor, const LocalTensor<T>& srcTensor)
    ```

---

## 参数说明

模板参数和接口参数在同一个"参数说明"章节下，分两个表格：
- 有模板参数时：先写 **表 1 模板参数说明**，再写 **表 2 接口参数说明**
- 无模板参数时：只写一个接口参数说明表格
- `## 参数说明` 下禁止新增 `### 模板参数`、`### 接口参数`、`### 结构体成员说明` 等自创子标题；只能使用规范表题（如 `**表 1**  模板参数说明`、`**表 2**  接口参数说明`）和 HTML 表格组织内容
- **参数说明必须完备，禁止遗漏任何参数**
- **参数取值范围以 `2_extract.md` 中提取的明确信息为准**
- 接口声明中的每个参数都必须在接口参数表中出现；即使 `2_extract.md` 标注某个参数语义来自实现链路推断，也必须保留该参数行并写明已确认的语义、单位、范围、"【待开发补齐】"或"【需开发确认】"

### 表 1：模板参数说明（2列：参数名、描述）

**格式示例（仅示意表结构，参数内容需来自提取报告）：**

**表 1**  模板参数说明

<table>
<thead align="left">
<tr>
  <th class="cellrowborder" valign="top" width="19.39%"><p>参数名</p></th>
  <th class="cellrowborder" valign="top" width="80.61%"><p>描述</p></th>
</tr>
</thead>
<tbody>
<tr>
  <td class="cellrowborder" valign="top"><p>T</p></td>
  <td class="cellrowborder" valign="top"><p>操作数的数据类型。</p><p><term>产品A</term>、<term>产品B</term>，支持的数据类型为：类型1、类型2、类型3。</p><p><term>产品C</term>，支持的数据类型为：类型1、类型2、类型3、类型4。</p></td>
</tr>
<tr>
  <td class="cellrowborder" valign="top"><p>isReuseSource</p></td>
  <td class="cellrowborder" valign="top"><p>是否允许修改源操作数，默认值为false。设置为true时复用src的内存空间，节省内存；设置为false时不复用。</p></td>
</tr>
</tbody>
</table>

### 表 2：接口参数说明（3列：参数名、输入/输出、描述）

**格式示例（仅示意表结构，参数内容需来自提取报告）：**

**表 2**  接口参数说明

<table>
<thead align="left">
<tr>
  <th class="cellrowborder" valign="top" width="18.36%"><p>参数名</p></th>
  <th class="cellrowborder" valign="top" width="10.09%"><p>输入/输出</p></th>
  <th class="cellrowborder" valign="top" width="71.55%"><p>描述</p></th>
</tr>
</thead>
<tbody>
<tr>
  <td class="cellrowborder" valign="top"><p>paramOut</p></td>
  <td class="cellrowborder" valign="top"><p>输出</p></td>
  <td class="cellrowborder" valign="top"><p>输出参数描述示例。</p></td>
</tr>
<tr>
  <td class="cellrowborder" valign="top"><p>paramIn</p></td>
  <td class="cellrowborder" valign="top"><p>输入</p></td>
  <td class="cellrowborder" valign="top"><p>输入参数描述示例。</p></td>
</tr>
</tbody>
</table>

### 参数描述书写规则

**参数名**：与函数原型严格一致，不加粗

**输入/输出**：输入表示入参，输出表示出参

**参数术语**：
- 描述 `src`、`dst`、`srcGap`、`dstGap`、`srcStride`、`dstStride` 等参数时，统一使用"源操作数"和"目的操作数"
- 禁止引入"源端"、"目的端"、"源端地址"、"目的端地址"、"源端块间隔"、"目的端块间隔"等非规范名词；应分别改为"源操作数"、"目的操作数"、"源操作数地址"、"目的操作数地址"、"源操作数块间隔"、"目的操作数块间隔"

**存储位置表述**：
- 描述 AscendC 存储位置时，必须区分三层概念：`LocalTensor`/`GlobalTensor` 是 Tensor 类型，`TPosition` 是逻辑位置，`L1 Buffer`/`L0A Buffer`/`L0B Buffer`/`L0C Buffer`/`Global Memory` 是物理存储或内存空间
- 参数说明优先采用人工文档句式：`类型为LocalTensor，支持的TPosition为A2/B2。`、`类型为GlobalTensor。`。不要在参数表中把 `LocalTensor`/`GlobalTensor` 和物理 Buffer 写成括号同位语
- 功能说明和数据流描述优先使用逻辑位置。数据搬运类 API 通常描述为"搬运"，例如：`Load2D支持如下数据通路的搬运：`、`支持如下数据通路：A1->A2、B1->B2。`；矩阵计算类 API 可写为：`矩阵A、矩阵B和结果矩阵分别为A2/B2/CO1中的数据。`
- 搬运方向、功能场景和原型标签不得用 `Local→Local`、`GM→Local`、`Global→Local`、`Local->Local` 等由 Tensor 类型拼接出的模型自造标签代替真实数据通路；若只能从原型确认 Tensor 类型，应表述为"`src`为LocalTensor"或"`src`为GlobalTensor"，不能推断具体 TPosition。只有 `2_extract.md` 明确给出 TPosition 时，才写"A1->A2、B1->B2"、"GM->A1、GM->B1"等数据通路
- 物理 Buffer 只在必要场景出现：映射解释（如 `TPosition为A2时，对应L0A Buffer`）、地址对齐（如 `TPosition为A2/B2时，起始地址需512Byte对齐`）、硬件数据通路说明（如 `A1/B1对应L1 Buffer，A2/B2分别对应L0A Buffer/L0B Buffer`）
- 地址对齐按人工文档句式就近写入参数描述，例如：`LocalTensor的起始地址需要保证：TPosition为A1/B1时，32字节对齐；TPosition为B2时，512Byte对齐。`
- 禁止写法：`L0ABuffer`、`L0BBuffer`、`LocalTensor（L1 Buffer）`、`LocalTensor（L0A Buffer）`、`LocalTensor（L0B Buffer）`、`LocalTensor（L0C Buffer）`、`GlobalTensor（Global Memory）`、`L0A Buffer（A2）`、`L0B Buffer（B2）`、`L1 Buffer（A1/B1）`、`L0C Buffer（CO1）`、`Cube计算单元的本地存储（L0A Buffer/L0B Buffer）`

**描述**内容要点（按以下顺序组织）：
1. **功能和场景**：描述参数的使用场景和功能
2. **参数取值**：
   - 数值类参数：列出单位（数字和国际单位之间无空格，如"32字节"）、取值范围、默认值、支持的数据类型。单位和取值范围在原型中已明确且无特殊说明的可省略
   - 数据结构类参数：列出结构体定义（过长时仅说明"结构体定义较长，以接口定义为准"），并详细介绍各成员。结构体成员说明必须使用 HTML 表格呈现，禁止使用 Markdown 表格；如需表题，沿用参数说明表编号顺序，不得使用 `###` 子标题
   - 枚举类参数：若 `2_extract.md` 中给出了枚举定义，必须在参数描述中列出完整枚举定义，并单独说明当前接口支持的枚举取值；不得只写当前支持取值而省略枚举定义，也不得把完整枚举值集合表述为当前接口全部支持取值
   - 有特殊含义的取值不使用"魔鬼数字"，需解释取值含义
   - 对用于控制行为的参数或结构体成员，参数说明中首次出现控制功能名或缩写时必须就近解释其含义。禁止只写"标志/模式/控制参数，取值为..."或"是否启用/禁用 xxx 功能"这类悬空描述。对 `enable*`、`disable*`、`*Mode`、`*Flag`、`*Ctrl` 等控制参数，必须根据 `2_extract.md` 写清每个取值对应的行为差异、典型使用方式、与其他 API/参数的配合关系和不适用场景；若 `2_extract.md` 仍缺失具体语义，保留取值并标注"【待开发补齐】"；若证据冲突或需接口 owner 裁定，标注"【需开发确认】"，不得用泛化描述掩盖不确定性
   - 对 `2_extract.md` 标注为预留、内部使用或无需用户设置的参数/结构体成员，保留说明但不得写成普通可配置参数。统一写清用户操作要求，并优先采用人工文档句式：
     - 明确预留且有默认值：`该参数预留，传入默认值xxx即可。`
     - 暂未启用：`预留参数，暂未启用，为后续的功能扩展做保留，需要指定时，传入默认值xxx即可。`
     - 当前不支持：`预留参数，当前暂不支持。`
     - 不可配置：`预留参数，不可配置。`
     - 为后续功能保留且用户无需关注：`预留参数。为后续的功能做保留，开发者暂时无需关注，使用默认值即可。`
     - 自动推导/无需配置：`根据输入参数xxx自动推导，开发者无需配置该参数，保证xxx满足...即可。`
     - 内部使用：`该成员由接口内部使用，用户无需主动配置。`
   - 禁止只列出预留/内部/无需设置字段的默认值、取值范围或结构体定义，而不说明用户无需配置；若 `2_extract.md` 缺少可读取证据，保留参数并标注"【待开发补齐】"；若证据冲突或需接口 owner 裁定，标注"【需开发确认】"
   - 若 `2_extract.md` 未给出预留、内部使用、无需配置或底层未使用的代码证据，generate 阶段不得自行把参数写成预留参数
   - **参数取值区分硬件型号时，按"芯片差异写作规范"处理**
3. **参数配置方法**：复杂或有特殊要求的配置需提供说明
4. **相关概念/API**：引用未介绍的概念、类型或 API 时，直接使用名称或行内代码，并说明与当前参数或 API 的关系
5. **约束信息**：单个参数的约束就近填写
6. **特殊值的处理**：列出特殊输入值的行为

**芯片差异写作规范**：

模板/接口参数说明表格中涉及芯片差异时，按以下规则处理：

- **需要区分芯片时，在表格描述列中按产品组分别列出**，使用 `<term>产品</term>` 标记
- **数据类型必须按产品组完整列出**：若不同产品支持的数据类型不同，禁止使用"额外支持"、"还支持"、"除xxx外支持"等增量式描述；每个产品组都必须写完整支持集合，格式为"`<term>产品</term>，支持的数据类型为：类型1、类型2。`"
- **有芯片差异时不写全局数据类型行**：若已按产品组列出数据类型，不再额外写"支持的数据类型为：..."的全局行，避免全局集合和分组集合混用
- **无差异时不拆分**：所有产品取值一致时，正常描述即可，不按产品拆分
- **格式示例**（模板参数 T 的描述列，数据类型有差异）：
  ```html
  <td class="cellrowborder" valign="top"><p>T</p></td>
  <td class="cellrowborder" valign="top">
    <p>操作数的数据类型。</p>
    <p><term>Atlas A2 训练系列产品</term>/<term>Atlas A2 推理系列产品</term>，支持的数据类型为：bool、int8_t、uint8_t、half、float。</p>
    <p><term>Atlas 推理系列产品</term>，支持的数据类型为：bool、int8_t、uint8_t、half、bfloat16_t、float。</p>
  </td>
  ```
- **格式示例**（接口参数数值取值有差异）：
  ```html
  <td class="cellrowborder" valign="top"><p>tmpSize</p></td>
  <td class="cellrowborder" valign="top">
    <p>临时空间大小。单位：字节。</p>
    <p><term>Atlas A2 训练系列产品</term>/<term>Atlas A2 推理系列产品</term>，取值范围不小于xxx字节；<term>Atlas 推理系列产品</term>，取值范围不小于yyy字节。</p>
  </td>
  ```
- **合并规则**：多个产品的描述完全相同时，必须合并为一条，禁止按产品逐行重复
- **信息来源**：从 `2_extract.md` 中按芯片差异提取方法提取的内容获取，同时参考 `1_chipdiff.md` 的数据类型差异和参数约束差异章节

**数据类型写作顺序**（位宽从小到大，有符号→无符号→浮点）：
bool、int4b_t、int8_t、uint8_t、fp4x2_e2m1_t、fp4x2_e1m2_t、hifloat8_t、fp8_e8m0_t、fp8_e5m2_t、fp8_e4m3fn_t、int16_t、uint16_t、half、bfloat16_t、int32_t、uint32_t、float、complex32、half2、bhalf2、int64_t、uint64_t、double、complex64

**补充说明**：
- 复杂参数功能可在表格后增加图示辅助说明
- 枚举定义在参数说明表格内使用 HTML 代码块呈现，格式为 `<pre class="screen" codetype="Cpp">enum class Xxx : uint32_t { ... };</pre>`；代码块前后用普通段落说明枚举用途和当前接口支持取值
- 单个参数自己的数据类型、取值范围、TPosition、默认值和用户配置要求在参数说明中就近呈现；多个参数共同决定的合法数据类型组合、取值组合、shape 组合等，属于跨参数组合约束，统一放入 `## 约束说明`
- 异常值处理若只影响单个参数，在参数说明中就近呈现；若影响多个参数组合或全局行为，放入 `## 约束说明`
- 必须加标点符号，中英文混合时中间不加空格

---

## 返回值说明

- 以 `2_extract.md` 中"返回值"章节为依据，与函数原型中的返回值类型严格一致
- 列出返回值的单位和具体取值的含义说明
- 无返回值（void）时写"无"

**格式示例（仅示意写法，具体返回值语义以报告为准）：**

返回值为 true/false：true 表示执行成功；false 表示执行失败。

---

## 约束说明

使用无序列表形式。以 `2_extract.md` 中"约束信息"章节为依据生成。约束说明应全面，保证资料内容完备性。
- `## 约束说明` 下禁止新增 `###`、`####` 等子标题；约束类别、适用产品组和适用参数集合必须写在无序列表项文字中
- `## 约束说明` 中出现的所有表格必须使用 HTML 表格，禁止使用 Markdown 表格

多参数组合约束写作规则：
- 凡 `2_extract.md` 中标注为"多参数组合约束"、"数据类型组合"、"参数组合合法性"或由 `SupportType<Tuple<...>>` 等证据提取的组合关系，必须写在 `## 约束说明`，不得放到 `## 参数说明` 下方
- 按产品组和实际函数原型参与参数集合展开。分类依据是"哪些参数共同参与组合约束"，不是把某个输入参数写成特殊机制；仅在特定原型中出现的参数仅在对应原型中作为普通参与参数列出现
- `2_extract.md` 中每个"适用参数集合"都必须在 `## 约束说明` 中有独立表述。若两个参数集合的参与参数不同，即使组合值看起来相似，也不得合并成一张少列的表或一句"与某参数集合相同/也支持"
- 约束涉及 N 个参数，生成表格必须包含 N 个参数列；不得把 N 参数约束降维为 N-1 参数表，再用正文说明剩余参数的支持情况
- 约束列表项的文字必须同时点明适用产品组和参数集合，例如"以下产品在参数集合为 `paramA`、`paramB`、`paramC` 时，支持的数据类型组合为："。参数集合名称来自函数原型参数名，不得使用模型自造分类名
- 若某个参数集合在 `2_extract.md` 中只有支持/不支持原型信息、没有完整组合矩阵，生成阶段不得自行猜测组合；应保留 `【待开发补齐】` 并在 review 阶段判为需要补抽取；若已有证据互相冲突，才保留 `【需开发确认】`

**数据类型/精度组合的表格组织：**
- 用**独立 HTML 表格**呈现，与文档其它章节的表格风格保持一致，禁止使用 Markdown 表格
- 表格直接跟在所属约束列表项的下方，**不写"表 N"编号标题**（表编号是参数说明章节专有，约束说明里的表不编号）。需要点明该表适用范围时，在所属列表项的文字里说明（如"以下产品支持的数据类型组合为："）
- **每个产品组单独成一张表**：当不同产品组的组合不一致时，分别成表；产品组在**所属列表项文字**中点明，禁止在表格内增加"支持产品"/"支持型号"列。组合完全相同的产品组才合并到同一张表
- **列顺序与列名**：每个参与组合的操作数各占一列，列名使用**实际参数名加 `type`**（参数名以函数原型为准），并按角色加中文前缀（如"源操作数""目的操作数"等）。列的排列顺序与组合约束在 `2_extract.md` 中的呈现顺序一致
- **列完整性**：表头必须覆盖 `2_extract.md` 中"适用参数集合"的全部参与约束参数。若参数集合为 `paramA/paramB/paramC/paramD`，表头必须包含 `paramA type`、`paramB type`、`paramC type`、`paramD type`；不得省略其中任一参数
- **备注列**：仅当 `2_extract.md` 明确标注了某些组合的附加适用条件/限定场景时，增加"备注"列写入该条件；`2_extract.md` 未标注则不加备注列，不得自行补写
- 表内各行数据类型按"数据类型写作顺序"排列；备注或某一列取值在连续多行相同时，可用 `rowspan` 合并该单元格
- 禁止使用"推断"、"标准组合"、"特殊类型组合"、"额外支持"、"还支持"、"支持与某原型相同组合"等概括或增量式表述；`2_extract.md` 未明确列出的组合不得自行补写

**HTML 表格模板（仅示意结构，产品组、参数名、类型组合必须以报告为准，不要照搬占位符）：**

```
- <term>产品A</term>、<term>产品B</term>支持的数据类型组合为：

  <table>
  <thead align="left">
  <tr>
    <th class="cellrowborder" valign="top" width="33.3%"><p>源操作数src0 type</p></th>
    <th class="cellrowborder" valign="top" width="33.3%"><p>源操作数src1 type</p></th>
    <th class="cellrowborder" valign="top" width="33.4%"><p>目的操作数dst type</p></th>
  </tr>
  </thead>
  <tbody>
  <tr>
    <td class="cellrowborder" valign="top"><p>类型1</p></td>
    <td class="cellrowborder" valign="top"><p>类型1</p></td>
    <td class="cellrowborder" valign="top"><p>类型2</p></td>
  </tr>
  </tbody>
  </table>
```

地址对齐要求写作规则：
- 若 `2_extract.md` 标注对齐要求来自`具体 API 约束`，按提取报告中的具体结论写入最终文档
- 若 `2_extract.md` 标注对齐要求来自`通用规则推导`，最终文档只写面向用户的技术结论，例如"srcTensor的起始地址需512Byte对齐"，不得输出推导过程、阶段证据说明、通用文档文件名或本地路径
- 若 `2_extract.md` 标注为`无法确认`、"【待开发补齐】"或"【需开发确认】"，保留该标记，不得自行套用通用对齐表补结论
- 具体 API 约束与通用规则推导同时出现时，以具体 API 约束为准

代码限定符写作规则：
- `__inout_pipe__(...)`、`#pragma begin_pipe(...)` 等编译限定符/管线标记只允许在函数原型代码块中原样出现
- 如果 `2_extract.md` 明确将此类标记作为用户可见约束，约束说明中只能原样写"接口原型包含 `__inout_pipe__(V)`"，不得解释为"Vector管线"、"Vector流水线"、"Vector Core管线"、"MTE管线"、"MTE流水线"等
- 如果此类标记不构成用户可配置或需遵守的约束，不在最终文档中额外说明

### 从以下几个方面考虑需要添加哪些约束

- 源操作数与目的操作数地址复用是否有约束？（基础API此类约束为必选）
- 操作数地址对齐是否有要求？（基础API此类约束为必选）
- 多个参数组合使用或参数之间的约束，尤其是数据类型组合、参数取值组合、shape/排布组合，应按实际参与参数集合写清楚。
- 表述的参数名与函数原型中的参数名保持一致。
- 在参数配置方面，和通用的API参数介绍相比有没有额外需要注意的地方？
- 在API使用、参数配置、计算结果的排布方面有没有开发者容易理解错误、易混淆的地方？
- 考虑接口对当前环境的影响，调用该接口后，是否需要调用其他API恢复当前环境？
- API对特殊数据类型（比如int4_t）的支持度有无差异，使用时有什么需要注意的地方？
- API接口支持的开发方式有无约束，Kernel直调开发方式和工程化开发方式是否都支持？
- API有无性能方面的约束，比如reduce类fp16性能比fp32性能差
- 其他从代码中提取到的、开发者使用时需要了解的约束

（注意，接口的约束要全面，保证资料内容完备性）

**格式示例（仅示意约束写法，约束内容必须来自提取报告）：**

- xxx
- xxx
- xxx

---

# 通用格式规范

## 调用示例

`## 调用示例` 是最终文档的最后一个章节。generate 阶段必须生成模型 fallback 示例；外部最终合成脚本若从 `0_call_example.md` 读取到脚本提取的有效示例，会替换本章节。若脚本未提取到示例，最终文档保留本章节。

### 生成规则

- 调用示例必须基于 `0_prototype.md` 和 `2_extract.md` 构造，参数个数、类型、顺序必须与函数原型一致。
- 必须标注 `【示例为基于函数原型构造】`。
- 示例代码只提供关键代码片段，不展开完整工程。
- 输入参数、关键接口调用需增加必要注释说明。
- 示例代码必须与功能说明匹配，禁止构造与 API 功能无关的调用。
- 结果示例必须展示输入数据和输出数据，且必须使用 `text` 代码块包裹。
- 无法确认具体数值时，使用结构化输入/输出说明并标注 `【待开发补齐】`，不得省略结果示例。
- 构造示例时，必须依据 `2_extract.md` 中的"输出参数初始化需求"判断输出参数是否需要调用前清零。只有代码明确读取输出参数旧值参与累加、原地更新、AtomicAdd 或注释明确要求预清零时，才允许生成清零操作；实现覆盖写入输出参数时禁止清零；缺少可读取证据时标注 `【待开发补齐】`。
- 构造示例中凡分配了 `LocalTensor`，包括 `sharedTmpBuffer`，必须配套释放或说明由框架管理。

### 输出格式

````markdown
## 调用示例

【示例为基于函数原型构造】

```cpp
// 关键代码片段
```

结果示例如下：

```text
输入数据(...): [...]
输出数据(...): [...]
```
````

---

## 芯片差异写作
- 表格内需要区分芯片时，可按产品组分别说明，使用 `<term>产品</term>` 标记
- 非表格模块同样用 `<term>产品1</term>、<term>产品2</term>：xx描述` 形式
- 多个产品的描述完全相同时，必须合并为一条，禁止按产品逐行重复。示例：`<term>产品A</term>、<term>产品B</term>、<term>产品C</term>，支持的能力为：X、Y。`

## 产品名称标记
- 所有产品名必须加 `<term>` 标记，符合 DITA/HTML 语法
- 最终文档只允许使用 `references/chip_mapping.md` 中列出的 6 个产品型号；不得把 AI Core、Vector Core 或其他处理器细分名称作为产品型号输出

## 代码格式
- 函数原型用 C++ 代码块，不带末尾分号
- 参数说明中的代码用行内代码格式
