# AscendC 文档生成 skill 使用说明

本文说明 `ascendc-doc-gen` skill 的完整运行流程。当前流程拆成三段：

```text
外部预处理脚本
    ↓
skill 执行 LLM 阶段
    ↓
外部最终合成脚本
    ↓
最终 AscendC API 文档
```

职责边界：

- 外部预处理脚本：执行确定性的静态提取，生成 `0_*` 中间产物。
- skill LLM 阶段：执行 `chipdiff`、`extract`、`generate`、`review`，生成文档底稿。
- 外部最终合成脚本：根据脚本示例是否可用处理 `## 调用示例`，并写入最终 `{API名}_YYYYMMDDHHmm.md`。

注意：skill 内部不运行预处理脚本，也不执行最终合成脚本。

## 1. 第一步：外部预处理

在 skill 根目录执行：

```powershell
cd C:\Users\tzh19\.config\opencode\skills\ascendc-doc-gen

node tools\ascendc-preprocess.mjs `
  <AscendC API文件或目录> `
  <代码库根目录> `
  --interface <API名> `
  --api-type <API类型>
```

参数说明：

- `<AscendC API文件或目录>`：目标 API 所在头文件或目录，例如 `D:\work\canndoc-project\asc-devkit\include\adv_api\math\exp.h`。
- 当传入目录时，脚本会递归扫描该目录下直接定义的 AscendC API；若检测到多个 API 且未传 `--interface`，会列出所有候选 API 并要求用户选择。
- 不建议传聚合入口头文件，例如 `include\basic_api\kernel_operator_intf.h`。这类文件通常只包含大量 `#include`，本身没有 API 定义；脚本不会递归展开这些 include 来检测 API。请传具体 API 头文件，例如 `include\basic_api\kernel_operator_mm_intf.h`，或传包含具体 API 头文件的目录。
- `<代码库根目录>`：AscendC 代码库根目录，例如 `D:\work\canndoc-project\asc-devkit`。
- `--interface <API名>`：目标 API 名，例如 `Exp`、`Mmad`、`LoadData`。不传时脚本会扫描输入文件或目录中的 API；未检测到 API 会报错，检测到 1 个 API 会自动使用，检测到多个 API 会在命令行提示选择。批量执行、自动化执行或需要可复现时建议显式传入。
- `--api-type <API类型>`：API 类别，可选值为 `adv_api`、`basic_api`、`c_api`、`simt_api`。不传时脚本会尝试自动检测。

`--api-type` 的作用：

- 缩小函数原型搜索范围，例如 `adv_api` 对应 `include/adv_api/`。
- 定位调用示例目录，例如 `adv_api`/`basic_api` 对应 `examples/01_simd_cpp_api/`。
- 避免同名 API 分布在多个类别时找错原型或示例。

预处理完成后，会在 `<代码库根目录>\outputs\<API名>\` 下生成：

```text
0_prototype.md
0_cross_dir.md
0_call_example.md
0_preprocess_manifest.json
```

各产物含义：

- `0_prototype.md`：外部脚本提取的函数原型，供 generate/review 阶段校验签名。
- `0_cross_dir.md`：跨目录引用追踪报告，列出阶段分析必须读取的头文件、实现文件和 check 文件。
- `0_call_example.md`：脚本从 examples 中提取的调用示例；若未提取到，会写入 `【待开发补齐】` 提示。
- `0_preprocess_manifest.json`：本次预处理的输入、输出和执行结果记录。

## 1.1 辅助：接口检测脚本

如需只检测某个 AscendC 文件或目录下有哪些接口，而不执行完整预处理，可使用：

```powershell
cd C:\Users\tzh19\.config\opencode\skills\ascendc-doc-gen

node scripts\detect-interfaces.js `
  <AscendC API文件或目录> `
  [代码库根目录] `
  --output <json输出文件>
```

示例：扫描整个 `include` 并写出 JSON：

```powershell
node scripts\detect-interfaces.js `
  D:\work\canndoc-project\asc-devkit\include `
  D:\work\canndoc-project\asc-devkit `
  --output D:\work\canndoc-project\asc-devkit\outputs\ascendc_interfaces.json
```

示例：只扫描 `basic_api`：

```powershell
node scripts\detect-interfaces.js `
  D:\work\canndoc-project\asc-devkit\include\basic_api `
  D:\work\canndoc-project\asc-devkit `
  --output D:\work\canndoc-project\asc-devkit\outputs\basic_api_interfaces.json
```

参数说明：

- `<AscendC API文件或目录>`：必填。待扫描的头文件或目录，例如 `include`、`include\adv_api`、`include\basic_api`、`include\simt_api` 或某个具体 `.h` 文件。
- `[代码库根目录]`：可选。用于计算 JSON 中的 `relativePath`，并辅助判断 `apiType`。建议传入，例如 `D:\work\canndoc-project\asc-devkit`。
- `--output <json输出文件>`：建议显式传入。脚本会创建父目录并写出 JSON 文件。
- `--compact`：可选。输出压缩 JSON；默认输出带缩进的可读 JSON。

输出 JSON 结构：

```json
{
  "schemaVersion": 1,
  "kind": "ascendc_interface_detection",
  "generatedAt": "...",
  "inputPath": "...",
  "projectRoot": "...",
  "summary": {
    "filesScanned": 83,
    "filesWithInterfaces": 64,
    "interfaceCount": 462,
    "byApiType": {
      "basic_api": 525
    }
  },
  "interfaces": [
    {
      "name": "Mmad",
      "apiTypes": ["basic_api"],
      "fileCount": 1,
      "files": [
        {
          "path": "...",
          "relativePath": "include/basic_api/kernel_operator_mm_intf.h",
          "apiType": "basic_api"
        }
      ]
    }
  ],
  "files": [
    {
      "path": "...",
      "relativePath": "...",
      "apiType": "basic_api",
      "interfaces": ["Mmad", "LoadData"]
    }
  ]
}
```

字段说明：

- `summary.filesScanned`：扫描到的源码文件数。
- `summary.filesWithInterfaces`：包含至少一个接口声明的文件数。
- `summary.interfaceCount`：去重后的接口名数量。
- `summary.byApiType`：按 `apiType` 统计的接口出现次数；同一接口在多个文件中出现会按出现次数统计。
- `interfaces`：按接口名聚合，列出接口所属 `apiType` 和出现文件。
- `files`：按文件聚合，列出每个文件中检测到的接口名。

注意：`detect-interfaces.js` 只做接口检测并写出 JSON，不生成 `0_prototype.md`、`0_cross_dir.md`、`0_call_example.md`，也不会执行 LLM 阶段。完整文档生成仍使用 `tools\ascendc-preprocess.mjs`。

## 2. 第二步：执行 skill LLM 阶段

预处理完成后，在 opencode 中使用 `ascendc-doc-gen` skill。可以直接复制下面的任务：

```text
使用 ascendc-doc-gen skill 生成 AscendC API 文档。

代码库根目录：
<代码库根目录>

目标 API：
<API名>

阶段产物目录：
<代码库根目录>\outputs\<API名>

外部预处理已经完成。请只执行 chipdiff → extract → generate → review 阶段。
不要运行预处理脚本。
不要执行最终合成脚本。
```

LLM 阶段会生成：

```text
1_chipdiff.md
2_extract.md
3_generate.md
4_review.md
```

各阶段含义：

- `1_chipdiff.md`：分析产品支持、数据类型、函数原型、参数约束、计算逻辑和功能特性的产品差异。
- `2_extract.md`：提取功能说明、函数原型语义、参数说明、返回值、约束信息、调用示例构造证据等结构化信息。
- `3_generate.md`：生成完整文档初稿，包含模型构造的 `## 调用示例`。
- `4_review.md`：对初稿做一致性校验和修正，保留并校验模型构造的调用示例。

## 3. 第三步：外部最终合成

LLM 阶段完成后，在 skill 根目录执行：

```powershell
cd C:\Users\tzh19\.config\opencode\skills\ascendc-doc-gen

node tools\ascendc-finalize.mjs `
  <代码库根目录> `
  --interface <API名>
```

最终合成脚本读取：

```text
4_review.md
0_call_example.md
```

调用示例处理规则：

- 如果 `0_call_example.md` 包含脚本提取到的有效代码块，则替换 `4_review.md` 中模型生成的 `## 调用示例`。
- 如果 `0_call_example.md` 是 `【待开发补齐】`、未找到 `.asc` 示例文件、未找到 `Compute()` 函数等失败提示，则保留模型生成的 `## 调用示例`。
- 如果 `4_review.md` 也没有调用示例，最终合成脚本会写入 `【待开发补齐】` 占位提示。

最终文档路径：

```text
<代码库根目录>\outputs\<API名>\<API名>_YYYYMMDDHHmm.md
```

其中 `YYYYMMDDHHmm` 为执行最终合成脚本时的本地时间，例如 `Exp_202606151717.md`。

## 4. 完整示例：Exp

目标文件：

```text
D:\work\canndoc-project\asc-devkit\include\adv_api\math\exp.h
```

代码库根目录：

```text
D:\work\canndoc-project\asc-devkit
```

目标 API：

```text
Exp
```

### 4.1 外部预处理

```powershell
cd C:\Users\tzh19\.config\opencode\skills\ascendc-doc-gen

node tools\ascendc-preprocess.mjs `
  D:\work\canndoc-project\asc-devkit\include\adv_api\math\exp.h `
  D:\work\canndoc-project\asc-devkit `
  --interface Exp `
  --api-type adv_api
```

预期生成：

```text
D:\work\canndoc-project\asc-devkit\outputs\Exp\
  0_prototype.md
  0_cross_dir.md
  0_call_example.md
  0_preprocess_manifest.json
```

### 4.2 执行 skill LLM 阶段

在 opencode 中输入：

```text
使用 ascendc-doc-gen skill 生成 AscendC API 文档。

代码库根目录：
D:\work\canndoc-project\asc-devkit

目标 API：
Exp

阶段产物目录：
D:\work\canndoc-project\asc-devkit\outputs\Exp

外部预处理已经完成。请只执行 chipdiff → extract → generate → review 阶段。
不要运行预处理脚本。
不要执行最终合成脚本。
```

预期生成：

```text
D:\work\canndoc-project\asc-devkit\outputs\Exp\
  1_chipdiff.md
  2_extract.md
  3_generate.md
  4_review.md
```

### 4.3 外部最终合成

```powershell
cd C:\Users\tzh19\.config\opencode\skills\ascendc-doc-gen

node tools\ascendc-finalize.mjs `
  D:\work\canndoc-project\asc-devkit `
  --interface Exp
```

最终文档：

```text
D:\work\canndoc-project\asc-devkit\outputs\Exp\Exp_202606151717.md
```

## 5. 常见问题

### 脚本没有提取到调用示例怎么办？

`0_call_example.md` 会写入 `【待开发补齐】` 相关提示。此时最终合成脚本不会用该文件替换模型生成的调用示例，而是保留 `4_review.md` 中的模型示例。

### 可以不传 `--interface` 吗？

可以。行为如下：

- 未检测到 API：脚本报错并退出，不生成完整预处理产物。
- 检测到 1 个 API：脚本自动使用该 API。
- 检测到多个 API：脚本在命令行列出候选项，要求输入序号或 API 名后继续。

为了批量执行、自动化执行和结果可复现，建议显式传 `--interface`。

注意：不传 `--interface` 时，脚本只扫描输入文件或目录内直接存在的 API 定义，不会把聚合头文件中的 `#include` 递归展开后再检测。例如传入 `include\basic_api\kernel_operator_intf.h` 可能会报"未检测到 AscendC API"，应改为传具体 API 头文件或具体目录。

### 可以不传 `--api-type` 吗？

可以。脚本会尝试自动检测。但当同名 API 可能出现在多个类别，或文件名与 API 名不容易匹配时，建议显式传入 `--api-type`。
