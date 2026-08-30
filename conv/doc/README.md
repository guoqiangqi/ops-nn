# Conv3DDX 知识产物索引

本目录是 Conv3DDX（conv3d_backprop_input_v2）inner product / kernel split 特性抽取的中间知识产物。
最终结构化 best practice 已贡献到
`skills-dev-conv/ops/ascendc-performance-best-practices/reference/conv/`。

## 文档清单

| 文档 | 内容 | 位置 |
|------|------|------|
| [conv3ddx_inner_product_analysis.md](conv3ddx_inner_product_analysis.md) | 内积模板（tiling 优先级 101，兜底模板）全解析：问题定义与 Cube 映射、tiling 侧逐方法原理（CalFmapH 几何 / baseMNK / stepK 搜索 / LegalProtection / 核间切分 / SplitK）、kernel 侧最通用实现（三段式数据通路、Dk 外置归约、L1/L0 双层 K 循环、事件拓扑） | 本目录（中间产物） |
| [conv3ddx_kernel_split_analysis.md](conv3ddx_kernel_split_analysis.md) | kernel split 方案（tiling 优先级 98/97）全解析：相位拆分数学、KernelSplitPara、准入链、全载判定、子核轮转、B1 全载 mStartPosition 选行、三段对齐 fixpipe、AIV interleave、AIC↔AIV 事件 | 本目录（中间产物） |
| **Conv3DDX Kernel Split best practice** | 模板说明（相位拆分理论推导 + 使用条件 + 数据流） | `reference/conv/templates/conv3ddx_kernel_split.md` |
| **模板翻译 guide** | 循环结构 / 子核轮转 / API 逐层翻译 / 事件同步 / Load3D 位域 / 与内积模板复用清单 | `reference/conv/conv3ddx_kernel_split_tuning_guide.md` |
| **模板代码**（5 个 .template） | tiling 契约（Conv3ddxKsCase + ValidateCase）、host tiling 实现、`__mix__(1,2)` kernel、entry、launch | `reference/conv/templates/conv3ddx_ks_*.template`、`reference/conv/templates/dav310/conv3ddx_ks_*.template` |

## 阅读顺序

1. conv3ddx_inner_product_analysis.md —— 理解基座（内积模板是所有衍生模板的地基）
2. conv3ddx_kernel_split_analysis.md —— 理解 kernel split 的源码级实现
3. best practice（skills-dev-conv 侧）—— 结构化后的可复用知识：
   先 conv3ddx_kernel_split.md（理论 + 契约），再 conv3ddx_kernel_split_tuning_guide.md（逐层翻译）

## 验证状态

- host tiling（conv3ddx_ks_tiling.template + impl）：g++ 编译通过，
  `conv3ddx_kernel_split_testcase.csv` 20 用例批量回归：16 准入通过且
  ValidateCase + L0/L1 容量自检全过；4 例（07~10，strideH=3/4 或 strideW=1）
  按模板声明域正确拒绝（属 H 单拆模式，见 best practice §4.4 扩展落点）。
- kernel 侧模板为知识抽取骨架（结构完整、API 与 ops-nn 对齐），
  板级精度/性能验证待直调算子生成任务（任务4）完成后回填。
