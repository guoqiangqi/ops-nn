# QuantBatchMatmulInplaceAdd 输入转置融合

将输入数据的二维转置吸收到 `transpose_x1` / `transpose_x2` 属性中，同时改写对应 MX scale 的布局。保留原 `QuantBatchMatmulInplaceAdd` 节点、输入 3 的 yRef、输出和控制边；不新增 kernel，不依赖 ops-tensor 的 Mix 迁移。

## 实现与准入

| 项目 | 实现 |
| --- | --- |
| 输入端口 | x1=0、x2=1、x2_scale=2、yRef=3、x1_scale=4；当前规格要求两个 scale 都连接 |
| 量化 | MX：E4M3FN/E5M2 四种 A/B 组合与 E8M0 scale；HIF8：双 HIF8 数据与双 FP32 `[1]` scale；yRef 为 FP32 |
| 目标布局 | x1=`[K,M]`、x2=`[K,N]`、yRef=`[M,N]`，融合后属性为 `(true,false)` |
| 转置侧 | 原 `(false,false)` 折叠 A；原 `(true,true)` 折叠 B；原 `(false,true)` 同时折叠 A/B。只选择到达目标属性所需的侧 |
| 数据转换 | TransposeD 的 `perm` 属性，或 Transpose 的 INT32/INT64 常量 perm，必须为 `[1,0]` |
| MX scale | 对应数据侧一起处理；常量 perm 必须为 `[1,0,2]`，融合后 shape 必须为 `[ceil(K/64),M或N,2]` |
| scale Reshape | 只接受静态 ND 三维、最后一维为 2、前两维交换且至少一维为 1；还验证常量目标 shape。仅元素数相同不构成等价证明 |
| Bitcast | 每个数据/scale 端口独立允许一层；只支持保持 shape 的 8 bit 到 8 bit 按位转换；保留节点，同时更新其输入、输出与目标输入描述 |
| group_size | 保留原属性；MX 的 M/N 组大小为 0（推导为 1）或 1，K 组大小为 32；K 是 64 的倍数时也允许 K 组大小为 0（推导为 32）；HIF8 必须为 0 |
| 安全性 | 完整校验所有拟改写端口后才提交；使用 GE `CanFuse` 检查融合限制；共享 Bitcast、转换节点的控制依赖均拒绝；共享 Transpose 保留其他消费者 |
| 失败行为 | 准入失败返回 `GRAPH_NOT_CHANGED`，不修改子图；提交期间 GE API 失败返回 `GRAPH_FAILED`，不能带部分改写继续编译 |
| 平台 | 与当前 tiling 的 `l12bt bf16` 能力检查一致；运行时 GE compiler 版本至少为 9.1 |

当前实现对动态维度、动态 Reshape 目标、数据侧 Reshape、多层转换链、非 ND、非 8 bit Bitcast 保守不融合。保留算子原有的后续 tiling/API 校验；本 pass 不扩展算子的硬件规格。

## 代码结构与构建

```text
matmul/quant_batch_matmul_inplace_add/
├── op_graph/fusion_pass/
│   ├── quant_batch_matmul_inplace_add_transpose_fusion_pass.h
│   └── quant_batch_matmul_inplace_add_transpose_fusion_pass.cpp
├── tests/ut/op_graph/
│   └── test_quant_batch_matmul_inplace_add_transpose_fusion_pass.cpp
└── docs/transpose_fusion.md
```

`FusionBasePass::Run` 先收集精确类型的目标节点；`PrepareFusion` / `PrepareInput` 生成只读改写计划，`FusionNodes` 收集转换和保留的 Bitcast，`CanFuse` 校验后由 `Commit` 重连边、更新描述及属性、上报融合并清理无消费者的转换。记录真实源输出端口；共享 scale 的转换按节点名去重清理。

使用公开 `REG_FUSION_PASS` 注册 `QuantBatchMatmulInplaceAddTransposeFusionPass`，阶段为 `kAfterInferShape`。当前 InferShape 只检查数据 rank、输入存在性并复制 yRef shape，因此本实现没有修改 InferShape 或 kernel。

`cmake/func.cmake` 已自动发现 `op_graph/fusion_pass/*_pass.cpp` 和 `tests/ut/op_graph`，无需修改公共构建脚本。标准 UT 入口：

```bash
bash build.sh -u --opgraph --ops=quant_batch_matmul_inplace_add -j8
```

## 已验证内容（2026-09-11）

验证环境为 114 服务器 `guiruoyu2`，CANN `20260902/cann-9.2.0`。使用真实 GE、graph、platform 和图构建器库，将生产 pass 单独编译为共享库（`--no-undefined`），UT 链接该共享库运行。SDK 和 gtest 均使用 `_GLIBCXX_USE_CXX11_ABI=0`；生产与测试编译启用 `-Wall -Wextra -Werror`，SDK 头文件使用 system include。

结果：**25 项 C++ UT 全部通过**。

| 测试分类 | 覆盖 |
| --- | --- |
| 正向矩阵 | 120 组参数：四种 MX 类型组合和 HIF8 × A/B/双侧 × Transpose/TransposeD、Bitcast、singleton Reshape 组合；每组检查幂等性 |
| 图连接 | yRef 与输出消费者保持；原地更新前后的控制依赖保持；真实非零源输出端口保持；共享 Transpose 保留旁支；双侧共享 scale 只清理一次 |
| 准入负例 | 错误数据/scale perm、非 singleton Reshape、动态 Reshape 目标、共享/非同宽 Bitcast、转换控制依赖、错误 y shape、NZ、缺失 scale、未知 shape、非法 group、缺失另一侧候选、非目标算子和不支持的平台 |
| 编码与边界 | INT32/INT64 常量 perm、group_size 0/32/4295032864 原样保留、K=65 的末组 |
| 随机语义 | 种子 20260911 的 60 组随机 M/N/K；非均匀、按组变化的 scale；y 初值 7；对真实改写前后图独立解释布局及矩阵计算，结果逐元素一致 |

随机语义测试使用解码后的精确可表示值，验证布局与原地累加数学等价；它不是设备执行或量化编解码精度测试。验证日志保存在服务器 `/home/guiruoyu/codex_runs/inplace_fusion_20260911/` 的 `library_compile.log`、`compile.log`、`ut.log`、`results.xml`，以及配套 `inplace_compile.sh`。

## 仍待核验的迁移项

- 尚未获取用户提及的 legacy 原 pass 源码。已找到的服务器同名 legacy 目录是教学目录，不能作为迁移依据；目前实现依据公开 V3 pass、当前 InplaceAdd 算子规格和 SRS，不能声明 legacy 功能逐项等价。
- 在确认 legacy 注册名、执行阶段与兼容继承规则之前，使用独立公开注册及 `kAfterInferShape`，不冒充 `kCompatibleInherited` 迁移。
- 尚未执行完整仓库构建、完整 GE 编译调度到 NPU 的图 ST、性能及临时内存对比；共享库与直接调用 Run 的 UT 不能证明这些集成验收项。
- 动态维度/符号关系证明暂未实现；本版本只融合可静态证明的场景。

因此本次以草稿 PR 提交代码和已验证证据，以上事项完成前不标记迁移验收完成。
