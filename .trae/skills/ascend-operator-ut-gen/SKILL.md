---
name: ascend-operator-ut-gen
description: 为 Ascend 自定义算子生成或迁移 framework_normal UT，覆盖 op_host infershape/tiling 与手写 op_api UT。先识别仓库目录、算子类型、arch、CMake/UT 框架，再按本算子的 def/infershape/tiling/op_api 实现生成用例；不要默认 attention、ops-transformer、arch22 或固定 build target。
---

# Ascend 算子 framework_normal UT 生成技能

为 Ascend 自定义算子补齐或迁移 framework_normal UT。默认范围是 host 侧 UT：

- `op_host` infershape UT
- `op_host` tiling UT
- 手写 `op_host/op_api/aclnn_<op>.cpp` 对应 op_api UT

不覆盖 op_kernel 仿真、ST、精度黄金数据生成，除非用户明确要求。

## 核心原则

先发现当前仓库事实，再写 UT。不要把某个仓库、某类算子或某个 SoC 的经验套到所有算子上。

**禁止默认项**

- 禁止默认算子路径是 `attention/<op>`。
- 禁止默认仓库是 ops-transformer。
- 禁止默认 tiling UT 放 `arch22`。
- 禁止默认 build 命令是 `bash build.sh -u --ops=<op>`。
- 禁止默认 host UT 目标是 `transformer_op_host_ut`。
- 禁止默认正例 tilingKey 是 `0UL`。
- 禁止从兄弟算子照搬 attr、optional index、shape 语义。
- 禁止把 `_def.cpp` 标 `OPTIONAL` 等同于 tiling 正例可不传。

## 按需读取资源

本 skill 的详细经验放在 `references/`，模板放在 `templates/`。只读取当前任务需要的文件。

| 场景 | 读取 |
|---|---|
| 开始任何 UT 任务 | `references/discovery-checklist.md` |
| 新建/迁移 framework_normal CMake | `references/framework-normal-cmake.md`，按需使用 `templates/CMakeLists.*.cmake` |
| 写 infershape UT | `templates/test_op_infershape.cpp` |
| 写 tiling UT | `templates/test_op_tiling.cpp` |
| optional 输入、空 shape、IrInstanceNum、Segfault | `references/ir-instance-and-optional.md` |
| tiling 正例 key 断言 | `references/tiling-key.md` |
| 多 tiling 模板注册/选择 | `references/multi-tiling-template.md` |
| 手写 aclnn op_api UT | `references/op-api-ut.md`，`templates/test_aclnn_op.cpp` |
| UT 崩溃、coredump、`Shape::GetDim` | `references/segfault-debug.md` |
| 当前仓库确认是 ops-transformer | `references/ops-transformer-notes.md` |
| 当前算子确认是 ops-transformer attention 类 | `references/ops-transformer-attention-notes.md` |

## 总工作流

1. **识别仓库与算子**
   - 定位算子根目录、`op_host`、`op_kernel`、`tests`。
   - 读取 `_def.cpp` 获取输入/输出/attr 顺序和 optional index。
   - 读取 infershape、tiling、op_api 实现，而不是只看已有 UT。

2. **确认 UT 框架和目录**
   - 复用当前仓库已有同类算子的 framework_normal 结构。
   - tiling UT 放到当前 CMake 会收集的 arch 目录；只有确认映射后才使用 `arch22`、`arch32`、`arch35` 等目录。

3. **设计用例**
   - infershape 用例关注输出 shape 与基础参数校验。
   - tiling 正例必须满足本算子的 `CheckParams` / `DoTiling` / `IsCapable` 约束。
   - 负例只改一个违规点，并确保失败发生在预期校验分支。
   - optional 输入按 tiling 实际访问方式构造。

4. **实现**
   - 新增或修正 CMake。
   - 新增 infershape UT。
   - 新增 tiling UT。
   - 仅当存在手写 `op_host/op_api/aclnn_<op>.cpp` 时新增 op_api UT。
   - 按新框架生成 UT 后，如果该算子仍存在 legacy `tests/comm`、`tests/utest`、`tests/utest_aclnn`，直接删除 legacy UT。

5. **验证**
   - 使用当前仓库官方 UT build/test 入口。
   - 如果旧 CANN 包导致编译异常，例如 CANN 头文件宏异常、缺少 `libhcomm.so` 等类似报错，不要继续绕过；向用户请求可用的新 CANN 包路径，并在 source 新 CANN 环境后重试。
   - 若 tilingKey 断言失败，优先确认期望值是否错误。
   - 若 Segfault，先查 `IrInstanceNum` 与 optional 输入构造。

## 必须收集的信息

- 算子根目录和实际源码文件名。
- `_def.cpp` 中 Input/Output/Attr 顺序、类型、optional 标记。
- infershape 是否读取 optional tensor。
- tiling 是否用 `GetInputShape`、`GetOptionalInputShape`、`GetOptionalInputTensor` 访问每一路输入。
- `CompileInfo` 结构体字段和构造要求。
- `CheckParams`、`CheckTilingData`、`Check*Shape`、`IsCapable`、`GetTilingKey` 的约束。
- 是否存在 kernel 模板 tiling key 头。
- 是否存在多个 host tiling 模板注册。
- 是否存在手写 `op_host/op_api/aclnn_<op>.cpp`。
- 当前仓库 build 命令、UT target、SoC/arch 目录映射。

## 输出物

按任务范围产出：

- framework_normal CMake 文件。
- `tests/ut/op_host/test_<op>_infershape.cpp`。
- 当前 arch 目录下的 `tests/ut/op_host/<arch>/test_<op>_tiling.cpp`。
- 手写 aclnn 时的 `tests/ut/op_api/test_aclnn_<op>.cpp`。
- 验证结果：编译命令、执行命令、通过/失败计数；失败时给出定位结论。