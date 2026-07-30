# 芯片→产品型号映射表

> **使用场景**：将代码中的内部芯片标识替换为对外产品型号

## `__NPU_ARCH__` 值 → 产品型号映射

AscendC 头文件中通过 `#if defined(__NPU_ARCH__) && (...)` 条件编译控制芯片支持范围。以下是 `__NPU_ARCH__` 值到固定对外产品型号的映射。最终文档只允许出现本文件"文档中允许出现的产品型号"章节列出的 6 个产品型号。

| `__NPU_ARCH__` 值 | 映射到的产品型号 |
|-----------------|----------------|
| 3510 | Ascend 950PR/Ascend 950DT |
| 3101 | Ascend 950PR/Ascend 950DT |
| 2201 | Atlas A3 训练系列产品/Atlas A3 推理系列产品 |
| 2201 | Atlas A2 训练系列产品/Atlas A2 推理系列产品 |
| 3002 | Atlas 200I/500 A2 推理产品 |
| 2002 | Atlas 推理系列产品 |
| 1001 | Atlas 训练系列产品 |

**注意**：
- `__NPU_ARCH__` 值 2002 统一映射为 **Atlas 推理系列产品**。最终文档产品支持表不拆分 AI Core 和 Vector Core；如代码存在 `ASCEND_IS_AIC` / `#pragma begin_pipe(V)` 等执行单元差异，只能在约束或差异描述中说明，不得新增产品行
- `__NPU_ARCH__` 值 2201 同时覆盖 **Atlas A3 训练系列产品/Atlas A3 推理系列产品** 和 **Atlas A2 训练系列产品/Atlas A2 推理系列产品**，代码层面无法区分两者。凡存在 `__NPU_ARCH__ == 2201` 的支持证据，产品支持表中 A3 和 A2 **必须同时标 ✓**，不可一个 ✓ 一个 ×
- 部分头文件中可能直接使用较旧的数值（如 2201 曾映射 Ascend 950PR），以本表为准

## chip_mapping（芯片标识 → 产品型号）

代码中 `AddConfig`、`SocVersion` 等使用的芯片标识映射（主要用于 ACLNN，AscendC 中较少出现）：

| 芯片标识（代码中） | 映射到的产品型号 | 匹配说明 |
|------------------|----------------|---------|
| Ascend 910D | Ascend 950PR/Ascend 950DT | 精确匹配 |
| Ascend 910_95 | Ascend 950PR/Ascend 950DT | 精确匹配 |
| Ascend 950 | Ascend 950PR/Ascend 950DT | 精确匹配 |
| Ascend 910C | Atlas A3 训练系列产品/Atlas A3 推理系列产品 | 精确匹配 |
| Ascend 910_93 | Atlas A3 训练系列产品/Atlas A3 推理系列产品 | 精确匹配 |
| Ascend 910B* | Atlas A2 训练系列产品/Atlas A2 推理系列产品 | **前缀匹配** |
| Ascend 310B* | Atlas 200I/500 A2 推理产品 | **前缀匹配** |
| Ascend 310P AIC | Atlas 推理系列产品 | 精确匹配 |
| Ascend 310P AIV | Atlas 推理系列产品 | 精确匹配 |
| Ascend 310P* | Atlas 推理系列产品 | **前缀匹配** |
| Ascend 910 | Atlas 训练系列产品 | 精确匹配 |

## 产品支持表产品顺序（固定）

文档中产品支持情况表格的产品排列顺序固定如下（从新产品到老产品）：

1. Ascend 950PR/Ascend 950DT
2. Atlas A3 训练系列产品/Atlas A3 推理系列产品
3. Atlas A2 训练系列产品/Atlas A2 推理系列产品
4. Atlas 200I/500 A2 推理产品
5. Atlas 推理系列产品
6. Atlas 训练系列产品

## 文档中允许出现的产品型号

最终文档**只允许**出现以下 6 个产品型号，其余芯片标识、处理器型号或按 AI Core/Vector Core 拆分出的名称均不得出现在文档中：

1. Ascend 950PR/Ascend 950DT
2. Atlas A3 训练系列产品/Atlas A3 推理系列产品
3. Atlas A2 训练系列产品/Atlas A2 推理系列产品
4. Atlas 200I/500 A2 推理产品
5. Atlas 推理系列产品
6. Atlas 训练系列产品

## 文档禁止出现的内容

生成文档时，**严禁**出现以下内部标识，必须替换为产品型号：

| 禁止出现 | 应替换为 |
|---------|---------|
| `__NPU_ARCH__` 数值（3510、2210 等） | 对应产品型号 |
| ascend910b, ascend910_95, ascend910_93 | 对应产品型号 |
| SOC_xxx, DAV_xxx | 对应产品型号 |
| Atlas 推理系列产品AI Core、Atlas 推理系列产品Vector Core | Atlas 推理系列产品 |
| MC62CM12AA AI处理器、BS9SX2A AI处理器、AS31XM1X AI处理器、BS9SX1A AI处理器、昇腾610 AI处理器、SoC、IPV350 | 不得作为最终文档产品型号输出 |
