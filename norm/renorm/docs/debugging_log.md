# Renorm 算子开发调试日志

## 背景

将 renorm 算子从 reduce 框架迁移到基础 Ascend C 实现，目标平台为 ascend910b (A2/910B3)。

## 已解决的问题

### 1. APT 模板标记不可见

**问题**: `renorm.h` 未包含 `renorm_tiling_key.h`，导致预处理后的 `.i` 文件中缺少 `@@ASCENDC_TPL_ARGS_DECL` 标记。APT 代码生成系统无法检测到模板参数，`TEMPLATE_PARAMS_LEN` 保持为 0，生成的包装代码调用 `renorm(...)` 而非 `renorm<TEMPLATE_PARAMS>(...)`，导致模板参数推导失败。

**错误信息**:
```
no matching function for call to 'renorm_0_tilingkey'
couldn't infer template argument 'D_T_X'
```

**修复**: 在 `renorm.h` 中添加 `#include "renorm_tiling_key.h"`，参考 `hard_sigmoid_v2` 的实现模式。

### 2. gather_v2 依赖导致构建极慢

**问题**: `CMakeLists.txt` 中有 `DEPENDENCIES gather_v2`，每个 gather_elements 变体编译约需 23 分钟，共 13+ 个变体。

**修复**: 移除 `DEPENDENCIES gather_v2`（renorm 不使用 gather，仅 `aclnn_embedding_renorm.cpp` 引用 `gather_v2.h`，且该文件通过 `ACLNNTYPE aclnn_exclude` 排除）。

### 3. ascend910b 内核二进制未生成

**问题**: `renorm_def.cpp` 只注册了 `ascend950`，未注册 `ascend910b`，导致构建系统生成空的 `_ascend910b.json` 且无内核二进制。

**错误信息**:
```
[ERROR] [Renorm]build_binary_opc_gen_task failed with ErrorCode[2]
```

**修复**: 在 `renorm_def.cpp` 中添加 `this->AICore().AddConfig("ascend910b", aicoreConfig);`。

## 当前问题：运行时 BinaryGetFunctionByEntry 失败

### 错误现象

构建和安装成功后，运行精度测试时出现以下错误：

```
[ERROR] RUNTIME BinaryGetFunctionByEntry:BinaryGetFunctionByEntry failed, funcEntry=0
[ERROR] RUNTIME rtsFuncGetByEntry:ErrCode=107000, desc=[invalid value]
[ERROR] ASCENDCL aclrtBinaryGetFunctionByEntryImpl:Binary get function by entry Failed, runtime result = 107000
[ERROR] OP errno[361001] OpName:[aclnnRenorm_1_RenormAiCore] aclrtBinaryGetFunctionByEntry failed, kernel name: Renorm, tiling key: 0
[ERROR] OP errno[361001] OpName:[aclnnRenorm_1_RenormAiCore] Init function handle failed.
[ERROR] OP errno[361001] OpName:[aclnnRenorm_1_RenormAiCore] Kernel Run failed. opType: 4, Renorm
[ERROR] OP errno[361001] OpName:[aclnnRenorm_1_RenormAiCore] launch failed for Renorm, errno:361001.
```

### 根因分析

CANN 内置已有 renorm 算子（位于 `ops_legacy`），与自定义算子存在 **opFile 冲突**：

| 来源 | opFile 值 | 配置文件 | 内核二进制 |
|------|-----------|----------|------------|
| 内置 (ops_legacy) | `renorm` | `renorm.json` | `Renorm_<hash>_high_performance.o` |
| 自定义 (vendor) | `renorm_apt` | `renorm_apt.json` | `Renorm_fp32/fp16/bf16_high_performance.o` |

运行时合并 ops-info 配置时，内置的 `opFile: renorm` 可能覆盖自定义的 `opFile: renorm_apt`，导致：
1. 运行时查找 `renorm.json`（内置配置），而非 `renorm_apt.json`（自定义配置）
2. 加载内置内核二进制（使用不同的 tiling key 方案）
3. 自定义 tiling 函数返回 tiling key 0（基于 dtype），但内置二进制在该 entry 无对应函数
4. `BinaryGetFunctionByEntry(funcEntry=0)` 失败

### 关键证据

1. **ACL_STATISTICS_LOAD_UNLOAD_BINARY, applyTotal = 0** - 无二进制被加载
2. 内置 `binary_info_config.json` 有 15 个 Renorm 条目，使用不同的 simplified key 格式：
   - 内置格式: `Renorm/d=0,p=1/p=2/float32`
   - 自定义格式: `Renorm/d=0,p=1/0,2/0,2`
3. 内置 ops-info (`aic-ascend910b-ops-info-legacy.json`) 中 `opFile: renorm`
4. 自定义 ops-info 中 `opFile: renorm_apt`

### 修复方案

移除 `renorm_def.cpp` 中的 `ExtendCfgInfo("opFile.value", "renorm_apt")`，使 opFile 默认为 `renorm`（与内置一致），从而让自定义 `renorm.json` 覆盖内置配置。

### liboptiling.so 符号链接缺失

安装包时 `liboptiling.so` 符号链接未正确安装到 `op_tiling/` 目录，需手动创建：
```bash
cd .../op_tiling && ln -sf lib/linux/aarch64/libcust_opmaster_rt2.0.so liboptiling.so
```

## 环境信息

- CANN 版本: 9.1.0
- 设备: Ascend 910B3 (A2)
- 构建目标: ascend910b
- simplifiedKeyMode: 0 (APT 模板模式)
- 支持数据类型: FP32, FP16, BF16
