---
name: reg-migration-verify
description: >-
  Use when migrating AscendC operator kernel code from MicroAPI:: namespace to
  Reg:: namespace and verifying compile-binary equivalence via MD5 comparison.
  Triggers on keywords: MicroAPI, Reg, namespace migration, 命名空间迁移, binary
  MD5 验证, 迁移验证, reg migration. Also use when the user asks to batch-verify
  operator namespace replacements or save verification artifacts to package/.
---

# MicroAPI → Reg 命名空间迁移验证工作流

> 完整文档见 `docs/reg_migration_verify_workflow.md`

## 原理

CANN 头文件 `kernel_macros.h` 中存在命名空间别名 `namespace MicroAPI = Reg;`，
因此将算子代码中的 `MicroAPI` 替换为 `Reg` 理论上不影响编译产物。
通过对比改动前后 binary `.o` 文件的 MD5 来验证。

## 构建系统行为（重要）

`build.sh` 每次执行自动完成以下清理，**无需手动删除旧产物**：

- `clean_build_binary()`：删除整个 `build/binary/` 目录
- `cmake_init()`：删除 `build/CMakeCache.txt`，触发 CMake 重新配置

因此 Step 1 和 Step 3 均为干净构建。`--soc` 自动触发 binary 构建，**不需要 `--pkg`**。

## 四步工作流

以算子 `elu`、平台 `ascend950` 为例（替换 `<op_name>` 和 `<soc>` 即可适配其他算子）：

### Step 1：改动前编译，保存 baseline

```bash
cd /workspace/wyl/ops-nn_9686
git stash

bash build.sh --soc=ascend950 --ops=elu -j16

mkdir -p package/elu
find build/binary/ascend950/bin/ascend950/elu/ -name "*.o" -exec md5sum {} \; \
    | sed 's|.*ascend950/||' | sort > package/elu/A_before.md5

git stash pop
```

### Step 2：执行改动

将算子 kernel 代码中所有 `MicroAPI` 替换为 `Reg`：

```bash
# 查看涉及文件
grep -rl "MicroAPI" --include="*.h" --include="*.cpp" activation/elu/op_kernel/

# 替换规则（用 edit 工具逐文件执行）：
#   AscendC::MicroAPI::  →  AscendC::Reg::
#   MicroAPI::            →  Reg::

# 确认无残留
grep -r "MicroAPI" activation/elu/op_kernel/
# 期望: 无输出
```

### Step 3：改动后编译

```bash
bash build.sh --soc=ascend950 --ops=elu -j16

find build/binary/ascend950/bin/ascend950/elu/ -name "*.o" -exec md5sum {} \; \
    | sed 's|.*ascend950/||' | sort > package/elu/B_after.md5
```

### Step 4：对比 A vs B

```bash
diff package/elu/A_before.md5 package/elu/B_after.md5 | tee package/elu/diff.txt
```

| 结果 | 判定 | 说明 |
|------|------|------|
| 无输出 | **PASS** | binary MD5 完全相同，命名替换无影响 |
| 有差异 | **DIFF** | 需排查（编译环境波动或代码问题） |

## 产物目录结构

所有验证产物保存在 `package/` 下：

```
package/
├── elu/
│   ├── A_before.md5
│   ├── B_after.md5
│   └── diff.txt
├── gelu/
│   └── ...
└── verify_summary.md
```

`package/verify_summary.md` 汇总表格式：

| 算子 | 分类 | 涉及文件数 | A 文件数 | B 文件数 | 结果 | 产物路径 |
|------|------|-----------|----------|----------|------|----------|
| elu | activation | 1 | 2 | 2 | PASS | package/elu/ |
| gelu | activation | 1 | - | - | 待测 | package/gelu/ |

## 注意事项

1. **每次只改一个算子**，避免交叉影响
2. Step 1 和 Step 3 编译参数必须完全一致（`--soc`、`-j`）
3. MD5 仅对比 `.o` 文件，排除 `.json` 元数据中可能的非确定性字段
4. 有差异时先排查编译器版本、时间戳等非代码因素
5. 验证完成后更新 `package/verify_summary.md`
