# MicroAPI → Reg 命名空间迁移验证工作流

> 适用于逐算子验证 `MicroAPI` → `Reg` 命名空间替换后，编译产物是否与改动前一致。

## 前置条件

- CANN 环境已就绪（`ASCEND_HOME_PATH`、`ASCEND_OPP_PATH` 已配置）
- 工作目录为 ops-nn 仓根目录
- 待改算子已确认使用 `MicroAPI::` 命名空间
- 产物保存目录 `package/`（用于存放各算子改动前后的 MD5 与对比结果）

## 背景

CANN 头文件 `kernel_macros.h` 中存在命名空间别名：

```cpp
namespace MicroAPI = Reg;
```

因此将算子代码中的 `MicroAPI` 替换为 `Reg` 理论上不影响编译产物。本工作流通过对比改动前后 binary 的 MD5 来验证这一点。

## 构建系统说明

`build.sh` 每次执行时自动完成以下清理（无需手动清除）：

- `clean_build_binary()`：删除整个 `build/binary/` 目录（含所有 binary 产物）
- `cmake_init()`：删除 `build/CMakeCache.txt`，触发 CMake 重新配置

因此 Step 1 和 Step 3 的编译均为干净构建，参数只需保持一致即可。

## 工作流（四步）

以算子 `elu`、平台 `ascend950` 为例：

### Step 1：改动前编译，保存 baseline

```bash
# 1.1 暂存当前改动（确保编译的是未改动代码）
cd /workspace/wyl/ops-nn_9686
git stash

# 1.2 编译 kernel binary（--soc 自动触发 binary 构建，无需 --pkg）
bash build.sh --soc=ascend950 --ops=elu -j16

# 1.3 保存改动前 binary 的 MD5（A）—— 仅对比 .o 文件，排除 .json 元数据干扰
mkdir -p package/elu
find build/binary/ascend950/bin/ascend950/elu/ -name "*.o" -exec md5sum {} \; \
    | sed 's|.*ascend950/||' | sort > package/elu/A_before.md5

# 1.4 恢复改动
git stash pop
```

### Step 2：执行改动

将算子 kernel 代码中所有 `MicroAPI` 替换为 `Reg`：

```bash
# 2.1 查看涉及 MicroAPI 的文件
grep -rl "MicroAPI" --include="*.h" --include="*.cpp" \
    activation/elu/op_kernel/

# 2.2 逐文件执行替换（手动或用 edit 工具）
#     AscendC::MicroAPI::  →  AscendC::Reg::
#     MicroAPI::            →  Reg::

# 2.3 确认无残留
grep -r "MicroAPI" activation/elu/op_kernel/
# 期望: 无输出
```

### Step 3：改动后编译

```bash
# 3.1 重新编译（build.sh 自动清理 build/binary/ 和 CMakeCache.txt，无需手动删除）
bash build.sh --soc=ascend950 --ops=elu -j16

# 3.2 保存改动后 binary 的 MD5（B）—— 同样仅对比 .o 文件
find build/binary/ascend950/bin/ascend950/elu/ -name "*.o" -exec md5sum {} \; \
    | sed 's|.*ascend950/||' | sort > package/elu/B_after.md5
```

### Step 4：对比 A vs B

```bash
# 4.1 比对 MD5，并将结果保存到产物目录
diff package/elu/A_before.md5 package/elu/B_after.md5 | tee package/elu/diff.txt
```

**结果判定：**

| 结果 | 含义 | 说明 |
|------|------|------|
| 无输出（一致） | **PASS** | binary MD5 完全相同，命名替换无影响 |
| 有差异 | **DIFF** | 需排查差异原因（可能是编译环境波动或代码问题） |

## 批量验证

逐算子重复 Step 1-4，所有产物保存在 `package/` 目录下：

```
package/
├── elu/
│   ├── A_before.md5      # 改动前 .o 文件 MD5
│   ├── B_after.md5       # 改动后 .o 文件 MD5
│   └── diff.txt          # 对比结果
├── gelu/
│   ├── A_before.md5
│   ├── B_after.md5
│   └── diff.txt
├── relu/
│   └── ...
└── verify_summary.md     # 汇总跟踪表（见下方）
```

汇总跟踪表记录在 `package/verify_summary.md`，格式如下（以下为示例）：

| 算子 | 分类 | 涉及文件数 | A 文件数 | B 文件数 | 结果 | 产物路径 |
|------|------|-----------|----------|----------|------|----------|
| elu | activation | 1 | 2 | 2 | PASS | package/elu/ |
| gelu | activation | 1 | - | - | 待测 | package/gelu/ |
| relu | activation | 1 | - | - | 待测 | package/relu/ |
| ... | ... | ... | ... | ... | ... | ... |

## 注意事项

1. **每次只改一个算子**，避免交叉影响
2. Step 1 和 Step 3 的编译参数必须完全一致（`--soc`、`-j` 等）
3. `build.sh` 每次执行自动清理 `build/binary/` 和 `build/CMakeCache.txt`，无需手动删除旧产物
4. MD5 对比仅针对 `.o` 文件，排除 `.json` 元数据中可能引入的非确定性字段（如时间戳、绝对路径）
5. 若 binary 有差异，先排查是否为编译器版本、时间戳等非代码因素
6. 验证完成后将结果更新到 `package/verify_summary.md`
