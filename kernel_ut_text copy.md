# Issue 2337 - Kernel UT 测试数据助手设计方案

## 一、问题背景

### 当前问题

Kernel UT 中存在大量分散的测试数据准备代码，使用 `system()` 调用执行 shell 命令：

- **重复样板代码多**：至少 131 个文件包含 `system()` 调用
- **依赖 GNU/Linux 工具**：cp、chmod、rm、get_current_dir_name（非跨平台）
- **错误定位困难**：system() 返回码粗糙，无法区分路径错误、权限问题、Python缺失等
- **维护成本高**：同一套逻辑散落在大量算子测试中

### 典型问题代码（test_glu.cpp）

```cpp
system("cp -r ../../../../activation/glu/tests/ut/op_kernel/glu_data ./");
system("chmod -R 755 ./glu_data/");
system("cd ./glu_data/ && rm -rf ./*bin");
system("cd ./glu_data/ && python3 gen_data.py 24 2 1 1 float32");
char* path_ = get_current_dir_name();  // GNU扩展，非标准C++
...
system("cd ./glu_data/ && python3 compare_data.py 'float32'");
free(path_);
```

---

## 二、解决方案

### 设计目标

1. **统一测试数据生命周期管理**：拷贝、清理、生成、比对
2. **降低环境耦合**：使用 C++17 std::filesystem 替代 shell 命令
3. **改善报错体验**：区分路径错误、脚本执行失败、输出文件缺失等
4. **降低贡献门槛**：开发者只需声明数据目录和参数

### 技术选型

| 功能 | 实现方式 |
|------|----------|
| 路径定位、目录操作 | C++17 std::filesystem |
| Python脚本调用 | 封装 system() + 错误处理 |
| 错误报告 | 统一日志格式 + 详细错误信息 |

---

## 三、新增公共助手

### 目录结构

```
tests/ut/op_kernel_helper/
├── CMakeLists.txt
├── kernel_ut_data_helper.h      # 路径、目录操作（std::filesystem）
├── kernel_ut_data_helper.cpp    # 实现
├── kernel_ut_data_executor.h    # 数据生成/比对执行封装
└── kernel_ut_data_executor.cpp  # 实现（封装system()）
```

### kernel_ut_data_helper.h 核心接口

```cpp
namespace kernel_ut {

// 获取仓库根目录
std::string GetRepoRootDir();

// 获取当前测试工作目录（替代 get_current_dir_name）
std::string GetTestWorkDir();

// 准备测试数据目录（替代 system("cp -r ...")）
// dataDirRelPath: 相对于仓库根的数据目录路径
// localName: 本地拷贝后的目录名（默认使用数据目录名）
bool PrepareTestDataDir(const std::string& dataDirRelPath, const std::string& localName = "");

// 清理生成的 .bin 文件（替代 system("rm -rf ./*bin")）
bool CleanGeneratedBinFiles(const std::string& dirPath);

// 构建数据目录本地路径
std::string BuildLocalDataPath(const std::string& localDirName);

// 一站式准备：拷贝数据目录 + 清理旧产物 + 设置权限
bool SetupTestEnvironment(const std::string& dataDirRelPath, const std::string& localDirName = "");

}  // namespace kernel_ut
```

### kernel_ut_data_executor.h 核心接口

```cpp
namespace kernel_ut {

struct DataExecResult {
    int exitCode;
    std::string stdoutOutput;
    std::string stderrOutput;
    bool success;
    std::string errorMessage;
};

// 统一执行命令（封装 system() + 错误处理）
DataExecResult ExecuteCommand(const std::string& command, const std::string& workDir = "");

// 调用 gen_data.py
bool RunGenData(const std::string& dataDir, const std::vector<std::string>& args);

// 调用 compare_data.py
bool RunCompareData(const std::string& dataDir, const std::vector<std::string>& args);

}  // namespace kernel_ut
```

### 实现要点

**kernel_ut_data_helper.cpp：**
- 使用 `std::filesystem::copy` 替代 `system("cp -r")`
- 使用 `std::filesystem::remove_all` 替代 `system("rm -rf")`
- 使用 `std::filesystem::permissions` 替代 `system("chmod")`
- 使用 `std::filesystem::current_path()` 替代 `get_current_dir_name()`

**kernel_ut_data_executor.cpp：**
- 封装 `system()` 调用，添加详细错误检查
- 执行前检查：Python3是否存在、脚本文件是否存在
- 执行后检查：退出码、输出文件是否存在
- 错误信息包含：完整命令、退出码、stderr片段

---

## 四、迁移示例

### 迁移前（test_glu.cpp 原代码）

```cpp
TEST_F(glu_test, test_case_1)
{
    system("cp -r ../../../../activation/glu/tests/ut/op_kernel/glu_data ./");
    system("chmod -R 755 ./glu_data/");
    system("cd ./glu_data/ && rm -rf ./*bin");
    system("cd ./glu_data/ && python3 gen_data.py 24 2 1 1 float32");
    
    char* path_ = get_current_dir_name();
    string path(path_);
    
    // ... kernel执行 ...
    
    ReadFile(path + "/glu_data/input_x.bin", ...);
    WriteFile(path + "/glu_data/output.bin", ...);
    
    system("cd ./glu_data/ && python3 compare_data.py 'float32'");
    free(path_);
}
```

### 迁移后（使用公共助手）

```cpp
#include "kernel_ut_data_helper.h"
#include "kernel_ut_data_executor.h"

TEST_F(glu_test, test_case_1)
{
    // 一站式准备：拷贝 + 清理 + 权限设置
    kernel_ut::SetupTestEnvironment(
        "activation/glu/tests/ut/op_kernel/glu_data", "glu_data");
    
    // 生成测试数据
    kernel_ut::RunGenData("./glu_data", {"24", "2", "1", "1", "float32"});
    
    std::string path = kernel_ut::GetTestWorkDir();
    
    // ... kernel执行 ...
    
    ReadFile(path + "/glu_data/input_x.bin", ...);
    WriteFile(path + "/glu_data/output.bin", ...);
    
    // 结果比对
    kernel_ut::RunCompareData("./glu_data", {"float32"});
}
```

---

## 五、CMake 集成

### 修改 cmake/ut.cmake

在 `add_opkernel_ut_modules` 函数中添加：

```cmake
file(GLOB OP_KERNEL_UT_HELPER_SRC
    ${PROJECT_SOURCE_DIR}/tests/ut/op_kernel_helper/kernel_ut_data_helper.cpp
    ${PROJECT_SOURCE_DIR}/tests/ut/op_kernel_helper/kernel_ut_data_executor.cpp
)
target_sources(${OP_KERNEL_MODULE_NAME}_common_obj PRIVATE
    ${OP_KERNEL_UT_COMMON_SRC}
    ${OP_KERNEL_UT_HELPER_SRC}
)
target_include_directories(${OP_KERNEL_MODULE_NAME}_common_obj PRIVATE
    ${PROJECT_SOURCE_DIR}/tests/ut/op_kernel_helper
)
```

### 新增 tests/ut/op_kernel_helper/CMakeLists.txt

```cmake
# Kernel UT Data Helper 编译配置
add_library(kernel_ut_data_helper_obj OBJECT
    kernel_ut_data_helper.cpp
    kernel_ut_data_executor.cpp
)
target_include_directories(kernel_ut_data_helper_obj PRIVATE
    ${GTEST_INCLUDE}
    ${ASCEND_DIR}/include
)
target_compile_features(kernel_ut_data_helper_obj PRIVATE cxx_std_17)
```

---

## 六、开发文档更新

### 修改 docs/zh/develop/aicore_develop_guide.md

**位置：第622-729行 Kernel UT 章节**

**修改内容：**

1. **第634行**：将原文：
   > 测试类继承testing::Test，实现SetUpTestCase/TearDownTestCase统一做数据准备与清理（如拷贝数据目录、chmod、生成bin）

   改为：
   > 测试类继承testing::Test，建议使用公共测试数据助手 `kernel_ut_data_helper.h` 进行数据准备与清理。

2. **新增章节**：在 "3. Tiling数据准备方式" 后添加 "5. 使用公共测试数据助手"

```markdown
**5. 使用公共测试数据助手**

ops-nn 提供了统一的 Kernel UT 测试数据助手，简化数据准备流程：

```cpp
#include "kernel_ut_data_helper.h"
#include "kernel_ut_data_executor.h"

class MyOpKernelTest : public testing::Test {
protected:
    static void SetUpTestCase() {
        // 一站式准备测试环境
        kernel_ut::SetupTestEnvironment(
            "my_op/tests/ut/op_kernel/my_op_data", "my_op_data");
    }
};

TEST_F(MyOpKernelTest, test_case_basic) {
    // 生成测试数据
    kernel_ut::RunGenData("./my_op_data", {"arg1", "arg2"});
    
    // 申请内存、设置tiling、执行kernel
    // ...
    
    // 结果比对
    kernel_ut::RunCompareData("./my_op_data", {});
}
```

**公共助手提供的能力：**

- `GetRepoRootDir()` / `GetTestWorkDir()`：路径定位，替代 `get_current_dir_name()`
- `SetupTestEnvironment()`：一站式准备，替代 `cp -r + chmod + rm -rf`
- `RunGenData()` / `RunCompareData()`：统一调用Python脚本，提供详细错误信息

**优势：**

- 减少样板代码，测试用例更清晰
- 跨平台兼容（使用 C++17 std::filesystem）
- 详细错误报告，便于定位问题
```

---

## 七、CI 检查规则

### 新增 .gitcode/workflows/check_kernel_ut_system_calls.yaml

```yaml
name: Check Kernel UT System Calls

on:
  pull_request:
    paths:
      - '**/tests/ut/op_kernel/*.cpp'

jobs:
  check-system-calls:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
        with:
          fetch-depth: 0
      
      - name: Check for direct system() calls
        run: |
          # 获取变更文件列表
          changed_files=$(git diff --name-only origin/${{ github.base_ref }} HEAD | grep 'tests/ut/op_kernel/.*\.cpp$')
          
          if [ -z "$changed_files" ]; then
            echo "No kernel UT files changed"
            exit 0
          fi
          
          # 检查新增的 system("cp")/system("chmod")/system("rm")/get_current_dir_name
          warnings=0
          for file in $changed_files; do
            # 只检查新增内容
            new_content=$(git diff origin/${{ github.base_ref }} HEAD -- "$file" | grep '^+' | grep -v '^+++')
            
            if echo "$new_content" | grep -q 'system("cp'; then
              echo "::warning file=$file::新增 system(\"cp\") 调用，建议使用 kernel_ut::PrepareTestDataDir()"
              warnings=$((warnings + 1))
            fi
            
            if echo "$new_content" | grep -q 'system("chmod'; then
              echo "::warning file=$file::新增 system(\"chmod\") 调用，建议使用 std::filesystem::permissions"
              warnings=$((warnings + 1))
            fi
            
            if echo "$new_content" | grep -q 'system("rm'; then
              echo "::warning file=$file::新增 system(\"rm\") 调用，建议使用 kernel_ut::CleanGeneratedBinFiles()"
              warnings=$((warnings + 1))
            fi
            
            if echo "$new_content" | grep -q 'get_current_dir_name'; then
              echo "::warning file=$file::新增 get_current_dir_name() 调用，建议使用 kernel_ut::GetTestWorkDir()"
              warnings=$((warnings + 1))
            fi
          done
          
          if [ $warnings -gt 0 ]; then
            echo ""
            echo "发现 $warnings 个警告：Kernel UT 中直接调用 shell 命令"
            echo "建议使用公共测试数据助手 tests/ut/op_kernel_helper/"
            echo "参考文档：docs/zh/develop/aicore_develop_guide.md Kernel UT 章节"
          fi
          exit 0  # 非强制，仅警告
```

---

## 八、完整文件清单

| 操作 | 文件路径 | 说明 |
|------|----------|------|
| **新增** | `tests/ut/op_kernel_helper/CMakeLists.txt` | 编译配置 |
| **新增** | `tests/ut/op_kernel_helper/kernel_ut_data_helper.h` | 路径、目录操作头文件 |
| **新增** | `tests/ut/op_kernel_helper/kernel_ut_data_helper.cpp` | 实现（std::filesystem） |
| **新增** | `tests/ut/op_kernel_helper/kernel_ut_data_executor.h` | 数据执行封装头文件 |
| **新增** | `tests/ut/op_kernel_helper/kernel_ut_data_executor.cpp` | 数据执行实现 |
| **修改** | `cmake/ut.cmake` | 集成公共助手 |
| **修改** | `docs/zh/develop/aicore_develop_guide.md` | 添加使用指南 |
| **修改** | `activation/glu/tests/ut/op_kernel/test_glu.cpp` | 迁移示例 |
| **修改** | `activation/glu/tests/ut/op_kernel/test_glu_apt.cpp` | 迁移示例 |
| **修改** | `activation/swi_glu/tests/ut/op_kernel/test_swi_glu.cpp` | 迁移示例 |
| **修改** | `quant/flat_quant/tests/ut/op_kernel/test_flat_quant.cpp` | 迁移示例 |
| **新增** | `.gitcode/workflows/check_kernel_ut_system_calls.yaml` | CI检查规则 |

---

## 九、首批迁移算子列表

| 算子 | 文件 | 复杂度 | 状态 |
|------|------|--------|------|
| activation/glu | test_glu.cpp | 简单 | 待迁移 |
| activation/glu | test_glu_apt.cpp | 简单 | 待迁移 |
| activation/swi_glu | test_swi_glu.cpp | 简单 | 待迁移 |
| quant/flat_quant | test_flat_quant.cpp | 中等 | 待迁移 |

---

## 十、实施步骤

### Step 1：创建公共助手基础文件
- 创建 tests/ut/op_kernel_helper/ 目录
- 实现 kernel_ut_data_helper.h/cpp
- 实现 kernel_ut_data_executor.h/cpp
- 配置 CMakeLists.txt

### Step 2：CMake 集成
- 修改 cmake/ut.cmake
- 确保公共助手被编译进 UT 模块

### Step 3：迁移首批算子
- 迁移 activation/glu/tests/ut/op_kernel/test_glu.cpp
- 迁移 activation/glu/tests/ut/op_kernel/test_glu_apt.cpp
- 迁移 activation/swi_glu/tests/ut/op_kernel/test_swi_glu.cpp
- 迁移 quant/flat_quant/tests/ut/op_kernel/test_flat_quant.cpp

### Step 4：更新开发文档
- 修改 docs/zh/develop/aicore_develop_guide.md
- 添加公共助手使用章节

### Step 5：添加 CI 检查
- 创建 .gitcode/workflows/check_kernel_ut_system_calls.yaml

### Step 6：验证测试
- 编译 UT 模块
- 执行迁移后的算子测试
- 确保功能正常

---

## 十一、技术细节

### std::filesystem 使用示例

```cpp
// 拷贝目录
std::filesystem::copy(srcDir, destDir, 
    std::filesystem::copy_options::recursive);

// 清理 .bin 文件
for (const auto& entry : std::filesystem::directory_iterator(dir)) {
    if (entry.path().extension() == ".bin") {
        std::filesystem::remove(entry.path());
    }
}

// 设置权限
std::filesystem::permissions(dir, 
    std::filesystem::perms::owner_all | 
    std::filesystem::perms::group_all | 
    std::filesystem::perms::others_read | 
    std::filesystem::perms::others_exec,
    std::filesystem::perm_options::replace);

// 获取当前路径
std::string currentPath = std::filesystem::current_path().string();
```

### Python 调用错误处理

```cpp
DataExecResult ExecuteCommand(const std::string& command, const std::string& workDir) {
    DataExecResult result;
    
    // 检查 Python3 是否存在
    int pythonCheck = system("python3 --version > /dev/null 2>&1");
    if (pythonCheck != 0) {
        result.success = false;
        result.errorMessage = "python3 not found in environment";
        return result;
    }
    
    // 执行命令
    std::string fullCommand = (workDir.empty()) ? command : 
        "cd " + workDir + " && " + command;
    
    result.exitCode = system(fullCommand.c_str());
    result.success = (result.exitCode == 0);
    
    if (!result.success) {
        result.errorMessage = "Command failed: " + fullCommand + 
            "\nExit code: " + std::to_string(result.exitCode);
    }
    
    return result;
}
```

---

## 十二、注意事项

1. **C++17 要求**：确保编译器支持 C++17，公共助手使用 std::filesystem
2. **兼容性**：公共助手同时支持 POSIX fallback（如 std::filesystem 不可用）
3. **渐进迁移**：先迁移首批算子验证，再逐步扩展到其他算子
4. **向后兼容**：保留原有 data_utils.h 的 ReadFile/WriteFile 接口
5. **CI 非强制**：检查规则仅发出警告，不阻止提交

---

## 十三、预期收益

- **代码简化**：每个测试用例减少约 10-15 行样板代码
- **错误定位**：从模糊的 system() 返回码到详细的错误信息
- **跨平台**：std::filesystem 替代 GNU/Linux 特定工具
- **维护成本**：统一基础设施，后续新增算子只需调用公共接口
- **规范引导**：CI 检查 + 文档更新，引导开发者使用正确方式

---

## 附录：参考文件

- issue_2337：问题描述和需求背景
- tests/ut/op_kernel/data_utils.h：现有文件读写工具
- docs/zh/develop/aicore_develop_guide.md：开发指南文档
- activation/glu/tests/ut/op_kernel/test_glu.cpp：典型问题示例
- cmake/ut.cmake：UT 编译配置