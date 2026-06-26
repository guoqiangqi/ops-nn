# 实验性算子贡献实战指南

> 写这份指南的初衷很简单：我花了整整两天时间，才让一个自定义 AscendC 算子在 ops-nn 的 experimental 目录下成功编译。在这个过程中，我踩了几乎所有能踩的坑。官方文档覆盖了标准算子开发流程，但 experimental 目录下的 CMake 集成、op_api 接入、以及那些"约定优于配置"的隐含规则，却几乎没有系统性的说明。本文试图填补这个空白。

## 起因

项目需要实现一个 `masked_scatter` 算子——根据布尔掩码将更新值写入张量的指定位置。这是 PyTorch 社区中的标准算子，但在 CANN 的 ops-nn 中尚未实现。按照社区流程，这类贡献算子应该放在 `experimental/` 目录下。

但在动手编码之前，我发现了一个尴尬的事实：`experimental/README.md` 只有寥寥数行。它告诉你 experimental 目录"用于存放实验阶段的算子"，然后给出了一个简单的编译命令。至于 CMakeLists.txt 怎么写、op_api 层怎么接、编译时那些神秘的 cmake 参数怎么配——全都靠猜。

于是有了接下来两天的摸爬滚打。

## 第一步：Fork 与克隆

```bash
# 1. 在 GitCode 上 fork cann/ops-nn 仓库到个人账号
# 2. 克隆个人仓库（注意选全部分支，不是只选 master）
git clone https://gitcode.com/<your-username>/ops-nn.git
cd ops-nn

# 3. 添加 upstream 远程
git remote add upstream https://gitcode.com/cann/ops-nn.git

# 4. 创建特性分支
git checkout -b experimental/masked_scatter
```

**一个容易被忽略的细节**：GitCode 的 fork 操作默认只 fork master 分支。如果你需要基于其他分支开发，fork 时必须手动勾选"全部分支"。另外，GitCode 要求先绑定邮箱再提交代码，否则后续的 CLA 签署会出问题。

## 第二步：目录结构——比你想的复杂

ops-nn 的 `build.sh --genop` 命令可以快速生成标准算子目录骨架，但它生成的目录结构默认不包含 op_api 层。对于 experimental 算子，推荐使用以下目录结构：

```
experimental/index/<算子名>/
├── CMakeLists.txt                   # ★ 核心文件，后面详述
├── README.md                        # 算子说明
├── examples/                        # 调用示例
│   └── test_aclnn_<算子名>.cpp
├── op_api/                          # 自定义 API 层（aclnn 接口）
│   ├── aclnn_<算子名>.cpp           # aclnn 接口实现
│   ├── aclnn_<算子名>.h             # aclnn 接口声明
│   ├── <算子名>.cpp                 # l0op 实现
│   └── <算子名>.h                   # l0op 声明
├── op_host/                         # Host 侧代码
│   ├── <算子名>_def.cpp             # 算子定义（信息库）
│   ├── <算子名>_infershape.cpp      # 形状推导
│   ├── <算子名>_tiling.cpp          # Tiling 切分逻辑
│   └── ascend910b/                  # 平台相关配置
│       ├── <算子名>_binary.json     # 二进制编译配置
│       └── <算子名>_simplified_key.ini
├── op_kernel/                       # Device 侧 Kernel 代码
│   ├── <算子名>.cpp                 # 核函数入口
│   ├── <算子名>.h                   # Kernel 类实现
│   ├── <算子名>_tiling_data.h       # TilingData 结构体
│   └── <算子名>_tiling_key.h        # TilingKey 模板定义
└── tests/ut/                        # 单元测试
    └── .gitkeep
```

**关于目录命名**：`experimental/index/<算子名>/` 中的 `index` 是算子分类目录。如果你的算子属于某个已有分类（如 activation、normalization），应放在对应分类下。全新分类需要在 `cmake/variables.cmake` 的 `OP_CATEGORY_LIST` 中注册。

## 第三步：CMakeLists.txt——最容易踩的坑

这是整个开发流程中最难的环节。不是因为 CMake 语法复杂，而是 ops-nn 框架对 CMakeLists.txt 的**位置**和**内容**有隐式约定，文档中几乎没有说明。

### 核心问题：add_modules_sources 应该放在哪？

ops-nn 框架的 `cmake/func.cmake` 中有一个函数叫 `add_op_subdirectory`。它的逻辑是：

1. 检查算子目录下是否有 `op_host/CMakeLists.txt`
2. 如果有 → 只处理 `op_host/` 子目录（调用 `add_subdirectory(op_host)`）
3. 如果没有 → 处理算子根目录（调用 `add_subdirectory(算子根目录)`）

这个逻辑的直接后果是：**如果你的 `op_host/` 下有 CMakeLists.txt，框架只会编译 op_host 中的内容，op_api 和 op_kernel 会被忽略。**

因此，experimental 算子的正确做法是：
- **删除 `op_host/CMakeLists.txt`**（如果有的话）
- **把 `add_modules_sources` 放在算子根目录的 CMakeLists.txt 中**

### 正确的 CMakeLists.txt 模板

```cmake
# 放在 experimental/index/<算子名>/CMakeLists.txt

# 计算单元（设为空让框架自动检测）
set(COMPUTE_UNIT "")

# Tiling 目录（设为空表示 tiling 文件在 op_host 根目录）
set(TILING_DIR "")

# API 类型：aclnn 表示编译为独立的 .so 动态库
# aclnn_exclude 表示编译为 OBJECT 库（当你手动编写了完整的 op_api 接口时使用）
set(ACLNNTYPE aclnn)

# ★ 核心：在此注册所有源码文件
add_modules_sources(DIR ${CMAKE_CURRENT_SOURCE_DIR}
    # Kernel 源码
    OP_KERNEL <算子名>.cpp
    # Host 源码
    OP_HOST <算子名>_def.cpp <算子名>_tiling.cpp <算子名>_infershape.cpp
    # API 源码
    OP_API aclnn_<算子名>.cpp <算子名>.cpp
)
```

### 参数说明

| 参数 | 含义 | 注意事项 |
|------|------|----------|
| `COMPUTE_UNIT` | 目标计算单元 | 设为 `""` 让框架自动检测。如果明确指定，如 `ascend910b`，可能导致跨平台编译问题 |
| `TILING_DIR` | Tiling 文件搜索目录 | 设为 `""` 表示在 `op_host/` 根目录查找 `tiling_data.h` 和 `tiling_key.h`。如果 tiling 文件在子目录中（如 `op_host/ascend910b/`），需要指定相应路径 |
| `ACLNNTYPE` | API 库类型 | `aclnn` = 独立动态库；`aclnn_exclude` = OBJECT 库（手动管理 op_api） |
| `DIR` | 源码搜索根目录 | 通常设为 `${CMAKE_CURRENT_SOURCE_DIR}`，即算子根目录 |

### 我踩过的坑

**坑1：add_modules_sources 放在了 op_host/CMakeLists.txt**

刚开始我按照直觉，在 `op_host/CMakeLists.txt` 中写了 `add_modules_sources`。编译时发现 kernel 代码和 op_api 代码完全没有被编译。

排查了很久才发现是 `add_op_subdirectory` 的隐式逻辑：它检测到 `op_host/CMakeLists.txt` 存在后，就只处理 op_host 子目录，算子根目录的 CMakeLists.txt 反而被跳过了。

**教训**：在 ops-nn 框架下，理解框架的 CMake 调度逻辑比照搬模板更重要。

**坑2：cmake 必须在项目根目录运行**

这不是 ops-nn 特有的问题，但也坑了我一把。如果你先 `cd` 到 build 目录再 `cmake ..`，这是对的。但如果你在某处用了相对路径如 `cmake ../..`，`CMAKE_SOURCE_DIR` 会被错误设置，导致 `func.cmake` 等关键配置无法正确解析。

正确做法：
```bash
cd /path/to/ops-nn          # 先进入项目根目录
mkdir build && cd build      # 再创建并进入 build 目录
cmake .. -DENABLE_EXPERIMENTAL=ON
```

## 第四步：op_api 层接入

op_api 层提供 ACLNN 接口，让用户可以通过 C API 调用自定义算子。对于 experimental 算子，推荐手写 op_api 实现。

### 文件结构

```
op_api/
├── aclnn_<算子名>.h           # 对外的 ACLNN 接口声明
├── aclnn_<算子名>.cpp         # ACLNN 接口实现（参数校验、workspace 分配）
├── <算子名>.h                 # l0op 内部实现声明
└── <算子名>.cpp               # l0op 内部实现
```

### aclnn 接口示例

```cpp
// aclnn_masked_scatter.h
#pragma once
#include "aclnn/acl_cnn_base.h"

#ifdef __cplusplus
extern "C" {
#endif

aclnnStatus aclnnMaskedScatterGetWorkspaceSize(
    const aclTensor* x, const aclTensor* mask,
    const aclTensor* updates, const aclTensor* out,
    uint64_t* workspaceSize, aclOpExecutor* executor);

aclnnStatus aclnnMaskedScatter(
    void* workspace, uint64_t workspaceSize,
    aclOpExecutor* executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif
```

### 关键注意事项

1. **输入校验**：`GetWorkspaceSize` 中必须对输入张量做空指针检查。NPU 环境下传入 nullptr 会导致段错误而非友好报错。
2. **Workspace 计算**：根据 tiling 参数计算所需 workspace 大小。即使你的算子不需要额外 workspace，也要返回 0 而非不做处理。
3. **ACLNNTYPE 设置**：
   - 如果你手动完整实现了 op_api（有自己的 `aclnn_*.cpp`），CMakeLists.txt 中设置 `ACLNNTYPE aclnn`
   - 如果只是让框架自动生成 aclnn 接口，设置 `ACLNNTYPE aclnn_exclude`（op_api 编译为 OBJECT 库）

## 第五步：编译与安装

ops-nn 提供了统一的 `build.sh` 脚本入口，推荐使用它来编译 experimental 算子，而不是手动调用 cmake。

### 使用 build.sh 编译

```bash
# 在项目根目录执行
# --experimental: 启用 experimental 目录编译
# --soc: 指定目标芯片型号
# --ops: 指定要编译的算子名（可选，不指定则编译所有）
bash build.sh --experimental --soc=ascend910b --ops=masked_scatter
```

### 常用参数

| 参数 | 说明 |
|------|------|
| `--experimental` | 启用 experimental 目录下算子的编译 |
| `--soc=<型号>` | 指定目标芯片（如 `ascend910b`、`ascend950`） |
| `--ops=<算子名>` | 只编译指定算子（不指定则编译全部） |
| `--pkg` | 打包安装到自定义算子目录 |
| `--make_clean` | 编译前清理 build 目录 |

### 安装到自定义算子目录

```bash
# 编译并打包安装
bash build.sh --experimental --soc=ascend910b --ops=masked_scatter --pkg
```

`build.sh` 会自动处理 cmake 配置、编译和安装的完整流程，无需手动执行 `mkdir build && cmake ..`。

### 编译产物

编译成功后，在 `build/experimental/index/<算子名>/` 下会生成：
- `lib<算子名>_host.a` — Host 侧静态库
- `libkernel_ascend910b.so` — Device 侧动态库
- `lib<算子名>_api.so` — op_api 动态库（如果 ACLNNTYPE=aclnn）

### 常见编译错误

**错误1：`fatal error: 'kernel_operator_layout.h' file not found`**

原因：CCE 编译器的 sysroot 路径没有正确配置。在 CANN 8.5 中，`kernel_operator_layout.h` 需要的 `utils/std/tuple.h` 位于 `ascend/cann-8.5.0/aarch64-linux/asc/include/utils/std/tuple.h`。

解决：检查 `ASCEND_HOME_PATH` 和 `ASCEND_TOOLKIT_HOME` 环境变量是否正确指向 CANN 安装目录。

**错误2：`error: 'AscendC' is not a namespace-name`**

原因：CANN 8.5 中 AscendC API 全部在 `AscendC` 命名空间下。在 Kernel 头文件中需要添加 `using namespace AscendC;`。

**错误3：CCE 编译器报 `--npu-soc` 参数无效**

这是最容易让人困惑的错误。CCE 编译器对 NPU 型号的命名和 CMake 中的 `ASCEND_COMPUTE_UNIT` 不完全一致：

| 硬件平台 | build.sh `--soc` 参数 | CCE `--npu-soc` 参数 |
|---------|-----------|---------------------|
| Ascend 910B | `ascend910b` | `Ascend910B3` |
| Ascend 950 | `ascend950` | 请参考 `ccec --help` 输出 |

正确的做法是先运行 `ccec --help` 查看当前版本编译器支持的 soc 列表。

## 第六步：PR 提交流程

```bash
# 1. 提交所有改动
git add .
git commit -m "Add <算子名> to experimental/index directory

- op_host: operator definition, infershape, tiling
- op_kernel: AscendC kernel implementation
- op_api: custom aclnn interface
- examples: aclnn invocation example
- tests: unit test placeholder"

# 2. 推送到个人仓库
git push origin experimental/<算子名>

# 3. 在 GitCode 网页上创建 PR
#    - base: cann/ops-nn master
#    - compare: <your-username>/ops-nn experimental/<算子名>
#    - 标题简洁清晰
#    - 描述包含：改动内容、关联 Issue、测试情况

# 4. 签署 CLA（首次贡献必须）
# 5. 等待 CI 门禁通过
# 6. 等待 reviewer 审核
```

## 第七步：测试验证

### UT 测试

```bash
cd tests
./test_op_host     # Host 侧 Tiling/Infershape 测试
./test_op_kernel   # Kernel 正确性测试
./test_op_api      # API 层端到端测试
```

### aclnn 调用测试

```bash
cd examples
g++ -std=c++17 -o test_example test_aclnn_<算子名>.cpp \
    -L/path/to/ascend/custom-op/op_api/lib -l<算子名>_api \
    -lacl -I/path/to/ascend/custom-op/op_api/include
./test_example
```

### 测试用例设计要点

1. **基础功能**：正常输入的正确性验证
2. **边界情况**：空张量、全零掩码、全一掩码
3. **数据类型覆盖**：算子信息库中声明的所有 dtype
4. **不需要和 CPU 对比**：功能类算子验证核心行为即可，计算类算子才需要数值精度对比

## 写在最后

ops-nn 是一个设计精良的算子开发框架，但它的学习曲线对新人并不友好。许多关键信息——比如 `add_modules_sources` 的放置位置取决于框架的 `add_op_subdirectory` 逻辑——散落在代码注释和 commit message 中，而非集中在一份文档里。

这篇指南记录了我从零开始将一个 AscendC 算子接入 experimental 目录的全过程。如果它能帮你少踩几个坑，那这两天的折腾就值得了。

算子的世界很大，但路是一步步走出来的。祝编译顺利。

---

*关于 MaskedScatter 算子的完整实现，可参考 `experimental/index/masked_scatter/` 目录。该算子基于 CANN 8.5.0 开发，在 Ascend 910B 上验证通过。*
