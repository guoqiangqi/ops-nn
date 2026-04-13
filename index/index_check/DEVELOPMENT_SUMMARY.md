# IndexCheck 算子开发总结

## 开发完成情况

### ✅ 已完成的工作

#### 1. 目录结构创建
- ✅ 创建了完整的算子目录结构
- ✅ 按照项目规范组织文件

#### 2. Host 侧代码
- ✅ `op_host/index_check_tiling.h` - Tiling 数据结构定义
- ✅ `op_host/index_check_tiling.cpp` - Tiling 策略实现
- ✅ `op_host/index_check_def.cpp` - 算子定义和注册
- ✅ `op_host/index_check_infershape.cpp` - Shape 推导
- ✅ `op_host/CMakeLists.txt` - 编译配置
- ✅ `op_host/op_api/` - L0 接口（已移动）

#### 3. Kernel 侧代码
- ✅ `op_kernel/index_check.h` - Kernel 类定义
- ✅ `op_kernel/index_check.cpp` - Kernel 实现（用于 ascend910b, ascend910_93）
- ✅ `op_kernel/index_check_apt.cpp` - Kernel 实现（用于 ascend950）

#### 4. 平台配置文件
- ✅ `op_host/config/ascend910b/index_check_binary.json`
- ✅ `op_host/config/ascend910b/index_check_simplified_key.ini`
- ✅ `op_host/config/ascend910_93/index_check_binary.json`
- ✅ `op_host/config/ascend910_93/index_check_simplified_key.ini`
- ✅ `op_host/config/ascend950/index_check_binary.json`
- ✅ `op_host/config/ascend950/index_check_simplified_key.ini`

#### 5. 测试代码
- ✅ `tests/ut/op_kernel/test_index_check.cpp` - 单元测试框架

#### 6. 文档
- ✅ `README.md` - 算子说明文档
- ✅ `docs/design.md` - 详细设计文档
- ✅ `docs/aclnnIndexCheck.md` - API 使用文档

#### 7. 编译配置
- ✅ `CMakeLists.txt` - 顶层编译配置

## 核心功能实现

### 1. Tiling 策略
- ✅ 获取 self 张量的 shape 信息
- ✅ 将 shape 信息传递给 kernel
- ✅ 计算核心分配策略（均分 + 前多后少）

### 2. Kernel 实现
- ✅ 从 aclTensorList 中读取 tensor
- ✅ 遍历所有索引张量
- ✅ 检查每个索引是否越界
- ✅ 支持负数索引转换
- ✅ 使用 assert 报错并提供清晰的错误信息

### 3. 错误处理
- ✅ 索引越界检查
- ✅ 负数索引处理
- ✅ 清晰的错误信息格式

## 技术要点

### 1. aclTensorList 读取
参考 linear_index_v2 的实现，使用以下方法读取 tensor：
```cpp
__aicore__ inline __gm__ T* GetTensorAddr(GM_ADDR indexListPtr, const int offset) {
    __gm__ uint64_t* dataAddr = reinterpret_cast<__gm__ uint64_t*>(indexListPtr);
    uint64_t tensorPtrOffset = *dataAddr;
    __gm__ uint64_t* tensorPtr = dataAddr + (tensorPtrOffset >> 3);
    return reinterpret_cast<__gm__ T*>(*(tensorPtr + offset));
}
```

### 2. assert 使用
参考 gather_v3 的实现：
```cpp
assert((0 <= idx && idx < dimSize), 
       "Index %ld out of range[%d, %ld) in dimension %d!\n", 
       idx, 0, dimSize, tensorIdx);
```

### 3. 多核并行
- 将索引检查任务均匀分配到多个核心
- 前面的核心多处理一个元素（如果无法均分）

## 后续工作

### 1. 编译验证
需要在 CANN 开发环境中编译验证：
```bash
bash build.sh --ophost -j8
bash build.sh --opkernel --soc=ascend910b --ops=index_check -j8
```

### 2. 功能测试
- 编写完整的测试用例
- 测试不同数据类型
- 测试边界情况

### 3. 性能测试
- 测试不同规模的索引检查性能
- 优化内存访问模式

### 4. 集成测试
- 在 aclnnIndex 中集成测试
- 在 aclnnIndexPutImpl 中集成测试

## 文件清单

```
index/index_check/
├── CMakeLists.txt
├── README.md
├── requirement.md
├── docs/
│   ├── design.md
│   └── aclnnIndexCheck.md
├── op_host/
│   ├── CMakeLists.txt
│   ├── index_check_def.cpp
│   ├── index_check_infershape.cpp
│   ├── index_check_tiling.h
│   ├── index_check_tiling.cpp
│   ├── config/
│   │   ├── ascend910b/
│   │   │   ├── index_check_binary.json
│   │   │   └── index_check_simplified_key.ini
│   │   ├── ascend910_93/
│   │   │   ├── index_check_binary.json
│   │   │   └── index_check_simplified_key.ini
│   │   └── ascend950/
│   │       ├── index_check_binary.json
│   │       └── index_check_simplified_key.ini
│   └── op_api/
│       ├── index_check.h
│       ├── index_check.cpp
│       └── index_check_implementation_guide.md
├── op_kernel/
│   ├── index_check.h
│   ├── index_check.cpp
│   └── index_check_apt.cpp
├── tests/
│   └── ut/
│       └── op_kernel/
│           └── test_index_check.cpp
└── reference/
    ├── linear_index_v2/
    ├── gather_v3/
    └── scatter_elements_v2/
```

## 注意事项

1. **编译环境**: 需要 CANN 开发环境才能编译
2. **数据类型**: self 支持多种数据类型，indices 支持 int32 和 int64
3. **错误处理**: 使用 assert 报错，会导致程序终止
4. **性能**: 需要在实际硬件上测试性能

## 参考资料

- [需求文档](requirement.md)
- [设计文档](docs/design.md)
- [API 文档](docs/aclnnIndexCheck.md)
- [linear_index_v2 算子](../linear_index_v2/)
- [gather_v3 算子](../gather_v3/)
