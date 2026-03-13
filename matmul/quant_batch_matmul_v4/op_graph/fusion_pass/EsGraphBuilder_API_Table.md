# EsGraphBuilder 函数接口表

| 序号 | 函数名 | 作用 |
|:---:|:---|:---|
| 1 | `explicit EsGraphBuilder(const char *name)` | 构造函数，用指定名称创建图构建器实例 |
| 2 | `template <typename T> std::unique_ptr<Tensor> CreateTensor(const std::vector<T> &value, const std::vector<int64_t> &dims, DataType dt, Format format = FORMAT_ND)` | 创建指定类型和形状的张量，支持泛型T |
| 3 | `std::unique_ptr<Tensor> CreateBoolTensor(const std::vector<bool> &value, const std::vector<int64_t> &dims, Format format = FORMAT_ND)` | 创建布尔类型的张量 |
| 4 | `EsTensorHolder CreateInput(int64_t index, const char *name, const char *type)` | 创建命名输入节点，指定索引、名称和类型 |
| 5 | `template <size_t inputs_num> std::array<EsTensorHolder, inputs_num> CreateInputs(size_t start_index = 0)` | 批量创建多个输入，返回固定大小的数组 |
| 6 | `std::vector<EsTensorHolder> CreateInputs(size_t inputs_num, size_t start_index = 0)` | 批量创建多个输入，返回动态向量 |
| 7 | `EsTensorHolder CreateInput(int64_t index)` | 创建输入节点，仅指定索引 |
| 8 | `EsTensorHolder CreateInput(int64_t index, const char *name)` | 创建命名输入节点，指定索引和名称 |
| 9 | `EsTensorHolder CreateInput(int64_t index, const char *name, ge::DataType data_type, ge::Format format, const std::vector<int64_t> &shape)` | 创建完整规格的输入节点，指定数据类型、格式和形状 |
| 10 | `EsTensorHolder CreateConst(const std::vector<int64_t> &value, const std::vector<int64_t> dims)` | 创建int64_t类型的常量张量 |
| 11 | `EsTensorHolder CreateConst(const std::vector<int32_t> &value, const std::vector<int64_t> dims)` | 创建int32_t类型的常量张量 |
| 12 | `EsTensorHolder CreateConst(const std::vector<uint64_t> &value, const std::vector<int64_t> dims)` | 创建uint64_t类型的常量张量 |
| 13 | `EsTensorHolder CreateConst(const std::vector<uint32_t> &value, const std::vector<int64_t> dims)` | 创建uint32_t类型的常量张量 |
| 14 | `EsTensorHolder CreateConst(const std::vector<float> &value, const std::vector<int64_t> dims)` | 创建float类型的常量张量 |
| 15 | `template <typename T> EsTensorHolder CreateConst(const std::vector<T> &value, const std::vector<int64_t> &dims, ge::DataType dt, ge::Format format = FORMAT_ND)` | 创建泛型类型的常量张量，可指定数据类型和格式 |
| 16 | `EsTensorHolder CreateVector(const std::vector<int64_t> &value)` | 创建一维int64_t向量常量 |
| 17 | `EsTensorHolder CreateVector(const std::vector<int32_t> &value)` | 创建一维int32_t向量常量 |
| 18 | `EsTensorHolder CreateVector(const std::vector<uint64_t> &value)` | 创建一维uint64_t向量常量 |
| 19 | `EsTensorHolder CreateVector(const std::vector<uint32_t> &value)` | 创建一维uint32_t向量常量 |
| 20 | `EsTensorHolder CreateVector(const std::vector<float> &value)` | 创建一维float向量常量 |
| 21 | `EsTensorHolder CreateScalar(int64_t value)` | 创建int64_t标量常量 |
| 22 | `EsTensorHolder CreateScalar(int32_t value)` | 创建int32_t标量常量 |
| 23 | `EsTensorHolder CreateScalar(uint64_t value)` | 创建uint64_t标量常量 |
| 24 | `EsTensorHolder CreateScalar(uint32_t value)` | 创建uint32_t标量常量 |
| 25 | `EsTensorHolder CreateScalar(float value)` | 创建float标量常量 |
| 26 | `EsTensorHolder CreateVariable(int32_t index, const char *name)` | 创建可变张量节点，用于动态形状输入 |
| 27 | `Status SetAttr(const char *attr_name, int64_t value)` | 设置int64_t类型的节点属性 |
| 28 | `Status SetAttr(const char *attr_name, const char *value)` | 设置字符串类型的节点属性 |
| 29 | `Status SetAttr(const char *attr_name, bool value)` | 设置布尔类型的节点属性 |
| 30 | `static int64_t SetOutput(const EsTensorHolder &tensor, int64_t index)` | 设置输出节点的索引 |
| 31 | `std::unique_ptr<Graph> BuildAndReset() const` | 构建图并重置构建器状态 |
| 32 | `std::unique_ptr<Graph> BuildAndReset(const std::vector<EsTensorHolder> &outputs)` | 指定输出节点构建图并重置 |
| 33 | `EsCGraphBuilder *GetCGraphBuilder() const` | 获取内部C图构建器指针 |

## 对外函数（非成员模板函数）

| 序号 | 函数名 | 作用 |
|:---:|:---|:---|
| 1 | `template <typename T> std::unique_ptr<Tensor> CreateTensor(const T *value, const int64_t *dims, int64_t dim_num, DataType dt, Format format = FORMAT_ND)` | 通过指针和维度数组创建张量 |
| 2 | `template <typename T> std::unique_ptr<Tensor> CreateTensorFromFile(const char *data_file_path, const std::vector<int64_t> &dims, DataType dt, Format format = FORMAT_ND)` | 从文件加载数据创建张量 |
| 3 | `template <typename T> EsCTensorHolder *EsCreateConst(EsCGraphBuilder *graph, const T *value, const int64_t *dims, int64_t dim_num, ge::DataType dt, ge::Format format = FORMAT_ND)` | 在C图构建器中创建常量，返回C接口的张量持有者 |
| 4 | `inline std::vector<EsCTensorHolder *> TensorsToEsCTensorHolders(const std::vector<EsTensorHolder> &tensors)` | 将张量持有者向量转换为C接口类型 |
| 5 | `inline std::vector<C_DataType> DataTypesToEsCDataTypes(const std::vector<ge::DataType> &data_types)` | 将数据类型向量转换为C接口数据类型 |
| 6 | `template <typename T> std::pair<std::vector<const T *>, std::vector<int64_t>> ListListTypeToPtrAndCounts(const std::vector<std::vector<T>> &list_list_type)` | 将嵌套向量转换为指针和计数对 |
| 7 | `inline std::vector<EsCGraph *> GeGraphsToEsCGraphs(std::vector<std::unique_ptr<ge::Graph>> graphs)` | 将C++ Graph智能指针向量转换为C接口图指针向量 |

## 补充说明

- **EsGraphBuilder**: 图构建器类，用于C++用户构建计算图
- **EsTensorHolder**: 张量持有者，封装图中的张量节点
- **Tensor**: 张量对象，存储数据值
- **Graph**: 构建完成的计算图
- **EsCGraphBuilder**: C语言风格的图构建器，内部实现使用C API
- **DataType/Format**: 数据类型和格式枚举，如float32、int32、FMT_ND等
