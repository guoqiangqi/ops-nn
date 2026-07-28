# SigmoidCustom 算子开发学习结果反馈

## 一、课程/资料学习完成情况

1. 我已完成 **AscendC 算子开发基础课程** 的学习，包括：
   - `tutorials/ascendc_operator_development_light/02_AscendC_basic/` 系列课程（02.01~02.08），涵盖 HelloWorld、编程范式、Kernel 函数、Tiling 设计、PyTorch 调用等内容
   - `tutorials/ascendc_operator_development/03_intermediate_vector_operator_development/` 中级课程（03.01~03.06），涵盖算子工程化、Tiling 模板、TBuf/Workspace 等进阶内容
   - `tutorials/ascendc_operator_development/06_opensource_repo_operator_intro_and_contribution/` 开源仓库算子贡献课程（06.01~06.05），涵盖开源仓库算子开发、UT/ST 编写与验证

2. 我已完成 **ops-nn 仓库贡献指南（CONTRIBUTING.md）** 的学习，了解了：
   - 生态最简算子与标准算子的交付件要求
   - PR 提交流程与 CI 门禁检查项
   - 代码规范与精度标准

3. 我已完成 **ops-nn/activation/sigmoid 参考算子** 的源码分析，包括：
   - `op_api/` 层：aclnn 两段式 API、L0 op 的 AiCore/AiCpu 分发、Contiguous/Cast/ViewCopy 流水线
   - `op_host/` 层：算子定义、Tiling 实现、InferShape
   - `op_kernel/` 层：Kernel 实现（手动 Muls+Exp+Adds+Div 分解方式）

## 二、方案分析完成情况

1. 我已完成 **sigmoid_custom 算子与参考 sigmoid 的差异化方案分析**，明确了以下特色设计：
   - **多数据类型支持**：在参考算子 FP32/FP16/BF16 基础上，新增 INT8/UINT8 支持，通过 Cast 到 FP32 计算再 Cast 回原类型实现
   - **Inplace 版本**：设计 `aclnnInplaceSigmoidCustom` 接口，原地计算节省显存
   - **融合算子变体**：设计 `aclnnSigmoidCustomAdd` 接口，将 Sigmoid + Add 融合为一次 kernel launch，减少中间内存读写，适用于 GELU/SiLU 场景
   - **自适应 Tiling 策略**：相比参考算子固定 blockDim=8 的方式，改为根据 UB 大小动态计算 tile、大小核自动均衡分配、支持 double buffer 优化
   - **TilingKey 4 种模式**：FP32 / FP16 / BF16 / FusedAdd，相比参考算子的 2 种更完整

2. 我已完成 **计算方式选择分析**：
   - 参考算子使用手动 Muls+Exp+Adds+Div 分解实现 Sigmoid
   - sigmoid_custom 选择使用 `AscendC::Sigmoid` 高级 API，代码更简洁，且对于 FP16/BF16 使用 Cast→FP32 计算→Cast 回的方式保证精度

## 三、算子开发完成情况

1. 我已完成 **ops-nn 标准算子结构** 的 sigmoid_custom 完整开发，共 23 个文件，包括：

   | 模块 | 文件 | 说明 |
   |------|------|------|
   | op_kernel | `sigmoid_custom_tiling_data.h` | TilingData 结构（自适应多核参数） |
   | op_kernel | `sigmoid_custom_tiling_key.h` | TilingKey 定义（4种调度模式） |
   | op_kernel | `sigmoid_custom.h` | Kernel 实现：标准/Inplace/融合三种计算模式 |
   | op_kernel | `sigmoid_custom.cpp` | Kernel 入口：按 schMode 调度不同模板实例 |
   | op_host | `sigmoid_custom_def.cpp` | 算子定义（5种数据类型 + InferShape/InferDataType） |
   | op_host | `sigmoid_custom_tiling.cpp` | 自适应 Tiling 策略（UB动态计算+大小核均衡） |
   | op_host | `sigmoid_custom_infershape.cpp` | InferShape + InferDataType 实现 |
   | op_graph | `sigmoid_custom_proto.h` | 算子 IR 定义 |
   | op_graph | `sigmoid_custom_graph_infer.cpp` | Graph InferDataType |
   | op_api | `aclnn_sigmoid_custom.h` | aclnn API（标准+Inplace+融合，共6个接口） |
   | op_api | `aclnn_sigmoid_custom.cpp` | aclnn 实现（含 Cast/Contiguous/ViewCopy 流水线） |
   | op_api | `sigmoid_custom.h` | L0 op 声明 |
   | op_api | `sigmoid_custom.cpp` | L0 op 实现（AiCore/AiCpu 分发） |
   | examples | `test_aclnn_sigmoid_custom.cpp` | 标准模式调用示例 |
   | examples | `test_aclnn_sigmoid_custom_add.cpp` | 融合算子调用示例 |
   | tests/ut | `test_sigmoid_custom_infershape.cpp` | InferShape UT（FP32/FP16/BF16 三组） |
   | tests/ut | `test_sigmoid_custom_tiling.cpp` | Tiling UT（FP32/FP16/BF16 三组） |
   | tests/ut | `test_sigmoid_custom.cpp` | Kernel UT |
   | tests/ut | `gen_data.py` / `compare_data.py` | 测试数据生成与比较工具 |
   | 根目录 | `CMakeLists.txt` / `README.md` | 构建配置与算子文档 |

2. 我已完成 **课程风格 .asc 格式** 的 sigmoid_custom 独立项目开发，支持：
   - FP32 / FP16 / BF16 三种数据类型的标准 Sigmoid 计算
   - sigmoid + add 融合计算模式
   - 自适应大小核 Tiling 策略
   - 可通过 `msopgen compile` 编译并在 NPU 上运行验证

## 四、代码审查与修复完成情况

1. 我已完成 **两轮代码审查**，发现并修复了以下问题：

   | 轮次 | 问题 | 严重程度 | 修复方案 |
   |------|------|---------|---------|
   | 第一轮 | `def.cpp` 中 `static` 函数跨编译单元不可见 | 严重 | 去掉 static，改为普通声明+定义 |
   | 第一轮 | INT8/UINT8 类型 Tiling 直接返回失败 | 严重 | 映射到 FP32 computeType 走 FP32 路径 |
   | 第一轮 | op_api Cast 逻辑错误（INT8→INT8 无意义） | 严重 | 非计算类型统一 Cast 到 DT_FLOAT |
   | 第一轮 | ComputeFused 中 bias 用裸指针偏移 | 中等 | 改用 GlobalTensor + CopyInBias 方法 |
   | 第二轮 | tiling UT 缺少 expectTilingData 参数 | 严重 | 补全参数 |
   | 第二轮 | op_host/CMakeLists.txt 不适用 | 中等 | 删除 |
   | 第二轮 | TilingData 中 tileNum 死字段 | 轻微 | 移除 |
   | 第二轮 | def.cpp 包含不必要头文件 | 轻微 | 清理 |
   | 第二轮 | 融合模式仅 float 模板无说明 | 轻微 | 添加防护注释 |

2. 所有问题已修复并提交至 ops-nn 子模块，共 2 次 commit：
   - `8ca5e3e909` feat: add sigmoid_custom operator
   - `713e43d0b5` fix: review fixes for sigmoid_custom operator

## 五、与参考 sigmoid 算子的对比总结

| 特性 | 参考 sigmoid | sigmoid_custom |
|------|-------------|----------------|
| 数据类型 | FP32/FP16/BF16 | FP32/FP16/BF16/**INT8/UINT8** |
| Inplace 版本 | 有 | 有 |
| 融合算子 | 无 | **sigmoid+add 融合** |
| Kernel 计算 | 手动 Muls+Exp+Adds+Div | **AscendC::Sigmoid 高级 API** |
| Tiling 策略 | 固定 blockDim=8 | **自适应 UB + 大小核均衡** |
| Double Buffer | BUFFER_NUM=1 | **BUFFER_NUM=2** |
| TilingKey | 2种 | **4种**（FP32/FP16/BF16/FusedAdd） |
| INT8/UINT8 | 不支持 | **支持（Cast→FP32→Cast回）** |

## 六、待完成事项

- [ ] Fork ops-nn 仓库并提交 PR
- [ ] 使用 ttk/simulator 工具进行 Kernel 级仿真验证
- [ ] 在 NPU（910B3）上实际运行 .asc 项目并比对 golden 数据
- [ ] 补充 BF16 数据类型的 UT 测试用例
