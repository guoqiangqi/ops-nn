# matmul开源算子代码结构介绍

本文档展示了当前matmul目录下现有开源算子工程实现代码结构。

- matmul目录：

```
matmul
├── docs					# matmul目录算子介绍文档
├── common					# matmul目录下公共实现函数文件
├── mat_mul_v3					# 算子mat_mul_v3的开源实现
├── batch_mat_mul_v3				# 算子batch_mat_mul_v3的开源实现
└── ...
```

- 各算子目录（以mat_mul_v3算子为例）：

```
mat_mul_v3
├── docs					# aclnn接口文档
├── examples					# aclnn接口调用样例工程
├── op_graph					# 图融合实现
│   ├── fusion_pass				# 算子融合pass
│   ├── mat_mul_v3_proto.h			# 算子入图原型定义
├── op_host					# 算子host侧实现
│   ├── config					# 不同平台下算子的知识库、二进制发布定义等配置文件
│   │   ├── ascend310p					
│   │   │   ├── mat_mul_v3_binary.json
│   │   │   ├── mat_mul_v3_simplified_key.ini
│   │   │   ├── Ascend310P3_8_AiCore_MatMulV3_runtime_kb.json
│   │   │   └── ...
│   │   ├── ascend910b					
│   │   ├── ...					
│   ├── op_api					# 算子aclnn接口实现
│   │   ├── op_api				# 算子aclnn接口实现
│   │   │   ├── aclnn_addmm.cpp					
│   │   │   ├── aclnn_addmm.h					
│   │   │   └── ...
│   ├── op_tiling				# 算子tiling实现
│   │   ├── matmul_v3_base_tiling.cpp				
│   │   ├── matmul_v3_base_tiling.h				
│   │   └── ...
│   ├── mat_mul_v3_def.cpp			# 算子定义
│   ├── mat_mul_v3_infershape.cpp		# 算子infershape
├── op_kernel					# 算子kernel侧实现
│   ├── mat_mul_v3.cpp				# 算子kernel调用入口
│   ├── mat_mul_v3_base_kernel.h			
│   ├── mat_mul_v3_sc_splitk_kernel.h			
│   └── ...
├── tests					# 测试代码
│   ├── ut					# 算子ut
│   │   ├── op_host				# 算子host侧ut
│   │   ├── op_kernel				# 算子kernel侧ut
├── README.md					# 算子介绍文档
└── CMakeList.txt				# 编译文件
```

