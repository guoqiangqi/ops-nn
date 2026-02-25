# matmul目录算子介绍文档

本文档介绍ops-nn仓下，矩阵乘法运算matmul算子的开源代码目录。

## 文档目录说明

```
├── figures                             # 图片目录
├── tutorials				# matmul算子教程
│   ├── advanced_guides			# 开发者进阶教程
│   	└── tiling.md	   		# 算子tiling实现介绍
│   ├── get_started			# 开发者入门教程
│   	├── code_organization.md	# 算子实现代码结构介绍
│   	├── overview.md	   		# 矩阵乘法介绍
│   	└── quick_run.md	   	# matmul算子实现及调优示例
│   ├── templates			# matmul算子模板文档
│   	├── batch_mat_mul_v3	   	# batch_mat_mul_v3算子模板
│   		├── common.md	   	# batch_mat_mul_v3算子common模板介绍
│   		└── ...
│   	├── mat_mul_v3	   	   	# mat_mul_v3算子模板
│   		├── base.md	   	# mat_mul_v3算子/base模板介绍
│   		└── ...
│   	└── quant_batch_matmul	   	# quant_batch_matmul算子模板
│   		├── msd.md	   	# quant_batch_matmul算子/msd模板介绍
│   		└── ...
└── README
```
