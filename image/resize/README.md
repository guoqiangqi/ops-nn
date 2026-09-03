# Resize

## 简介

Resize 算子（兼容 ONNX Resize）的锚点算子目录，当前提供 `ResizeFusionPass` 图融合规则，
将单节点 `Resize` 按插值模式拆解替换为昇腾原生 resize 类算子，提升执行性能。

## 融合规则说明

### ResizeFusionPass

将 GE 图中的单节点 `Resize`（mode 为 nearest / linear）替换为如下目标算子：

| 条件 | 目标算子 | size 输入来源 |
| ---- | -------- | ------------- |
| 静态 shape + nearest | ResizeNearestNeighborV2 | Const（按输入 format 从输出 dims 提取） |
| 静态 shape + linear 4D | ResizeBilinearV2 | Const（按输入 format 从输出 dims 提取） |
| 动态 shape（onnx）或 linear 5D | ResizeNearestNeighborV2 / ResizeBilinearV2 / ResizeTrilinear | `Slice(sizes, offsets=[2], size=[2/3])` |

融合过程中 `coordinate_transformation_mode` 属性转换为 `half_pixel_centers` /
`align_corners` 两个 bool 属性；`roi` / `scales` 输入被删除（等价 Identity 消费）。

### 过滤条件（不融合场景）

- 节点带 DVPP 属性（`_specified_engine_name == "DNN_VM_DVPP"` 或
  `_specified_kernel_lib_name == "dvpp_ops_kernel"`）
- `mode` 不属于 nearest / linear / cubic，或 `mode == "cubic"`
- 输出维度小于 4
- 动态 shape 且非 onnx 导入（无 `resize_original_type == "onnx_resize"` 属性）
- nearest 模式输入 dtype 非 float16 / float32
- 静态 shape 分支输入 format 不属于 NHWC / NCHW / NCDHW
- Slice 分支缺少 sizes 输入

## 目录结构

```text
resize/
├── README.md
├── CMakeLists.txt
├── op_graph/
│   ├── CMakeLists.txt
│   ├── resize_proto.h               # 锚点算子 Resize 原型定义
│   ├── resize_proto_extend.h        # 目标算子原型定义
│   └── fusion_pass/
│       ├── resize_fusion_pass.h
│       └── resize_fusion_pass.cpp   # ResizeFusionPass 实现
└── tests/ut/op_graph/
    ├── CMakeLists.txt
    └── test_resize_fusion_pass.cpp  # 融合规则 UT
```

## 编译与测试

```bash
# 编译 opgraph 模块并运行 UT
bash build.sh --opgraph -u --ops=resize
```
