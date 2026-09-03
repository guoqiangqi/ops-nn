# ResizeD

## 简介

ResizeD 算子（动态空间尺寸 Resize，兼容 PyTorch upsample 动态场景）的锚点算子目录，
当前提供 `ResizeDFusionPass` 图融合规则，将单节点 `ResizeD` 按插值模式替换为昇腾原生
resize 类算子，提升执行性能。

## 融合规则说明

### ResizeDFusionPass

将 GE 图中的单节点 `ResizeD`（mode 为 linear / cubic，regbase 平台）替换为如下目标算子：

| 条件 | 目标算子 | 结构 |
| ---- | -------- | ---- |
| linear（data_format=NCHW，x 为 4D [N,C,1,W]） | ResizeLinear | Squeeze(axis=2) → ResizeLinear → Unsqueeze(axes=2) |
| cubic（data_format=NCHW） | ResizeBicubicV2 | 单节点替换 |
| cubic（data_format=HWNC） | ResizeBicubicV2 | Transpose(perm=[2,3,0,1]) → ResizeBicubicV2 |

融合过程中的属性与输入转换：

- `sizes` attr → Const size 输入（int32，linear 1 元素 / cubic 2 元素）
- `coordinate_transformation_mode == "align_corners"` → 目标算子 `align_corners` bool 属性
- `scales` attr：linear 转为 `scale`（float）；cubic 保留 `scales`（listfloat）
- 删除 `roi` / `coordinate_transformation_mode` / `cubic_coeff_a` / `exclude_outside` /
  `extrapolation_value` / `mode` / `nearest_mode` / `data_format` 等源算子属性

### 过滤条件（不融合场景）

- 非 regbase 平台（原 pass `IsRegBase()`，即 NpuArch DAV_3510 / DAV_5102，新框架对应
  short soc version `Ascend950` / `MC62CM12A`）
- `mode` 属性不存在，或不属于 linear / cubic
- `data_format` 属性不存在；linear 时非 NCHW；cubic 时非 NCHW / HWNC
- x dtype 不属于 float16 / float32 / bfloat16
- 已知 shape 时 x 非 4D（linear 还要求 C/H/W 维非 0；cubic 要求 format 为 NCHW）
- `sizes` attr 不存在 / 长度不符（linear 1 / cubic 2）/ 元素非正
- y dtype 与 x dtype 不一致（cubic 还要求 y format 与 x format 一致）
- 已知 shape 时 y 非 4D
- `scales` attr 长度不符（linear 1 / cubic 2）
- x 为未知秩（`[-2]`）时跳过 shape 相关检查，仍可融合

## 目录结构

```text
resize_d/
├── README.md
├── CMakeLists.txt
├── op_graph/
│   ├── CMakeLists.txt
│   ├── resize_d_proto.h             # 锚点算子 ResizeD 原型定义
│   ├── resize_d_proto_extend.h      # 目标算子原型定义（ResizeLinear / ResizeBicubicV2）
│   └── fusion_pass/
│       ├── resize_d_fusion_pass.h
│       └── resize_d_fusion_pass.cpp # ResizeDFusionPass 实现
└── tests/ut/op_graph/
    ├── CMakeLists.txt
    └── test_resize_d_fusion_pass.cpp  # 融合规则 UT
```
