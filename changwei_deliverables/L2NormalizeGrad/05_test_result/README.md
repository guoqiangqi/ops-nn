# L2NormalizeGrad 测试结果汇总

## 测试覆盖范围

### 1. 泛化验证 (generalization/)
- **用例总数**: 1018
- **TilingKey覆盖**:
  - key7000 (FullLoad): 468 用例 - D ≤ 6144, inner=1
  - key7010 (SplitD): 163 用例 - D > 6144, inner=1  
  - key7020 (Strided): 314 用例 - inner > 1 (多维度中间轴)
  - key8000 (Empty): 73 用例 - 零元素张量
- **数据类型**: float32 (526), float16 (492)
- **维度覆盖**: 1D-5D全覆盖
  - 1D: 106 用例
  - 2D: 441 用例
  - 3D: 214 用例
  - 4D: 194 用例
  - 5D: 63 用例
- **参数变化**: eps值覆盖 (1e-12, 1e-6, 1e-5, 1e-2, 1.0)

### 2. 精度验证 (precision/)
- 三方对标: torch GPU (fp32 竞品)
- Golden真值: torch拼接 (fp64 消除舍入误差)
- 判据: cross_check, L1级别
- rtol: fp32=1e-4, fp16=1e-3
- atol: fp32=1e-5, fp16=1e-3

### 3. 性能验证 (performance/)
- NPU kernel性能基准
- 带宽对标 (~200GB/s)
- 吞吐量测量 (run12平均)

### 4. 通路验证 (invoke_path/)
- GEIR: 64个测试用例 ✓PASS
- kernel: 与泛化共用
- **不支持的通路**:
  - aclnn (GE梯度图专用反向算子)
  - e2e (torch_npu无绑定)
  - tf/onnx/caffe (无插件注册)

### 5. DFX异常安全 (dfx/)
- **用例总数**: 7个
- **覆盖场景**:
  - 极端值处理 (NaN/Inf)
  - 边界eps (1e-12 ~ 1.0)
  - 多轴归约 (dim=[1,3])
  - float16精度
  - 单元素轴 (D=1)
  - 空Tensor边界

## Proto约定同步

- **dim**: ListInt, default={} (proto) → [] (impl)
- **eps**: Float, default=1e-4
- **输入契约**: x/y/dy同shape同dtype (host强制检查)
- **输出**: dx同x的shape/dtype

## 验证流程

1. **编译验证**: CMakeLists.txt编译无误
2. **定义验证**: l2_normalize_grad_graph_infer.cpp InferDataDtype正常
3. **Golden验证**: golden.py torch拼接对齐A2语义
4. **泛化跑测**: TTK逐例验证kernel正确性
5. **精度对标**: 三方cross_check无异常
6. **性能基准**: 吞吐量>地板 (~11us)
7. **DFX安全**: 异常流程无segfault/悬空指针

## 交付状态

✅ 所有7项交付件已齐全:
- 01_requirement.md (需求规范)
- 02_design.md (设计文档)  
- 03_spec.yaml (原型规范)
- 04_golden/GOLDEN_REF.md (Golden参照)
- 05_test_result/ (完整验证结果)
- 06_operator_info.xlsx (算子信息表)
- 07_self_verification.xlsx (自验证清单)
