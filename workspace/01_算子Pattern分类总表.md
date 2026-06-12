# 算子 Pattern 分类总表

> 基于 AscendC SIMT 现有 4 个 Pattern（Broadcast/Reduce/Scan/Sort）+ 新增 5 个 Pattern，对 150 个算子进行分类。

## 一、统计汇总

| Pattern | 算子数 | 状态 |
|---------|--------|------|
| Broadcast（逐元素/坐标映射） | 22 | 现有 |
| Reduce（归约） | 11 | 现有 |
| Scan（前缀累积） | 5 | 现有 |
| Sort（比较/重排） | 0 | 现有（本批无对应算子） |
| Scatter（索引写入） | 13 | **新增** |
| Variable-Length（变长迭代） | 12 | **新增** |
| Sequential Recurrence（时序递归） | 16 | **新增** |
| Sliding Window（滑动窗口） | 8 | **新增** |
| Sparse Indexed Update（稀疏更新） | 15 | **新增** |
| Interpolation/Resample（插值重采样，含 ROI） | 28 | 基于 Broadcast 基础设施可实现 |
| MoE Dispatch（专家路由） | 7 | Variable-Length 子类 |
| 无固定 Pattern（按基础设施自行设计） | ~13 | — |
| **合计** | **~150** | |

---

## 二、Broadcast 类（逐元素/坐标映射）— 22 个

| 算子 | 分类理由 |
|------|---------|
| CheckValid | 逐元素有效性判断 |
| Threshold | 逐元素阈值比较 |
| ThresholdV2D | 同上 |
| StrideAdd | 逐元素加（带 stride） |
| Trilu | 逐元素三角位置判断 |
| FillDiagonalV2 | 逐元素对角位置填充 |
| DiagPartD | 逐元素对角提取 |
| Bias | 逐元素加偏置 |
| ToAbsoluteBBox | 逐 box 坐标变换 |
| MseLossGradV2 | 逐元素 MSE 梯度 |
| InplaceAddD | 逐元素原地加 |
| InplaceSubD | 逐元素原地减 |
| AscendAntiQuant | 逐元素反量化 |
| AscendRequant | 逐元素重量化 |
| AscendWeightQuant | 逐元素权重量化 |
| DataCompare | 逐元素比较 |
| DIoUGrad | 逐 box IoU 梯度 |
| GIoUGrad | 逐 box IoU 梯度 |
| ModulateGrad | 逐元素调制梯度 |
| SliceLastDim | 坐标映射（连续子区域提取） |
| SliceWithAxes | 坐标映射（多轴 slice） |
| TileWithAxis | 坐标映射（周期重复） |
| BlendFaceBgPartOne | 逐元素混合计算 |
| BlendFaceBgPartTwo | 逐元素混合计算 |

---

## 三、Reduce 类（归约）— 11 个

| 算子 | 分类理由 |
|------|---------|
| ArgMaxGradD | argmax 归约的反向 |
| CosineSimilarity | 沿 feature 维内积 + 归一化（含 reduce） |
| L2Normalize | 沿指定维求范数（reduce）+ 归一化 |
| L2NormalizeGrad | L2Normalize 反向 |
| MVN | Mean-Variance Normalization（reduce 求均值方差） |
| MVNV2 | 同上 V2 |
| NormalizeScale | 归一化 + 缩放（含 reduce） |
| NormalizeSum | 求和归一化 |
| DenseBincount | 按值计数归约 |
| AvgPool1DD | 1D 空间窗口均值归约 |
| AvgPoolUpdate | 池化更新（归约） |
| Trace | 对角元素求和（reduce） |
| SparseSegmentSumGrad | segment sum 梯度 |

---

## 四、Scan 类（前缀累积）— 5 个

| 算子 | 分类理由 |
|------|---------|
| CumprodD | 累积乘 |
| CumsumCube | cumsum 变体 |
| CumsumD | 累积和 |
| Segsum | 分段前缀和 |
| ExpSegsumGrad | 分段 exp-sum 梯度 |

---

## 五、Scatter 类（索引写入 + 冲突处理）— 13 个

| 算子 | 分类理由 |
|------|---------|
| ScatterMaxWithArgmax | scatter max + 返回 argmax 索引 |
| ScatterNdSub | 多维 scatter 减法 |
| ScatterNonAliasingAdd | 无别名 scatter 加 |
| InplaceScatterAdd | 原地 scatter 加 |
| InplaceUpdate | 按索引原地更新 |
| InplaceUpdateD | 同上（D 变体） |
| IndexByTensor | tensor 索引取值 |
| ReadSelect | 按索引读 |
| WriteSelect | 按索引写 |
| DynamicQuantUpdateScatter | 动态量化 scatter 更新 |
| DynamicQuantUpdateScatterV2 | 同上 V2 |
| StridedSliceAssignV2 | stride slice 赋值（scatter 写入） |
| Mask2Argmax | 按 mask 索引映射 |

---

## 六、Variable-Length 类（变长迭代 + 检测后处理）— 12 个

| 算子 | 分类理由 |
|------|---------|
| StackBallQuery | 每查询点邻居数 data-dependent |
| StackGroupPoints | 按变长邻居列表 gather |
| Iou3D | 3D box 交集计算（变长顶点） |
| RaggedBinCount | Ragged tensor 计数（变长行） |
| SparseBincount | 输出大小取决于 max value |
| SearchN | 搜索 Top-N（变长匹配） |
| Yolo | YOLO decode + 变长过滤 |
| YoloPreDetection | 预检测变长过滤 |
| YoloV2DetectionOutputD | YOLOv2 后处理（NMS 变长输出） |
| YoloV3DetectionOutputV2D | YOLOv3 后处理 |
| YoloV5DetectionOutputD | YOLOv5 后处理 |
| YoloxBoundingBoxDecode | YOLOX 解码 + 变长输出 |

---

## 七、Sequential Recurrence 类（时序递归）— 16 个

| 算子 | 分类理由 |
|------|---------|
| DynamicAUGRU | 注意力 GRU 前向（h[t]=f(h[t-1],x[t])） |
| DynamicGRU | GRU 前向 |
| DynamicGRUCellGrad | GRU 单步反向 |
| DynamicGRUV2 | GRU V2 前向 |
| DynamicGRUV2Grad | GRU V2 反向 |
| DynamicGRUV2Hidden | GRU V2 隐状态计算 |
| DynamicLSTMGradCell | LSTM 反向 |
| DynamicRNN | RNN 前向 |
| DynamicRNNGrad | RNN 反向 |
| DynamicRNNV2 | RNN V2 前向 |
| DynamicRNNV2Grad | RNN V2 反向 |
| DynamicRNNV3 | RNN V3 前向 |
| LRU | Linear Recurrent Unit |
| CTCLossV3 | CTC 前向 DP（时序依赖） |
| CTCLossV3Grad | CTC 反向 |
| AddLora | LoRA 含两次 MatVec（Reduce 实现） |

---

## 八、Sliding Window 类（滑动窗口/形态学）— 8 个

| 算子 | 分类理由 |
|------|---------|
| Dilation2D | 形态学膨胀（窗口内 max + filter） |
| Dilation2DBackpropFilter | 膨胀反向（对 filter） |
| Dilation2DBackpropInput | 膨胀反向（对 input） |
| ExtractImagePatches | 滑窗提取 patch（im2col） |
| MaxPoolExt2 | 扩展 max pooling |
| MaxPoolGradGradWithArgmax | max pool 二阶梯度 |
| MaxPoolV3Grad | max pool V3 反向 |
| Pooling | 通用 pooling（多模式） |

---

## 九、Sparse Indexed Update 类（稀疏优化器更新）— 15 个

| 算子 | 分类理由 |
|------|---------|
| SparseApplyAdadelta | Adadelta 稀疏更新 |
| SparseApplyAdadeltaD | 同上 D 变体 |
| SparseApplyAdagradD | Adagrad 稀疏更新 |
| SparseApplyAdagradV2 | Adagrad V2 稀疏更新 |
| SparseApplyAdagradV2D | 同上 D 变体 |
| SparseApplyFtrl | FTRL 稀疏更新 |
| SparseApplyFtrlD | 同上 D 变体 |
| SparseApplyFtrlV2 | FTRL V2 稀疏更新 |
| SparseApplyFtrlV2D | 同上 D 变体 |
| SparseApplyProximalAdagrad | ProximalAdagrad 稀疏更新 |
| SparseApplyProximalAdagradD | 同上 D 变体 |
| SparseApplyRMSProp | RMSProp 稀疏更新 |
| SparseApplyRMSPropD | 同上 D 变体 |
| LarsV2Update | LARS 优化器更新（类似模式） |
| SparseReshape | 稀疏索引重组 |

---

## 十、Interpolation/Resample 类（基于 Broadcast 基础设施可实现）— 28 个

| 算子 | 分类理由 |
|------|---------|
| Resize | 通用 resize |
| ResizeGradD | resize 反向 |
| Upsample | 上采样 |
| UpsampleBicubic2d | 双三次上采样 |
| UpsampleBicubic2dGrad | 双三次反向 |
| UpsampleBilinear2dGrad | 双线性反向 |
| UpsampleLinear1d | 1D 线性上采样 |
| UpsampleNearest2dGrad | 最近邻反向 |
| GridSampler2D | 2D 网格采样 |
| GridUnnormal | 网格反归一化 |
| ExtractGlimpseV2 | 区域抽取 + 插值 |
| ImageProjectiveTransform | 投影变换 |
| IMGWarpResize | 图像 warp resize |
| ThreeInterpolate | 3 点加权插值 |
| ThreeInterpolateBackward | 3 点插值反向 |
| ROIAlign | ROI 双线性采样 + 均值池化 |
| ROIAlignGrad | ROIAlign 反向 |
| RoiAlignRotated | 旋转 ROI 对齐 |
| RoiAlignRotatedGrad | 旋转 ROI 反向 |
| ROIPooling | ROI max 池化 |
| RoiExtractor | 多尺度 ROI 提取 |
| PSROIPooling | Position-Sensitive ROI 池化 |
| PSROIPoolingGradV2D | PS ROI 反向 |
| PSROIPoolingV2 | PS ROI V2 |
| DeformableRoiPool | 可变形 ROI 池化 |
| DeformableRoiPoolGrad | 可变形 ROI 反向 |
| SppPooling | 空间金字塔池化 |
| Crop / CropAndResizeD | 裁剪 + resize |

---

## 十一、MoE Dispatch 类（Variable-Length 子类）— 7 个

| 算子 | 分类理由 |
|------|---------|
| MoeTokenPermute | token 置换到 expert |
| MoeTokenPermuteGrad | 置换反向 |
| MoeTokenUnpermute | token 逆置换 |
| MoeTokenUnpermuteGrad | 逆置换反向 |
| MoeTutelCombineGates | gate 权重合并 |
| MoeTutelCombineX | expert 输出合并 |
| MoeTutelDispatch | token 分发 |

---

## 十二、无固定 Pattern（按基础设施自行设计）— ~13 个

| 算子 | 最近的 Pattern | 说明 |
|------|---------------|------|
| AnchorResponseFlags | Broadcast | 检测辅助 flag 生成 |
| AtomicAddrClean | 特殊 | 内存管理（非计算算子） |
| DynamicAtomicAddrClean | 特殊 | 同上 |
| CircularPad / CircularPadGrad | Broadcast | 循环填充（坐标映射） |
| SpaceToBatchD / SpaceToBatchNDD | Broadcast | 空间 → batch 重排 |
| RGB2YUV422 / YUV4442YUV422 | Broadcast | 像素格式转换 |
| TabulateFusion / TabulateFusionGrad | Interpolation | 查表 + 插值 |
| RotatedFeatureAlign / Grad | Interpolation | 旋转特征对齐 |
| Sinkhorn | Reduce + 迭代 | 迭代行列归一化 |
| MaskedSoftmaxWithRelPosBias | Reduce + Broadcast | 带 mask 和位置偏置的 softmax |
