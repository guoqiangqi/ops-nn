#!/bin/bash
# Torch 通路验证 - InplaceApplyKerasMomentum
# 跳过原因: 无原生 PyTorch 单算子 API + ACLNNTYPE=aclnn_exclude

echo "========================================"
echo "Torch 通路验证 - InplaceApplyKerasMomentum"
echo "========================================"
echo ""
echo "[SKIP] Torch 通路跳过，原因如下："
echo ""
echo "1. 无原生 PyTorch 单算子 API 对应"
echo "   InplaceApplyKerasMomentum 是 Keras Momentum SGD 优化器的参数更新算子，"
echo "   PyTorch 的 torch.optim.SGD(momentum=...) 是高层 optimizer 类，"
echo "   内部通过多个 element-wise 算子实现(buf = momentum*buf + grad; p.add_(buf, alpha=-lr))，"
echo "   并非单算子调用，无法直接映射到本算子。"
echo ""
echo "2. ACLNNTYPE=aclnn_exclude（算子仅支持 GE IR 图模式）"
echo "   算子定义中 ACLNNTYPE=aclnn_exclude，未生成 aclnn API，"
echo "   torch_npu 无法通过 aclnn 通路调用本算子。"
echo ""
echo "3. torch.optim.SGD 无法验证本算子调用通路"
echo "   即使在 NPU 上运行 torch.optim.SGD，PyTorch 也会拆解为标准 element-wise 算子，"
echo "   不会调用自定义的 InplaceApplyKerasMomentum 融合算子，无法达到通路验证目的。"
echo ""
echo "结论: Torch 通路不适用于本算子，GE IR 通路为唯一验证通路。"
echo "========================================"

exit 0
