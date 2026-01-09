import torch
import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests
import custom_ops_lib
import torchaudio
torch.npu.config.allow_internal_format = False
import numpy as np
import sys  

torch.manual_seed(42)
# 核心改造：扩展至10组测试数据，保持原有字典样式，参数严格对齐C++侧

case_data = {
    'case1': {
        'logits':torch.randn(2, 1, 2, 2, dtype=torch.float16).requires_grad_(True),
        'targets':torch.tensor([[1], [1]], dtype=torch.int32),
        'logit_lengths':torch.tensor([1, 1], dtype=torch.int32),
        'target_lengths':torch.tensor([1, 1], dtype=torch.int32),
        'blank':0,
        'clamp':-1.0,
        'reduction':"sum",
        'fused_log_softmax':True,
        'requires_grad':True
    },
    'case2': {
        'logits':torch.rand(2, 200, 501, 32, dtype=torch.float32).requires_grad_(True),
        'targets':torch.randint(low=1, high=32, size=(2, 500), dtype=torch.int32),
        'logit_lengths':torch.tensor([200, 200], dtype=torch.int32),
        'target_lengths':torch.tensor([500, 500], dtype=torch.int32),
        'blank':0,
        'clamp':-1.0,
        # 'reduction':"mean",
        'reduction':"none",
        'fused_log_softmax':True,
        'requires_grad':True
    },
    'case3': {
        'logits':torch.rand(2, 200, 501, 33, dtype=torch.float32).requires_grad_(True),
        'targets':torch.randint(low=1, high=33, size=(2, 500), dtype=torch.int32),
        'logit_lengths':torch.tensor([200, 200], dtype=torch.int32),
        'target_lengths':torch.tensor([500, 500], dtype=torch.int32),
        'blank':0,
        'clamp':-1.0,
        'reduction':"mean",
        'fused_log_softmax':False,
        'requires_grad':True
    },
    'case4': {
        'logits':torch.rand(2, 200, 501, 333, dtype=torch.float32).requires_grad_(True),
        'targets':torch.randint(low=1, high=333, size=(2, 500), dtype=torch.int32),
        'logit_lengths':torch.tensor([200, 80], dtype=torch.int32),
        'target_lengths':torch.tensor([321, 500], dtype=torch.int32),
        'blank':0,
        'clamp':-1.0,
        'reduction':"none",
        'fused_log_softmax':False,
        'requires_grad':True
    },
    'case5': {
        'logits':torch.rand(4, 124, 233, 1321, dtype=torch.float16).requires_grad_(True),
        'targets':torch.randint(low=1, high=1321, size=(4, 232), dtype=torch.int32),
        'logit_lengths':torch.tensor([83, 124, 14, 57], dtype=torch.int32),
        'target_lengths':torch.tensor([101, 232, 131, 76], dtype=torch.int32),
        'blank':0,
        'clamp':1e-6,
        'reduction':"none",
        'fused_log_softmax':False,
        'requires_grad':True
    },
    'case6': {
        'logits':torch.rand(2, 200, 501, 32, dtype=torch.float32).requires_grad_(True),
        'targets':torch.randint(low=1, high=32, size=(2, 500), dtype=torch.int32),
        'logit_lengths':torch.tensor([200, 200], dtype=torch.int32),
        'target_lengths':torch.tensor([500, 500], dtype=torch.int32),
        'blank':0,
        'clamp':-1.0,
        'reduction':"mean",
        'fused_log_softmax':True,
        'requires_grad':True
    },
    # ========== 新增case7~case10，覆盖更多场景 ==========
    'case7': {
        'logits':torch.rand(8, 50, 101, 64, dtype=torch.float16).requires_grad_(True),
        'targets':torch.randint(low=1, high=64, size=(8, 100), dtype=torch.int32),
        'logit_lengths':torch.tensor([50, 42, 38, 50, 29, 45, 18, 50], dtype=torch.int32),
        'target_lengths':torch.tensor([100, 89, 76, 100, 55, 92, 41, 100], dtype=torch.int32),
        'blank':0,
        'clamp':1e-5,
        'reduction':"sum",
        'fused_log_softmax':True,
        'requires_grad':True
    },
    'case8': {
        'logits':torch.rand(4, 300, 201, 512, dtype=torch.float32).requires_grad_(True),
        'targets':torch.randint(low=1, high=512, size=(4, 200), dtype=torch.int32),
        'logit_lengths':torch.tensor([300, 256, 189, 222], dtype=torch.int32),
        'target_lengths':torch.tensor([200, 178, 156, 190], dtype=torch.int32),
        'blank':0,
        'clamp':1e-4,
        'reduction':"none",
        'fused_log_softmax':False,
        'requires_grad':True
    },
    'case9': {
        'logits':torch.rand(1, 10, 6, 10, dtype=torch.float16).requires_grad_(True),
        'targets':torch.tensor([[1,2,3,4,5]], dtype=torch.int32),
        'logit_lengths':torch.tensor([10], dtype=torch.int32),
        'target_lengths':torch.tensor([5], dtype=torch.int32),
        'blank':0,
        'clamp':-1.0,
        'reduction':"mean",
        'fused_log_softmax':True,
        'requires_grad':True
    },
    'case10': {
        'logits':torch.rand(6, 150, 301, 256, dtype=torch.float32).requires_grad_(True),
        'targets':torch.randint(low=1, high=256, size=(6, 300), dtype=torch.int32),
        'logit_lengths':torch.tensor([150, 120, 90, 150, 80, 110], dtype=torch.int32),
        'target_lengths':torch.tensor([300, 250, 200, 300, 180, 220], dtype=torch.int32),
        'blank':0,
        'clamp':1e-6,
        'reduction':"sum",
        'fused_log_softmax':True,
        'requires_grad':True
    }
}
UNIFIED_10_CASES = [
    # ========== 原版4组（完全保留，保证兼容）==========
    # (1, 1, 2, 424,torch.float32),      # case1：小批次+小词汇表
    (4, 10, 10, 424,torch.float32),      # case1：小批次+小词汇表
    (2, 30, 45, 1277 ,torch.float16),     # case2：小批次+超大词汇表
    (2, 85, 103, 699,torch.float32),     # case3：大批次+小词汇表
    (10, 10, 10, 1802,torch.float16),    # case4：大批次+超大词汇表
    # ========== 新增6组（补齐至10组，覆盖全场景）==========
    (2, 137, 87, 3033,torch.float32),       # case5：中等批次+中等时序+小词汇表
    (2, 122, 87, 2033,torch.float16),       # case6：大批次+中等时序+中词汇表
    (4, 321, 296, 1024,torch.float32),     # case7：超大批次+短时序+通用词汇表
    (16, 20, 30, 4096,torch.float16),    # case8：小批次+长时序+大词汇表
    (8, 39, 47, 2191,torch.float32),     # case9：小批次+超长时序+超大词汇表
    (3, 100, 80, 279 ,torch.float32)     # case10：中等批次+通用时序+超大规模词汇表
]
def verify_result(real_result, golden):
    # 根据数据类型设置误差阈值（与原逻辑一致）
    if golden.dtype == torch.float32:
        rtol = 1e-4  # fp32相对误差阈值
        atol = 1e-4  # fp32绝对误差阈值
    else:
        rtol = 1e-3  # fp16相对误差阈值
        atol = 1e-3  # fp16绝对误差阈值

    minimum = 10e-10
    golden = torch.where(golden == 0, minimum, golden)
    real_result = torch.where(real_result == 0, minimum, real_result)

    abs_diff = torch.abs(real_result - golden)
    rel_diff = abs_diff / torch.max(torch.abs(real_result), torch.abs(golden))
    is_close = (abs_diff <= atol) | (rel_diff <= rtol)
    # 补充NaN判断（与equal_nan=True保持一致）
    both_nan = torch.isnan(real_result) & torch.isnan(golden)
    is_close = is_close | both_nan
    err_num = torch.sum(~is_close).item()  # 取反统计不满足的数量

    # 与原逻辑相同的误差数量判断
    if real_result.numel() * rtol < err_num:
        print(f"[ERROR] result error")
        return False
    print("test pass")
    return True


# 保留原有测试类，仅修正C++扩展调用名，参数顺序严格对齐
class TestCustomOP(TestCase):
    def test_custom_op_case(self,num):
        print(num)
        caseName='case'+str(num) 
        B,T,U,V,D = UNIFIED_10_CASES[i-1]
        logits = torch.rand(B, T, U, V, dtype=D, requires_grad=True)
        targets = torch.randint(1, V, (B, U - 1), dtype=torch.int32)
        logit_lengths = torch.randint(low=T//2, high=T, size=(B,), dtype=torch.int32)
        target_lengths = torch.randint(low=(U-1)//2, high=U-1, size=(B,), dtype=torch.int32)
        logit_lengths[B-1] = T
        target_lengths[B-1] = U - 1
        
        blank = case_data[caseName]["blank"]
        clamp = case_data[caseName]["clamp"]
        reduction = case_data[caseName]["reduction"]
        fused_log_softmax = case_data[caseName]["fused_log_softmax"]
        requires_grad = case_data[caseName]["requires_grad"]
        if fused_log_softmax == False:
            logits = logits.log_softmax(-1).clone().detach().requires_grad_(True)
        
        # torchaudio golden结果计算，不变
        output = torchaudio.functional.rnnt_loss(logits=logits, 
                                                 targets=targets, 
                                                 logit_lengths=logit_lengths, 
                                                 target_lengths=target_lengths,
                                                 blank=blank,
                                                 clamp=clamp,
                                                 reduction=reduction,
                                                 fused_log_softmax=fused_log_softmax)
        # 核心修正：调用名改为rnnt_loss，参数顺序与C++ Pybind完全一致
        output_npu_all= custom_ops_lib.custom_op(logits.npu(),
                                                 targets.npu(),
                                                 logit_lengths.npu(),
                                                 target_lengths.npu(),
                                                 blank,
                                                 clamp,
                                                 reduction,
                                                 fused_log_softmax,
                                                 requires_grad)
        # 比对loss和梯度，不变
        loss = output_npu_all[0]
        grad = output_npu_all[1]
        if verify_result(loss.cpu(), output):
            print(f"{caseName} verify loss result pass!")
        else:
            print(f"{caseName} verify loss result failed!")
        output.sum().backward()
        if verify_result(grad.cpu(), logits.grad):
            print(f"{caseName} verify grad result pass!")
        else:
            print(f"{caseName} verify grad result failed!")

# 保留原有命令行传参方式，支持1~10
if __name__ == "__main__":
    # for i in range(1,11):
    i = 1
    print(f"\n===== 第 {i}/10 组 =====")
    TestCustomOP().test_custom_op_case(i)