import torch
import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests
import custom_ops_lib
import torchaudio
torch.npu.config.allow_internal_format = False
import numpy as np
import sys  

case_data = {
    'case1': {
        'logits':torch.rand(2, 1, 2, 2, dtype=torch.float16).requires_grad_(True),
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
        'reduction':"mean",
        'fused_log_softmax':True,
        'requires_grad':True
    }
}



def verify_result(real_result, golden):
    if golden.dtype == torch.float32:
        loss = 1e-4  # 容忍偏差，一般fp32要求绝对误差和相对误差均不超过万分之一
    else:
        loss = 1e-3  # 容忍偏差，一般fp16要求绝对误差和相对误差均不超过千分之一
    minimum = 10e-10
    print(real_result)
    print(golden)
    a = real_result - golden  # 计算运算结果和预期结果偏差
    rtol_diff = torch.abs(a)   # 计算运算结果和预期结果偏差绝对值
    golden = torch.where(golden == 0, minimum, golden) # 替换0值为10e-10，防止除零错误
    atol_diff = torch.abs(torch.div(a, golden))  # 计算运算结果和预期结果偏差相对误差
    error_result = (rtol_diff > loss) & (atol_diff > loss)  # 计算运算结果和预期结果偏差是否同时超出误差范围
    err_num = torch.sum(error_result == True) # 相对偏差和绝对偏差均超出预期的元素个数
    print(err_num)
    if real_result.numel() * loss < err_num:  # 误差超出预期时返回打印错误，返回对比失败
            print("[ERROR] result error")
            return False
    print("test pass")
    return True
    
class TestCustomOP(TestCase):
    def test_custom_op_case(self,num):
        print(num)
        caseName='case'+str(num) 
        logits = case_data[caseName]["logits"]
        targets = case_data[caseName]["targets"]
        logit_lengths = case_data[caseName]["logit_lengths"]
        target_lengths = case_data[caseName]["target_lengths"]
        blank = case_data[caseName]["blank"]
        clamp = case_data[caseName]["clamp"]
        reduction = case_data[caseName]["reduction"]
        fused_log_softmax = case_data[caseName]["fused_log_softmax"]
        requires_grad = case_data[caseName]["requires_grad"]
        # ll = torch.tensor(logits.log_softmax(-1)).requires_grad_(True)
        output = torchaudio.functional.rnnt_loss(logits=logits, 
                                                 targets=targets, 
                                                 logit_lengths=logit_lengths, 
                                                 target_lengths=target_lengths,
                                                 blank=blank,
                                                 clamp=clamp,
                                                 reduction=reduction,
                                                 fused_log_softmax=fused_log_softmax)
        output_npu_all= custom_ops_lib.custom_op(logits.npu(),
                                                 targets.npu(),
                                                 logit_lengths.npu(),
                                                 target_lengths.npu(),
                                                 blank,
                                                 clamp,
                                                 reduction,
                                                 fused_log_softmax,
                                                 requires_grad)
        # 对比结果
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



if __name__ == "__main__":
    TestCustomOP().test_custom_op_case(sys.argv[1])
    
