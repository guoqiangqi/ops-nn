import torch
import numpy as np
from ml_dtypes import bfloat16

def SoftplusBackward(gradOutput, input_x, beta, threshold):
    BFLOAT16_FLAG = False
    if input_x.dtype.name == 'bfloat16':
        BFLOAT16_FLAG = True
        input_x = torch.from_numpy(input_x.astype(np.float32)).bfloat16()
        gradOutput = torch.from_numpy(gradOutput.astype(np.float32)).bfloat16()
    else: 
        input_x = torch.from_numpy(input_x)
        gradOutput = torch.from_numpy(gradOutput)
    input_x.requires_grad = True
    
    # 使用指定beta的Softplus
    softplus = torch.nn.Softplus(beta=beta, threshold=threshold)
    y_softplus = softplus(input_x)
    
    # 计算梯度
    y_softplus.backward(gradOutput, retain_graph=True)

    if BFLOAT16_FLAG:
        x_grad = input_x.grad.to(torch.float32).numpy().astype(bfloat16)
    else:
        x_grad = input_x.grad.numpy()
    
    return [x_grad]