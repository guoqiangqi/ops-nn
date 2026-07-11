import torch
import torch_npu
import cann_ops_nn
import torchair

npu_backend = "npu"

class NetModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x, mxscale, dst_type=torch.float8_e4m3fn, src_type=torch_npu.float4_e2m1fn_x2):
        return torch.ops.cann_ops_nn.mx_to_block_mx_quant(x, mxscale, dst_type=dst_type, src_type=src_type)


def mx_to_block_mx_quant_test(x_type, dst_type, src_type):
    # generate inputs
    x = torch.randn((64, 32), dtype=torch.float32).to(dtype=x_type)
    # x[0][0] = 3
    x = x.npu()
    mxscale = torch.randn((64, 1, 2), dtype=torch.float32).to(dtype=torch.float8_e8m0fnu).npu()

    # run model
    model = NetModel()
    config = torchair.CompilerConfig()
    npu_backend = torchair.get_npu_backend(compiler_config=config)
    model = torch.compile(model, backend=npu_backend, dynamic=True, fullgraph=True)
    y, scale1, scale2 = model(x, mxscale, dst_type=dst_type, src_type=src_type)
    print("x:============", x.shape, x.cpu())
    print("mxscale:============", mxscale.shape, mxscale.cpu().view(torch.uint8))
    print("y:============", y.shape, y.cpu())
    print("scale1:============", scale1.shape, scale1.cpu().view(torch.uint8))
    print("scale2:============", scale2.shape, scale2.cpu().view(torch.uint8))

if __name__ == "__main__":
    # mx_to_block_mx_quant_test(torch.uint8, torch.float8_e4m3fn, torch_npu.float4_e2m1fn_x2)
    # mx_to_block_mx_quant_test(torch.uint8, torch.float8_e4m3fn, torch_npu.float4_e1m2fn_x2)
    # mx_to_block_mx_quant_test(torch.uint8, torch.float8_e5m2, torch_npu.float4_e2m1fn_x2)
    mx_to_block_mx_quant_test(torch.uint8, torch.float8_e5m2, torch_npu.float4_e1m2fn_x2)
    # mx_to_block_mx_quant_test(torch.uint8, 36, 40)
