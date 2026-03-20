import torch
import tile.language as tl


@ascend_kernel
def sym_stride_kernel(
    input_ptr,
    output_ptr,
    dim,
    input_shape_0,
    input_shape_1,
    input_shape_2,
    input_shape_3,
    input_stride_0,
    input_stride_1,
    input_stride_2,
    input_stride_3,
):
    """
    Kernel to compute the symbolic stride at a specified dimension.
    The stride value is extracted from the tensor's stride metadata.
    """
    # Get the stride value at the specified dimension
    # Stride values are passed as separate parameters based on dim
    stride_val = 0
    if dim == 0:
        stride_val = input_stride_0
    elif dim == 1:
        stride_val = input_stride_1
    elif dim == 2:
        stride_val = input_stride_2
    else:
        stride_val = input_stride_3
    
    # Allocate UB for output (single int64 value)
    out_ub = tl.alloc_ub(1, dtype=tl.int64)
    
    with tl.copyin():
        # Use duplicate to set the scalar value in UB
        tl.duplicate(out_ub, stride_val, count=1)
    
    with tl.compute():
        # VFCompute for scalar output
        with tl.VFCompute():
            vreg_out = tl.micro.create_reg(dtype=tl.micro.int64)
            tl.micro.load2reg(vreg_out, out_ub[0])
            tl.micro.storefromreg(out_ub[0], vreg_out)
    
    with tl.copyout():
        # Store single value to output
        tl.store(output_ptr, out_ub)


def sym_stride_host(x: torch.Tensor, dim: int):
    """
    Host function to launch sym_stride kernel.
    Returns the stride at the specified dimension.
    """
    # Get tensor shape and stride information
    shape = x.shape
    strides = x.stride()
    
    # Handle negative dimensions
    if dim < 0:
        dim += len(shape)
    
    # Pad shape and stride to 4 dimensions for simplicity
    shape_0 = shape[0] if len(shape) > 0 else 1
    shape_1 = shape[1] if len(shape) > 1 else 1
    shape_2 = shape[2] if len(shape) > 2 else 1
    shape_3 = shape[3] if len(shape) > 3 else 1
    
    stride_0 = strides[0] if len(strides) > 0 else 1
    stride_1 = strides[1] if len(strides) > 1 else 1
    stride_2 = strides[2] if len(strides) > 2 else 1
    stride_3 = strides[3] if len(strides) > 3 else 1
    
    # Create output tensor (scalar int64)
    output = torch.empty(1, dtype=torch.int64, device=x.device)
    
    # Launch kernel with 1 core (scalar output)
    n_cores = 1
    
    sym_stride_kernel[n_cores](
        x,
        output,
        dim,
        shape_0,
        shape_1,
        shape_2,
        shape_3,
        stride_0,
        stride_1,
        stride_2,
        stride_3,
    )
    
    return output
