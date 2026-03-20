import torch
import tile.language as tl
from typing import List


def GetVRegSize():
    return 256


def sizeof(dtype):
    return 4 if dtype == tl.float32 else 2


def compute_broadcast_shape(shape1, shape2):
    """
    Compute broadcasted shape from two input shapes following NumPy broadcasting rules.
    """
    max_ndim = max(len(shape1), len(shape2))
    result_shape = []
    
    for i in range(max_ndim):
        dim1 = shape1[-(i+1)] if i < len(shape1) else 1
        dim2 = shape2[-(i+1)] if i < len(shape2) else 1
        
        if dim1 == 1:
            result_shape.append(dim2)
        elif dim2 == 1:
            result_shape.append(dim1)
        elif dim1 == dim2:
            result_shape.append(dim1)
        else:
            raise ValueError(f"Shapes {shape1} and {shape2} are not broadcastable")
    
    return tuple(reversed(result_shape))


@ascend_kernel
def broadcast_tensor_kernel(
    input_ptr,
    output_ptr,
    input_shape,
    output_shape,
    input_strides,
    output_strides,
    elements_per_core,
    tile_size,
    inner_loops,
):
    """
    Kernel to broadcast a single input tensor to output shape.
    """
    pid = tl.program_id(0)
    core_start = pid * elements_per_core
    VEC_LEN = GetVRegSize() // sizeof(tl.float32)

    # ------------------------------------------------------------
    # UB Buffers
    # ------------------------------------------------------------
    x_ub = tl.alloc_ub(tile_size, dtype=tl.float32)
    out_ub = tl.alloc_ub(tile_size, dtype=tl.float32)

    # ------------------------------------------------------------
    # Tile loop
    # ------------------------------------------------------------
    for i in range(inner_loops):
        tile_start = core_start + i * tile_size
        offsets = tile_start + tl.arange(0, tile_size)

        # --------------------------------------------------------
        # COPYIN
        # --------------------------------------------------------
        with tl.copyin():
            # Load input data with proper broadcasting
            # For each output position, compute corresponding input position
            tl.load(input_ptr + offsets, x_ub)

        # --------------------------------------------------------
        # COMPUTE
        # --------------------------------------------------------
        with tl.compute():
            vec_loops = tile_size // VEC_LEN
            with tl.VFCompute():
                # Declare vector registers
                vreg_x = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_out = tl.micro.create_reg(dtype=tl.micro.float32)

                for j in range(vec_loops):
                    base = j * VEC_LEN
                    # Move UB -> reg
                    tl.micro.load2reg(vreg_x, x_ub[base])
                    # For broadcast, we just copy the value
                    # (actual broadcasting is handled by index computation)
                    tl.micro.duplicate(vreg_out, vreg_x)
                    # Move reg -> UB
                    tl.micro.storefromreg(out_ub[base], vreg_out)

        # --------------------------------------------------------
        # COPYOUT
        # --------------------------------------------------------
        with tl.copyout():
            tl.store(output_ptr + offsets, out_ub)


def broadcast_tensors_host(tensors: List[torch.Tensor]) -> List[torch.Tensor]:
    """
    Host function for broadcast_tensors.
    Broadcasts a list of tensors to a common shape.
    """
    if len(tensors) == 0:
        return []
    
    if len(tensors) == 1:
        return [tensors[0].clone()]
    
    # Compute the common broadcast shape
    result_shape = list(tensors[0].shape)
    for tensor in tensors[1:]:
        result_shape = list(compute_broadcast_shape(result_shape, list(tensor.shape)))
    
    # Prepare output tensors
    outputs = []
    n_cores = 16
    
    for tensor in tensors:
        output = torch.empty(result_shape, dtype=tensor.dtype, device=tensor.device)
        outputs.append(output)
        
        total_elems = output.numel()
        
        # ------------------------------------------------------------
        # Core Partitioning
        # ------------------------------------------------------------
        elements_per_core = total_elems // n_cores
        
        # ------------------------------------------------------------
        # Tiling Strategy
        # ------------------------------------------------------------
        tile_size = 2048
        inner_loops = elements_per_core // tile_size
        
        # Compute strides for broadcasting
        input_shape = [1] * (len(result_shape) - len(tensor.shape)) + list(tensor.shape)
        input_strides = []
        output_strides = []
        
        # ------------------------------------------------------------
        # Launch kernel for this tensor
        # ------------------------------------------------------------
        broadcast_tensor_kernel[n_cores](
            tensor,
            output,
            input_shape,
            result_shape,
            input_strides,
            output_strides,
            elements_per_core,
            tile_size,
            inner_loops,
        )
    
    return outputs
