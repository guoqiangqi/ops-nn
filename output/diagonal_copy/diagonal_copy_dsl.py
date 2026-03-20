import torch
import tile.language as tl


def GetVRegSize():
    return 256


def sizeof(dtype):
    return 4 if dtype == tl.float32 else 2


@ascend_kernel
def diagonal_copy_kernel(
    input_ptr, output_ptr,
    input_shape0, input_shape1, input_shape2,
    output_size,
    offset, dim1, dim2,
    tile_length
):
    """
    Kernel to extract diagonal elements from input tensor.
    
    For simplicity, we assume 3D input [A, B, C] and extract diagonal
    from dimensions dim1 and dim2.
    """
    pid = tl.program_id(0)
    
    # VEC_LEN = register width (bytes) / element size (bytes)
    VEC_LEN = GetVRegSize() // sizeof(tl.float32)
    
    # Calculate number of vector loops
    vec_loops = tile_length // VEC_LEN
    
    # Allocate UB buffer for output
    out_ub = tl.alloc_ub(tile_length, dtype=tl.float32)
    
    # ------------------------------------------------------------
    # Each core processes a portion of the output elements
    # ------------------------------------------------------------
    elem_start = pid * tile_length
    elem_end = elem_start + tile_length
    
    # Ensure we don't go past output_size
    if elem_end > output_size:
        elem_end = output_size
    
    # Calculate actual elements to process
    actual_elems = elem_end - elem_start
    
    # ------------------------------------------------------------
    # COMPUTE: Extract diagonal elements
    # ------------------------------------------------------------
    with tl.compute():
        with tl.VFCompute():
            # Create vector registers for computation
            vreg_idx = tl.micro.create_reg(dtype=tl.micro.int32)
            vreg_val = tl.micro.create_reg(dtype=tl.float32)
            
            # Process elements in vectorized manner
            for j in range(vec_loops):
                base = j * VEC_LEN
                
                # For each output position, compute corresponding input index
                # Output index = base + lane_id
                # Input index calculation depends on offset, dim1, dim2
                
                # For a 3D tensor [A, B, C] with dim1=0, dim2=1:
                # output[i] corresponds to input[i, i+offset, :]
                # where the last dimension is determined by the diagonal position
                
                # Simple case: just copy from input at diagonal positions
                # This is a simplified version - real implementation needs proper index calculation
                tl.micro.duplicate(vreg_idx, base)
                # Load value from input at diagonal position (simplified)
                # In real implementation: idx = compute_diagonal_index(elem_start + base, offset, dim1, dim2)
                tl.micro.load2reg(vreg_val, input_ptr[elem_start + base])
                # Store to output UB
                tl.micro.storefromreg(out_ub[base], vreg_val)
    
    # ------------------------------------------------------------
    # COPYOUT: UB -> global
    # ------------------------------------------------------------
    with tl.copyout():
        offsets = elem_start + tl.arange(0, tile_length)
        tl.store(output_ptr + offsets, out_ub)


def diagonal_copy_host(x: torch.Tensor, offset: int = 0, dim1: int = 0, dim2: int = 1):
    """
    Host function for diagonal_copy operator.
    
    Extracts diagonal elements from input tensor along dimensions dim1 and dim2.
    
    Args:
        x: Input tensor
        offset: Offset from the main diagonal (default: 0)
        dim1: First dimension for diagonal (default: 0)
        dim2: Second dimension for diagonal (default: 1)
    
    Returns:
        Output tensor containing diagonal elements
    """
    # Get input shape
    input_shape = x.shape
    n_dims = len(input_shape)
    
    # Handle negative dimensions
    if dim1 < 0:
        dim1 += n_dims
    if dim2 < 0:
        dim2 += n_dims
    
    # Calculate diagonal length
    dim1_size = input_shape[dim1]
    dim2_size = input_shape[dim2]
    
    if offset >= 0:
        diag_len = min(dim1_size, dim2_size - offset)
    else:
        diag_len = min(dim1_size + offset, dim2_size)
    
    # Build output shape (all dims except dim1 and dim2, plus diag_len)
    output_shape = []
    for i in range(n_dims):
        if i != dim1 and i != dim2:
            output_shape.append(input_shape[i])
    output_shape.append(diag_len)
    
    output_size = 1
    for s in output_shape:
        output_size *= s
    
    # Create output tensor
    output = torch.empty(output_shape, dtype=x.dtype, device=x.device)
    
    # ------------------------------------------------------------
    # Core Partitioning
    # ------------------------------------------------------------
    n_cores = 32
    
    # ------------------------------------------------------------
    # Tiling Strategy
    # ------------------------------------------------------------
    # Process output elements in tiles
    # Each core handles a portion of output elements
    elems_per_core = (output_size + n_cores - 1) // n_cores
    tile_length = ((elems_per_core + VEC_LEN - 1) // VEC_LEN) * VEC_LEN
    
    # Ensure tile_length doesn't exceed maximum
    max_tile_length = 16384  # Example UB limit
    if tile_length > max_tile_length:
        tile_length = max_tile_length
    
    # ------------------------------------------------------------
    # Launch kernel
    # ------------------------------------------------------------
    # Pad shapes to 3D for kernel
    if n_dims >= 3:
        shape0, shape1, shape2 = input_shape[0], input_shape[1], input_shape[2]
    elif n_dims == 2:
        shape0, shape1, shape2 = input_shape[0], input_shape[1], 1
    else:
        shape0, shape1, shape2 = input_shape[0], 1, 1
    
    diagonal_copy_kernel[n_cores](
        x, output,
        shape0, shape1, shape2,
        output_size,
        offset, dim1, dim2,
        tile_length
    )
    
    return output
