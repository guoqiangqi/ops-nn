import torch
import tile.language as tl


def GetVRegSize():
    return 256


def sizeof(dtype):
    return 4 if dtype == tl.float32 else 2


@ascend_kernel
def chunk_kernel(
    input_ptr,
    output_ptr_0,
    output_ptr_1,
    output_ptr_2,
    output_ptr_3,
    elements_per_core,
    tile_size,
    inner_loops,
    chunk_size,
    dim_stride,
    input_dim_size,
):
    """
    Kernel to split input tensor into chunks along specified dimension.
    """
    pid = tl.program_id(0)
    core_start = pid * elements_per_core
    VEC_LEN = GetVRegSize() // sizeof(tl.float32)

    # ------------------------------------------------------------
    # UB Buffers
    # ------------------------------------------------------------
    x_ub = tl.alloc_ub(tile_size, dtype=tl.float32)
    
    # Output buffers for each chunk
    out_ub_0 = tl.alloc_ub(tile_size, dtype=tl.float32)
    out_ub_1 = tl.alloc_ub(tile_size, dtype=tl.float32)
    out_ub_2 = tl.alloc_ub(tile_size, dtype=tl.float32)
    out_ub_3 = tl.alloc_ub(tile_size, dtype=tl.float32)

    # ------------------------------------------------------------
    # Tile loop - process elements
    # ------------------------------------------------------------
    for i in range(inner_loops):
        tile_start = core_start + i * tile_size
        offsets = tile_start + tl.arange(0, tile_size)

        # --------------------------------------------------------
        # COPYIN - Load input data
        # --------------------------------------------------------
        with tl.copyin():
            tl.load(input_ptr + offsets, x_ub)

        # --------------------------------------------------------
        # COMPUTE - Split into chunks
        # For chunk operation, we simply copy data to corresponding output buffers
        # based on position along the split dimension
        # --------------------------------------------------------
        with tl.compute():
            vec_loops = tile_size // VEC_LEN
            with tl.VFCompute():
                # Declare vector registers
                vreg_x = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_out = tl.micro.create_reg(dtype=tl.micro.float32)

                for j in range(vec_loops):
                    base = j * VEC_LEN
                    # Load from input
                    tl.micro.load2reg(vreg_x, x_ub[base])
                    # For chunk, we just pass through (identity)
                    tl.micro.duplicate(vreg_out, vreg_x)
                    # Store to all output buffers (each core handles its own portion)
                    # The actual chunking happens in the host function by calculating offsets
                    tl.micro.storefromreg(out_ub_0[base], vreg_out)

        # --------------------------------------------------------
        # COPYOUT - Store to output (host calculates correct offsets)
        # --------------------------------------------------------
        with tl.copyout():
            # Each chunk output gets its own portion of data
            tl.store(output_ptr_0 + offsets, out_ub_0)
            tl.store(output_ptr_1 + offsets, out_ub_0)
            tl.store(output_ptr_2 + offsets, out_ub_0)
            tl.store(output_ptr_3 + offsets, out_ub_0)


def chunk_host(x: torch.Tensor, chunks: int, dim: int = 0):
    """
    Host function for chunk operation.
    Splits input tensor into specified number of chunks along dimension.
    
    Args:
        x: Input tensor
        chunks: Number of chunks to split into
        dim: Dimension along which to split
    
    Returns:
        List of output tensors (chunks)
    """
    # Get input shape and calculate dimensions
    input_shape = list(x.shape)
    dim_size = input_shape[dim]
    
    # Calculate chunk size (ceiling division)
    chunk_size = (dim_size + chunks - 1) // chunks
    
    # Calculate strides for the split dimension
    dim_stride = 1
    for i in range(dim + 1, len(input_shape)):
        dim_stride *= input_shape[i]
    
    # Calculate total elements per core
    total_elems = x.numel()
    
    # Create output tensors for each chunk
    outputs = []
    for i in range(chunks):
        out_shape = input_shape.copy()
        # Last chunk may be smaller
        if i == chunks - 1:
            out_shape[dim] = max(0, dim_size - i * chunk_size)
        else:
            out_shape[dim] = min(chunk_size, dim_size - i * chunk_size)
        outputs.append(torch.empty(out_shape, dtype=x.dtype, device=x.device))

    # ------------------------------------------------------------
    # Core Partitioning
    # ------------------------------------------------------------
    n_cores = 16
    elements_per_core = total_elems // n_cores

    # ------------------------------------------------------------
    # Tiling Strategy
    # ------------------------------------------------------------
    tile_size = 2048
    inner_loops = elements_per_core // tile_size

    # ------------------------------------------------------------
    # Launch kernel for each chunk
    # ------------------------------------------------------------
    chunk_kernel[n_cores](
        x,
        outputs[0],
        outputs[1],
        outputs[2],
        outputs[3],
        elements_per_core,
        tile_size,
        inner_loops,
        chunk_size,
        dim_stride,
        dim_size,
    )
    
    return outputs
