import torch
import tile.language as tl


def GetVRegSize():
    return 256


def sizeof(dtype):
    return 4 if dtype == tl.float32 else 2


@ascend_kernel
def size_kernel(
    input_ptr,
    output_ptr,
    input_ndim,
    elements_per_core,
    tile_size,
    inner_loops,
):
    pid = tl.program_id(0)
    core_start = pid * elements_per_core

    # ------------------------------------------------------------
    # UB Buffers
    # ------------------------------------------------------------
    # Allocate UB buffer for input data (we need to load some data to get shape info)
    x_ub = tl.alloc_ub(tile_size, dtype=tl.float32)
    # Allocate UB buffer for output (shape info as int64)
    out_ub = tl.alloc_ub(input_ndim, dtype=tl.int64)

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
            # Load input data (needed to establish the tensor context)
            tl.load(input_ptr + offsets, x_ub)

        # --------------------------------------------------------
        # COMPUTE
        # --------------------------------------------------------
        # For Size operator, we extract the shape metadata
        # The shape is stored in the tensor descriptor, we copy it to output
        with tl.compute():
            # Size operation: get the shape of input tensor
            # We use extract_scalar to get individual shape dimensions
            # and store them in the output buffer
            for dim_idx in range(input_ndim):
                # Extract shape dimension from input tensor metadata
                # In practice, this reads from the tensor's shape info
                shape_val = tl.extract_scalar(input_ptr, dim_idx)
                tl.duplicate(out_ub[dim_idx:dim_idx+1], shape_val, count=1)

        # --------------------------------------------------------
        # COPYOUT
        # --------------------------------------------------------
        with tl.copyout():
            # Store the shape information to output
            # Output is a 1D tensor with input_ndim elements
            out_offsets = tl.arange(0, input_ndim)
            tl.store(output_ptr + out_offsets, out_ub)


def size_host(self: torch.Tensor, output: torch.Tensor):
    """
    Host function for Size operator.
    Returns the size of input tensor as a list stored in output tensor.
    
    Args:
        self: Input tensor of any shape
        output: Output tensor to store the shape (1D tensor with ndim elements)
    """
    input_shape = self.shape
    input_ndim = len(input_shape)
    total_elems = self.numel()

    # ------------------------------------------------------------
    # Core Partitioning
    # ------------------------------------------------------------
    n_cores = 1  # Size is a metadata operation, use single core
    elements_per_core = total_elems

    # ------------------------------------------------------------
    # Tiling Strategy
    # ------------------------------------------------------------
    # For Size, we don't need large tiles since we only need shape metadata
    tile_size = min(256, total_elems) if total_elems > 0 else 1
    inner_loops = elements_per_core // tile_size if tile_size > 0 else 1

    # ------------------------------------------------------------
    # Launch kernel
    # ------------------------------------------------------------
    size_kernel[n_cores](
        self,
        output,
        input_ndim,
        elements_per_core,
        tile_size,
        inner_loops,
    )
