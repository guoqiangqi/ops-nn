"""
Softmax Operator Constraints Module

This module defines parameter dependencies and constraints for test case generation.
"""

from typing import List, Dict, Any


class SoftmaxConstraints:
    """Constraints for Softmax operator parameters"""
    
    @staticmethod
    def validate_dim_range(dim: int, rank: int) -> bool:
        """
        Validate dim is within valid range [-rank, rank-1]
        
        Args:
            dim: Normalization dimension
            rank: Tensor rank (number of dimensions)
        
        Returns:
            True if valid, False otherwise
        """
        return -rank <= dim <= rank - 1
    
    @staticmethod
    def normalize_dim(dim: int, rank: int) -> int:
        """
        Normalize negative dim to positive index
        
        Args:
            dim: Original dim value (can be negative)
            rank: Tensor rank
        
        Returns:
            Normalized positive dim index
        
        Example:
            normalize_dim(-1, 3) -> 2 (last dimension of 3D tensor)
        """
        if dim < 0:
            return dim + rank
        return dim
    
    @staticmethod
    def validate_output_shape(input_shape: List[int], output_shape: List[int]) -> bool:
        """
        Validate output shape matches input shape
        
        Args:
            input_shape: Input tensor shape
            output_shape: Output tensor shape
        
        Returns:
            True if shapes match, False otherwise
        """
        return input_shape == output_shape
    
    @staticmethod
    def validate_output_dtype(input_dtype: str, output_dtype: str) -> bool:
        """
        Validate output dtype matches input dtype
        
        Args:
            input_dtype: Input tensor dtype
            output_dtype: Output tensor dtype
        
        Returns:
            True if dtypes match, False otherwise
        """
        return input_dtype == output_dtype
    
    @staticmethod
    def get_reduce_size(input_shape: List[int], dim: int) -> int:
        """
        Calculate the size of reduction dimension
        
        Args:
            input_shape: Input tensor shape
            dim: Normalization dimension (already normalized)
        
        Returns:
            Size of the dimension to be reduced
        """
        rank = len(input_shape)
        dim_normalized = dim if dim >= 0 else dim + rank
        return input_shape[dim_normalized]
    
    @staticmethod
    def get_outer_inner_size(input_shape: List[int], dim: int) -> tuple:
        """
        Calculate outer and inner sizes for memory layout
        
        Args:
            input_shape: Input tensor shape
            dim: Normalization dimension (already normalized)
        
        Returns:
            Tuple of (outer_size, inner_size)
            - outer_size: Product of dimensions before dim
            - inner_size: Product of dimensions after dim
        """
        rank = len(input_shape)
        dim_normalized = dim if dim >= 0 else dim + rank
        
        outer_size = 1
        for i in range(dim_normalized):
            outer_size *= input_shape[i]
        
        inner_size = 1
        for i in range(dim_normalized + 1, rank):
            inner_size *= input_shape[i]
        
        return outer_size, inner_size


class ParameterDependencies:
    """Define dependencies between parameters for test case generation"""
    
    @staticmethod
    def get_valid_dims(rank: int) -> List[int]:
        """
        Get all valid dim values for a given rank
        
        Args:
            rank: Tensor rank
        
        Returns:
            List of valid dim values
        """
        return list(range(-rank, rank))
    
    @staticmethod
    def get_boundary_dims(rank: int) -> List[int]:
        """
        Get boundary dim values for a given rank
        
        Args:
            rank: Tensor rank
        
        Returns:
            List of boundary dim values (first, last, negative boundaries)
        """
        if rank == 0:
            return []
        return [-rank, 0, rank - 1, -1]
    
    @staticmethod
    def get_random_dims(rank: int, count: int = 5) -> List[int]:
        """
        Get random valid dim values for a given rank
        
        Args:
            rank: Tensor rank
            count: Number of random dims to generate
        
        Returns:
            List of random valid dim values
        """
        import random
        valid_dims = list(range(-rank, rank))
        return random.sample(valid_dims, min(count, len(valid_dims)))


class ShapeConstraints:
    """Constraints for tensor shapes"""
    
    @staticmethod
    def get_valid_shapes(rank_range: tuple = (1, 8), 
                        size_range: tuple = (1, 2097152)) -> List[List[int]]:
        """
        Generate valid tensor shapes
        
        Args:
            rank_range: Tuple of (min_rank, max_rank)
            size_range: Tuple of (min_size, max_size) per dimension
        
        Returns:
            List of valid shapes
        """
        min_rank, max_rank = rank_range
        min_size, max_size = size_range
        
        # Common test shapes
        shapes = [
            [1],  # 1D minimal
            [2, 2],  # 2D minimal
            [10, 20],  # 2D typical
            [1024, 1024],  # 2D large (cann-bench case)
            [10, 20, 30],  # 3D typical
            [2, 3, 4, 5],  # 4D typical
            [2, 2, 2, 2, 2],  # 5D minimal
            [2, 3, 4, 5, 6, 7, 8],  # 7D typical
            [2, 2, 2, 2, 2, 2, 2, 2],  # 8D maximal rank
        ]
        
        return shapes
    
    @staticmethod
    def get_special_shapes() -> List[List[int]]:
        """
        Get special/edge case shapes
        
        Returns:
            List of special shapes for boundary testing
        """
        return [
            [1],  # Single element
            [1, 1],  # Single element 2D
            [1000000],  # Very large 1D
            [1024, 1024],  # Square matrix
            [2048, 2048],  # Larger square
            [100, 1, 100],  # Dim size = 1 in middle
        ]


class ValueConstraints:
    """Constraints for tensor values"""
    
    @staticmethod
    def get_special_values() -> List[Dict[str, Any]]:
        """
        Get special value configurations for testing
        
        Returns:
            List of special value configs
        """
        return [
            {"name": "zeros", "description": "All zeros", "value": 0.0},
            {"name": "ones", "description": "All ones", "value": 1.0},
            {"name": "negative", "description": "All negative", "value": -1.0},
            {"name": "large_positive", "description": "Large positive values", "value": 1000.0},
            {"name": "large_negative", "description": "Large negative values", "value": -1000.0},
            {"name": "mixed", "description": "Mixed positive and negative", "range": [-10.0, 10.0]},
        ]
    
    @staticmethod
    def get_inf_nan_configs() -> List[Dict[str, Any]]:
        """
        Get inf/nan test configurations
        
        Returns:
            List of inf/nan configs
        """
        return [
            {"name": "contains_positive_inf", "description": "Contains +inf", "value": float('inf')},
            {"name": "contains_negative_inf", "description": "Contains -inf", "value": float('-inf')},
            {"name": "contains_nan", "description": "Contains NaN", "value": float('nan')},
            {"name": "all_positive_inf", "description": "All elements are +inf", "fill": float('inf')},
            {"name": "all_negative_inf", "description": "All elements are -inf", "fill": float('-inf')},
            {"name": "all_nan", "description": "All elements are NaN", "fill": float('nan')},
        ]


def get_precision_thresholds(dtype: str) -> Dict[str, float]:
    """
    Get precision thresholds for a given dtype
    
    Args:
        dtype: Data type string
    
    Returns:
        Dictionary with MERE and MARE thresholds
    """
    thresholds = {
        'float16': {'mere': 2 ** -10, 'mare': 10 * (2 ** -10)},
        'float32': {'mere': 2 ** -13, 'mare': 10 * (2 ** -13)},
        'bfloat16': {'mere': 2 ** -7, 'mare': 10 * (2 ** -7)},
    }
    
    return thresholds.get(dtype, {'mere': 1e-3, 'mare': 1e-2})


# Export main classes
__all__ = [
    'SoftmaxConstraints',
    'ParameterDependencies',
    'ShapeConstraints',
    'ValueConstraints',
    'get_precision_thresholds',
]
